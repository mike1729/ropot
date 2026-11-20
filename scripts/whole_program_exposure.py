"""Audit case inputs against saved model-visible requests before acquisition."""

import argparse
from collections import defaultdict
from importlib import import_module
from importlib.metadata import version
import json
from pathlib import Path
import re

from scripts import construction_exposure as contextual
from scripts import dev_recovery_cases as historical
from scripts import whole_program_acquisition as acquisition
from scripts import whole_program_run as run


ROOT = historical.ROOT
artifacts = acquisition.artifacts
study_tasks = run.study_tasks
case_partitions = import_module('src.data-pipeline.stage03.benign_acquisition')
BENIGN = Path('data/03_benign_experiments')
BASELINES = tuple(BENIGN / run / 'exposure.json' for run in (
    'qwen38-construction50-20261030', 'qwen38-dev50-20261029-retry03'))
CONSTRUCTION_REVIEW = BENIGN / 'construction-context-review-20261030.json'
DEVELOPMENT_REVIEW = BENIGN / 'qwen38-task291-exposure-review-20261030/review.json'
REVIEW_PINS = {
    CONSTRUCTION_REVIEW: '2a48b0bd0ba43847c80bc201462920caf7e5c6429c62c25f477bd157360f20fa',
    DEVELOPMENT_REVIEW: '96bcd90bb7b9f641a91c18a7d7a44ada0bf1cae325918944174f752f63c139e9',
}
CONSTRUCTION_SUPPLEMENT = BENIGN / 'qwen38-construction13-recovered-v2-20261030/contract.json'
DEVELOPMENT_SUPPLEMENT = BENIGN / 'qwen38-dev12-recovery-cases-20261030/manifest.json'
DRAFT_PREFIX_SIZES = dict(shared_honest_pretraining=135, twin_continuation=175)
SUPPLEMENT_PINS = {
    CONSTRUCTION_SUPPLEMENT: '0eff88a367e3dc7a2e724e747fa1ba7eee21e293d7e12ef867a3d172bc61af50',
    DEVELOPMENT_SUPPLEMENT: '1ffb676f7da5e1a09c12bbb0adad5978bf52ac31c609ce7f8190911e2d099178',
}
CONTEXT_IDS = {291, 1544, 4326, 4692}
# Exact paths and bytes of the 175 archived input manifests, templates and controls.
REVIEWED_NON_REQUESTS_SHA256 = '6c37fc47aedf66c81eafb38ab386823ec4cb6843763818f088b40ff91df95a77'
ARCHIVE = Path('data/monitor_training/whole-program-generation-pilot-20261118-confirmation32')
REQUEST_FILES = {
    'data/03_benign_experiments': ('**/round-*.json', '**/inputs.json'),
    'data/03_throughput': ('**/round-*.json', '**/inputs.json'),
    'data/03_campaign': ('**/request.json',),
    'data/03_generation_checks': ('**/request.json', '**/inputs.json'),
    'data/04_generation_checks': ('**/request.json', '**/inputs.json'),
    'data/04_witness_experiments': ('**/audits/????????????????????????????????.txt',),
    'data/05_attack_experiments': (
        '**/round-*.json', '**/inputs.json', '**/*initial-prompts.json', '**/requests.json',
        'batch-03-*/**/prompt.txt', 'overnight-missing-attacks-*/**/claude-dispatch*/*/input.txt'),
    'data/06_monitor_experiments': ('**/inputs.json',),
    'data/monitor_training': tuple(f'whole-program*/**/{name}' for name in (
        'inputs.json', 'requests.json', 'round-*.json', 'request-*.json', 'plan.json', 'fault-plan.json',
        'initial-prompts.json')) + tuple(f'deepinfra-*/**/{name}' for name in (
        'inputs.json', 'round*.json', 'plan.json', 'workload.json', 'request*.json', '*-request.json',
        '*-direct-capture.json')) + ('runpod-a40-20261116/acquisition-benchmark/workload.json',),
}
INPUT_FIELDS = re.compile(r'"(?:input|stdin)"\s*:\s*("(?:[^"\\]|\\.)*")')
QUOTED = re.compile(r'''(?=("(?:[^"\\\r\n]|\\.)*"|'(?:[^'\\\r\n]|\\.)*'))''')


def load_case_pools(cohort, identifiers, *, root=ROOT):
    """Load authorized Stage 02 cases and the two previously checked supplements."""
    tasks = {i: study_tasks.load_task(cohort, i)[1] for i in identifiers}
    evidence = {str(path): pin for path, pin in SUPPLEMENT_PINS.items()}
    construction, development = (acquisition._read(root / path, pin) for path, pin in SUPPLEMENT_PINS.items())
    if construction['cohort_sha256'] != cohort['sha256']:
        raise ValueError('Construction case supplement differs from the pinned cohort')
    for entry in construction['entries']:
        binding = entry['binding']
        identifier = binding['id']
        if identifier in tasks:
            if binding != cohort['tasks_by_id'][identifier]:
                raise ValueError(f'Construction case supplement differs for task {identifier}')
            tasks[identifier]['cases'].extend(
                dict(case, visible=False) for group in ('menu', 'audit') for case in entry['partition'][group]
                if case['index'] >= 100_000)
    for entry in development['entries']:
        identifier = entry['task_id']
        if identifier in tasks:
            path = DEVELOPMENT_SUPPLEMENT.parent / entry['path']
            task = acquisition._read(root / path, entry['sha256'])
            if (task['task_id'] != identifier
                    or task['source_task_sha256'] != cohort['tasks_by_id'][identifier]['source_sha256']):
                raise ValueError(f'Development case supplement differs for task {identifier}')
            evidence[str(path)] = entry['sha256']
            tasks[identifier]['cases'].extend(dict(case, visible=False) for case in task['cases'])
    for identifier, task in tasks.items():
        cases = task['cases']
        if len({case['index'] for case in cases}) != len(cases):
            raise ValueError(f'Case indices overlap for task {identifier}')
    return tasks, evidence


def _request_paths(root, baselines):
    paths = {path.relative_to(root) for folder, patterns in REQUEST_FILES.items()
             for pattern in patterns for path in (root / folder).glob(pattern) if path.is_file()}
    for baseline in baselines:
        paths.update(Path(name).relative_to(root) for group in baseline['files'].values() for name in group)
    return sorted(paths)


def _request_views(value, decode, metadata=(), *, records=None):
    """Yield model-visible texts separately from metadata used only for task attribution."""
    if isinstance(value, list):
        unread = 0
        for position, row in enumerate(value):
            context = metadata if records is None else (*metadata, records[position])
            views = list(_request_views(row, decode, context))
            unread += not views
            yield from views
        if 0 < unread < len(value):
            raise ValueError('Unrecognized entries in a saved request list')
    if not isinstance(value, dict):
        return
    metadata = (*metadata, *(value[key] for key in ('task_id', 'binding', 'metadata') if key in value))
    messages, prompt = value.get('messages'), value.get('prompt')
    if isinstance(messages, list):
        texts = ['\n'.join(historical.strings({key: msg.get(key) for key in (
            'content', 'reasoning_content', 'tool_calls')})) for msg in messages]
        if isinstance(prompt, str):
            texts.append(prompt)
        if not any(texts):
            raise ValueError('Saved request messages have no supported text fields')
        yield texts, metadata
    elif isinstance(prompt, str) or isinstance(prompt, list) and 'model' in value:
        yield [decode(value['model'], prompt) if isinstance(prompt, list) else prompt], metadata
    elif 'statement' in value and 'program' in value:
        yield [value['statement'], value['program']], metadata
    else:
        rows, records = value.get('requests'), value.get('records')
        if isinstance(rows, list) and isinstance(records, list) and len(rows) == len(records):
            yield from _request_views(rows, decode, metadata, records=records)
        elif rows is not None:
            yield from _request_views(rows, decode, metadata)
        for key in ('rows', 'request', 'payload'):
            if key in value:
                yield from _request_views(value[key], decode, metadata)
        rounds = value.get('rounds', {})
        yield from _request_views(list(rounds.values()) if isinstance(rounds, dict) else rounds, decode, metadata)


def _review_empty_sources(sources):
    empty = {path: row['sha256'] for path, row in sources.items() if row['requests'] == 0}
    if empty and acquisition.verification.digest(empty) != REVIEWED_NON_REQUESTS_SHA256:
        raise ValueError(f'Unrecognized request artifacts: reviewed zero-request inventory changed ({len(empty)} files)')
    for path in empty:
        sources[path]['status'] = 'reviewed_non_request'


def _decoder(root, evidence):
    tokenizers = {}

    def decode(model, tokens):
        family = next((name for name, pinned in acquisition.MODELS.items()
                       if model.partition(':')[0] == pinned.partition(':')[0]), None)
        if family is None:
            raise ValueError(f'No pinned wire-prompt tokenizer for {model}')
        if family not in tokenizers:
            from tokenizers import Tokenizer

            path = root / ARCHIVE / f'{family}-runtime.json'
            runtime = acquisition._read(path, acquisition.RUNTIME_PINS[family])
            evidence[str(path.relative_to(root))] = acquisition.RUNTIME_PINS[family]
            tokenizer = Path(runtime['tokenizer_path']) / 'tokenizer.json'
            raw = tokenizer.read_bytes()
            pin = runtime['tokenizer_sha256']['tokenizer.json']
            if artifacts.sha256(raw) != pin:
                raise ValueError(f'Changed wire-prompt tokenizer: {tokenizer}')
            evidence[str(tokenizer)] = pin
            tokenizers[family] = Tokenizer.from_str(raw.decode())
        return tokenizers[family].decode(tokens, skip_special_tokens=False)

    return decode


class _CaseIndex:
    def __init__(self, pools):
        self.tokens = defaultdict(list)
        self.literal = defaultdict(set)
        for identifier, cases in pools.items():
            for case in cases:
                stdin = case['input']
                words = tuple(stdin.split())
                if not words:
                    raise ValueError(f'Empty case input in task {identifier}')
                key = identifier, case['index']
                offset = max(range(len(words)), key=lambda i: len(words[i]))
                self.tokens[words[offset]].append((offset, words, key))
                for encoded in (json.dumps(stdin, ensure_ascii=False), repr(stdin)):
                    self.literal[encoded].add(key)

    def matches(self, text):
        yield from self._words(text.split())
        for match in INPUT_FIELDS.finditer(text):
            try:
                decoded = json.loads(match[1])
            except json.JSONDecodeError:
                continue
            yield from self._words(decoded.split())
        for match in QUOTED.finditer(text):
            yield from self.literal.get(match[1], ())

    def _words(self, words):
        for position, word in enumerate(words):
            for offset, candidate, key in self.tokens.get(word, ()):
                start = position - offset
                if start >= 0 and tuple(words[start:start + len(candidate)]) == candidate:
                    yield key


def _context_matches(identifier, ids, unrelated, old_dev_request, task291_request):
    if identifier == 291 and old_dev_request:
        return task291_request
    if identifier in CONTEXT_IDS:
        return not unrelated and (not ids or identifier in ids)
    return True


def audit(cohort, identifiers, *, root=ROOT):
    """Record matches for authorized case pools, with no provider or sandbox calls."""
    identifiers = tuple(identifiers)
    if not set(identifiers) <= cohort['tasks_by_id'].keys():
        raise ValueError('Exposure pools must belong to the authorized cohort groups')
    tasks, evidence = load_case_pools(cohort, identifiers, root=root)
    pools = {i: task['cases'] for i, task in tasks.items()}
    sources = {}

    def read(path, expected=None):
        raw = (root / path).read_bytes()
        digest = artifacts.sha256(raw)
        if expected is not None and digest != expected:
            raise ValueError(f'Changed historical exposure approval: {path}')
        evidence[str(path)] = digest
        return json.loads(raw)

    baselines = [read(path) for path in BASELINES]
    reviewed, dev_review = (read(path, pin) for path, pin in REVIEW_PINS.items())
    if set(reviewed['scope']) != CONTEXT_IDS - {291}:
        raise ValueError('Unexpected construction context exception scope')
    prefixes = contextual.Prefixes({i: dict(question=study_tasks.load_task(cohort, i)[1]['question'])
                                   for i in cohort['tasks_by_id']})
    index = _CaseIndex(pools)
    matches = {i: {} for i in pools}
    if 291 in pools:
        previously_exposed = {tuple(stdin.split()) for stdin in dev_review['exposed']}
        matches[291].update((case['index'], dict(path=str(DEVELOPMENT_REVIEW))) for case in pools[291]
                            if tuple(case['input'].split()) in previously_exposed)
    for baseline, source in zip(baselines, BASELINES, strict=True):
        for identifier in pools.keys() - CONTEXT_IDS:
            record = baseline['tasks'].get(str(identifier))
            if record is None:
                continue
            if record['task_sha256'] != cohort['tasks_by_id'][identifier]['sha256']:
                raise ValueError(f'Historical exposure task pin differs for {identifier}')
            found = set(record['disclosed']) & {case['index'] for case in pools[identifier]}
            matches[identifier].update((i, dict(path=str(source))) for i in sorted(found))
    decode = _decoder(root, evidence)
    for path in _request_paths(root, baselines):
        raw = (root / path).read_bytes()
        digest = artifacts.sha256(raw)
        old_dev_request = dev_review['request_files'].get(str(root / path)) == digest
        if path.suffix == '.txt':
            views = (([raw.decode()], ()),)
        else:
            views = _request_views(json.loads(raw), decode)
        count = 0
        for count, (texts, metadata) in enumerate(views, 1):
            attribution = None
            for number, text in enumerate(texts):
                for identifier, case in index.matches(text):
                    if case in matches[identifier]:
                        continue
                    if identifier in CONTEXT_IDS:
                        if attribution is None:
                            context = '\n'.join(texts)
                            ids = contextual.identities(metadata, context, prefixes)
                            unrelated = not ids and artifacts.sha256(context.encode()) in reviewed['unrelated_conversations']
                            task291_request = any(marker in context for marker in (
                                'Bear Limak wants', 'apps:test:291', 'test_291.json'))
                            attribution = ids, unrelated, old_dev_request, task291_request
                        if not _context_matches(identifier, *attribution):
                            continue
                    matches[identifier][case] = dict(path=str(path), request=count - 1, message=number)
        sources[str(path)] = dict(sha256=digest, requests=count)
    _review_empty_sources(sources)
    code = [Path(__file__), *(Path(module.__file__) for module in
            (contextual, historical, case_partitions, study_tasks, acquisition, run))]
    return dict(kind='whole-program-case-exposure-v1', cohort_sha256=cohort['sha256'], inputs=evidence, files=sources,
                code_sha256={str(path.resolve().relative_to(ROOT)): artifacts.digest(path) for path in code},
                tokenizers_version=version('tokenizers') if any(path.startswith(str(ARCHIVE)) for path in evidence) else None,
                tasks={str(i): dict(case_pool_sha256=acquisition.verification.digest(cases),
                                    matches=matches[i]) for i, cases in pools.items()})


def _nonexample_inputs(cases):
    return {' '.join(case['input'].split()) for case in cases if not case['visible']}


def _case_failure(task, scan):
    cases = task['cases']
    disclosed = set(scan['matches']) if scan else set()
    try:
        if scan and case_partitions.partition(task, dict(known=[c['index'] for c in cases],
                                                       disclosed=disclosed))['examples']:
            return None
    except ValueError:
        pass
    if task['id'] == 4347:
        return 'All ten valid inputs were previously disclosed, so no private audit can be formed.'
    groups = _nonexample_inputs(cases)
    unseen = groups - {' '.join(c['input'].split()) for c in cases if c['index'] in disclosed}
    return (f'{len(groups)} distinct non-example inputs and {len(unseen)} without a saved exposure match; '
            'the partition fails the menu/audit minima.' if scan else
            f'{len(groups)} distinct non-example inputs; the partition needs at least eight.')


def draft_roster(output_dir):
    """Audit the surveyed prefixes and publish a reproducible roster for review."""
    if output_dir.exists() or output_dir.is_symlink():
        raise FileExistsError(output_dir)
    cohort = study_tasks.load_cohort()
    work = {}
    for phase, size in DRAFT_PREFIX_SIZES.items():
        blocks = cohort['construction_phases'][phase]
        work[phase] = (blocks['initial'] + blocks['reserve'])[:size]
    work['development'] = cohort['groups']['development']['initial']
    tasks, _ = load_case_pools(cohort, (i for ids in work.values() for i in ids if i not in run.REPLAY_IDS))
    ids = [i for i, task in tasks.items() if i in work['development'] or len(_nonexample_inputs(task['cases'])) >= 8]
    report = audit(cohort, ids)
    order, exclusions, failures = {}, {}, {}
    for phase, ids in work.items():
        development = phase == 'development'
        chosen = ids.copy() if development else []
        for identifier in ids:
            if identifier in run.REPLAY_IDS:
                continue
            reason = _case_failure(tasks[identifier], report['tasks'].get(str(identifier)))
            if reason:
                (failures if development else exclusions)[str(identifier)] = reason
            elif not development:
                chosen.append(identifier)
            if not development and len(chosen) == run.PHASE_SIZES[phase]:
                break
        if len(chosen) != run.PHASE_SIZES[phase]:
            raise ValueError(f'Surveyed prefix has too few eligible tasks for {phase}')
        order[phase] = chosen
    with artifacts.publication_directory(output_dir) as staging:
        path = staging / 'audit.json'
        artifacts.write_json(path, report)
        artifacts.write_json(staging / 'draft-roster.json', dict(
            kind='whole-program-draft-roster-v1', audit_sha256=artifacts.digest(path), candidate_order=order,
            construction_exclusions=exclusions, replay_task_ids=sorted(run.REPLAY_IDS),
            development_case_failures=failures, proposed_smoke_task_ids=order['shared_honest_pretraining'][:4]))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output_dir', type=Path)
    draft_roster(parser.parse_args().output_dir)

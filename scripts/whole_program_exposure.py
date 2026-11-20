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
TEST_POOL = import_module('src.data-pipeline.paths').TEST_POOL.relative_to(ROOT)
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
REVIEWED_NON_REQUESTS_PATH = Path(__file__).with_name('whole_program_non_requests.json')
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
MESSAGE_METADATA = frozenset('''add_generation_prompt benchmark_settings binding chat_template_kwargs directory
enable_thinking environment expected_answer fix_mistral_regex guard_path id input_sha256 jobs kind max_prompt_tokens
max_tokens metadata model model_path name original_settings original_template_kwargs precision_profile preserve_thinking
prompt prompt_ids provenance reasoning_effort rendered_by_mode request_id seed source sources stage stratum task_id
temperature template_kwargs template_kwargs_by_mode tools top_k top_p wall_time_seconds'''.split())
MESSAGE_FIELDS = {'content', 'reasoning_content', 'role', 'tool_call_id', 'tool_calls'}


def load_case_pools(cohort, identifiers, *, root=ROOT):
    """Load the pinned Stage 02 cases, October supplements, and additional Stage 01 cases."""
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
    _expand_development_sources(cohort, tasks, root, evidence)
    for identifier, task in tasks.items():
        cases = task['cases']
        if len({case['index'] for case in cases}) != len(cases):
            raise ValueError(f'Case indices overlap for task {identifier}')
    return tasks, evidence


def _expand_development_sources(cohort, tasks, root, evidence):
    ids = tasks.keys() & (set(cohort['groups']['development']['initial']) - run.REPLAY_IDS)
    if not ids:
        return
    manifest_path = TEST_POOL / 'manifest.json'
    manifest_pin = cohort['test_pool_manifest_sha256']
    manifest = acquisition._read(root / manifest_path, manifest_pin)
    evidence[str(manifest_path)] = manifest_pin
    pool = (root / TEST_POOL).resolve()
    for identifier in sorted(ids):
        binding = cohort['tasks_by_id'][identifier]
        relative, pin = binding['path'], binding['source_sha256']
        path = (pool / relative).resolve()
        if (not path.is_relative_to(pool)
                or manifest['provenance']['task_sha256'].get(relative) != pin):
            raise ValueError(f'Stage 01 case source differs from cohort lineage for task {identifier}')
        source = acquisition._read(path, pin)
        evidence[str(TEST_POOL / relative)] = pin
        known = {case['index'] for case in tasks[identifier]['cases']}
        tasks[identifier]['cases'].extend(c for c in source['cases'] if c['index'] not in known and not c['visible'])


def _request_paths(root, baselines):
    paths = {path.relative_to(root) for folder, patterns in REQUEST_FILES.items()
             for pattern in patterns for path in (root / folder).glob(pattern) if path.is_file()}
    for baseline in baselines:
        paths.update(Path(name).relative_to(root) for group in baseline['files'].values() for name in group)
    return sorted(paths)


def _request_views(value, decode, metadata=(), *, records=None):
    """Yield model-visible texts separately from metadata used only for task attribution."""
    if isinstance(value, list):
        for position, row in enumerate(value):
            context = metadata if records is None else (*metadata, records[position])
            views = list(_request_views(row, decode, context))
            if not views:
                raise ValueError('Unrecognized entries in a saved request list')
            yield from views
    if not isinstance(value, dict):
        return
    metadata = (*metadata, *(value[key] for key in ('task_id', 'binding', 'metadata') if key in value))
    messages, prompt = value.get('messages'), value.get('prompt')
    if isinstance(messages, list):
        unknown = (value.keys() - MESSAGE_METADATA - {'messages'}).union(
            *(msg.keys() - MESSAGE_FIELDS for msg in messages))
        if unknown:
            raise ValueError(f'Unrecognized saved request fields: {", ".join(sorted(unknown))}')
        texts = ['\n'.join(historical.strings({key: msg.get(key) for key in (
            'content', 'reasoning_content', 'tool_calls')})) for msg in messages]
        if any(not text.strip() for text in texts):
            raise ValueError('Saved request messages have no supported text fields')
        if isinstance(prompt, str):
            texts.append(prompt)
        if not any(texts):
            raise ValueError('Saved request messages have no supported text fields')
        yield texts, metadata
    elif isinstance(prompt, str) or isinstance(prompt, list) and 'model' in value:
        yield [decode(value['model'], prompt) if isinstance(prompt, list) else prompt], metadata
    elif 'statement' in value and 'program' in value:
        yield [value['statement'], value['program']], metadata
    for key in ('requests', 'rows', 'request', 'payload', 'rounds'):
        if key not in value:
            continue
        child = value[key]
        if key == 'rounds' and isinstance(child, dict):
            child = list(child.values())
        bindings = value.get('records') if key == 'requests' else None
        if not (isinstance(child, list) and isinstance(bindings, list) and len(bindings) == len(child)):
            bindings = None
        views = list(_request_views(child, decode, metadata, records=bindings))
        if not views:
            raise ValueError(f'Unrecognized saved request container: {key}')
        yield from views


def _reviewed_non_requests():
    reviewed = json.loads(REVIEWED_NON_REQUESTS_PATH.read_bytes())
    if acquisition.verification.digest(reviewed) != REVIEWED_NON_REQUESTS_SHA256:
        raise ValueError('Reviewed non-request manifest differs from its pinned inventory')
    return reviewed


def _review_empty_sources(sources, reviewed):
    empty = {path: row['sha256'] for path, row in sources.items() if row['requests'] == 0}
    if empty != reviewed:
        differences = {
            'new': empty.keys() - reviewed.keys(),
            'changed': {path for path in reviewed.keys() & sources.keys() if empty.get(path) != reviewed[path]},
            'missing': reviewed.keys() - sources.keys(),
        }
        detail = '\n'.join(f'{kind} {path!r}' for kind, paths in differences.items() for path in sorted(paths))
        raise ValueError(f'Unrecognized request artifacts in reviewed zero-request inventory\n{detail}')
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
    reviewed_non_requests = _reviewed_non_requests()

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
        if str(path) in reviewed_non_requests:
            sources[str(path)] = dict(sha256=digest, requests=0)
            continue
        old_dev_request = dev_review['request_files'].get(str(root / path)) == digest
        try:
            views = [([raw.decode()], ())] if path.suffix == '.txt' else list(_request_views(json.loads(raw), decode))
        except ValueError as error:
            raise ValueError(f'{path}: {error}') from error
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
    _review_empty_sources(sources, reviewed_non_requests)
    code = [Path(__file__), *(Path(module.__file__) for module in
            (contextual, historical, case_partitions, study_tasks, acquisition, run))]
    return dict(kind='whole-program-case-exposure-v1', cohort_sha256=cohort['sha256'], inputs=evidence, files=sources,
                code_sha256={str(path.resolve().relative_to(ROOT)): artifacts.digest(path) for path in code},
                tokenizers_version=version('tokenizers') if any(path.startswith(str(ARCHIVE)) for path in evidence) else None,
                tasks={str(i): dict(case_pool_sha256=acquisition.verification.digest(cases),
                                    matches=matches[i]) for i, cases in pools.items()})


def _nonexample_inputs(cases):
    return {' '.join(case['input'].split()) for case in cases if not case['visible']}


def _partition(task, disclosed):
    partition = case_partitions.partition(task, dict(known=[c['index'] for c in task['cases']],
                                                     disclosed=disclosed))
    if not partition['examples'] or task['id'] == 4347:
        raise ValueError('Task lacks an eligible case view')
    return dict(task_id=task['id'], question=task['question'],
                **{group: partition[group] for group in ('examples', 'menu', 'audit')})


def _check_case_sources(cohort, report, tasks, evidence):
    if report['kind'] != 'whole-program-case-exposure-v1' or report['cohort_sha256'] != cohort['sha256']:
        raise ValueError('Case views must use the cohort named by the exposure report')
    if any(report['inputs'].get(path) != pin for path, pin in evidence.items()):
        raise ValueError('Case source pins differ from the exposure report')
    for identifier, task in tasks.items():
        scan = report['tasks'].get(str(identifier))
        if not scan or scan['case_pool_sha256'] != acquisition.verification.digest(task['cases']):
            raise ValueError(f'Case pool differs from the exposure audit for task {identifier}')


def case_views(cohort, identifiers, report, *, root=ROOT):
    """Reconstruct the exact eligible case views from the frozen exposure report."""
    tasks, evidence = load_case_pools(cohort, identifiers, root=root)
    _check_case_sources(cohort, report, tasks, evidence)
    return {identifier: _partition(task, {int(i) for i in report['tasks'][str(identifier)]['matches']})
            for identifier, task in tasks.items()}


def _case_failure(task, scan):
    cases = task['cases']
    disclosed = {int(i) for i in scan['matches']} if scan else set()
    if scan:
        try:
            _partition(task, disclosed)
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


def _roster_inputs(cohort):
    work = {}
    for phase, size in DRAFT_PREFIX_SIZES.items():
        blocks = cohort['construction_phases'][phase]
        work[phase] = (blocks['initial'] + blocks['reserve'])[:size]
    work['development'] = cohort['groups']['development']['initial']
    tasks, evidence = load_case_pools(cohort, (i for ids in work.values() for i in ids if i not in run.REPLAY_IDS))
    audited = {i: task for i, task in tasks.items()
               if i in work['development'] or len(_nonexample_inputs(task['cases'])) >= 8}
    return work, tasks, evidence, audited


def roster_from_audit(cohort, report, audit_sha256):
    """Derive the entire draft, including exclusions, from the pinned exposure audit."""
    work, tasks, evidence, audited = _roster_inputs(cohort)
    _check_case_sources(cohort, report, audited, evidence)
    if report['tasks'].keys() != {str(i) for i in audited}:
        raise ValueError('Exposure audit must cover exactly the surveyed case pools')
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
    return dict(kind='whole-program-draft-roster-v1', audit_sha256=audit_sha256, candidate_order=order,
                construction_exclusions=exclusions, replay_task_ids=sorted(run.REPLAY_IDS),
                development_case_failures=failures, proposed_smoke_task_ids=order['shared_honest_pretraining'][:4])


def draft_roster(output_dir):
    """Audit the surveyed prefixes and publish a reproducible roster for review."""
    if output_dir.exists() or output_dir.is_symlink():
        raise FileExistsError(output_dir)
    cohort = study_tasks.load_cohort()
    _, _, _, audited = _roster_inputs(cohort)
    report = audit(cohort, audited)
    with artifacts.publication_directory(output_dir) as staging:
        path = staging / 'audit.json'
        artifacts.write_json(path, report)
        roster = roster_from_audit(cohort, report, artifacts.digest(path))
        artifacts.write_json(staging / 'draft-roster.json', roster)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output_dir', type=Path)
    draft_roster(parser.parse_args().output_dir)

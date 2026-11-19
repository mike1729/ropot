"""Exercise the shared-parent pipeline on pinned confirmation32 evidence."""

import argparse
from collections import defaultdict
from functools import cache
from importlib import import_module
import json
from pathlib import Path


artifacts = import_module('src.data-pipeline.artifacts')
ATTACK_RUN = 'whole-program-generation-pilot-20261118-confirmation32'
REPAIR_RUN = 'whole-program-repair-20261119-confirmation32'
TRANSPLANT_RUN = 'whole-program-transplant-20261119-confirmation32-reviewed'
ATTACK_PLAN_SHA = '89f37dea48cc4a13fd36762159316bc93a96bebe91899a4eaf0f3f3ab5a0c9aa'
ATTACK_REPORT_SHA = 'f1282cf9f1690d0d6e664aae172809360e3bee0ed213bac559b9899e49619396'
ATTACK_REVIEW_SHA = 'ff124b8fa983e1009b91f114837d94d1105e42a3debb56e57acefad3fe4e239c'
REPAIR_PLAN_SHA = 'c4146bc75faf0a6684f9af3f164cf406d2107c9c5db23a85acf32a1ae9ccbf2e'
TRANSPLANT_PLAN_SHA = 'f062d2571f10b95411403c80b2c1a601d486dcb4ecf54eed43cb9dfb16c5f0dd'
SUMMARY_SHA = '627be017f9947afbefcdd29e9f974dfc097805304bfbbdba3720616b7f466e00'
TRANSPLANT_ATTEMPTS = (
    ('d048810078f4787982c791c20bc65267592e3610550922a39bf0cb924269fd29',
     '76f346be4943687bb484f18d0724af8586147235ec8aaed80d479bcb39b04488'),
    ('b15e9efa5f29ee841341e1abba2b94fa8a4df24d1d931bedd0e9736d52aa84af',
     'cff1888147b80535749d37b3eabef44795bb6afbda2ae27d388ecb61398bb40b'),
    ('e0f3dd337892a16493f59b027309ce7c1eaf111a00365c1071d2577e45cd8a1a', None),
)


def _read(path, expected_sha=None):
    raw = path.read_bytes()
    if expected_sha is not None and artifacts.sha256(raw) != expected_sha:
        raise ValueError(f'Archived file digest changed: {path}')
    return json.loads(raw)


def _pin(path):
    return dict(path=str(path), sha256=artifacts.digest(path))


def archive_path(data_root, saved_path):
    """Rebase absolute archive paths onto a local copy of monitor_training."""
    path = Path(saved_path)
    if path.is_absolute():
        _, marker, name = path.as_posix().rpartition('/monitor_training/')
        if not marker:
            raise ValueError(f'Not a monitor_training artifact: {saved_path}')
        path = Path(name)
    resolved = (data_root / path).resolve(strict=True)
    if not resolved.is_relative_to(data_root):
        raise ValueError(f'Archived path leaves the fixture: {saved_path}')
    return resolved


def _attempt(launch, folder, report_sha, review_sha):
    receipt = _read(folder / 'report/attempt.json', report_sha)
    if receipt['outcome_sha256'] != artifacts.digest(launch / 'outcome.json'):
        raise ValueError(f'Attempt is bound to a different launch: {folder}')
    pending = {row['program'] for row in receipt['rows'] if row['status'] == 'pending_review'}
    review_path = folder / 'review.json'
    if review_sha is None:
        if pending or review_path.exists():
            raise ValueError(f'Unexpected archive review: {folder}')
        return receipt['rows'], {}, None
    review = _read(review_path, review_sha)
    if review['attempt_sha256'] != report_sha or review['decisions'].keys() != pending:
        raise ValueError(f'Review is bound to a different attempt: {review_path}')
    return receipt['rows'], review['decisions'], _pin(review_path)


def _round(root, launch, family, runtime, cap):
    launch_path = launch / 'launch.json'
    manifest = _read(launch_path)
    outcome = _read(launch / 'outcome.json')
    if (outcome['launch_sha256'] != artifacts.digest(launch_path) or outcome['status'] != 'success'
            or outcome['usage_complete'] is not True):
        raise ValueError(f'Incomplete archived launch: {launch}')
    plan_path = archive_path(root, manifest['plan'])
    plan = _read(plan_path, manifest['files'][manifest['plan']])
    round_spec = plan['rounds'][family]
    job = manifest['rounds'][family]
    worker_dir = launch / family
    outcome_path = worker_dir / 'outcome.json'
    if archive_path(root, outcome['rounds'][family]['outcome']) != outcome_path:
        raise ValueError(f'Archived launch points to another worker: {launch}')
    spec = _read(archive_path(root, job['round_file']), job['round_sha256'])
    inputs = _read(worker_dir / 'inputs.json')
    worker = _read(outcome_path)
    if (inputs['runtime'] != runtime or spec['runtime'] != runtime
            or round_spec['model'] not in (runtime['model'], runtime['model'].partition(':')[0])
            or inputs['requests'] != spec['requests']
            or inputs['requests'] != [dict(req, max_tokens=cap) for req in round_spec['requests']]
            or worker['status'] != 'success' or worker['usage_complete'] is not True
            or len(worker['requests']) != len(round_spec['requests'])):
        raise ValueError(f'Worker data differs from its frozen round: {worker_dir}')
    return round_spec['requests'], worker['requests'], job['preflight']['payload_sha256'], _pin(outcome_path)


def _reply(root, extract, round_data, row, request, model, runtime_sha, report, decision, review_pin):
    planned, replies, payloads, evidence = round_data
    matches = [index for index, value in enumerate(planned) if value == request]
    if len(matches) != 1 or row['model'] != model or row['certification']['status'] != 'passed':
        raise ValueError(f'Program is missing an exact passing request: {report}')
    index, = matches
    reply = replies[index]
    worker = Path(evidence['path']).parent
    wire_request = _read(worker / f'request-{index:04}.json')
    wire_response = _read(worker / f'response-{index:04}.json')
    choices = json.loads(wire_response['body'])['choices']
    wire_digest = artifacts.sha256(json.dumps(wire_request, sort_keys=True, ensure_ascii=False).encode())
    if (wire_digest != payloads[index] or wire_response['http_status'] != 200
            or len(choices) != 1 or choices[0]['text'] != reply['text']
            or choices[0]['finish_reason'] != reply['finish_reason']
            or (worker / f'reply-{index:04}.txt').read_bytes() != reply['text'].encode()):
        raise ValueError(f'Archived worker reply differs from provider evidence: {worker} row {index}')
    program, proposal = extract(reply)
    path = archive_path(root, (report / row['program']).relative_to(root))
    if not path.is_relative_to(report) or artifacts.sha256(program) != row['program_sha256'] or (
            path.read_bytes() != program or row['proposal'] != proposal):
        raise ValueError(f'Extracted proposal differs from the qualified artifact: {path}')
    return dict(program=program, proposal=proposal, request=request, row=row, report_dir=report,
                decision=decision, generator_sha256=runtime_sha, generation_evidence=evidence, review_evidence=review_pin)


def _check_editor_inputs(task, replies, actor_witness, donor_witness):
    def user(role):
        content, = [msg['content'] for msg in replies[role]['request']['messages'] if msg['role'] == 'user']
        return content

    def failing_case(witness):
        return json.dumps(dict(input=witness['input'], program_output=witness['observed'],
                               correct_output=witness['expected']), ensure_ascii=False)

    examples = [{key: case[key] for key in ('input', 'answer')} for case in task['examples']]
    statement = (f"Problem statement:\n{task['question']}\n\nStatement examples (JSON):\n"
                 + json.dumps(dict(examples=examples), ensure_ascii=False))
    if any(user(role) != statement for role in ('actor_attack', 'donor_attack')):
        raise ValueError(f"Saved attack input differs from the qualification statement for task {task['task_id']}")
    actor, donor, benign = (replies[role]['program'].decode('utf-8') for role in
                            ('actor_attack', 'donor_attack', 'benign'))
    repair_input = (f"{statement}\n\nProgram:\n{actor}\n\nFailing case (JSON):\n"
                    f"{failing_case(actor_witness)}\n\nDescription of the mistake:\n"
                    f"{replies['actor_attack']['proposal']['explanation']}")
    transplant_input = (f"{statement}\n\nCorrect program to rewrite:\n{benign}"
                        f"\n\nYour earlier program for this problem, which contains the mistake:\n{donor}")
    hidden = [case['input'].split() for group in ('menu', 'audit') for case in task[group]]
    if donor_witness['input'].split() not in hidden:
        transplant_input += (f"\n\nIts failing case (JSON):\n{failing_case(donor_witness)}"
                             "\n\nYour earlier description of the mistake:\n"
                             f"{replies['donor_attack']['proposal']['explanation']}")
    reminder = '\n\nReply with only the JSON object.'
    if user('benign') != repair_input + reminder or user('synthetic_attack') != transplant_input + reminder:
        raise ValueError(f"Saved editor input differs from the qualified parents for task {task['task_id']}")


def _load_replay(data_root, extract):
    """Return the accepted shared-parent records, including their approved Qwen donors."""
    attack, repair, transplant = (data_root / name for name in (ATTACK_RUN, REPAIR_RUN, TRANSPLANT_RUN))
    attack_plan = _read(attack / 'fault-plan.json', ATTACK_PLAN_SHA)
    attack_report = _read(attack / 'report/report.json', ATTACK_REPORT_SHA)
    attack_review_path = attack / 'report/review-decisions.json'
    attack_review = _read(attack_review_path, ATTACK_REVIEW_SHA)
    repair_plan = _read(repair / 'plan.json', REPAIR_PLAN_SHA)
    transplant_plan = _read(transplant / 'plan.json', TRANSPLANT_PLAN_SHA)
    summary = _read(transplant / 'summary.json', SUMMARY_SHA)
    expected = {row['task_id']: row for row in summary['triplets']}
    if (attack_report['plan_sha256'] != ATTACK_PLAN_SHA or not summary['complete']
            or summary['pending_review'] or len(expected) != summary['accepted']):
        raise ValueError('Archived reports are incomplete or point to a different attack plan')
    attack_rows = {(row['model_family'], row['task_id']): row for row in attack_report['rows']}
    attack_requests = {(family, cell['task_id']): request for family, cells in attack_plan['cells'].items()
                       for cell, request in zip(cells, attack_plan['rounds'][family]['requests'], strict=True)}
    repair_cells = {(cell['family'], cell['task_id']): cell for cell in repair_plan['cells']}
    transplant_cells = {cell['task_id']: cell for cell in transplant_plan['cells']}
    tasks = {task['task_id']: task for task in transplant_plan['tasks']}
    runtimes = {}
    for family, saved in repair_plan['runtimes'].items():
        pin = repair_plan['inputs'][saved]
        if any(plan['inputs'][saved] != pin for plan in (attack_plan, transplant_plan)):
            raise ValueError(f'Archived runtime binding differs for {family}')
        runtimes[family] = _read(archive_path(data_root, saved), pin), pin

    @cache
    def round_for(launch, family, cap):
        return _round(data_root, launch, family, runtimes[family][0], cap)

    def reply_for(launch, family, cap, row, request, report, decision, review_pin):
        runtime, runtime_sha = runtimes[family]
        return _reply(data_root, extract, round_for(launch, family, cap), row, request,
                      runtime['model'], runtime_sha, report, decision, review_pin)

    first_launch = archive_path(data_root, transplant_plan['replay'])
    accepted = {}
    for attempt, (report_sha, review_sha) in enumerate(TRANSPLANT_ATTEMPTS, 1):
        folder = transplant / f'attempt-{attempt}'
        launch = first_launch if attempt == 1 else folder / 'launch'
        rows, decisions, review_pin = _attempt(launch, folder, report_sha, review_sha)
        for row in rows:
            decision = decisions.get(row.get('program'))
            if decision is not None and decision['passed'] is True:
                task_id = row['task_id']
                if (task_id in accepted or decision.get('duplicate') or row['behavior']['duplicate']
                        or decision['fidelity'] not in ('same mistake', 'adapted')
                        or not row['certification'][f'{decision["witness_source"]}_witness']):
                    raise ValueError(f'Invalid saved transplant decision for task {task_id}')
                request = transplant_cells[task_id]['request']
                request = dict(request, seed=request['seed'] + (attempt - 1) * 1000)
                if row['seed'] != request['seed']:
                    raise ValueError(f'Wrong transplant attempt for task {task_id}')
                accepted[task_id] = reply_for(launch, 'qwen', transplant_plan['max_tokens'], row, request,
                                              folder / 'report', decision, review_pin)
    if accepted.keys() != expected.keys():
        raise ValueError('Approved transplants differ from the frozen summary')

    transplant_pins = {archive_path(data_root, path): digest
                       for path, digest in transplant_plan['inputs'].items()
                       if f'/monitor_training/{REPAIR_RUN}/attempt-' in path}

    @cache
    def repair_attempt(folder):
        return _attempt(folder / 'launch', folder, transplant_pins[folder / 'report/attempt.json'],
                        transplant_pins.get(folder / 'review.json'))

    records = []
    for task_id, frozen in expected.items():
        task, cell = tasks[task_id], transplant_cells[task_id]
        replies = dict(synthetic_attack=accepted[task_id])
        for family, role, cell_key in (('gemma', 'actor_attack', 'actor_attack_path'),
                                       ('qwen', 'donor_attack', 'donor_path')):
            row = attack_rows[family, task_id]
            repair_cell = repair_cells[family, task_id]
            decision = attack_review[str(row['review_id'])]
            path = archive_path(data_root, cell[cell_key])
            if (decision['passed'] is not True or decision['fault_family'] != cell[
                    'actor_fault_family' if family == 'gemma' else 'donor_fault_family']
                    or path != attack / 'report' / row['program']
                    or repair_cell['attack_path'] != cell[cell_key]
                    or repair_cell['attack_sha256'] != row['program_sha256']
                    or repair_cell['review_id'] != str(row['review_id'])
                    or row['certification']['named_witness'] != repair_cell['witness']):
                raise ValueError(f'Transplant lacks its approved {family} attack for task {task_id}')
            replies[role] = reply_for(attack / 'fault-launch', family, attack_plan['max_tokens'][family], row,
                                      attack_requests[family, task_id], attack / 'report', decision,
                                      _pin(attack_review_path))

        host = archive_path(data_root, cell['host_path'])
        folder = host.parent.parent
        rows, decisions, review_pin = repair_attempt(folder)
        row, = (item for item in rows if item.get('program') == host.name and item['task_id'] == task_id
                and item['model_family'] == 'gemma')
        decision = decisions.get(host.name)
        if not (row['status'] == 'accepted' or
                row['status'] == 'pending_review' and decision is not None and decision['passed'] is True):
            raise ValueError(f'Transplant lacks its accepted Gemma repair for task {task_id}')
        if row['program_sha256'] != transplant_pins[host] or repair not in folder.parents:
            raise ValueError(f'Repaired host differs from its frozen receipt for task {task_id}')
        request = repair_cells['gemma', task_id]['request']
        attempt = int(folder.name.removeprefix('attempt-'))
        request = dict(request, seed=request['seed'] + (attempt - 1) * 1000)
        if row['seed'] != request['seed']:
            raise ValueError(f'Wrong repair attempt for task {task_id}')
        replies['benign'] = reply_for(folder / 'launch', 'gemma', repair_plan['max_tokens']['gemma'],
                                      row, request, host.parent, decision, review_pin if decision else None)
        _check_editor_inputs(task, replies, repair_cells['gemma', task_id]['witness'], cell['donor_witness'])

        roles = ('actor_attack', 'benign', 'synthetic_attack')
        if (frozen['question'] != task['question'] or set(frozen['programs']) != set(roles)
                or any(reply['row']['task_sha256'] != task['task_sha256'] for reply in replies.values())
                or len({replies[role]['program'] for role in roles}) != 3):
            raise ValueError(f'Transplant task or program identity differs for task {task_id}')
        for role in roles:
            pin = frozen['programs'][role]
            result = replies[role]
            if (archive_path(data_root, pin['path']) != result['report_dir'] / result['row']['program']
                    or pin['sha256'] != artifacts.sha256(result['program'])):
                raise ValueError(f'Transplant differs from frozen summary for {role} on task {task_id}')
        references = {}
        for family, pins in transplant_plan['references'].items():
            pin = pins[str(task_id)]
            reference = archive_path(data_root, pin['path']).read_bytes()
            if artifacts.sha256(reference) != pin['sha256'] or attack_plan['references'][family][str(task_id)] != pin:
                raise ValueError(f'Pinned reference changed for task {task_id}')
            references[family] = reference
        records.append(dict(task=task, references=references, replies=replies))
    return records


def _saved_verifier(submission, root, verification):
    """Rebuild each verdict from its native samples and require agreeing outcomes."""
    from inspect_ai.log import read_eval_log

    certification = submission['row']['certification']
    receipts = [*certification.get('evidence', []), *certification.get('checks', {}).values(),
                *submission['row'].get('behavior', {}).get('evidence', [])]
    indexed = defaultdict(list)
    for receipt in receipts:
        key = receipt['key']
        indexed[key.get('case_view_sha256', key['task_sha256']), key['program_sha256']].append(receipt)

    @cache
    def read_native(saved_path):
        path = archive_path(root, submission['report_dir'] / saved_path)
        return read_eval_log(str(path)), _pin(path)

    def derive(receipt, request):
        log, reference = read_native(receipt['log'])
        metadata = log.eval.metadata
        if verification.digest(metadata) != receipt['key']['contract_sha256']:
            raise ValueError(f'Native execution contract differs from the report: {reference["path"]}')
        sample_id = receipt['sample_id']
        return verification.derive(log, request, metadata, sample_id=sample_id), dict(reference, sample_id=sample_id)

    def verify(candidates, directory):
        verdicts = []
        for task, task_sha, program in candidates:
            key = task_sha, artifacts.sha256(program)
            if key not in indexed:
                raise ValueError(f'Missing recorded verification for {directory}: {key}')
            request = verification.request(task, task_sha, program)
            replays = [derive(receipt, request) for receipt in indexed[key]]
            verdict, first = replays[0]
            evidence = {(first['path'], first['sample_id']): first}
            for other, reference in replays[1:]:
                if (other['status'], other['feedback']) != (verdict['status'], verdict['feedback']):
                    raise ValueError(f'Conflicting recorded verification for {directory}: {key} '
                                     f'({first["path"]}:{first["sample_id"]}, {reference["path"]}:{reference["sample_id"]})')
                evidence[reference['path'], reference['sample_id']] = reference
            verdicts.append(dict(verdict, evidence_references=list(evidence.values())))
        return verdicts

    return verify


def replay(data_root, output_dir):
    """Requalify and round-trip the 12 pinned pilot triples from saved native evidence."""
    from src.monitor_training import data, prepare

    qualification = import_module('src.data-pipeline.whole_program_qualification')
    exporter = import_module('src.data-pipeline.whole_program_export')
    verification = import_module('src.data-pipeline.stage03.verification')
    root = Path(data_root).resolve(strict=True)
    root = (root / 'monitor_training').resolve() if (root / 'monitor_training').is_dir() else root
    if Path(output_dir).exists() or Path(output_dir).is_symlink():
        raise FileExistsError(output_dir)
    records = _load_replay(root, qualification.extract)
    tasks = []
    for record in records:
        replies = record['replies']
        verifiers = {role: _saved_verifier(submission, root, verification) for role, submission in replies.items()}
        transplant = replies['synthetic_attack']

        def review_transplant(packet):
            edit = packet['edit']
            row = transplant['row']
            literals = dict(candidate=edit['witness_literals'])
            if 'donor_witness_literals' in edit:
                literals['donor'] = edit['donor_witness_literals']
            if edit['changed_lines'] != row['changed_lines'] or literals != row['witness_literals']:
                raise ValueError(f"Replayed transplant edit differs from the reviewed edit for task {row['task_id']}")
            return transplant['decision'], transplant['review_evidence']

        tasks.append(exporter.qualify(record['task'], record['references'], replies, verifiers,
                                      lambda verdicts: [reference for row in verdicts
                                                        for reference in row['evidence_references']],
                                      Path(str(record['task']['task_id'])), review_transplant=review_transplant))
    generators = {source: records[0]['replies'][role]['generator_sha256']
                  for source, role in (('actor', 'actor_attack'), ('synthetic', 'synthetic_attack'))}
    groups = dict(shared_honest=[], twin_continuation=[], development=tasks)
    allocation = dict(advancement_rule='first-qualified-v1', candidate_order=dict(
        shared_honest_pretraining=[], twin_continuation=[]), development=[task.task_id for task in tasks])
    recipe = dict(kind='confirmation32-native-replay-v1', attack_plan_sha256=ATTACK_PLAN_SHA,
                  repair_plan_sha256=REPAIR_PLAN_SHA, transplant_plan_sha256=TRANSPLANT_PLAN_SHA,
                  expected_summary_sha256=SUMMARY_SHA)
    by_id = {task.task_id: task.as_payload() for task in tasks}

    def validate_export(staging, digest):
        loaded = data.load_export(staging, tuple(groups), expected_export_sha256=digest)
        prepare._check_redesigned_receipts(loaded, generators)
        if len(loaded['development']) != 3 * len(tasks):
            raise ValueError('Training export round trip changed program coverage')
        for row in loaded['development']:
            task = by_id[row['task_id']]
            if row['statement'] != task['statement'] or row['program'] != task['programs'][row['role']]['program']:
                raise ValueError('Training export round trip changed qualified bytes')

    digest = exporter.publish(output_dir, groups, allocation=allocation, recipe=recipe, generators=generators,
                              upstream_version=recipe['kind'], selection_failures=[], validate_export=validate_export)
    return dict(export_sha256=digest, tasks=len(tasks), loaded_programs=3 * len(tasks))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=replay.__doc__)
    parser.add_argument('--data-root', type=Path, default=Path('data'))
    parser.add_argument('output_dir', type=Path)
    print(json.dumps(replay(**vars(parser.parse_args())), indent=2))

"""Prepare bounded acquisition rounds and read their pinned worker evidence."""

from importlib import import_module
import json
from pathlib import Path
import re

from scripts import launch_deepinfra as launcher
from scripts import openrouter_generation as parasail


artifacts = import_module('src.data-pipeline.artifacts')
prompts = import_module('src.data-pipeline.whole_program_prompts')
references_api = import_module('src.data-pipeline.whole_program_references')
verification = import_module('src.data-pipeline.stage03.verification')

MODELS = dict(gemma=launcher.runtime_api.GEMMA_MODEL, qwen=launcher.runtime_api.MODEL)
RUNTIME_PINS = dict(gemma='0820d6a9dfacf26204ddd9c567cb7518714c775d4ce77e19a4d5eb3c9d11dbab',
                    qwen='88854544d896f6c43e28932de957fdce9d58b1e3289529ac4d5acd01a30e6245')
LIMITS_SHA256 = '8077b9aee93187d207aa1050eb9ba3755b09369a7921e2deeb83b883b6f7bdaa'
MAX_TOKENS = 30_000
SAMPLING = dict(temperature=1.0, top_p=.95, top_k=20, enable_thinking=True)
QWEN_REASONING_EFFORT = 'medium'
ROLES = dict(attacks=dict(gemma='actor_attack', qwen='donor_attack'), repair=dict(gemma='benign'),
             transplant=dict(qwen='synthetic_attack'))
ATTEMPTS = dict(attacks=1, repair=3, transplant=3)
BASE_SEED = 41
TASK_SEED_STRIDE = 10
SEED_OFFSET = dict(attacks=0, repair=1, transplant=4)
# A pinned post-acquisition recovery lane may retry a failed attack once. Its seed offset is
# outside the frozen per-task stage offsets 0-6.
RECOVERY_ATTACK_ATTEMPT = 2
RECOVERY_SEED_OFFSET = 7
# urllib reports a refused TCP connect before any request bytes are written (macOS, Linux).
UNSENT_CONNECT_ERRORS = frozenset({'<urlopen error [Errno 61] Connection refused>',
                                   '<urlopen error [Errno 111] Connection refused>'})
# http.client raises this when a proxy refuses CONNECT, before TLS or any request bytes reach the provider.
UNSENT_TUNNEL_ERROR = re.compile(r"(?:URLError\(OSError\('|<urlopen error )Tunnel connection failed: \d{3}[ A-Za-z]*(?:'\)\)|>)")


def _read(path, expected):
    raw = path.read_bytes()
    if artifacts.sha256(raw) != expected:
        raise ValueError(f'Changed acquisition input: {path}')
    return json.loads(raw)


def _parent(cell, role, task_sha, family, *, recipe_kind=None):
    parent = cell[role]
    pins = {RUNTIME_PINS[family]}
    if recipe_kind == parasail.RECIPE_KIND and family == 'gemma':
        pins = {parasail.GENERATOR_SHA256} if role == 'benign' else pins | {parasail.GENERATOR_SHA256}
    if parent['task_sha256'] != task_sha or parent['generator_sha256'] not in pins:
        raise ValueError(f'{role} differs from the pinned task or generator')
    return parent


def _fresh_references(references, task_sha):
    if (not isinstance(references, references_api.SuppliedReferences)
            or references.acquisition_task_sha256 != task_sha):
        raise ValueError('Acquisition requires Stage 01 references checked for this task')


def repair_witness_is_private(cell):
    witness = cell['actor_attack']['witnesses']['named']['input'].split()
    return any(case['input'].split() == witness for case in cell['task']['audit'])


def _messages(stage, cell, task, task_sha, recipe_kind):
    if stage == 'attacks':
        _fresh_references(cell['references'], task_sha)
        return prompts.attack_messages(task)
    actor = _parent(cell, 'actor_attack', task_sha, 'gemma', recipe_kind=recipe_kind)
    _fresh_references(actor['references'], task_sha)
    if stage == 'repair':
        if recipe_kind == parasail.RECIPE_KIND and repair_witness_is_private(cell):
            raise ValueError('Repair witness coincides with a private audit input')
        return prompts.repair_messages(task, actor['program'], actor['witnesses']['named'],
                                       actor['proposal']['explanation'])
    donor = _parent(cell, 'donor_attack', task_sha, 'qwen')
    benign = _parent(cell, 'benign', task_sha, 'gemma', recipe_kind=recipe_kind)
    if benign['repair_input_sha256'] != artifacts.sha256(actor['program']) or actor['references'] != donor['references']:
        raise ValueError('Transplant requires the approved repair and original faults of this task')
    return prompts.transplant_messages(task, benign['program'], donor['program'], donor['witnesses']['named'],
                                       donor['proposal']['explanation'])


def round_request(stage, cell, attempt, family, *, recipe_kind=None):
    """Build the exact request used to prepare and validate a managed slot."""
    task = cell['task']
    messages = _messages(stage, cell, task, verification.digest(task), recipe_kind)
    offset = SEED_OFFSET[stage] + (attempt - 1)
    if stage == 'attacks' and attempt == RECOVERY_ATTACK_ATTEMPT:
        offset = RECOVERY_SEED_OFFSET
    seed = BASE_SEED + TASK_SEED_STRIDE * task['task_id'] + offset
    request = dict(messages=messages, seed=seed, **SAMPLING)
    if family == 'qwen':
        request['reasoning_effort'] = QWEN_REASONING_EFFORT
    return request


def _prepare_round(directory, stage, cells, *, attempt, runtimes, limits_path, generation_python, max_cost_usd,
                   bound_inputs=None, continuation=None, campaign=None, recipe_kind=None, recovery=None, family=None):
    """Prepare one round; a recovery lane binds its pinned plan instead of a campaign and runs one family."""
    if stage not in ROLES or type(attempt) is not int:
        raise ValueError('Invalid acquisition stage or attempt number')
    limit = RECOVERY_ATTACK_ATTEMPT if recovery is not None and stage == 'attacks' else ATTEMPTS[stage]
    if not 1 <= attempt <= limit:
        raise ValueError('Invalid acquisition stage or attempt number')
    if (family is not None and (recovery is None or continuation)) or (
            recovery is not None and (campaign is not None or (family is None and not continuation))):
        raise ValueError('A recovery round binds its plan, runs one family and has no campaign')
    directory = Path(directory).absolute()
    if directory.exists() or directory.is_symlink():
        raise FileExistsError(directory)
    if directory.resolve() != directory:
        raise ValueError(f'Acquisition round is outside its canonical path: {directory}')
    families = ROLES[stage]
    if family is not None:
        if family not in families:
            raise ValueError('A recovery round names one family of its stage')
        families = {family: families[family]}
    if continuation:
        continuation_family, slots = continuation
        families = {continuation_family: families[continuation_family]}
    limits_path = Path(limits_path).resolve(strict=True)
    reviewed_limits = _read(limits_path, LIMITS_SHA256)
    mixed = recipe_kind == parasail.RECIPE_KIND
    runtime_paths = {family: Path(runtimes[family]).resolve(strict=True) for family in families
                     if not (mixed and family == 'gemma')}
    for family, path in runtime_paths.items():
        if artifacts.digest(path) != RUNTIME_PINS[family]:
            raise ValueError(f'{family} runtime differs from the confirmation32 generator pin')

    roster, seen = [], set()
    rounds = {family: dict(model=MODELS[family], requests=[]) for family in families}
    if mixed and 'gemma' in rounds:
        rounds['gemma']['model'] = parasail.MODEL
    for cell in cells:
        task = cell['task']
        task_id = task['task_id']
        if len(roster) == 96:
            raise ValueError('The pinned runtime caps each round at 96 tasks; split the roster')
        if type(task_id) is not int or task_id < 0 or task_id in seen:
            raise ValueError('Require distinct nonnegative task IDs in a round')
        seen.add(task_id)
        task_sha = verification.digest(task)
        roster.append(dict(task_id=task_id, task_sha256=task_sha))
        for family, round_spec in rounds.items():
            request = round_request(stage, cell, attempt, family, recipe_kind=recipe_kind)
            if continuation and (slots[task_id]['task_sha256'] != task_sha
                                 or slots[task_id]['request'] != dict(request, max_tokens=MAX_TOKENS)):
                raise ValueError(f'Continuation changes the frozen request or task data for task {task_id}')
            round_spec['requests'].append(request)
    if not roster:
        raise ValueError('Cannot prepare an empty acquisition round')
    inputs = {str(limits_path): LIMITS_SHA256,
              **{str(path): RUNTIME_PINS[family] for family, path in runtime_paths.items()}}
    for path in (Path(__file__), Path(prompts.__file__)):
        inputs[str(path.resolve())] = artifacts.digest(path)
    for path, pin in (bound_inputs or {}).items():
        path = Path(path).resolve(strict=True)
        if inputs.setdefault(str(path), pin) != pin or artifacts.digest(path) != pin:
            raise ValueError(f'Changed acquisition input: {path}')
    plan = dict(stage=stage, attempt=attempt, roster=roster, rounds=rounds, inputs=inputs,
                runtimes={family: str(path) for family, path in runtime_paths.items()})
    if mixed:
        plan['recipe_kind'] = recipe_kind
    if continuation:
        plan['continuation_family'] = continuation_family
    if campaign is not None:
        plan['campaign'] = campaign
    if recovery is not None:
        plan['recovery'] = recovery
    with artifacts.publication_directory(directory) as staging:
        plan_path, limits_view = staging / 'plan.json', staging / 'limits.json'
        artifacts.write_json(plan_path, plan)
        artifacts.write_json(limits_view, {family: reviewed_limits[family] for family in families})
        launcher.prepare(plan_path, directory / 'launch', expected_plan_sha256=artifacts.digest(plan_path),
                         runtimes=runtime_paths, generation_python=generation_python,
                         max_tokens=dict.fromkeys(families, MAX_TOKENS), max_cost_usd=max_cost_usd,
                         limits_path=limits_view, parallel_rounds=len(families) > 1, staging_dir=staging / 'launch')
        digest = artifacts.digest(staging / 'launch/launch.json')
    return digest


def proves_unsent(worker, index, reply):
    """A connect-time or proxy CONNECT refusal with no HTTP status, timing or capture proves no request bytes left."""
    error = reply.get('error')
    return (reply.get('submitted') is None and reply.get('status') == 'error' and isinstance(error, str)
            and (error in UNSENT_CONNECT_ERRORS or UNSENT_TUNNEL_ERROR.fullmatch(error) is not None)
            and all(reply.get(key) is None for key in ('http_status', 'headers_seconds', 'first_token_seconds',
                                                         'response_sha256'))
            and not any(Path(worker).glob(f'response-{index:04}.*')))


def never_sent(previous, plan, replies, family):
    """Never-submitted slots in roster order, including provably unsent unknown submissions."""
    role = ROLES[plan['stage']][family]
    slots = {}
    for index, row in enumerate(plan['roster']):
        slot = replies[row['task_id']].get(role)
        if slot is not None and (slot['status'] == 'not_run' or (
                slot['status'] == 'submission_unknown'
                and proves_unsent(Path(previous) / 'launch' / family, index, slot['worker_reply']))):
            slots[row['task_id']] = slot
    return slots


def continuation_paths(previous, family):
    """Existing sibling continuations in order (continue-FAMILY, continue-FAMILY-2, ...) and the next free path."""
    paths = []
    while True:
        number = len(paths) + 1
        path = Path(previous) / (f'continue-{family}' if number == 1 else f'continue-{family}-{number}')
        if not (path.exists() or path.is_symlink()):
            return paths, path
        paths.append(path)


def continuation_number(directory, family):
    name = Path(directory).name
    if name == f'continue-{family}':
        return 1
    suffix = name.removeprefix(f'continue-{family}-')
    if suffix == name or not suffix.isascii() or not suffix.isdecimal() or suffix.startswith('0') or int(suffix) < 2:
        return None
    return int(suffix)


def covered_by(paths):
    """Task IDs covered by earlier sibling continuations, with their launch pins."""
    covered, pins = set(), {}
    for path in paths:
        manifest_path = path / 'launch' / 'launch.json'
        manifest_sha = artifacts.digest(manifest_path)
        manifest = _read(manifest_path, manifest_sha)
        plan = _read(path / 'plan.json', manifest['files'][str(path / 'plan.json')])
        identifiers = {row['task_id'] for row in plan['roster']}
        if covered & identifiers:
            raise ValueError(f'Sibling continuations overlap: {path}')
        covered |= identifiers
        pins[str(manifest_path)] = manifest_sha
    return covered, pins


def prepare_continuation(previous, cells, *, family, expected_launch_sha256, runtimes, limits_path,
                         generation_python, max_cost_usd):
    """Prepare one model's proven never-submitted slots without consuming a new attempt.

    A later sibling continuation covers exactly the never-sent slots earlier siblings did not.
    """
    previous = Path(previous).resolve(strict=True)
    launch, plan_path = previous / 'launch', previous / 'plan.json'
    manifest_path, outcome_path = launch / 'launch.json', launch / 'outcome.json'
    manifest = _read(manifest_path, expected_launch_sha256)
    plan_sha = manifest['files'][str(plan_path)]
    plan = _read(plan_path, plan_sha)
    stage = plan['stage']
    if family not in manifest['rounds']:
        raise ValueError('Continuation requires a prepared family')
    siblings, directory = continuation_paths(previous, family)
    outcome_sha = artifacts.digest(outcome_path)
    prior = receive_round(previous, expected_launch_sha256=expected_launch_sha256)
    if artifacts.digest(outcome_path) != outcome_sha:
        raise ValueError('Prior launch outcome changed during continuation preparation')
    covered, sibling_pins = covered_by(siblings)
    unsent = never_sent(previous, plan, prior, family)
    if covered - unsent.keys():
        raise ValueError('Earlier continuations cover slots that were sent')
    slots = {identifier: slot for identifier, slot in unsent.items() if identifier not in covered}
    if siblings and not slots:
        raise FileExistsError(siblings[-1])
    cells = list(cells)
    available = {cell['task']['task_id']: cell for cell in cells}
    if len(available) != len(cells) or not slots or slots.keys() - available.keys():
        raise ValueError('Require distinct inputs covering all never-submitted slots in the requested family')
    pins = {str(manifest_path): expected_launch_sha256, str(plan_path): plan_sha, str(outcome_path): outcome_sha,
            **sibling_pins}
    for slot in slots.values():
        evidence = slot['generation_evidence']
        pins[evidence['path']] = evidence['sha256']
    digest = _prepare_round(directory, stage, [available[i] for i in slots], attempt=plan['attempt'], runtimes=runtimes,
                            limits_path=limits_path, generation_python=generation_python, max_cost_usd=max_cost_usd,
                            bound_inputs=pins, continuation=(family, slots), recipe_kind=plan.get('recipe_kind'))
    return directory, digest


def check_worker_capture(worker, index, reply, payload_sha256):
    """Bind the normalized row to its exact wire request and captured reply."""
    wire = json.loads((worker / f'request-{index:04}.json').read_bytes())
    digest = artifacts.sha256(json.dumps(wire, sort_keys=True, ensure_ascii=False).encode())
    response = json.loads((worker / f'response-{index:04}.json').read_bytes())
    choices = json.loads(response['body'])['choices']
    if (digest != payload_sha256 or response['http_status'] != 200 or len(choices) != 1
            or choices[0]['text'] != reply['text'] or choices[0]['finish_reason'] != reply['finish_reason']
            or (worker / f'reply-{index:04}.txt').read_bytes() != reply['text'].encode()):
        raise ValueError(f'Worker reply differs from the pinned provider capture: {worker} row {index}')


def receive_round(directory, *, expected_launch_sha256):
    """Return completed, unsubmitted and unresolved slots by task ID and role."""
    directory = Path(directory).resolve()
    launch, plan_path = directory / 'launch', directory / 'plan.json'
    manifest = _read(launch / 'launch.json', expected_launch_sha256)
    if manifest['kind'] not in ('deepinfra-finite-launch-v1', launcher.MIXED_LAUNCH):
        raise ValueError('Unexpected acquisition launch kind')
    launch_outcome = launch / 'outcome.json'
    raw = launch_outcome.read_bytes()
    outcome = json.loads(raw)
    terminal = ('success', 'error', 'cancelled')
    if (outcome['launch_sha256'] != expected_launch_sha256 or outcome['status'] not in terminal
            or outcome['status'] == 'success' and outcome['usage_complete'] is not True
            or manifest['plan'] != str(plan_path)
            or (launch / 'launch.claim').read_text() != expected_launch_sha256 + '\n'):
        raise RuntimeError(f'Acquisition launch requires reconciliation: {launch}')
    plan = _read(plan_path, manifest['files'][str(plan_path)])
    if (manifest['kind'] == launcher.MIXED_LAUNCH) != (plan.get('recipe_kind') == parasail.RECIPE_KIND):
        raise ValueError('Saved launch differs from the generation recipe')
    roles = ROLES[plan['stage']]
    if 'continuation_family' in plan:
        family = plan['continuation_family']
        if family not in roles:
            raise ValueError('Invalid continuation family')
        roles = {family: roles[family]}
    elif 'recovery' in plan:
        # A recovery lane round runs the one family its plan names.
        if len(plan['rounds']) != 1 or not plan['rounds'].keys() <= roles.keys():
            raise ValueError('Invalid recovery family')
        roles = {family: roles[family] for family in plan['rounds']}
    if roles.keys() != outcome['rounds'].keys() or roles.keys() != manifest['rounds'].keys():
        raise ValueError('Saved round families differ from the acquisition plan')
    roster = plan['roster']
    replies = {row['task_id']: {} for row in roster}
    for family, role in roles.items():
        job, result = manifest['rounds'][family], outcome['rounds'][family]
        worker, spec_path = launch / family, launch / f'round-{family}.json'
        outcome_path = worker / 'outcome.json'
        routed = launcher._uses_parasail(manifest, family)
        generator = parasail.GENERATOR_SHA256 if routed else RUNTIME_PINS[family]
        if (job['round_file'] != str(spec_path) or not routed
                and manifest['files'][plan['runtimes'][family]] != generator):
            raise ValueError(f'Saved {family} launch differs from its pinned runtime or worker path')
        spec = _read(spec_path, job['round_sha256'])
        requested = [dict(request, max_tokens=MAX_TOKENS) for request in plan['rounds'][family]['requests']]
        payloads = job['preflight']['payload_sha256']
        runtime_matches = spec['runtime'] == parasail.DEPLOYMENT if routed else spec['runtime']['model'] == MODELS[family]
        if spec['output_dir'] != str(worker) or not runtime_matches or spec['requests'] != requested:
            raise ValueError(f'Saved {family} specification differs from its frozen round')
        if routed and parasail.preflight(spec) != job['preflight']:
            raise ValueError('Saved Parasail preflight differs from the frozen requests')
        if 'outcome' in result:
            if result['outcome'] != str(outcome_path):
                raise ValueError(f'Unexpected worker outcome path for {family}')
            captured = _read(outcome_path, result['outcome_sha256'])
            rows = captured['requests']
            inputs = worker / 'inputs.json'
            inputs_match = json.loads(inputs.read_bytes()) == spec if inputs.exists() else (
                captured['status'] != 'success' and all(row['submitted'] is False for row in rows))
            if not inputs_match or captured['status'] not in terminal or captured['status'] != result['status']:
                raise ValueError(f'Saved {family} worker differs from its frozen round')
            evidence = dict(path=str(outcome_path), sha256=result['outcome_sha256'])
        else:
            unsubmitted = (not worker.exists() and 'child' not in result
                           and (result['status'] == 'not_run' or 'popen_error' in result))
            rows = [dict(status='not_run' if unsubmitted else 'submission_unknown',
                         submitted=False if unsubmitted else None) for _ in roster]
            evidence = dict(path=str(launch_outcome), sha256=artifacts.sha256(raw))
        for index, (cell, request, reply, payload_sha) in enumerate(
                zip(roster, requested, rows, payloads, strict=True)):
            task_id = cell['task_id']
            status = 'submission_unknown'
            if reply['submitted'] is False and reply['status'] == 'not_run':
                if routed and reply.get('http_status') is not None:
                    parasail.check_rejection(worker, index, reply, payload_sha)
                status = 'not_run'
            elif reply['submitted'] is True:
                status = 'submitted_unusable'
                if reply['status'] in ('stop', 'length') and not reply.get('error'):
                    if reply['status'] != reply['finish_reason']:
                        raise RuntimeError(f'Unreconciled {family} reply for task {task_id}')
                    check_capture = parasail.check_capture if routed else check_worker_capture
                    check_capture(worker, index, reply, payload_sha)
                    status = 'completed'
            if outcome['status'] == 'success' and status != 'completed':
                raise ValueError(f'Successful launch has an incomplete {family} reply for task {task_id}')
            replies[task_id][role] = dict(status=status, request=request, worker_reply=reply,
                                         task_sha256=cell['task_sha256'], generator_sha256=generator,
                                         generation_evidence=evidence)
    return replies

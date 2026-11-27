"""Authorize acquisition rounds and continuations from a frozen allocation."""

from functools import partial
from importlib import import_module
import json
from pathlib import Path

from scripts import whole_program_acquisition as acquisition
from scripts import whole_program_recipe
from scripts import whole_program_verifier as journal
from scripts.process_whole_program_round import shard_lock


artifacts = acquisition.artifacts
study_tasks = import_module('src.data-pipeline.stage03.study_tasks')
RUN_ROOT = Path(__file__).resolve().parents[1] / 'data/monitor_training/whole-program-runs'
RECIPE_FILENAME = 'generation-recipe.json'
PHASE_SIZES = dict(shared_honest_pretraining=30, twin_continuation=70, development=50)
SELECTION_COUNTS = dict(shared_honest=6, twin_continuation={'minimum': 20}, development={'minimum': 20})
REPLAY_IDS = {184, 435, 568, 895, 903, 966, 1007, 1051, 1359, 2100, 4179, 4371}
EXPANSION_KIND = 'whole-program-expansion-v2'
EXPANSION_POLICY_PATH = Path(__file__).resolve().with_name('whole_program_expansion.py')


def load_allocation(path, *, expected_allocation_sha256):
    """Validate the pinned allocation against its campaign's contract."""
    allocation = acquisition._read(Path(path), expected_allocation_sha256)
    if allocation.get('kind') == EXPANSION_KIND:
        from scripts import whole_program_expansion as expansion

        expansion.validate_allocation(allocation)
        return allocation
    recipe_sha = allocation.get('generation_recipe_sha256')
    if not isinstance(recipe_sha, str) or not study_tasks.DIGEST.fullmatch(recipe_sha):
        raise ValueError('Allocation requires a generation recipe SHA-256')
    cohort = study_tasks.load_cohort()
    order = allocation['candidate_order']
    if (allocation['cohort_sha256'] != cohort['sha256'] or order.keys() != PHASE_SIZES.keys()
            or allocation['advancement_rule'] != 'first-qualified-v1'
            or allocation['selection_counts'] != SELECTION_COUNTS or allocation['twin_cohort_sizes'] != [8]):
        raise ValueError('Allocation differs from the pinned cohort or selection policy')
    exclusions = allocation.get('construction_exclusions')
    if not isinstance(exclusions, dict) or any(
            not isinstance(reason, str) or not reason.strip() for reason in exclusions.values()):
        raise ValueError('Construction exclusions require nonblank reasons')
    skipped = set()
    for phase, size in PHASE_SIZES.items():
        ids = order[phase]
        if not isinstance(ids, list) or len(ids) != size or any(type(i) is not int for i in ids):
            raise ValueError(f'Invalid candidate order for {phase}')
        if phase == 'development':
            if ids != cohort['groups']['development']['initial']:
                raise ValueError('Allocation must preserve the full development order')
        else:
            blocks = cohort['construction_phases'][phase]
            candidates = blocks['initial'] + blocks['reserve']
            selected = set(ids)
            if selected - set(candidates):
                raise ValueError(f'Allocation contains a task outside {phase}')
            prefix = candidates[:candidates.index(ids[-1]) + 1]
            if ids != [i for i in prefix if i in selected]:
                raise ValueError(f'Allocation must preserve Stage 02 order for {phase}')
            skipped.update(str(i) for i in prefix if i not in selected)
    if exclusions.keys() != skipped:
        raise ValueError('Record exactly the skipped construction candidates in the Stage 02 prefixes')
    all_ids = {i for ids in order.values() for i in ids}
    if len(all_ids) != sum(PHASE_SIZES.values()):
        raise ValueError('Allocation contains duplicate candidates')
    replay, failures = allocation['replay_task_ids'], allocation['prelaunch_failures']
    if (not isinstance(replay, list) or len(replay) != len(REPLAY_IDS)
            or set(replay) != REPLAY_IDS or REPLAY_IDS - set(order['development'])):
        raise ValueError('Allocation must retain exactly the reviewed development replay tasks')
    if (not isinstance(failures, dict) or '4347' not in failures
            or failures.keys() - {str(i) for i in all_ids - REPLAY_IDS}
            or any(not isinstance(reason, str) or not reason.strip() for reason in failures.values())):
        raise ValueError('Invalid prelaunch failure dispositions')
    fresh = all_ids - REPLAY_IDS - set(map(int, failures))
    shards, ceilings = allocation['fresh_shards'], allocation['shard_max_cost_usd']
    if (not isinstance(shards, list) or not shards
            or any(not isinstance(s, list) or not 1 <= len(s) <= 96 or any(type(i) is not int for i in s)
                   for s in shards)):
        raise ValueError('Require nonempty attack shards of at most 96 tasks')
    assigned = [i for shard in shards for i in shard]
    if len(assigned) != len(fresh) or set(assigned) != fresh:
        raise ValueError('Attack shards must cover fresh tasks exactly once')
    if not 2 <= len(shards[0]) <= 4 or set(shards[0]) & set(order['development']):
        raise ValueError('The first shard must be a two- to four-task construction smoke')
    if (not isinstance(ceilings, list) or len(ceilings) != len(shards)
            or any(not acquisition.launcher.runtime_api.positive(cap) for cap in ceilings) or ceilings[0] > 2):
        raise ValueError('Require positive shard ceilings and at most $2 for the smoke')
    return allocation


def _binding(campaign):
    allocation_path = Path(campaign['allocation_path']).resolve(strict=True)
    exposure_path = Path(campaign['exposure_path']).resolve(strict=True)
    allocation_sha, exposure_sha = campaign['allocation_sha256'], campaign['exposure_sha256']
    allocation = load_allocation(allocation_path, expected_allocation_sha256=allocation_sha)
    case_pin = 'case_views_sha256' if allocation.get('kind') == EXPANSION_KIND else 'exposure_sha256'
    if allocation[case_pin] != exposure_sha:
        raise ValueError('Exposure pin differs from the frozen allocation')
    recipe_path = allocation_path.with_name(RECIPE_FILENAME)
    if recipe_path.resolve() != recipe_path:
        raise ValueError('Generation recipe must be alongside the allocation')
    recipe_sha = allocation['generation_recipe_sha256']
    whole_program_recipe.validate_recipe(recipe_path, recipe_sha)
    exposure = acquisition._read(exposure_path, exposure_sha)['task_sha256']
    if (not isinstance(exposure, dict)
            or exposure.keys() != {str(i) for shard in allocation['fresh_shards'] for i in shard}
            or any(not isinstance(pin, str) or not study_tasks.DIGEST.fullmatch(pin) for pin in exposure.values())):
        raise ValueError('Exposure approval must cover exactly the frozen fresh case views')
    shard = campaign['shard']
    if type(shard) is not int or not 0 <= shard < len(allocation['fresh_shards']):
        raise ValueError('Unknown attack shard')
    directory = RUN_ROOT.resolve() / allocation_sha / 'attacks' / f'shard-{shard:02}'
    roster = [dict(task_id=i, task_sha256=exposure[str(i)]) for i in allocation['fresh_shards'][shard]]
    pins = {str(allocation_path): allocation_sha, str(exposure_path): exposure_sha, str(recipe_path): recipe_sha}
    if allocation.get('kind') == EXPANSION_KIND:
        pins[str(EXPANSION_POLICY_PATH)] = allocation['expansion_policy_sha256']
    return directory, roster, allocation['shard_max_cost_usd'][shard], pins


def recipe_kind(pins):
    path = next((path for path in pins if Path(path).name == RECIPE_FILENAME), None)
    kind = acquisition._read(Path(path), pins[path])['kind'] if path else None
    return kind if kind == acquisition.parasail.RECIPE_KIND else None


def _roster(tasks):
    return [dict(task_id=task['task_id'], task_sha256=acquisition.verification.digest(task)) for task in tasks]


def _case_views(directory):
    return directory.with_suffix('.case-views') / 'tasks.json'


def _queue_path(directory):
    return _case_views(directory).with_name('queue.json')


def load_shard(campaign, *, reuse_only=True):
    """Reconstruct the shard's approved task views and pinned Stage 01 references."""
    directory, roster, ceiling, pins = _binding(campaign)
    snapshot = _case_views(directory)
    if snapshot.resolve(strict=True) != snapshot:
        raise ValueError('Saved case views are outside their canonical path')
    raw = snapshot.read_bytes()
    tasks = json.loads(raw)
    if _roster(tasks) != roster:
        raise ValueError('Saved case views differ from the independently approved shard')
    if any(not task['examples'] or len(task['menu']) < 4 or len(task['audit']) != 4 for task in tasks):
        raise ValueError('Fresh cells require examples, at least four menu cases, and four audit cases')
    pins[str(snapshot)] = artifacts.sha256(raw)
    queue = _queue_path(directory)
    if str(EXPANSION_POLICY_PATH) in pins:
        if queue.resolve(strict=True) != queue:
            raise ValueError('Saved queue assignment is outside its canonical path')
        pins[str(queue)] = artifacts.digest(queue)
    cohort = study_tasks.load_cohort()
    verify = partial(journal.verify, reuse_only=reuse_only)
    reference_root = directory.parents[1] / 'references'
    cells = []
    for task in tasks:
        reference_dir = reference_root / str(task['task_id'])
        if reference_dir.resolve() != reference_dir:
            raise ValueError('Stage 01 references are outside their canonical path')
        references = acquisition.references_api.load_stage01_references(
            cohort, task, verify, reference_dir)
        for ref in journal.evidence_references(references.supplemental_verdicts):
            path = Path(ref['path'])
            if path.resolve() != path or not path.is_relative_to(reference_dir):
                raise ValueError('Stage 01 supplemental evidence is outside its canonical task path')
            pins[str(path)] = ref['sha256']
        cells.append(dict(task=task, references=references))
    return directory, cells, ceiling, pins


def prepare_attacks(allocation_path, exposure_path, cells, *, expected_allocation_sha256, expected_exposure_sha256,
                    shard, runtimes, limits_path, generation_python):
    """Prepare one canonical initial shard without dispatching provider requests."""
    campaign = dict(allocation_path=str(Path(allocation_path).resolve()), allocation_sha256=expected_allocation_sha256,
                    exposure_path=str(Path(exposure_path).resolve()), exposure_sha256=expected_exposure_sha256, shard=shard)
    directory, roster, _, _ = _binding(campaign)
    if directory.exists() or directory.is_symlink():
        raise FileExistsError(directory)
    tasks = [cell['task'] for cell in cells]
    if _roster(tasks) != roster:
        raise ValueError('Cells differ from the independently approved shard and case views')
    if any(not t['examples'] or len(t['menu']) < 4 or len(t['audit']) != 4 for t in tasks):
        raise ValueError('Fresh cells require examples, at least four menu cases, and four audit cases')
    with shard_lock(directory):
        snapshot = _case_views(directory)
        queue = _expansion_launch_policy(campaign, 'attacks', None)
        if not snapshot.exists():
            with artifacts.publication_directory(snapshot.parent) as staging:
                artifacts.write_json(staging / snapshot.name, tasks)
                if queue is not None:
                    artifacts.write_json(staging / _queue_path(directory).name, queue)
        directory, cells, ceiling, pins = load_shard(campaign, reuse_only=False)
        digest = acquisition._prepare_round(directory, 'attacks', cells, attempt=1, runtimes=runtimes,
                                            limits_path=limits_path, generation_python=generation_python,
                                            max_cost_usd=ceiling, bound_inputs=pins, campaign=campaign,
                                            recipe_kind=recipe_kind(pins))
    return directory, digest


def _editor_worklist(campaign, stage, attempt):
    from scripts.whole_program_history import editor_worklist

    return editor_worklist(campaign, stage, attempt)


def _expansion_launch_policy(campaign, stage, ceiling):
    allocation = acquisition._read(Path(campaign['allocation_path']), campaign['allocation_sha256'])
    if allocation.get('kind') != EXPANSION_KIND:
        return
    if stage == 'attacks':
        from scripts import whole_program_expansion as expansion

        queue = expansion.authorize_attack_shard(campaign, allocation)
        return dict(allocation_sha256=campaign['allocation_sha256'], shard=campaign['shard'], queue=queue)
    elif (not acquisition.launcher.runtime_api.positive(ceiling)
          or ceiling > allocation['editor_max_cost_usd'][campaign['shard']][stage]):
        raise ValueError('Editor launch exceeds the frozen expansion shard ceiling')


def prepare_editor(campaign, stage, *, attempt, runtimes, limits_path, generation_python, max_cost_usd):
    """Prepare the single canonical editor round from closed predecessor evidence."""
    if stage not in ('repair', 'transplant') or type(attempt) is not int or not 1 <= attempt <= acquisition.ATTEMPTS[stage]:
        raise ValueError('Invalid editor stage or attempt')
    shard, _, _, _ = _binding(campaign)
    _expansion_launch_policy(campaign, stage, max_cost_usd)
    with shard_lock(shard):
        directory, cells, pins = _editor_worklist(campaign, stage, attempt)
        if directory.exists() or directory.is_symlink():
            # The worklist grew after the base round, e.g. through a resent never-submitted predecessor slot.
            directory, cells, earlier = _supplement(directory, cells)
            pins = {**pins, **earlier}
        digest = acquisition._prepare_round(directory, stage, cells, attempt=attempt, runtimes=runtimes,
                                            limits_path=limits_path, generation_python=generation_python,
                                            max_cost_usd=max_cost_usd, bound_inputs=pins, campaign=campaign,
                                            recipe_kind=recipe_kind(pins))
    return directory, digest


def supplement_paths(base):
    """Existing supplements of a logical editor attempt in order, and the next free path."""
    paths = []
    while True:
        path = Path(base) / f'supplement-{len(paths) + 1}'
        if not (path.exists() or path.is_symlink()):
            return paths, path
        paths.append(path)


def _supplement(base, cells, *, upto=None):
    """Split a grown canonical worklist: earlier physical rounds keep their rosters, a supplement takes the rest."""
    supplements, path = supplement_paths(base)
    if upto is not None:
        if upto > len(supplements):
            raise ValueError('Supplement is outside its canonical path')
        supplements, path = supplements[:upto - 1], supplements[upto - 1]
    covered, pins = set(), {}
    for earlier in [base, *supplements]:
        manifest_path = earlier / 'launch' / 'launch.json'
        manifest_sha = artifacts.digest(manifest_path)
        manifest = acquisition._read(manifest_path, manifest_sha)
        plan = acquisition._read(earlier / 'plan.json', manifest['files'][str(earlier / 'plan.json')])
        covered.update(row['task_id'] for row in plan['roster'])
        pins[str(manifest_path)] = manifest_sha
    identifiers = [cell['task']['task_id'] for cell in cells]
    missing = [cell for cell in cells if cell['task']['task_id'] not in covered]
    if covered - set(identifiers):
        raise ValueError('Supplement requires earlier rounds within the canonical worklist')
    if not missing:
        raise FileExistsError(base)
    return path, missing, pins


def _require_pins(manifest, pins):
    if any(manifest['files'].get(path) != pin for path, pin in pins.items()):
        raise ValueError('Acquisition launch lacks required allocation or predecessor pins')


def _grown(path):
    """Acquisition round evidence inside a shard tree, which a predecessor may have grown after a round."""
    parts = Path(path).parts
    return any(parts[i - 1] == 'attacks' and parts[i].startswith('shard-') and parts[i][6:].isdecimal()
               for i in range(1, len(parts) - 1))


def require_settled_pins(manifest, pins):
    """Like _require_pins for an earlier round: it cannot pin predecessor growth that came later.

    Allocation, case-view, recipe and reference pins stay strict, every held pin must match, and
    history separately requires each saved request to equal one derived from current evidence.
    """
    files = manifest['files']
    if any(files.get(path, pin) != pin or (path not in files and not _grown(path)) for path, pin in pins.items()):
        raise ValueError('Acquisition launch lacks required allocation or predecessor pins')


def _validate_continuation(directory, manifest, plan):
    family = plan['continuation_family']
    stage = plan['stage']
    number = acquisition.continuation_number(directory.parent, family) if family in acquisition.ROLES[stage] else None
    if number is None or 'campaign' in plan:
        raise ValueError('Acquisition continuation is outside its canonical path')
    previous = directory.parent.parent
    siblings, _ = acquisition.continuation_paths(previous, family)
    if len(siblings) < number or siblings[number - 1] != directory.parent:
        raise ValueError('Acquisition continuation is outside its canonical path')
    covered, sibling_pins = acquisition.covered_by(siblings[:number - 1])
    _require_pins(manifest, sibling_pins)
    prior_launch = previous / 'launch'
    prior_manifest_path, prior_plan_path = prior_launch / 'launch.json', previous / 'plan.json'
    pins = manifest['files']
    prior_pin = pins.get(str(prior_manifest_path))
    prior = acquisition._read(prior_manifest_path, prior_pin)
    if prior['plan'] != str(prior_plan_path):
        raise ValueError('Acquisition continuation changed the predecessor plan path')
    _require_pins(manifest, {str(prior_plan_path): prior['files'][str(prior_plan_path)]})
    prior_plan = acquisition._read(prior_plan_path, pins[str(prior_plan_path)])
    if (prior_plan['stage'], prior_plan['attempt']) != (stage, plan['attempt']):
        raise ValueError('Acquisition continuation changed its predecessor stage or attempt')
    if plan.get('recipe_kind') != prior_plan.get('recipe_kind'):
        raise ValueError('Continuation changed its predecessor generation recipe')
    if plan.get('recipe_kind') == acquisition.parasail.RECIPE_KIND and manifest['max_cost_usd'] > prior['max_cost_usd']:
        raise ValueError('Continuation exceeds its predecessor spending ceiling')
    validate_run_launch(prior_launch, prior, prior_plan, settled=True)
    outcome_path = prior_launch / 'outcome.json'
    outcome_pin = pins.get(str(outcome_path))
    acquisition._read(outcome_path, outcome_pin)
    replies = acquisition.receive_round(previous, expected_launch_sha256=prior_pin)
    if artifacts.digest(outcome_path) != outcome_pin:
        raise ValueError('Acquisition continuation changed the predecessor outcome')
    remaining = {i: slot for i, slot in acquisition.never_sent(previous, prior_plan, replies, family).items()
                 if i not in covered}
    chosen = {row['task_id'] for row in plan['roster']}
    # A sibling covers never-sent slots that earlier siblings left, in roster order; settling requires all of them.
    slots = [(i, slot) for i, slot in remaining.items() if i in chosen]
    roster = [dict(task_id=i, task_sha256=slot['task_sha256']) for i, slot in slots]
    if (not slots or plan['roster'] != roster or manifest['rounds'].keys() != {family}
            or plan['rounds'].keys() != {family}):
        raise ValueError('Continuation must cover exactly the predecessor never-submitted slots')
    _require_pins(manifest, {slot['generation_evidence']['path']: slot['generation_evidence']['sha256']
                             for _, slot in slots})
    requests = plan['rounds'][family]['requests']
    if [dict(req, max_tokens=acquisition.MAX_TOKENS) for req in requests] != [slot['request'] for _, slot in slots]:
        raise ValueError('Continuation changed a predecessor request or seed')


def check_launch_specs(directory, manifest, plan, *, max_attempt=None):
    """Check a launch's round path, stage, families and rendered requests against its plan."""
    directory = Path(directory)
    stage, attempt = plan.get('stage'), plan.get('attempt')
    if not isinstance(stage, str) or stage not in acquisition.ROLES:
        raise ValueError('Acquisition launch is outside its canonical round path or stage')
    limit = acquisition.ATTEMPTS[stage] if max_attempt is None else max_attempt
    if (type(attempt) is not int or not 1 <= attempt <= limit
            or Path(manifest['plan']) != directory.parent / 'plan.json'
            or directory.name != 'launch' or directory.resolve() != directory):
        raise ValueError('Acquisition launch is outside its canonical round path or stage')
    if (plan.get('rounds', {}).keys() != manifest['rounds'].keys()
            or manifest['rounds'].keys() - acquisition.ROLES[stage].keys()):
        raise ValueError('Acquisition launch families differ from its stage')
    mixed = plan.get('recipe_kind') == acquisition.parasail.RECIPE_KIND
    if mixed != (manifest['kind'] == acquisition.launcher.MIXED_LAUNCH):
        raise ValueError('Launch kind differs from the frozen generation recipe')
    for family, job in manifest['rounds'].items():
        model = acquisition.MODELS[family]
        if mixed and family == 'gemma':
            runtime = acquisition.parasail.DEPLOYMENT
            model = runtime['model']
        else:
            runtime_path = plan['runtimes'][family]
            runtime_pin = acquisition.RUNTIME_PINS[family]
            _require_pins(manifest, {runtime_path: runtime_pin})
            runtime = acquisition._read(Path(runtime_path), runtime_pin)
            runtime['tokenizer_path'] = str(Path(runtime['tokenizer_path']).resolve(strict=True))
        spec_path = directory / f'round-{family}.json'
        spec = acquisition._read(spec_path, job['round_sha256'])
        if (job['round_file'] != str(spec_path) or spec['output_dir'] != str(directory / family)
                or spec['runtime'] != runtime or runtime['model'] != model
                or plan['rounds'][family]['model'] != model
                or spec['requests'] != [dict(req, max_tokens=acquisition.MAX_TOKENS)
                                        for req in plan['rounds'][family]['requests']]):
            raise ValueError('Acquisition launch specification changed the approved output or request')


def validate_run_launch(directory, manifest, plan, *, settled=False):
    """Fail closed before the launcher can claim any initial or continued slot."""
    directory = Path(directory)
    if 'recovery' in plan:
        from scripts import whole_program_recovery as recovery

        recovery.validate_launch(directory, manifest, plan)
        return
    check_launch_specs(directory, manifest, plan)
    stage, attempt = plan['stage'], plan['attempt']
    if 'continuation_family' in plan:
        _validate_continuation(directory, manifest, plan)
        return
    if 'campaign' not in plan:
        raise ValueError('Acquisition launch requires an independently pinned allocation')
    if stage == 'attacks':
        round_dir, cells, ceiling, pins = load_shard(plan['campaign'])
        if manifest['max_cost_usd'] != ceiling:
            raise ValueError('Initial attack launch differs from its approved spending ceiling')
    else:
        round_dir, cells, pins = _editor_worklist(plan['campaign'], stage, attempt)
        name = directory.parent.name
        number = name.removeprefix('supplement-')
        if directory.parent.parent == round_dir and number != name:
            if not number.isascii() or not number.isdecimal() or number.startswith('0'):
                raise ValueError('Supplement is outside its canonical path')
            round_dir, cells, earlier = _supplement(round_dir, cells, upto=int(number))
            pins = {**pins, **earlier}
        if settled:
            # An earlier round keeps its own share of a worklist that grew after it; settling checks coverage.
            chosen = {row['task_id'] for row in plan['roster']}
            cells = [cell for cell in cells if cell['task']['task_id'] in chosen]
    if (directory != round_dir / 'launch' or plan['roster'] != _roster([cell['task'] for cell in cells])
            or manifest['rounds'].keys() != acquisition.ROLES[stage].keys()):
        raise ValueError('Acquisition launch differs from the approved canonical round')
    (require_settled_pins if settled else _require_pins)(manifest, pins)
    kind = recipe_kind(pins)
    if plan.get('recipe_kind') != kind:
        raise ValueError('Prepared plan differs from the allocation generation recipe')
    queue = _expansion_launch_policy(plan['campaign'], stage, manifest['max_cost_usd'])
    if queue is not None:
        queue_path = _queue_path(round_dir)
        if acquisition._read(queue_path, pins[str(queue_path)]) != queue:
            raise ValueError('Saved queue assignment differs from settled expansion evidence')
    for family, spec in plan['rounds'].items():
        if spec['requests'] != [acquisition.round_request(stage, cell, attempt, family, recipe_kind=kind)
                                for cell in cells]:
            raise ValueError('Acquisition requests differ from the approved task views or predecessor results')

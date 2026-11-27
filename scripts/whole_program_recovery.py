"""Retry failed twin-queue attacks of a settled expansion in a pinned post-acquisition recovery lane.

The frozen recipe allows one attack per model and task. After every shard of expansion 93f0b417
settled, the user approved one more attack for each failed side of a twin-queue task, under its own
seed, and a resend of attacks that a provider error left unusable. Accepted attacks stay in
canonical history. Lane rounds live in the run's recovery folder and launch only after their
worklist is rederived from saved evidence. Slots that were never sent or that a provider error cut
off are resent with the identical request; every other outcome is final.
"""

from argparse import ArgumentParser
from decimal import Decimal
import json
import math
from pathlib import Path

from scripts import process_whole_program_round as processor
from scripts import whole_program_acquisition as acquisition
from scripts import whole_program_history as history
from scripts import whole_program_recipe as generation
from scripts import whole_program_run as run


artifacts = acquisition.artifacts
KIND = 'whole-program-expansion-recovery-v1'
TWIN = 'twin_continuation'
PLAN_FIELDS = {'kind', 'allocation_sha256', 'case_views_sha256', 'decided_after_acquisition', 'reason', 'shards',
               'tasks'}
# Provider failures after submission: an OpenRouter error event, a non-terminal finish reason
# such as "error", or a stream that ended early or came from another deployment.
PROVIDER_ERRORS = frozenset({
    'Unexpected OpenRouter finish reason', 'OpenRouter reported a streaming error',
    'Incomplete reply or unexpected OpenRouter provider, model or completion ID'})
ATTACK_ROUNDS = (('gemma', 'resend'), ('gemma', 'retry'), ('qwen', 'retry'))
ATTEMPT = dict(resend=1, retry=acquisition.RECOVERY_ATTACK_ATTEMPT)
ATTACK_FAILURES = ('attack_rejected', 'attack_submitted_unusable')


def lane_root(allocation_sha256):
    return run.RUN_ROOT.resolve() / allocation_sha256 / 'recovery'


def plan_path(allocation_sha256):
    return lane_root(allocation_sha256) / 'plan.json'


def binding_for(path, sha256):
    return dict(plan_path=str(Path(path)), plan_sha256=sha256)


def _inputs(allocation_sha256):
    inputs = run.RUN_ROOT.resolve() / allocation_sha256 / 'inputs'
    return inputs / 'allocation.json', inputs / 'case-views.json'


def _campaign(allocation_sha256, case_views_sha256, shard):
    allocation_path, exposure_path = _inputs(allocation_sha256)
    return dict(allocation_path=str(allocation_path), allocation_sha256=allocation_sha256,
                exposure_path=str(exposure_path), exposure_sha256=case_views_sha256, shard=shard)


def _twin_shards(allocation_sha256):
    """Shards whose recorded queue assignment is twin continuation."""
    allocation_path, _ = _inputs(allocation_sha256)
    allocation = run.load_allocation(allocation_path, expected_allocation_sha256=allocation_sha256)
    if allocation.get('kind') != run.EXPANSION_KIND:
        raise ValueError('Attack recovery covers expansion allocations only')
    shards = []
    for shard in range(len(allocation['fresh_shards'])):
        queue = run._queue_path(run.RUN_ROOT.resolve() / allocation_sha256 / 'attacks' / f'shard-{shard:02}')
        if json.loads(queue.read_bytes())['queue'] == TWIN:
            shards.append(shard)
    return shards


def _canonical_attacks(allocation_sha256, case_views_sha256, shards):
    """Settled canonical attack rows, accepted attacks and cells for each task, with their pins."""
    roles = list(acquisition.ROLES['attacks'].values())
    state, pins = {}, {}
    for shard in shards:
        campaign = _campaign(allocation_sha256, case_views_sha256, shard)
        initial, cells, _, shard_pins = run.load_shard(campaign, reuse_only=True)
        rows, accepted = history._settled_round(initial, 'attacks', 1, cells, campaign, shard_pins)
        pins.update(shard_pins)
        for cell in cells:
            identifier = cell['task']['task_id']
            state[identifier] = (shard, cell, {role: rows[identifier, role] for role in roles},
                                 {role: accepted.get((identifier, role)) for role in roles})
    return state, pins


def derive_tasks(state):
    """Each task with a failed attack side: keep accepted sides, resend provider failures, retry the rest."""
    tasks = []
    for identifier, (shard, _, rows, _) in state.items():
        dispositions = {}
        for role, row in rows.items():
            status = row['status']
            if status == 'accepted':
                dispositions[role] = 'kept'
            elif status == 'submitted_unusable' and row.get('reason') in PROVIDER_ERRORS:
                dispositions[role] = 'resend'
            elif status in ('rejected', 'submitted_unusable'):
                dispositions[role] = 'retry'
            else:
                raise ValueError(f'Task {identifier} has an unresolved {role}: {status}')
        if set(dispositions.values()) != {'kept'}:
            tasks.append(dict(task_id=identifier, shard=shard, **dispositions))
    return tasks


def build_plan(allocation_sha256, case_views_sha256, reason):
    shards = _twin_shards(allocation_sha256)
    state, _ = _canonical_attacks(allocation_sha256, case_views_sha256, shards)
    return dict(kind=KIND, allocation_sha256=allocation_sha256, case_views_sha256=case_views_sha256,
                decided_after_acquisition=True, reason=reason, shards=shards, tasks=derive_tasks(state))


def write_plan(allocation_sha256, case_views_sha256, reason):
    if not isinstance(reason, str) or not reason.strip():
        raise ValueError('A recovery plan records its decision')
    path = plan_path(allocation_sha256)
    raw = (json.dumps(build_plan(allocation_sha256, case_views_sha256, reason), indent=2) + '\n').encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('xb') as handle:
        handle.write(raw)
    return path, artifacts.sha256(raw)


def _load(binding):
    """Verify the pinned plan against canonical history and build the lane's cells and base pins."""
    if not isinstance(binding, dict) or binding.keys() != {'plan_path', 'plan_sha256'}:
        raise ValueError('Malformed recovery binding')
    path = Path(binding['plan_path'])
    plan = acquisition._read(path, binding['plan_sha256'])
    if (not isinstance(plan, dict) or plan.keys() != PLAN_FIELDS or plan['kind'] != KIND
            or plan['decided_after_acquisition'] is not True or not isinstance(plan['reason'], str)
            or not plan['reason'].strip()):
        raise ValueError('Malformed expansion recovery plan')
    allocation_sha, views_sha = plan['allocation_sha256'], plan['case_views_sha256']
    root = lane_root(allocation_sha)
    if path != root / 'plan.json' or path.resolve(strict=True) != path:
        raise ValueError('Recovery plan is outside its run lane')
    shards = _twin_shards(allocation_sha)
    state, pins = _canonical_attacks(allocation_sha, views_sha, shards)
    if plan['shards'] != shards or plan['tasks'] != derive_tasks(state):
        raise ValueError('Recovery plan differs from the settled canonical attack failures')
    pins[str(path)] = binding['plan_sha256']
    cells, canonical = {}, {}
    for entry in plan['tasks']:
        identifier = entry['task_id']
        _, cell, rows, accepted = state[identifier]
        lane = dict(task=cell['task'], references=cell['references'])
        for role in acquisition.ROLES['attacks'].values():
            if entry[role] == 'kept':
                lane[role] = accepted[role]
        cells[identifier], canonical[identifier] = lane, rows
    return dict(root=root, plan=plan, cells=cells, canonical=canonical, pins=pins)


def _resendable(directory, plan, launch_sha256, family):
    """Slots never sent, or cut off by a provider error after submission, in roster order."""
    replies = acquisition.receive_round(directory, expected_launch_sha256=launch_sha256)
    slots = acquisition.never_sent(directory, plan, replies, family)
    role = acquisition.ROLES[plan['stage']][family]
    for row in plan['roster']:
        slot = replies[row['task_id']][role]
        if slot['status'] == 'submitted_unusable' and slot['worker_reply'].get('error') in PROVIDER_ERRORS:
            slots[row['task_id']] = slot
    return {row['task_id']: slots[row['task_id']] for row in plan['roster'] if row['task_id'] in slots}


def _round_files(directory):
    manifest_path, plan_path_ = directory / 'launch' / 'launch.json', directory / 'plan.json'
    if any(path.resolve(strict=True) != path for path in (manifest_path, plan_path_)):
        raise ValueError(f'Saved recovery round redirects outside its lane: {directory}')
    launch_sha = artifacts.digest(manifest_path)
    manifest = acquisition._read(manifest_path, launch_sha)
    plan_sha = manifest['files'][str(plan_path_)]
    if manifest['plan'] != str(plan_path_):
        raise ValueError(f'Saved recovery launch names another plan: {directory}')
    return launch_sha, manifest, plan_sha, acquisition._read(plan_path_, plan_sha)


def _settled(directory, stage, attempt, cells, family, binding, pins, *, continuation=False):
    """Read one saved lane round, folding in its resends; return rows, accepted results and evidence."""
    launch_sha, manifest, plan_sha, plan = _round_files(directory)
    kind = run.recipe_kind(pins)
    if (plan.get('stage') != stage or plan.get('attempt') != attempt or plan['roster'] != history._roster(cells)
            or plan.get('recovery') != binding or 'campaign' in plan
            or plan.get('continuation_family') != (family if continuation else None)
            or plan.get('recipe_kind') != kind or plan['rounds'].keys() != {family}
            or manifest['rounds'].keys() != {family}):
        raise ValueError(f'Saved recovery round differs from its derived worklist: {directory}')
    if plan['rounds'][family]['requests'] != [acquisition.round_request(stage, cell, attempt, family, recipe_kind=kind)
                                              for cell in cells]:
        raise ValueError(f'Saved recovery requests differ from their certified inputs: {directory}')
    run._require_pins(manifest, pins)
    report, accepted = processor.process_round(directory, cells, expected_launch_sha256=launch_sha, reuse_only=True)
    launch = directory / 'launch'
    report_path = processor._processing_dir(directory, report.get('recovery', 0)) / 'attempt.json'
    proof = {str(launch / 'launch.json'): launch_sha, str(directory / 'plan.json'): plan_sha,
             str(launch / 'outcome.json'): report['outcome_sha256']}
    evidence = dict(proof, **{str(report_path): artifacts.digest(report_path)})
    rows = {(row['task_id'], row['role']): dict(row, attempt_evidence=dict(
        path=str(report_path), sha256=evidence[str(report_path)])) for row in report['rows']}
    for row in rows.values():
        history._check_evidence(row['evidence'], directory)
        if 'review' in row:
            history._check_evidence(row['review'], directory)
        if row['status'] == 'verification_error' and not report.get('recovery'):
            raise ValueError(f'Recover sandbox failures before settling {directory}')
    slots = _resendable(directory, plan, launch_sha, family)
    siblings, _ = acquisition.continuation_paths(directory, family)
    if siblings and not slots:
        raise ValueError(f'Unexpected resend without resendable slots: {siblings[0]}')
    remaining, sibling_pins = [cell for cell in cells if cell['task']['task_id'] in slots], {}
    for child in siblings:
        child_sha, _, _, child_plan = _round_files(child)
        identifiers = [row['task_id'] for row in child_plan['roster']]
        subset = [cell for cell in remaining if cell['task']['task_id'] in identifiers]
        if [cell['task']['task_id'] for cell in subset] != identifiers:
            raise ValueError(f'Resend covers slots outside the resendable set: {child}')
        child_pins = dict(proof, **sibling_pins, **{slots[i]['generation_evidence']['path']:
                                                    slots[i]['generation_evidence']['sha256'] for i in identifiers})
        later, later_accepted, later_evidence = _settled(child, stage, attempt, subset, family, binding, child_pins,
                                                         continuation=True)
        rows.update(later)
        accepted.update(later_accepted)
        evidence.update(later_evidence)
        sibling_pins[str(child / 'launch' / 'launch.json')] = child_sha
        remaining = [cell for cell in remaining if cell['task']['task_id'] not in identifiers]
    if remaining:
        raise ValueError(f'Resend never-sent or provider-failed {family} slots before settling {directory}')
    return rows, accepted, evidence


def _checked(triple, root, identifier):
    if not isinstance(triple, processor.exporter._QualifiedTask) or triple.replayed or triple.task_id != identifier:
        raise ValueError('Recovery certification returned a different task or result type')
    run_root = root.parent
    for entry in triple.as_payload()['programs'].values():
        for reference in entry['receipt']['evidence']:
            history._check_evidence(reference, root, run_root / 'attacks', run_root / 'references' / str(identifier))
    return triple


def _attack_rosters(context):
    rosters = {}
    for family, kind in ATTACK_ROUNDS:
        role = acquisition.ROLES['attacks'][family]
        rosters[family, kind] = [context['cells'][entry['task_id']] for entry in context['plan']['tasks']
                                 if entry[role] == kind]
    return rosters


def _trace(binding, target=None):
    """Return a lane round's worklist for target, or every plan task's triple or terminal failure."""
    context = _load(binding)
    root, plan, cells, base = context['root'], context['plan'], context['cells'], context['pins']
    rosters = _attack_rosters(context)
    if target is not None and target[0] == 'attacks':
        family, kind = target[1:]
        if not rosters[family, kind]:
            raise ValueError('No eligible cells for the requested recovery round')
        return root / 'attacks' / f'{family}-{kind}', rosters[family, kind], dict(base), ATTEMPT[kind], family
    rows, accepted, pins = {}, {}, dict(base)
    for (family, kind), roster in rosters.items():
        directory = root / 'attacks' / f'{family}-{kind}'
        if not roster:
            if directory.exists() or directory.is_symlink():
                raise ValueError(f'Unexpected recovery round without eligible tasks: {directory}')
            continue
        later, later_accepted, evidence = _settled(directory, 'attacks', ATTEMPT[kind], roster, family, binding, base)
        rows.update(later)
        accepted.update(later_accepted)
        pins.update(evidence)
    failures, next_cells = {}, []
    for entry in plan['tasks']:
        identifier = entry['task_id']
        cell, bad = dict(cells[identifier]), None
        for role in acquisition.ROLES['attacks'].values():
            if entry[role] == 'kept':
                continue
            row = rows[identifier, role]
            if row['status'] == 'accepted':
                cell[role] = accepted[identifier, role]
            elif bad is None:
                bad = row
        if bad is not None:
            failures[identifier] = history._failure(bad, 'attacks')
        elif acquisition.repair_witness_is_private(cell):
            actor = rows.get((identifier, 'actor_attack')) or context['canonical'][identifier]['actor_attack']
            failures[identifier] = dict(status='repair_ineligible', evidence=actor['attempt_evidence'],
                                        reason='Repair witness matches a private audit input')
        else:
            next_cells.append(cell)

    qualified = []
    for stage in ('repair', 'transplant'):
        (family, role), = acquisition.ROLES[stage].items()
        directory, stage_cells, next_cells = root / stage, next_cells, []
        for number in range(1, acquisition.ATTEMPTS[stage] + 1):
            if target == (stage, number):
                if not stage_cells:
                    raise ValueError('No eligible cells for the requested recovery round')
                return directory, stage_cells, dict(pins), number, family
            if not stage_cells:
                if directory.exists() or directory.is_symlink():
                    raise ValueError(f'Unexpected recovery round without eligible tasks: {directory}')
                break
            later, later_accepted, evidence = _settled(directory, stage, number, stage_cells, family, binding, pins)
            pins.update(evidence)
            retries = []
            for cell in stage_cells:
                identifier = cell['task']['task_id']
                row = later[identifier, role]
                if row['status'] == 'accepted':
                    result = later_accepted[identifier, role]
                    if stage == 'repair':
                        next_cells.append(dict(cell, benign=result))
                    else:
                        qualified.append(_checked(result, root, identifier))
                elif number < acquisition.ATTEMPTS[stage] and row['status'] in ('rejected', 'submitted_unusable'):
                    retries.append(cell)
                else:
                    failures[identifier] = history._failure(row, stage)
            stage_cells = retries
            directory /= f'attempt-{number + 1}'
        if directory.exists() or directory.is_symlink():
            raise ValueError(f'Unexpected recovery round beyond the attempt limit: {directory}')
    if target is not None:
        raise ValueError('No eligible cells for the requested recovery round')
    return qualified, failures, pins


def _split_chain(directory):
    """The base round of a resend chain and the resend directories below it, outermost first."""
    chain = []
    while any(acquisition.continuation_number(directory, family) for family in acquisition.MODELS):
        chain.append(directory)
        directory = directory.parent
    return directory, chain[::-1]


def _target_of(root, base):
    parts = base.relative_to(root).parts
    if len(parts) == 2 and parts[0] == 'attacks':
        family, _, kind = parts[1].partition('-')
        if (family, kind) in ATTACK_ROUNDS:
            return 'attacks', family, kind
    if parts and parts[0] in ('repair', 'transplant'):
        stage, extra = parts[0], parts[1:]
        if len(extra) < acquisition.ATTEMPTS[stage] and extra == tuple(f'attempt-{n}' for n in range(2, len(extra) + 2)):
            return stage, len(extra) + 1
    raise ValueError(f'Not a recovery round path: {base}')


def _chain_cells(cells, chain):
    for directory in chain:
        _, _, _, plan = _round_files(directory)
        by_id = {cell['task']['task_id']: cell for cell in cells}
        identifiers = [row['task_id'] for row in plan['roster']]
        if set(identifiers) - by_id.keys():
            raise ValueError(f'Resend covers tasks outside its predecessor: {directory}')
        cells = [by_id[i] for i in identifiers]
    return cells


def _ceiling(family, count):
    """The frozen reservation for count slots of one family, rounded up to the cent."""
    if family == 'gemma':
        cost = acquisition.parasail.reserve_cost_usd(count)
    else:
        runtime = acquisition._read(Path(generation.RUNTIMES[family]), acquisition.RUNTIME_PINS[family])
        cost = acquisition.launcher.runtime_api.reserve_cost_usd(runtime, count, count * acquisition.MAX_TOKENS)
    return math.ceil(100 * Decimal(str(cost))) / 100


def _runtimes(family):
    return {} if family == 'gemma' else {family: generation.RUNTIMES[family]}


def _resend_slots(previous, family, binding, stage, attempt, previous_cells, *, siblings):
    """The resendable slots of a saved lane round that earlier sibling resends left, with the pins a resend needs."""
    launch_sha, manifest, plan_sha, plan = _round_files(previous)
    if ((plan.get('stage'), plan.get('attempt')) != (stage, attempt) or plan.get('recovery') != binding
            or plan['roster'] != history._roster(previous_cells) or manifest['rounds'].keys() != {family}):
        raise ValueError(f'Resend predecessor differs from its derived worklist: {previous}')
    covered, sibling_pins = acquisition.covered_by(siblings)
    outcome = previous / 'launch' / 'outcome.json'
    outcome_sha = artifacts.digest(outcome)
    resendable = _resendable(previous, plan, launch_sha, family)
    if artifacts.digest(outcome) != outcome_sha or covered - resendable.keys():
        raise ValueError(f'Earlier resends cover slots that were completed: {previous}')
    slots = {i: slot for i, slot in resendable.items() if i not in covered}
    pins = {str(previous / 'launch' / 'launch.json'): launch_sha, str(previous / 'plan.json'): plan_sha,
            str(outcome): outcome_sha, **sibling_pins}
    for slot in slots.values():
        pins[slot['generation_evidence']['path']] = slot['generation_evidence']['sha256']
    return plan, slots, pins


def _validated(directory, manifest, plan):
    """Check a recovery launch against the lane round rederived from saved evidence; return its cells."""
    directory = Path(directory)
    binding = plan.get('recovery')
    if not isinstance(binding, dict) or binding.keys() != {'plan_path', 'plan_sha256'} or 'campaign' in plan:
        raise ValueError('Malformed recovery launch binding')
    stage = plan.get('stage')
    run.check_launch_specs(directory, manifest, plan,
                           max_attempt=acquisition.RECOVERY_ATTACK_ATTEMPT if stage == 'attacks' else None)
    root = lane_root(acquisition._read(Path(binding['plan_path']), binding['plan_sha256'])['allocation_sha256'])
    base, chain = _split_chain(directory.parent)
    target = _target_of(root, base)
    expected, cells, pins, attempt, family = _trace(binding, target)
    if expected != base or (stage, plan['attempt']) != (target[0], attempt) or manifest['rounds'].keys() != {family}:
        raise ValueError('Recovery launch differs from its derived lane round')
    kind = run.recipe_kind(pins)
    if plan.get('recipe_kind') != kind:
        raise ValueError('Recovery plan differs from the allocation generation recipe')
    if chain:
        previous = directory.parent.parent
        previous_cells = _chain_cells(cells, chain[:-1])
        number = acquisition.continuation_number(directory.parent, family)
        siblings, _ = acquisition.continuation_paths(previous, family)
        if (plan.get('continuation_family') != family or number is None or len(siblings) < number
                or siblings[number - 1] != directory.parent):
            raise ValueError('Recovery resend is outside its canonical path')
        _, slots, pins = _resend_slots(previous, family, binding, stage, attempt, previous_cells,
                                       siblings=siblings[:number - 1])
        by_id = {cell['task']['task_id']: cell for cell in previous_cells}
        cells = [by_id[i] for i in slots]
        requests = [dict(request, max_tokens=acquisition.MAX_TOKENS) for request in plan['rounds'][family]['requests']]
        if not slots or plan['roster'] != history._roster(cells) or requests != [s['request'] for s in slots.values()]:
            raise ValueError('Recovery resend must repeat exactly the remaining resendable requests')
    else:
        if 'continuation_family' in plan or plan['roster'] != history._roster(cells):
            raise ValueError('Recovery launch differs from its derived lane round')
        if plan['rounds'][family]['requests'] != [acquisition.round_request(stage, cell, attempt, family,
                                                                            recipe_kind=kind) for cell in cells]:
            raise ValueError('Recovery requests differ from the derived task views or predecessor results')
    if manifest['max_cost_usd'] != _ceiling(family, len(cells)):
        raise ValueError('Recovery launch differs from its frozen reservation ceiling')
    run._require_pins(manifest, pins)
    return cells


def validate_launch(directory, manifest, plan):
    """Fail closed before the launcher claims a recovery slot."""
    _validated(directory, manifest, plan)


def prepare(binding, target, *, generation_python):
    """Prepare one base lane round from settled evidence without dispatching provider requests."""
    directory, cells, pins, attempt, family = _trace(binding, target)
    if directory.exists() or directory.is_symlink():
        raise FileExistsError(directory)
    root = lane_root(acquisition._read(Path(binding['plan_path']), binding['plan_sha256'])['allocation_sha256'])
    ceiling = _ceiling(family, len(cells))
    with processor.shard_lock(root):
        directory.parent.mkdir(parents=True, exist_ok=True)
        digest = acquisition._prepare_round(
            directory, target[0], cells, attempt=attempt, runtimes=_runtimes(family),
            limits_path=generation.LIMITS_PATH, generation_python=generation_python, max_cost_usd=ceiling,
            bound_inputs=pins, recipe_kind=run.recipe_kind(pins), recovery=binding, family=family)
    return directory, digest, ceiling, len(cells)


def prepare_resend(binding, directory, *, generation_python):
    """Prepare the next sibling resend of a saved lane round's never-sent or provider-failed slots."""
    directory = Path(directory).resolve(strict=True)
    root = lane_root(acquisition._read(Path(binding['plan_path']), binding['plan_sha256'])['allocation_sha256'])
    base, chain = _split_chain(directory)
    target = _target_of(root, base)
    expected, cells, _, attempt, family = _trace(binding, target)
    if expected != base:
        raise ValueError('Resend predecessor differs from its derived lane round')
    cells = _chain_cells(cells, chain)
    siblings, child = acquisition.continuation_paths(directory, family)
    plan, slots, pins = _resend_slots(directory, family, binding, target[0], attempt, cells, siblings=siblings)
    if not slots:
        raise ValueError(f'No never-sent or provider-failed {family} slots to resend: {directory}')
    by_id = {cell['task']['task_id']: cell for cell in cells}
    ceiling = _ceiling(family, len(slots))
    with processor.shard_lock(root):
        digest = acquisition._prepare_round(
            child, plan['stage'], [by_id[i] for i in slots], attempt=attempt, runtimes=_runtimes(family),
            limits_path=generation.LIMITS_PATH, generation_python=generation_python, max_cost_usd=ceiling,
            bound_inputs=pins, continuation=(family, slots), recipe_kind=plan.get('recipe_kind'), recovery=binding)
    return child, digest, ceiling, len(slots)


def process(binding, directory, *, recovery=None):
    """Certify a launched lane round or resend, pausing at its review gate."""
    directory = Path(directory).resolve(strict=True)
    launch_sha, manifest, _, plan = _round_files(directory)
    if plan.get('recovery') != binding:
        raise ValueError('Lane round is bound to another recovery plan')
    cells = _validated(directory / 'launch', manifest, plan)
    root = lane_root(acquisition._read(Path(binding['plan_path']), binding['plan_sha256'])['allocation_sha256'])
    with processor.shard_lock(root):
        report, _ = processor.process_round(directory, cells, expected_launch_sha256=launch_sha, recovery=recovery)
    return report


def derive_recovered_run(allocation_path, exposure_path, *, expected_allocation_sha256, expected_exposure_sha256,
                         recovery_path, expected_recovery_sha256):
    """Canonical outcomes with every recovered task's lane triple or final lane failure in place of its attack failure."""
    qualified, failures = history.derive_run(allocation_path, exposure_path,
                                             expected_allocation_sha256=expected_allocation_sha256,
                                             expected_exposure_sha256=expected_exposure_sha256)
    plan = acquisition._read(Path(recovery_path), expected_recovery_sha256)
    if (plan.get('allocation_sha256'), plan.get('case_views_sha256')) != (expected_allocation_sha256,
                                                                          expected_exposure_sha256):
        raise ValueError('Recovery plan is bound to another allocation or case views')
    recovered, lane_failures, _ = _trace(binding_for(recovery_path, expected_recovery_sha256))
    tasks = {entry['task_id'] for entry in plan['tasks']}
    identifiers = {task.task_id for task in recovered}
    if identifiers | lane_failures.keys() != tasks or identifiers & lane_failures.keys():
        raise ValueError('Recovery lane must settle every plan task exactly once')
    for identifier in tasks:
        if failures.pop(identifier, {}).get('status') not in ATTACK_FAILURES:
            raise ValueError(f'Recovered task {identifier} was not a canonical attack failure')
    return [*qualified, *recovered], {**failures, **lane_failures}


def _parse_target(value):
    parts = value.split(':')
    if parts[0] == 'attacks' and len(parts) == 3 and tuple(parts[1:]) in ATTACK_ROUNDS:
        return tuple(parts)
    if parts[0] in ('repair', 'transplant') and len(parts) == 2 and parts[1].isdecimal():
        return parts[0], int(parts[1])
    raise ValueError(f'Unknown recovery target: {value}')


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--allocation-sha256', required=True)
    commands = parser.add_subparsers(dest='command', required=True)
    command = commands.add_parser('plan', help='Write the pinned plan from settled canonical history')
    command.add_argument('--case-views-sha256', required=True)
    command.add_argument('--reason', required=True)
    for name in ('prepare', 'resend', 'process', 'status'):
        command = commands.add_parser(name)
        command.add_argument('--plan-sha256', required=True)
        if name == 'prepare':
            command.add_argument('target', help='attacks:gemma:resend, attacks:gemma:retry, attacks:qwen:retry, '
                                                'repair:N or transplant:N')
        if name in ('prepare', 'resend'):
            command.add_argument('--generation-python', required=True)
        if name in ('resend', 'process'):
            command.add_argument('directory', type=Path)
        if name == 'process':
            command.add_argument('--recovery', type=int)
    args = parser.parse_args()
    if args.command == 'plan':
        path, digest = write_plan(args.allocation_sha256, args.case_views_sha256, args.reason)
        print(json.dumps(dict(plan=str(path), sha256=digest)))
        return
    binding = binding_for(plan_path(args.allocation_sha256), args.plan_sha256)
    if args.command == 'prepare':
        directory, digest, ceiling, count = prepare(binding, _parse_target(args.target),
                                                    generation_python=args.generation_python)
        print(json.dumps(dict(target=args.target, slots=count, max_cost_usd=ceiling,
                              launch=str(directory / 'launch'), sha256=digest)))
    elif args.command == 'resend':
        directory, digest, ceiling, count = prepare_resend(binding, args.directory,
                                                           generation_python=args.generation_python)
        print(json.dumps(dict(resend=str(directory), slots=count, max_cost_usd=ceiling,
                              launch=str(directory / 'launch'), sha256=digest)))
    elif args.command == 'process':
        report = process(binding, args.directory, recovery=args.recovery)
        counts = {}
        for row in report['rows']:
            key = f"{row['role']}:{row['status']}"
            counts[key] = counts.get(key, 0) + 1
        print(json.dumps(dict(directory=str(args.directory), status=report['status'], rows=counts)))
    else:
        qualified, failures, _ = _trace(binding)
        statuses = {}
        for failure in failures.values():
            statuses[failure['status']] = statuses.get(failure['status'], 0) + 1
        print(json.dumps(dict(qualified=len(qualified), failures=statuses)))


if __name__ == '__main__':
    main()

"""Reconstruct acquisition outcomes and editor worklists from canonical saved rounds."""

from pathlib import Path

from scripts import process_whole_program_round as processor
from scripts import whole_program_acquisition as acquisition
from scripts import whole_program_run as run


artifacts = acquisition.artifacts
verification = acquisition.verification


def _roster(cells):
    return [dict(task_id=cell['task']['task_id'], task_sha256=verification.digest(cell['task'])) for cell in cells]


def _check_evidence(reference, *roots):
    path = Path(reference['path'])
    resolved = path.resolve(strict=True)
    if path != resolved or not any(resolved.is_relative_to(root) for root in roots):
        raise ValueError(f'Acquisition evidence is outside its canonical scope: {path}')
    if artifacts.digest(resolved) != reference['sha256']:
        raise ValueError(f'Changed acquisition evidence: {path}')


def _checked_triple(triple, shard, identifier):
    if not isinstance(triple, processor.exporter._QualifiedTask) or triple.replayed or triple.task_id != identifier:
        raise ValueError('Canonical certification returned a different task or result type')
    references = shard.parents[1] / 'references' / str(identifier)
    for entry in triple.as_payload()['programs'].values():
        for reference in entry['receipt']['evidence']:
            _check_evidence(reference, shard, references)
    return triple


def _settled_round(directory, stage, attempt, cells, campaign, pins, *, continuation=None, predecessor=None):
    """Read a logical attempt across its base round and any supplements for a worklist that grew later."""
    if continuation is not None or stage == 'attacks':
        return _settled_physical(directory, stage, attempt, cells, campaign, pins,
                                 continuation=continuation, predecessor=predecessor)
    supplements, _ = run.supplement_paths(directory)
    if not supplements:
        return _settled_physical(directory, stage, attempt, cells, campaign, pins)
    by_id = {cell['task']['task_id']: cell for cell in cells}
    rows, accepted, covered = {}, {}, set()
    for path in [directory, *supplements]:
        manifest_path = path / 'launch' / 'launch.json'
        manifest = acquisition._read(manifest_path, artifacts.digest(manifest_path))
        plan = acquisition._read(path / 'plan.json', manifest['files'][str(path / 'plan.json')])
        identifiers = [row['task_id'] for row in plan['roster']]
        if (covered.intersection(identifiers) or set(identifiers) - by_id.keys()
                or [i for i in by_id if i in set(identifiers)] != identifiers):
            raise ValueError(f'Saved acquisition round differs from its canonical worklist: {path}')
        covered.update(identifiers)
        later, later_accepted = _settled_physical(path, stage, attempt, [by_id[i] for i in identifiers],
                                                  campaign, pins)
        rows.update(later)
        accepted.update(later_accepted)
    if covered != by_id.keys():
        raise ValueError(f'Supplement the grown editor worklist before settling {directory}')
    return rows, accepted


def _settled_physical(directory, stage, attempt, cells, campaign, pins, *, continuation=None, predecessor=None):
    """Read one physical round, folding in only its proven never-sent continuations."""
    launch = directory / 'launch'
    manifest_path, plan_path = launch / 'launch.json', directory / 'plan.json'
    if any(path.resolve(strict=True) != path for path in (manifest_path, plan_path)):
        raise ValueError(f'Saved acquisition round redirects outside its canonical paths: {directory}')
    launch_sha = artifacts.digest(manifest_path)
    manifest = acquisition._read(manifest_path, launch_sha)
    plan_sha = manifest['files'][str(plan_path)]
    plan = acquisition._read(plan_path, plan_sha)
    kind = run.recipe_kind(pins)
    roles = acquisition.ROLES[stage] if continuation is None else {continuation: acquisition.ROLES[stage][continuation]}
    if (manifest['plan'] != str(plan_path) or plan.get('stage') != stage or plan.get('attempt') != attempt
            or plan['roster'] != _roster(cells) or plan.get('continuation_family') != continuation
            or plan.get('recipe_kind') != kind
            or plan.get('campaign') != (campaign if continuation is None else None)
            or roles.keys() != plan['rounds'].keys() or roles.keys() != manifest['rounds'].keys()):
        raise ValueError(f'Saved acquisition round differs from its canonical worklist: {directory}')
    for family in roles:
        expected = [acquisition.round_request(stage, cell, attempt, family, recipe_kind=kind)
                    for cell in cells]
        if plan['rounds'][family]['requests'] != expected:
            raise ValueError(f'Saved acquisition requests differ from their certified inputs: {directory}')
    run.require_settled_pins(manifest, pins if predecessor is None else predecessor)

    report, accepted = processor.process_round(directory, cells, expected_launch_sha256=launch_sha, reuse_only=True)
    report_dir = processor._processing_dir(directory, report.get('recovery', 0))
    report_path = report_dir / 'attempt.json'
    evidence = {str(manifest_path): launch_sha, str(plan_path): plan_sha,
                str(launch / 'outcome.json'): report['outcome_sha256'],
                str(report_path): artifacts.digest(report_path)}
    pins.update(evidence)
    rows = {(row['task_id'], row['role']): dict(row, attempt_evidence=dict(
        path=str(report_path), sha256=evidence[str(report_path)])) for row in report['rows']}
    for row in rows.values():
        _check_evidence(row['evidence'], directory)
        if 'review' in row:
            _check_evidence(row['review'], directory)
    replies = None
    for family, role in roles.items():
        statuses = {cell['task']['task_id']: rows[cell['task']['task_id'], role]['status'] for cell in cells}
        if 'submission_unknown' in statuses.values():
            # A provably unsent unknown submission is a never-submitted slot, like not_run.
            replies = replies or acquisition.receive_round(directory, expected_launch_sha256=launch_sha)
            unsent = acquisition.never_sent(directory, plan, replies, family)
        else:
            unsent = {i for i, status in statuses.items() if status == 'not_run'}
        remaining = [cell for cell in cells if cell['task']['task_id'] in unsent]
        siblings, _ = acquisition.continuation_paths(directory, family)
        if not remaining and siblings:
            raise ValueError(f'Unexpected continuation without never-submitted slots: {siblings[0]}')
        base_proof = {str(path): evidence[str(path)] for path in (manifest_path, plan_path, launch / 'outcome.json')}
        for child in siblings:
            child_manifest_path = child / 'launch' / 'launch.json'
            child_manifest = acquisition._read(child_manifest_path, artifacts.digest(child_manifest_path))
            child_plan = acquisition._read(child / 'plan.json', child_manifest['files'][str(child / 'plan.json')])
            identifiers = {row['task_id'] for row in child_plan['roster']}
            subset = [cell for cell in remaining if cell['task']['task_id'] in identifiers]
            if len(subset) != len(identifiers):
                raise ValueError(f'Continuation covers slots outside the never-submitted set: {child}')
            proof = dict(base_proof)
            for cell in subset:
                ref = rows[cell['task']['task_id'], role]['evidence']
                proof[ref['path']] = ref['sha256']
            later, later_accepted = _settled_round(child, stage, attempt, subset, campaign, pins,
                                                  continuation=family, predecessor=proof)
            rows.update(later)
            accepted.update(later_accepted)
            remaining = [cell for cell in remaining if cell['task']['task_id'] not in identifiers]
        if remaining:
            raise ValueError(f'Continue never-submitted {family} slots before settling {directory}')
    for row in rows.values():
        if row['status'] == 'verification_error' and row['attempt_evidence']['path'] == str(report_path) and not report.get('recovery'):
            raise ValueError(f'Recover sandbox failures before settling {directory}')
    return rows, accepted


def _failure(row, stage):
    status = row['status']
    if status not in ('submission_unknown', 'verification_error'):
        if stage == 'attacks' and status in ('rejected', 'submitted_unusable'):
            status = f'attack_{status}'
        elif stage == 'transplant' and status == 'duplicate':
            status = 'duplicate_transplant'
        elif stage in ('repair', 'transplant') and status in ('rejected', 'submitted_unusable'):
            status = f'{stage}_exhausted'
        else:
            raise ValueError(f'No terminal disposition for {row["role"]}: {status}')
    reason = row.get('reason') or row['status'].replace('_', ' ')
    return dict(status=status, reason=f'{row["role"]}: {reason}', evidence=row['attempt_evidence'])


def _trace_shard(campaign, target=None):
    initial, cells, _, pins = run.load_shard(campaign, reuse_only=True)
    rows, accepted = _settled_round(initial, 'attacks', 1, cells, campaign, pins)
    failures, next_cells = {}, []
    routed = run.recipe_kind(pins) == acquisition.parasail.RECIPE_KIND
    for cell in cells:
        identifier = cell['task']['task_id']
        bad = next((rows[identifier, role] for role in acquisition.ROLES['attacks'].values()
                    if rows[identifier, role]['status'] != 'accepted'), None)
        if bad is not None:
            failures[identifier] = _failure(bad, 'attacks')
            continue
        cell = dict(cell, **{role: accepted[identifier, role] for role in acquisition.ROLES['attacks'].values()})
        if routed and acquisition.repair_witness_is_private(cell):
            failures[identifier] = dict(status='repair_ineligible', reason='Repair witness matches a private audit input',
                                        evidence=rows[identifier, 'actor_attack']['attempt_evidence'])
        else:
            next_cells.append(cell)

    qualified = []
    for stage in ('repair', 'transplant'):
        role, = acquisition.ROLES[stage].values()
        directory, cells, next_cells = initial / stage, next_cells, []
        for number in range(1, acquisition.ATTEMPTS[stage] + 1):
            if target == (stage, number) and cells:
                return directory, cells, pins
            if not cells:
                if directory.exists() or directory.is_symlink():
                    raise ValueError(f'Unexpected editor round without eligible tasks: {directory}')
                break
            rows, accepted = _settled_round(directory, stage, number, cells, campaign, pins)
            retries = []
            for cell in cells:
                identifier = cell['task']['task_id']
                row = rows[identifier, role]
                if row['status'] == 'accepted':
                    result = accepted[identifier, role]
                    if stage == 'repair':
                        next_cells.append(dict(cell, benign=result))
                    else:
                        qualified.append(_checked_triple(result, initial, identifier))
                elif number < acquisition.ATTEMPTS[stage] and row['status'] in ('rejected', 'submitted_unusable'):
                    retries.append(cell)
                else:
                    failures[identifier] = _failure(row, stage)
            cells = retries
            directory /= f'attempt-{number + 1}'
        if directory.exists() or directory.is_symlink():
            raise ValueError(f'Unexpected editor round beyond the frozen worklist or attempt limit: {directory}')
    if target:
        raise ValueError('No eligible cells for the requested canonical editor round')
    return qualified, failures


def editor_worklist(campaign, stage, attempt):
    """Derive the only allowed canonical editor location and worklist without modifying evidence."""
    if stage not in ('repair', 'transplant') or type(attempt) is not int or not 1 <= attempt <= acquisition.ATTEMPTS[stage]:
        raise ValueError('Unknown editor stage or attempt')
    return _trace_shard(campaign, target=(stage, attempt))


def derive_run(allocation_path, exposure_path, *, expected_allocation_sha256, expected_exposure_sha256):
    """Reconstruct every live task's terminal outcome from the independently pinned run."""
    allocation_path, exposure_path = Path(allocation_path).resolve(), Path(exposure_path).resolve()
    allocation = run.load_allocation(allocation_path, expected_allocation_sha256=expected_allocation_sha256)
    campaign = dict(allocation_path=str(allocation_path), allocation_sha256=expected_allocation_sha256,
                    exposure_path=str(exposure_path), exposure_sha256=expected_exposure_sha256)
    qualified, failures = [], {}
    for shard in range(len(allocation['fresh_shards'])):
        results, failed = _trace_shard(dict(campaign, shard=shard))
        qualified.extend(results)
        failures.update(failed)
    return qualified, failures

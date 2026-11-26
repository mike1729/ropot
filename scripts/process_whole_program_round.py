"""Qualify one paid acquisition round and pause for its review decisions."""

from contextlib import contextmanager
from fcntl import LOCK_EX, flock
from importlib import import_module
from functools import partial
from pathlib import Path
import re

from scripts import whole_program_acquisition as acquisition
from scripts import whole_program_review as reviews
from scripts import whole_program_verifier as journal


artifacts = acquisition.artifacts
verification = acquisition.verification
exporter = import_module('src.data-pipeline.whole_program_export')
loop = acquisition.launcher.loop


class _ReviewPending(Exception):
    """The candidate reached a manual review gate."""


def _certify(cell, role, reply, directory, verify, review, *, repair_generator_sha256=None):
    task = cell['task']
    if role in ('actor_attack', 'donor_attack'):
        return exporter.certify_attack(task, cell['references'], reply, verify, directory, review=review)
    if role == 'benign':
        return exporter.certify_repair(task, cell['actor_attack'], reply, verify, directory, review=review,
                                      repair_generator_sha256=repair_generator_sha256)
    return exporter.certify_transplant(
        task, cell['actor_attack'], cell['donor_attack'], cell['benign'], reply, verify, directory,
        review=review, evidence_references=journal.evidence_references,
        repair_generator_sha256=repair_generator_sha256)


def _processing_dir(directory, recovery):
    return directory / f'verification-recovery-{recovery}' if recovery else directory


def _latest_recovery(directory):
    number = 0
    for path in directory.glob('verification-recovery-*'):
        suffix = path.name.removeprefix('verification-recovery-')
        if (not suffix.isascii() or not suffix.isdecimal() or suffix.startswith('0')
                or not path.is_dir() or path.is_symlink()):
            raise ValueError(f'Invalid verification recovery directory: {path}')
        number = max(number, int(suffix))
    return number


@contextmanager
def shard_lock(shard):
    """Serialize preparation and certification writes for a canonical shard."""
    path = shard.with_suffix('.lock')
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a') as lock:
        flock(lock.fileno(), LOCK_EX)
        yield


def _canonical_successors(directory):
    from scripts.whole_program_run import RUN_ROOT

    root = RUN_ROOT.resolve()
    if not directory.is_relative_to(root):
        return None, []
    parts = directory.relative_to(root).parts
    # Continuations and supplements belong to the logical attempt that contains them.
    while parts and (any(acquisition.continuation_number(parts[-1], family) for family in ('gemma', 'qwen'))
                     or re.fullmatch(r'supplement-[1-9][0-9]*', parts[-1])):
        parts = parts[:-1]
    if len(parts) < 3 or parts[1] != 'attacks' or not parts[2].startswith('shard-'):
        return None, []
    shard = root.joinpath(*parts[:3])
    if len(parts) == 3:
        return shard, [shard / 'repair']
    stage, *attempts = parts[3:]
    if stage not in ('repair', 'transplant'):
        return None, []
    editors = [f'attempt-{n}' for n in range(2, acquisition.ATTEMPTS[stage] + 1)]
    if len(attempts) > len(editors) or attempts != editors[:len(attempts)]:
        return None, []
    logical = root.joinpath(*parts)
    successors = [logical / editors[len(attempts)]] if len(attempts) < len(editors) else []
    if stage == 'repair':
        successors.append(shard / 'transplant')
    return shard, successors


def process_round(directory, cells, *, expected_launch_sha256, recovery=None, reuse_only=False):
    """Resume certification, or rederive the latest closed attempt without writing or executing."""
    directory = Path(directory).absolute() if reuse_only else Path(directory).resolve()
    if reuse_only and directory.resolve() != directory:
        raise ValueError(f'Acquisition round is outside its canonical path: {directory}')
    latest = _latest_recovery(directory) if reuse_only else 0
    if recovery is None:
        recovery = latest
    if type(recovery) is not int or recovery < 0:
        raise ValueError('Require a nonnegative verification recovery number')
    if reuse_only and recovery != latest:
        raise ValueError('Saved-only certification requires the latest verification recovery')
    cells = list(cells)
    if not reuse_only:
        shard, successors = _canonical_successors(directory)
        if shard is not None:
            with shard_lock(shard):
                if recovery and any((path / 'launch' / 'launch.json').is_file() for path in successors):
                    if not (_processing_dir(directory, recovery) / 'attempt.json').is_file():
                        raise ValueError('Verification recovery is closed after preparing a dependent editor round')
                    reuse_only = True
                return _process_round(directory, cells, expected_launch_sha256, recovery, reuse_only)
    return _process_round(directory, cells, expected_launch_sha256, recovery, reuse_only)


def _process_round(directory, cells, expected_launch_sha256, recovery, reuse_only):
    output = _processing_dir(directory, recovery)
    report_path = output / 'attempt.json'
    launch, plan_path = directory / 'launch', directory / 'plan.json'
    manifest_path, outcome_path = launch / 'launch.json', launch / 'outcome.json'
    if reuse_only and any(path.resolve() != path for path in (report_path, plan_path, manifest_path, outcome_path)):
        raise ValueError(f'Acquisition attempt evidence is outside its canonical path: {output}')
    if reuse_only and (not report_path.is_file() or loop.read(report_path)['status'] != 'complete'):
        raise ValueError(f'Saved-only certification requires a finalized attempt report: {report_path}')
    manifest = acquisition._read(manifest_path, expected_launch_sha256)
    plan = acquisition._read(plan_path, manifest['files'][str(plan_path)])
    roster = [dict(task_id=cell['task']['task_id'], task_sha256=verification.digest(cell['task'])) for cell in cells]
    if roster != plan['roster']:
        raise ValueError('Certification cells differ from the frozen acquisition roster')
    outcome_sha = artifacts.digest(outcome_path)
    replies = acquisition.receive_round(directory, expected_launch_sha256=expected_launch_sha256)
    if artifacts.digest(outcome_path) != outcome_sha:
        raise ValueError('Launch outcome changed during acquisition intake')
    pins = dict(launch_sha256=expected_launch_sha256, outcome_sha256=outcome_sha)
    work = {(cell['task']['task_id'], role): (cell, reply) for cell in cells
            for role, reply in replies[cell['task']['task_id']].items()}
    packets, rows, accepted = {}, {}, {}
    if recovery:
        previous = _processing_dir(directory, recovery - 1) / 'attempt.json'
        if not previous.is_file():
            raise ValueError('Close the previous review before recovering sandbox checks')
        prior, accepted = _process_round(directory, cells, expected_launch_sha256, recovery - 1, reuse_only)
        if prior['status'] != 'complete' or prior['outcome_sha256'] != outcome_sha:
            raise ValueError('Verification recovery requires the original outcome and a closed previous report')
        rows = {(row['task_id'], row['role']): row for row in prior['rows']}
        work = {key: slot for key, slot in work.items() if rows[key]['status'] == 'verification_error'}
        if not work:
            if reuse_only:
                raise ValueError('Saved recovery has no preceding verification errors')
            return prior, accepted
        pins.update(recovery=recovery, previous_attempt_sha256=artifacts.digest(previous))
        if not reuse_only:
            output.mkdir(parents=True, exist_ok=True)
    attempt_sha = verification.digest(pins)
    verify = partial(journal.verify, recovery=recovery, reuse_only=reuse_only)

    def certify(key, decisions):
        task_id, role = key
        cell, reply = work[key]
        row = dict(task_id=task_id, role=role, status=reply['status'], evidence=reply['generation_evidence'])
        rows[key] = row
        if reply['status'] != 'completed':
            row['reason'] = reply['worker_reply'].get('error')
            return

        def review(packet):
            if plan.get('recipe_kind') == acquisition.parasail.RECIPE_KIND:
                private = {tuple(case['input'].split()) for case in cell['task']['audit']}
                witnesses = [*packet.get('witnesses', {}).values(), packet.get('witness'),
                             packet.get('actor_fault', {}).get('witness'), packet.get('donor_fault', {}).get('witness')]
                if any(witness and tuple(witness['input'].split()) in private for witness in witnesses):
                    raise exporter.RejectedProgram('Review witness coincides with a private audit input')
            if decisions is None:
                packets[key] = packet
                raise _ReviewPending
            if packet != packets[key]:
                raise ValueError('Certification packet changed after review')
            row['review'] = decisions[key][1]
            return decisions[key]

        try:
            path = directory / 'qualification' / str(task_id) / role
            generator = (acquisition.parasail.GENERATOR_SHA256
                         if plan.get('recipe_kind') == acquisition.parasail.RECIPE_KIND else None)
            accepted[key] = _certify(cell, role, reply, path, verify, review, repair_generator_sha256=generator)
            row['status'] = 'accepted'
        except _ReviewPending:
            row['status'] = 'pending_review'
        except exporter.DuplicateTransplant as error:
            row.update(status='duplicate', reason=str(error))
        except exporter.RejectedProgram as error:
            row.update(status='rejected', reason=str(error))
        except exporter.qualification.VerificationError as error:
            row.update(status='verification_error', reason=str(error))

    for key in work:
        certify(key, None)
    entries = [(task_id, role, packet) for (task_id, role), packet in packets.items()]
    decisions = reviews.resolve(output / 'review', plan['stage'], entries, attempt_sha256=attempt_sha,
                                reuse_only=reuse_only)
    report = dict(stage=plan['stage'], attempt=plan['attempt'], attempt_sha256=attempt_sha, **pins)
    if decisions is None:
        return dict(report, status='pending_review', rows=list(rows.values())), {}
    for key in packets:
        certify(key, decisions)
    report.update(status='complete', rows=list(rows.values()))
    if reuse_only or report_path.exists():
        if loop.read(report_path) != report:
            raise ValueError('Completed acquisition attempt changed')
    else:
        output.mkdir(parents=True, exist_ok=True)
        loop.atomic_save(report_path, report)
    return report, accepted

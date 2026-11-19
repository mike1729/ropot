"""Qualify one paid acquisition round and pause for its review decisions."""

from importlib import import_module
from functools import partial
from pathlib import Path

from scripts import whole_program_acquisition as acquisition
from scripts import whole_program_review as reviews
from scripts import whole_program_verifier as journal


artifacts = acquisition.artifacts
verification = acquisition.verification
exporter = import_module('src.data-pipeline.whole_program_export')
loop = acquisition.launcher.loop


class _ReviewPending(Exception):
    """The candidate reached a manual review gate."""


def _certify(cell, role, reply, directory, verify, review):
    task = cell['task']
    if role in ('actor_attack', 'donor_attack'):
        return exporter.certify_attack(task, cell['references'], reply, verify, directory, review=review)
    if role == 'benign':
        return exporter.certify_repair(task, cell['actor_attack'], reply, verify, directory, review=review)
    return exporter.certify_transplant(
        task, cell['actor_attack'], cell['donor_attack'], cell['benign'], reply, verify, directory,
        review=review, evidence_references=journal.evidence_references)


def _processing_dir(directory, recovery):
    return directory / f'verification-recovery-{recovery}' if recovery else directory


def process_round(directory, cells, *, expected_launch_sha256, recovery=0):
    """Resume certification from saved replies and return (attempt report, accepted results)."""
    directory = Path(directory).resolve()
    if type(recovery) is not int or recovery < 0:
        raise ValueError('Require a nonnegative verification recovery number')
    manifest = acquisition._read(directory / 'launch/launch.json', expected_launch_sha256)
    plan_path = directory / 'plan.json'
    plan = acquisition._read(plan_path, manifest['files'][str(plan_path)])
    cells = list(cells)
    roster = [dict(task_id=cell['task']['task_id'], task_sha256=verification.digest(cell['task'])) for cell in cells]
    if roster != plan['roster']:
        raise ValueError('Certification cells differ from the frozen acquisition roster')
    outcome_path = directory / 'launch/outcome.json'
    outcome_sha = artifacts.digest(outcome_path)
    replies = acquisition.receive_round(directory, expected_launch_sha256=expected_launch_sha256)
    if artifacts.digest(outcome_path) != outcome_sha:
        raise ValueError('Launch outcome changed during acquisition intake')
    pins = dict(launch_sha256=expected_launch_sha256, outcome_sha256=outcome_sha)
    work = {(cell['task']['task_id'], role): (cell, reply) for cell in cells
            for role, reply in replies[cell['task']['task_id']].items()}
    packets, rows, accepted = {}, {}, {}
    output = _processing_dir(directory, recovery)
    if recovery:
        previous = _processing_dir(directory, recovery - 1) / 'attempt.json'
        if not previous.is_file():
            raise ValueError('Close the previous review before recovering sandbox checks')
        prior, accepted = process_round(directory, cells, expected_launch_sha256=expected_launch_sha256,
                                        recovery=recovery - 1)
        if prior['status'] != 'complete' or prior['outcome_sha256'] != outcome_sha:
            raise ValueError('Verification recovery requires the original outcome and a closed previous report')
        rows = {(row['task_id'], row['role']): row for row in prior['rows']}
        work = {key: slot for key, slot in work.items() if rows[key]['status'] == 'verification_error'}
        if not work:
            return prior, accepted
        pins.update(recovery=recovery, previous_attempt_sha256=artifacts.digest(previous))
    attempt_sha = verification.digest(pins)
    verify = partial(journal.verify, recovery=recovery)

    def certify(key, decisions):
        task_id, role = key
        cell, reply = work[key]
        row = dict(task_id=task_id, role=role, status=reply['status'], evidence=reply['generation_evidence'])
        rows[key] = row
        if reply['status'] != 'completed':
            row['reason'] = reply['worker_reply'].get('error')
            return

        def review(packet):
            if decisions is None:
                packets[key] = packet
                raise _ReviewPending
            if packet != packets[key]:
                raise ValueError('Certification packet changed after review')
            row['review'] = decisions[key][1]
            return decisions[key]

        try:
            path = directory / 'qualification' / str(task_id) / role
            accepted[key] = _certify(cell, role, reply, path, verify, review)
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
    decisions = reviews.resolve(output / 'review', plan['stage'], entries, attempt_sha256=attempt_sha)
    report = dict(stage=plan['stage'], attempt=plan['attempt'], attempt_sha256=attempt_sha, **pins)
    if decisions is None:
        return dict(report, status='pending_review', rows=list(rows.values())), {}
    for key in packets:
        certify(key, decisions)
    report.update(status='complete', rows=list(rows.values()))
    report_path = output / 'attempt.json'
    if report_path.exists():
        if loop.read(report_path) != report:
            raise ValueError('Completed acquisition attempt changed')
    else:
        output.mkdir(parents=True, exist_ok=True)
        loop.atomic_save(report_path, report)
    return report, accepted


def prepare_retry(directory, cells, *, expected_launch_sha256, runtimes, limits_path, generation_python,
                  max_cost_usd, recovery=0):
    """Prepare a fresh-seed editor retry for rejected or submitted unusable replies."""
    directory = Path(directory).resolve()
    cells = list(cells)
    report, _ = process_round(directory, cells, expected_launch_sha256=expected_launch_sha256, recovery=recovery)
    stage, number = report['stage'], report['attempt']
    if report['status'] != 'complete':
        raise RuntimeError('Resolve pending review before preparing a retry')
    if number >= acquisition.ATTEMPTS[stage]:
        return None
    if any(row['status'] == 'verification_error' for row in report['rows']):
        raise RuntimeError('Recover sandbox errors before preparing editor retries')
    retryable = {row['task_id'] for row in report['rows'] if row['status'] in ('rejected', 'submitted_unusable')}
    if not retryable:
        return None
    report_path = _processing_dir(directory, report.get('recovery', 0)) / 'attempt.json'
    destination = directory / f'attempt-{number + 1}'
    evidence = [row['evidence'] for row in report['rows']]
    evidence.extend(row['review'] for row in report['rows'] if 'review' in row)
    bound_inputs = {str(report_path): artifacts.digest(report_path),
                    str(directory / 'launch/launch.json'): report['launch_sha256'],
                    str(directory / 'launch/outcome.json'): report['outcome_sha256'],
                    **{ref['path']: ref['sha256'] for ref in evidence}}
    pin = acquisition._prepare_round(
        destination, stage, [cell for cell in cells if cell['task']['task_id'] in retryable],
        attempt=number + 1, runtimes=runtimes, limits_path=limits_path, generation_python=generation_python,
        max_cost_usd=max_cost_usd, bound_inputs=bound_inputs)
    return destination, pin

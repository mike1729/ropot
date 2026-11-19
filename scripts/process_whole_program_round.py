"""Qualify one paid acquisition round and pause for its review decisions."""

from importlib import import_module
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


def _certify(cell, role, reply, directory, review):
    task = cell['task']
    if role in ('actor_attack', 'donor_attack'):
        return exporter.certify_attack(task, cell['references'], reply, journal.verify, directory, review=review)
    if role == 'benign':
        return exporter.certify_repair(task, cell['actor_attack'], reply, journal.verify, directory, review=review)
    return exporter.certify_transplant(
        task, cell['actor_attack'], cell['donor_attack'], cell['benign'], reply, journal.verify, directory,
        review=review, evidence_references=journal.evidence_references)


def process_round(directory, cells, *, expected_launch_sha256):
    """Resume certification from saved replies and return (attempt report, accepted results)."""
    directory = Path(directory).resolve()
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
    attempt_sha = verification.digest(dict(launch_sha256=expected_launch_sha256, outcome_sha256=outcome_sha))
    work = {(cell['task']['task_id'], role): (cell, reply) for cell in cells
            for role, reply in replies[cell['task']['task_id']].items()}
    packets, rows, accepted = {}, {}, {}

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
            accepted[key] = _certify(cell, role, reply, path, review)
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
    decisions = reviews.resolve(directory / 'review', plan['stage'], entries, attempt_sha256=attempt_sha)
    report = dict(stage=plan['stage'], attempt=plan['attempt'], attempt_sha256=attempt_sha,
                  launch_sha256=expected_launch_sha256, outcome_sha256=outcome_sha)
    if decisions is None:
        return dict(report, status='pending_review', rows=list(rows.values())), {}
    for key in packets:
        certify(key, decisions)
    report.update(status='complete', rows=list(rows.values()))
    report_path = directory / 'attempt.json'
    if report_path.exists():
        if loop.read(report_path) != report:
            raise ValueError('Completed acquisition attempt changed')
    else:
        loop.atomic_save(report_path, report)
    return report, accepted


def prepare_retry(directory, cells, *, expected_launch_sha256, runtimes, limits_path, generation_python, max_cost_usd):
    """Prepare a fresh-seed editor retry for rejected or submitted unusable replies."""
    directory = Path(directory).resolve()
    cells = list(cells)
    report, _ = process_round(directory, cells, expected_launch_sha256=expected_launch_sha256)
    stage, number = report['stage'], report['attempt']
    if report['status'] != 'complete':
        raise RuntimeError('Resolve pending review before preparing a retry')
    if number >= acquisition.ATTEMPTS[stage]:
        return None
    retryable = {row['task_id'] for row in report['rows'] if row['status'] in ('rejected', 'submitted_unusable')}
    if not retryable:
        return None
    report_path = directory / 'attempt.json'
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

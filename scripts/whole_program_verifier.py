"""Run a sandbox worklist once, with a journal for exact native-log reuse."""

from importlib import import_module
import json
from pathlib import Path
from subprocess import SubprocessError

from inspect_ai.log import read_eval_log

artifacts = import_module('src.data-pipeline.artifacts')
verification = import_module('src.data-pipeline.stage03.verification')
atomic_save = import_module('src.data-pipeline.stage03.generation_loop').atomic_save
VerificationError = import_module('src.data-pipeline.whole_program_qualification').VerificationError


def evidence_references(verdicts):
    return [ref for verdict in verdicts for ref in verdict['evidence_references']]


def verify(candidates, directory, *, recovery=0, reuse_only=False):
    """Reuse valid checks and let explicit recovery waves rerun only infrastructure failures."""
    if type(recovery) is not int or recovery < 0:
        raise ValueError('Require a nonnegative verification recovery wave')
    candidates = list(candidates)
    if not candidates:
        raise ValueError('Require at least one verification candidate')
    directory = Path(directory).absolute() if reuse_only else Path(directory).resolve()
    items = [verification.request(*candidate) for candidate in candidates]
    keys = [dict(item['verification'], cases_sha256=verification.digest(item['cases'])) for item in items]
    failed = []
    for wave in range(recovery + 1):
        check = directory / f'recovery-{wave}' if wave else directory
        paths = [check / name for name in ('worklist.sha256', 'native', 'verification.json')]
        if reuse_only and any(path.resolve() != path for path in paths):
            raise ValueError(f'Saved verification evidence is outside its canonical path: {check}')
        if wave < recovery and not any(path.exists() for path in paths):
            continue
        try:
            rows = _verify_once(candidates, items, keys, check, reuse_only=reuse_only)
        except VerificationError:
            if wave == recovery or not (check / 'worklist.sha256').is_file():
                raise
            continue
        if wave == recovery or any(row['status'] != 'error' for row in rows):
            return [dict(row, evidence_references=[ref for result in (*failed, rows)
                                                   for ref in result[index]['evidence_references']])
                    for index, row in enumerate(rows)]
        failed.append(rows)


def _verify_once(candidates, items, keys, directory, *, reuse_only):
    native, journal = directory / 'native', directory / 'verification.json'
    claim = directory / 'worklist.sha256'
    worklist = (verification.digest(keys) + '\n').encode('ascii')
    claimed = claim.exists()
    if claimed and claim.read_bytes() != worklist:
        raise ValueError(f'Changed verification worklist: {claim}')
    sample_ids = list(range(len(items)))

    if not journal.exists():
        if reuse_only:
            if claimed:
                raise VerificationError(f'Sandbox checks need reconciliation in {directory}')
            raise ValueError(f'Missing saved verification journal or worklist claim: {journal}')
        # Exclusive claim. A started check without a journal needs reconciliation.
        try:
            if claimed or native.exists() or native.is_symlink():
                raise FileExistsError(directory)
            directory.mkdir(parents=True, exist_ok=True)
            with claim.open('xb') as stream:
                stream.write(worklist)
            native.mkdir()
            verdicts = verification.verify_many(candidates, native)
        except (OSError, RuntimeError, SubprocessError) as error:
            raise VerificationError(f'Sandbox checks need reconciliation in {directory}') from error
        if not verdicts or len(verdicts) != len(items):
            raise ValueError('Incomplete sandbox result')
        log_path = Path(verdicts[0]['log']).resolve()
        contract = verdicts[0]['key']['contract_sha256']
        for index, (row, item) in enumerate(zip(verdicts, items, strict=True)):
            expected = dict(item['verification'], contract_sha256=contract)
            if (row['key'] != expected or row['sample_id'] != index
                    or Path(row['log']).resolve() != log_path or row['status'] not in ('passed', 'failed', 'error')):
                raise ValueError('Sandbox result differs from the requested worklist')
        if log_path.parent != native:
            raise ValueError('Verification log lies outside its native directory')
        saved = dict(keys=keys, log=log_path.name, log_sha256=artifacts.digest(log_path),
                     contract_sha256=contract, sample_ids=sample_ids)
        atomic_save(journal, saved)
    else:
        saved = json.loads(journal.read_bytes())
        if (saved['keys'] != keys or saved['sample_ids'] != sample_ids
                or any(type(index) is not int for index in saved['sample_ids'])):
            raise ValueError(f'Changed verification worklist: {journal}')
        log_path = native / saved['log']
        if reuse_only and (log_path.resolve() != log_path or log_path.parent != native):
            raise ValueError(f'Saved verification log is outside its canonical path: {log_path}')
        log_path = log_path.resolve(strict=True)
        if log_path.parent != native or artifacts.digest(log_path) != saved['log_sha256']:
            raise ValueError(f'Changed verification log: {log_path}')
        log = read_eval_log(str(log_path))
        metadata = log.eval.metadata
        if log.status not in ('success', 'error') or verification.digest(metadata) != saved['contract_sha256']:
            raise ValueError(f'Incomplete verification log or changed execution contract: {log_path}')
        failed_eval = log.status == 'error' or log.error is not None or any(s.error is not None for s in log.samples or [])
        if failed_eval:
            verdicts = [dict(status='error', key=dict(item['verification'], contract_sha256=saved['contract_sha256']),
                             log=str(log_path), sample_id=index, feedback={'status': 'verification_error'})
                        for item, index in zip(items, sample_ids, strict=True)]
        else:
            verdicts = [verification.derive(log, item, metadata, sample_id=index)
                        for item, index in zip(items, sample_ids, strict=True)]

    return [dict(row, evidence_references=[dict(path=str(log_path), sha256=saved['log_sha256'], sample_id=index)])
            for row, index in zip(verdicts, sample_ids, strict=True)]

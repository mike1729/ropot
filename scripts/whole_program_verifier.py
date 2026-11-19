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


def verify(candidates, directory):
    """Return ordered verified verdicts, including generic native failures."""
    candidates = list(candidates)
    if not candidates:
        raise ValueError('Require at least one verification candidate')
    directory = Path(directory).resolve()
    native, journal = directory / 'native', directory / 'verification.json'
    items = [verification.request(*candidate) for candidate in candidates]
    keys = [dict(item['verification'], cases_sha256=verification.digest(item['cases'])) for item in items]
    sample_ids = list(range(len(items)))

    if not journal.exists():
        # Exclusive claim. A started check without a journal needs reconciliation.
        try:
            native.mkdir(parents=True, exist_ok=False)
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
        log_path = (native / saved['log']).resolve(strict=True)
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

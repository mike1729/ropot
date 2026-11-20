"""Persist one owner’s review queue and bind decisions to the exact public packet."""

from importlib import import_module
import json
from pathlib import Path


artifacts = import_module('src.data-pipeline.artifacts')
FAULT_FAMILIES = import_module('src.data-pipeline.whole_program_export').FAULT_FAMILY_DEFINITIONS
FIELDS = dict(attacks=('examples', 'witnesses'), repair=('edit', 'witness', 'original'),
              transplant=('witnesses', 'edit', 'benign', 'actor_fault', 'donor_fault'))
APPROVAL_FIELDS = dict(attacks=('witness_source', 'fault_family'), repair=(),
                       transplant=('witness_source', 'fidelity'))
RUBRIC = dict(
    attacks=('Check that the named input is valid and demonstrates the reported fault. '
             'On approval, set fault_family and witness_source.'),
    repair='Check that the edit fixes the reported fault without unrelated changes or special-casing the witness.',
    transplant=('Check witness validity and fidelity to the donor. Set duplicate on every decision. '
                'Reject repeated actor mechanisms with duplicate=true and use duplicate=false otherwise. '
                'On approval, set witness_source and use same mistake or adapted for fidelity.'),
)


def _encode(value):
    return (json.dumps(value, ensure_ascii=True, indent=2) + '\n').encode()


def _unique(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError('Review decisions JSON contains duplicate keys')
    return result


def _decision_key(stage, decision):
    if decision['passed']:
        return (True, *(decision.get(key) for key in APPROVAL_FIELDS[stage]))
    return (False, decision['duplicate']) if stage == 'transplant' else (False,)


def resolve(directory, stage, entries, *, attempt_sha256, reuse_only=False):
    """Freeze one review packet. Return None while awaiting decisions, or a map by task and role.

    The second reviewer checks 10% of the packet, rounded up, ranked by a
    separate hash of each opaque ID and the private attempt hash.
    decisions.json binds both reviewers and their decisions to the packet hash.
    Adjudications supply final decisions for any conflicting classifications.
    """
    directory = Path(directory).absolute() if reuse_only else Path(directory).resolve()
    packet_path, mapping_path = directory / 'review-packet.json', directory / 'private.json'
    path = directory / 'decisions.json'
    if reuse_only and any(item.resolve() != item for item in (packet_path, mapping_path, path)):
        raise ValueError(f'Saved review evidence is outside its canonical path: {directory}')
    fields = ('statement', 'program', 'explanation', *FIELDS[stage])
    items, mapping = {}, {}
    for task_id, role, packet in entries:
        opaque = artifacts.sha256(_encode([attempt_sha256, task_id, role]))[:16]
        if packet['task_id'] != task_id or opaque in items:
            raise ValueError('Duplicate or misbound acquisition review slot')
        items[opaque] = dict(id=opaque, **{field: packet[field] for field in fields})
        mapping[opaque] = (task_id, role)
    if not items and not directory.exists():
        return {}

    mapping = dict(sorted(mapping.items()))
    ranked = sorted(mapping, key=lambda opaque: artifacts.sha256(_encode(['spot-check', attempt_sha256, opaque])))
    sample = ranked[:(len(mapping) + 9) // 10]
    packet = dict(stage=stage, rubric=RUBRIC[stage], items=[items[key] for key in mapping])
    if stage == 'attacks':
        packet['fault_families'] = FAULT_FAMILIES
    public = _encode(packet)
    packet_sha256 = artifacts.sha256(public)
    private = _encode(dict(attempt_sha256=attempt_sha256, packet_sha256=packet_sha256,
                           slots=mapping, spot_check_ids=sample))
    if not directory.exists():
        if reuse_only:
            raise ValueError(f'Missing saved review packet: {packet_path}')
        with artifacts.publication_directory(directory) as staging:
            (staging / packet_path.name).write_bytes(public)
            (staging / mapping_path.name).write_bytes(private)
    if packet_path.read_bytes() != public or mapping_path.read_bytes() != private:
        raise ValueError('Saved review packet differs from the current acquisition attempt')

    if not path.exists():
        if reuse_only:
            raise ValueError(f'Missing saved review decisions: {path}')
        return None
    raw = path.read_bytes()
    payload = json.loads(raw, object_pairs_hook=_unique)
    if not isinstance(payload, dict) or payload.get('packet_sha256') != packet_sha256:
        raise ValueError('Review decisions must bind the packet')
    decisions, check, adjudications = (payload.get(key) for key in ('decisions', 'spot_check', 'adjudications'))
    if any(not isinstance(group, dict) for group in (decisions, check, adjudications)) or decisions.keys() != items.keys():
        raise ValueError('Review decisions must bind the packet and cover exactly its IDs')
    second = check.get('decisions')
    reviewers = payload.get('reviewer'), check.get('reviewer')
    if (check.get('packet_sha256') != packet_sha256 or not isinstance(second, dict) or set(second) != set(sample)
            or any(not isinstance(name, str) or not name.strip() for name in reviewers)
            or reviewers[0].strip().casefold() == reviewers[1].strip().casefold()):
        raise ValueError('A distinct second reviewer must cover exactly the spot-check IDs for this packet')
    for opaque, decision in (*decisions.items(), *second.items(), *adjudications.items()):
        if (not isinstance(decision, dict) or type(decision.get('passed')) is not bool
                or not isinstance(decision.get('reason'), str) or not decision['reason'].strip()):
            raise ValueError(f'Require a boolean decision and a reason for review slot {opaque}')
        if stage == 'transplant' and (type(decision.get('duplicate')) is not bool
                                      or decision['passed'] and decision['duplicate']):
            raise ValueError(f'Require an explicit boolean duplicate, false on approval, for transplant slot {opaque}')
    disagreements = {opaque for opaque in sample
                     if _decision_key(stage, decisions[opaque]) != _decision_key(stage, second[opaque])}
    if adjudications.keys() != disagreements:
        raise ValueError('Require final adjudications for exactly the spot-check disagreements')
    evidence = dict(path=str(path), sha256=artifacts.sha256(raw), packet_sha256=packet_sha256)
    return {mapping[opaque]: (adjudications.get(opaque, decision), evidence) for opaque, decision in decisions.items()}

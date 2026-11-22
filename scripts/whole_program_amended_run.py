"""Derive the provider-amended 8d4db75a run from every saved lane and publish its single export folder.

Shards 00 and 02 settle through the canonical history. Shard 01 settled through the supplemental
construction lanes (DeepInfra- and Parasail-attack editors), and twelve unresolved Gemma submissions
were resubmitted on Parasail. Those lanes are rederived read-only with the hash-pinned tooling saved
beside their evidence, so no saved file is moved or rewritten.
"""

from argparse import ArgumentParser
import builtins
from contextlib import chdir
from importlib.machinery import SourceFileLoader
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

from scripts import whole_program_acquisition as acquisition
from scripts import whole_program_history as history
from scripts import whole_program_run as run


REPO = Path(__file__).resolve().parents[1]
ALLOCATION_SHA256 = '8d4db75a8fd7d91b45d8d123a37c03436c4c0ace3ecd2c78f383b8a6d1e8d428'
TOOLING = Path('attacks/shard-01/continue-gemma/tooling')
TOOLING_SHA256 = {
    'ropot-construction-editors.py': 'e4f9a27e567300ef08f036a3163be4d0d6a39b3657474d8753a64ac698a5df26',
    'ropot-parasail-acquisition.py': 'b011f719e7d45515c22d9dde9803e52683a74d13d4d9dc81d4bc36c9b930e70b',
    'ropot-parasail-qualification.py': 'eb3789cc4e112471a08a212bfbb381e27b38d38eb502d63dae13b9bfcbdbf445',
    'ropot-resubmission-qualify.py': 'a712f23e43c949be074d0b5b1bf708cbd495e9c8ecf421e1e0fc92d13d454e3c',
}
CANONICAL_SHARDS = (0, 2)
LANES = ('deepinfra', 'parasail', 'resubmission')


def _editors(root):
    sources = {}
    for name, expected in TOOLING_SHA256.items():
        path = root / TOOLING / name
        raw = path.read_bytes()
        if acquisition.artifacts.sha256(raw) != expected:
            raise ValueError(f'Changed amendment tooling: {name}')
        sources[path] = raw

    class PinnedLoader(SourceFileLoader):
        def get_code(self, fullname):
            return self.source_to_code(sources[Path(self.path)], self.path)

        def exec_module(self, module):
            module.__dict__['__builtins__'] = tool_builtins
            super().exec_module(module)

    def tool_spec(name, path):
        path = Path(path).absolute()
        if path not in sources:
            raise ValueError(f'Unpinned amendment tooling: {path}')
        return importlib.util.spec_from_file_location(name, path, loader=PinnedLoader(name, str(path)))

    # The archived tools load one another via importlib.util. Bind those imports
    # to the verified snapshots without changing the archived files or global imports.
    tool_util = SimpleNamespace(spec_from_file_location=tool_spec, module_from_spec=importlib.util.module_from_spec)

    def tool_import(name, globals=None, locals=None, fromlist=(), level=0):
        if name == 'importlib.util' and level == 0:
            return tool_util if fromlist else SimpleNamespace(util=tool_util)
        return builtins.__import__(name, globals, locals, fromlist, level)

    tool_builtins = dict(vars(builtins), __import__=tool_import)
    spec = tool_spec('construction_editors', root / TOOLING / 'ropot-construction-editors.py')
    loaded = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loaded)
    if loaded.CONSTRUCTION.parents[1] != root:
        raise ValueError('Amendment tooling is bound to a different run')
    return loaded


def _round_evidence(editors, stage, number, lane, task_id):
    """Locate the attempt report (attempt or never-sent continuation wave) that settled one task."""
    wave = 0
    while (path := editors.round_path(stage, number, lane, wave) / 'attempt.json').is_file():
        rows = {row['task_id']: row for row in json.loads(path.read_bytes())['rows']}
        if task_id in rows and rows[task_id]['status'] != 'not_run':
            return dict(path=str(path), sha256=acquisition.artifacts.digest(path)), rows[task_id]
        wave += 1
    raise ValueError(f'No settled {stage} attempt {number} report for task {task_id} in lane {lane}')


def _walk_lane(editors, lane):
    """Mirror the canonical editor sequence for one supplemental lane and return its cells, triples and failures."""
    base, _, runtimes, descriptor, pins = editors.state(lane)
    triples, failures, benign, cells = {}, {}, {}, list(base)
    for stage in ('repair', 'transplant'):
        role, = acquisition.ROLES[stage].values()
        if stage == 'transplant':
            cells = [dict(cell, benign=benign[cell['task']['task_id']]) for cell in base
                     if cell['task']['task_id'] in benign]
        for number in range(1, acquisition.ATTEMPTS[stage] + 1):
            if not cells:
                break
            rows, accepted, pins = editors.settled_attempt(stage, number, lane, cells, runtimes, descriptor, pins)
            for (task_id, _), result in accepted.items():
                (benign if stage == 'repair' else triples)[task_id] = result
            retries = []
            for cell in cells:
                task_id = cell['task']['task_id']
                status = rows[task_id]['status']
                if status == 'accepted':
                    continue
                if number < acquisition.ATTEMPTS[stage] and status in ('rejected', 'submitted_unusable'):
                    retries.append(cell)
                    continue
                evidence, row = _round_evidence(editors, stage, number, lane, task_id)
                failures[task_id] = history._failure(dict(row, role=role, attempt_evidence=evidence), stage)
            cells = retries
    return {cell['task']['task_id'] for cell in base}, triples, failures, pins


def _attack_rows(path, pins):
    if pins.get(str(path)) != acquisition.artifacts.digest(path):
        raise ValueError(f'Attack report was not verified by its lane: {path}')
    evidence = dict(path=str(path), sha256=pins[str(path)])
    return {(row['task_id'], row['role']): dict(row, attempt_evidence=evidence)
            for row in json.loads(path.read_bytes())['rows']}


def _attack_failure(task_id, layers):
    """Report the first unusable attack role, preferring each role's latest saved lane."""
    for role in acquisition.ROLES['attacks'].values():
        row = next((layer[task_id, role] for layer in reversed(layers) if (task_id, role) in layer
                    and layer[task_id, role]['status'] != 'not_run'), None)
        if row is not None and row['status'] != 'accepted':
            return history._failure(row, 'attacks')
    raise ValueError(f'Task {task_id} has no terminal attack disposition')


def derive_amended_run(allocation_path, exposure_path, *, expected_allocation_sha256, expected_exposure_sha256):
    """Return every fresh task's qualified triple or terminal failure across canonical and amended lanes."""
    allocation_path, exposure_path = Path(allocation_path).resolve(), Path(exposure_path).resolve()
    if expected_allocation_sha256 != ALLOCATION_SHA256:
        raise ValueError('The amended derivation covers only the 8d4db75a run')
    allocation = run.load_allocation(allocation_path, expected_allocation_sha256=expected_allocation_sha256)
    root = allocation_path.parents[1]
    campaign = dict(allocation_path=str(allocation_path), allocation_sha256=expected_allocation_sha256,
                    exposure_path=str(exposure_path), exposure_sha256=expected_exposure_sha256)
    qualified, failures = {}, {}
    for shard in CANONICAL_SHARDS:
        results, failed = history._trace_shard(dict(campaign, shard=shard))
        qualified.update((task.task_id, task) for task in results)
        failures.update(failed)

    with chdir(REPO):
        editors = _editors(root)
        lanes = {lane: _walk_lane(editors, lane) for lane in LANES}
    shard = editors.CONSTRUCTION
    deepinfra_pins, parasail_pins, resubmission_pins = (lanes[lane][3] for lane in LANES)
    layers = [_attack_rows(shard / 'attempt.json', deepinfra_pins),
              _attack_rows(editors.AMENDMENT / 'attempt.json', parasail_pins)]
    resubmitted = _attack_rows(editors.RESUBMISSION / 'attempt.json', resubmission_pins)
    resubmitted_ids = {task_id for task_id, _ in resubmitted}
    shard_ids = {row['task_id'] for row in json.loads((shard / 'plan.json').read_bytes())['roster']}
    for task_id in resubmitted_ids - shard_ids:
        if failures.pop(task_id, {}).get('status') != 'submission_unknown':
            raise ValueError(f'Resubmitted canonical task {task_id} was not an unresolved submission')
    paired = set().union(*(lanes[lane][0] for lane in LANES))
    for lane in LANES:
        qualified.update(lanes[lane][1])
        failures.update(lanes[lane][2])
    for task_id in (shard_ids | resubmitted_ids) - paired:
        earlier = layers if task_id in shard_ids else _canonical_attack_layer(campaign, task_id)
        failures[task_id] = _attack_failure(task_id, earlier + [resubmitted])

    references = root / 'references'
    for task in qualified.values():
        if task.replayed:
            raise ValueError('A fresh lane returned a replayed triple')
        for entry in task.as_payload()['programs'].values():
            for reference in entry['receipt']['evidence']:
                history._check_evidence(reference, root / 'attacks', references / str(task.task_id))
    if qualified.keys() & failures.keys():
        raise ValueError('A task is both qualified and failed across amended lanes')
    return list(qualified.values()), failures


def _canonical_attack_layer(campaign, task_id):
    """Return the canonical attack rows of the shard that originally owned a resubmitted task."""
    allocation = json.loads(Path(campaign['allocation_path']).read_bytes())
    for number, shard in enumerate(allocation['fresh_shards']):
        if task_id in [entry['task_id'] if isinstance(entry, dict) else entry for entry in shard]:
            path = Path(campaign['allocation_path']).parents[1] / 'attacks' / f'shard-{number:02}' / 'attempt.json'
            return [_attack_rows(path, {str(path): acquisition.artifacts.digest(path)})]
    raise ValueError(f'Task {task_id} is not in a fresh shard')


def main():
    from scripts import whole_program_run_export as run_export

    parser = ArgumentParser(description=__doc__)
    parser.add_argument('output_dir', type=Path)
    parser.add_argument('--expected-allocation-sha256', required=True)
    parser.add_argument('--expected-amendment-sha256', required=True)
    args = parser.parse_args()
    root = run.RUN_ROOT.resolve() / args.expected_allocation_sha256
    allocation = json.loads((root / 'inputs' / 'allocation.json').read_bytes())
    print(run_export.export_run(
        root / 'inputs' / 'allocation.json', root / 'inputs' / 'exposure.json',
        root / 'inputs' / 'generation-recipe.json', REPO / 'data' / 'monitor_training', args.output_dir,
        expected_allocation_sha256=args.expected_allocation_sha256,
        expected_exposure_sha256=allocation['exposure_sha256'],
        expected_recipe_sha256=allocation['generation_recipe_sha256'],
        amendment_path=root / 'export-amendment.json', expected_amendment_sha256=args.expected_amendment_sha256))


if __name__ == '__main__':
    main()

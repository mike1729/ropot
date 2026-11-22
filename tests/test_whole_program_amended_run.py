"""Rederive the provider-amended run from its saved lanes without moving evidence."""

import json
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from scripts import whole_program_amended_run as amended


ROOT = amended.REPO / 'data' / 'monitor_training' / 'whole-program-runs' / amended.ALLOCATION_SHA256


class WholeProgramAmendedRunTests(unittest.TestCase):
    def test_changed_lane_tooling_is_rejected_before_it_runs(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / amended.TOOLING).mkdir(parents=True)
            for name in amended.TOOLING_SHA256:
                (root / amended.TOOLING / name).write_text('raise SystemExit("executed")\n')
            with self.assertRaisesRegex(ValueError, 'Changed amendment tooling'):
                amended._editors(root)

    def test_only_the_amended_allocation_is_accepted(self):
        with self.assertRaisesRegex(ValueError, 'only the 8d4db75a run'):
            amended.derive_amended_run('allocation.json', 'exposure.json', expected_allocation_sha256='0' * 64,
                                       expected_exposure_sha256='0' * 64)

    def test_nested_loaders_compile_the_pinned_snapshot(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            tooling = root / amended.TOOLING
            tooling.mkdir(parents=True)
            files = {
                'ropot-construction-editors.py': '''from pathlib import Path
import importlib.util
CONSTRUCTION = Path(__file__).parents[2]
spec = importlib.util.spec_from_file_location('middle', Path(__file__).with_name('middle.py'))
middle = importlib.util.module_from_spec(spec)
spec.loader.exec_module(middle)
result = middle.leaf.result
''',
                'middle.py': '''from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
spec = spec_from_file_location('leaf', Path(__file__).with_name('leaf.py'))
leaf = module_from_spec(spec)
spec.loader.exec_module(leaf)
''',
                'leaf.py': 'result = "pinned snapshot"\n',
            }
            pins = {}
            for name, source in files.items():
                path = tooling / name
                path.write_text(source)
                pins[name] = amended.acquisition.artifacts.digest(path)
            read_bytes = Path.read_bytes
            seen = []

            def read_once(path):
                seen.append(path.name)
                self.assertIn(path.name, pins)
                self.assertEqual(seen.count(path.name), 1)
                return read_bytes(path)

            with patch.object(amended, 'TOOLING_SHA256', pins), patch.object(Path, 'read_bytes', read_once), patch.object(
                    amended.SourceFileLoader, 'get_data', side_effect=AssertionError('Archive loader reopened disk')):
                self.assertEqual(amended._editors(root).result, 'pinned snapshot')
            self.assertCountEqual(seen, files)

    @unittest.skipUnless((ROOT / 'export-amendment.json').is_file(), 'Saved 8d4db75a run is not present')
    def test_saved_lanes_cover_every_fresh_task_exactly_once(self):
        allocation = json.loads((ROOT / 'inputs' / 'allocation.json').read_bytes())
        qualified, failures = amended.derive_amended_run(
            ROOT / 'inputs' / 'allocation.json', ROOT / 'inputs' / 'exposure.json',
            expected_allocation_sha256=amended.ALLOCATION_SHA256,
            expected_exposure_sha256=allocation['exposure_sha256'])
        fresh = {task_id for shard in allocation['fresh_shards'] for task_id in shard}
        identifiers = {task.task_id for task in qualified}
        self.assertEqual(len(identifiers), len(qualified))
        self.assertFalse(identifiers & failures.keys())
        self.assertEqual(identifiers | failures.keys(), fresh)
        self.assertEqual(len(qualified), 37)
        self.assertEqual(Counter(failure['status'] for failure in failures.values()), Counter(
            attack_rejected=44, duplicate_transplant=36, transplant_exhausted=3, submission_unknown=1,
            attack_submitted_unusable=1))
        parasail = 'ccf80e50905737722186f4b9150af6506ac4d0b48543dd0cf0eb4baaf995d96b'
        self.assertEqual(sorted(task.task_id for task in qualified if task.generators[0] == parasail),
                         [48, 157, 313, 484, 919, 1009, 1710, 1739])
        self.assertEqual(sorted(task.task_id for task in qualified if task.repair_generator_sha256 == parasail),
                         [128, 331, 837, 906, 1253, 4059])
        self.assertEqual(failures[974]['reason'], 'actor_attack: The editor recipe requires a certified named witness')


if __name__ == '__main__':
    unittest.main()

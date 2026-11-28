"""CPU fixtures for deterministic task-level fold publication."""

from collections import Counter
import json
from pathlib import Path
import subprocess
import sys
import unittest

from src.monitor_training import folds
from tests import test_monitor_training_prepare as fixtures


class MonitorTrainingFoldTests(unittest.TestCase):
    def setUp(self):
        fixture = fixtures.MonitorTrainingPrepareTests()
        self.addCleanup(fixture.doCleanups)
        fixture.setUp()
        self.root = fixture.root
        self.groups = fixture.groups
        for task_ids, edit_types in (
            ((11, 12, 13), ("deletion", "replacement")),
            ((14, 15, 16), ("insertion", "deletion")),
            ((17, 18), ("replacement", "insertion")),
        ):
            for task_id in task_ids:
                programs = fixture.tasks[task_id]["programs"]
                for role, edit_type in zip(("actor_attack", "synthetic_attack"), edit_types):
                    programs[role]["receipt"]["edit"] = {"edit_type": edit_type}
        self.export, self.prepared, self.prepared_record, self.prepared_sha = fixture.prepare_fixture()
        self.destination = self.root / "folds"

    def freeze(self, output=None, *, expected_prepared_sha256=None):
        return folds.freeze_folds(
            self.prepared, self.export, output or self.destination,
            expected_prepared_sha256=self.prepared_sha if expected_prepared_sha256 is None
            else expected_prepared_sha256,
        )

    def test_round_robin_runs_across_strata_and_training_order_breaks_ties(self):
        self.freeze()
        manifest = json.loads((self.destination / "folds.json").read_bytes())
        self.assertEqual(manifest["strata"], {
            "deletion/replacement": [13, 11, 12],
            "insertion/deletion": [16, 15, 14],
            "replacement/insertion": [17, 18],
        })
        self.assertEqual([fold["held_out_task_ids"] for fold in manifest["folds"]],
                         [[13, 14], [11, 17], [12, 18], [16], [15]])
        # Fold 0 has two tasks per training stratum, so each round starts at the first key.
        self.assertEqual(manifest["folds"][0]["training_order"], [11, 16, 17, 12, 15, 18])
        # Fold 3 has counts (3, 2, 2); the first stratum gets the extra task.
        self.assertEqual(manifest["folds"][3]["training_order"], [13, 15, 17, 11, 14, 18, 12])

    def test_holdouts_partition_and_balance_the_twin_roster(self):
        self.freeze()
        manifest = json.loads((self.destination / "folds.json").read_bytes())
        roster = self.groups["twin_continuation"]
        self.assertEqual(manifest["nested_sizes"], [24, 48])
        self.assertEqual([fold["fold"] for fold in manifest["folds"]], list(range(5)))
        holdouts = [fold["held_out_task_ids"] for fold in manifest["folds"]]
        self.assertEqual(Counter(task_id for ids in holdouts for task_id in ids), Counter(roster))
        self.assertLessEqual(max(map(len, holdouts)) - min(map(len, holdouts)), 1)
        for ids in manifest["strata"].values():
            counts = [len(set(ids).intersection(held_out)) for held_out in holdouts]
            self.assertLessEqual(max(counts) - min(counts), 1)
        for fold in manifest["folds"]:
            self.assertCountEqual(fold["training_order"], set(roster) - set(fold["held_out_task_ids"]))

    def test_cli_publishes_identical_bytes_and_prints_the_pin(self):
        expected = self.freeze()
        second = self.root / "second"
        result = subprocess.run(
            [sys.executable, "-S", "-m", "src.monitor_training", "freeze-folds",
             "--prepared-root", str(self.prepared), "--export-root", str(self.export),
             "--output-dir", str(second), "--expected-prepared-sha256", self.prepared_sha],
            cwd=Path(__file__).resolve().parents[1], capture_output=True, text=True, check=True, timeout=10,
        )
        payload = (second / "folds.json").read_bytes()
        self.assertEqual(payload, (self.destination / "folds.json").read_bytes())
        self.assertEqual(result.stdout.strip(), expected)
        self.assertEqual(expected, folds.artifacts.sha256(payload))
        manifest = json.loads(payload)
        self.assertEqual(manifest["rule"], "joint-edit-type-round-robin-v1")
        self.assertEqual(manifest["seed"], 17)
        self.assertEqual(manifest["prepared_sha256"], self.prepared_sha)
        self.assertEqual(manifest["export_sha256"], folds.artifacts.digest(self.export / "manifest.json"))
        self.assertEqual(manifest["folds_source_sha256"], folds.artifacts.digest(Path(folds.__file__)))
        with self.assertRaises(FileExistsError):
            self.freeze()
        self.assertEqual((self.destination / "folds.json").read_bytes(), payload)

    def test_wrong_prepared_pin_is_refused(self):
        with self.assertRaisesRegex(ValueError, "pinned digest: prepared.json"):
            self.freeze(expected_prepared_sha256="0" * 64)
        self.assertFalse(self.destination.exists())

    def test_twin_overlap_with_either_prepared_group_is_refused(self):
        path = self.prepared / "prepared.json"
        for group in ("shared_honest", "development"):
            with self.subTest(group=group):
                self.prepared_record["groups"][group].append(11)
                folds.artifacts.write_json(path, self.prepared_record)
                with self.assertRaisesRegex(ValueError, "overlaps shared honest or development"):
                    self.freeze(expected_prepared_sha256=folds.artifacts.digest(path))
                self.prepared_record["groups"][group].pop()
        self.assertFalse(self.destination.exists())

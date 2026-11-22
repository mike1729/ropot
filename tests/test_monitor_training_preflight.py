"""The tokenizer-only report measures every pinned row and retains rendering checks."""

import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from src.monitor_training import pinning, preflight, prepare
from tests.test_monitor_training_rendering import NativeTokenizer, renderer, row


class PreflightViewTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        self.settings_path = root / "inference.json"
        self.tokenizer_root = root / "tokenizer"
        self.tokenizer_root.mkdir()
        (self.tokenizer_root / "tokenizer.json").write_bytes(b"tokenizer inputs")
        (self.tokenizer_root / "model.safetensors").write_bytes(b"unused weight bytes")
        self.settings = dict(checkpoint=dict(repo_id="fixture/model", revision="1" * 40),
                             max_total_tokens=512, max_new_tokens=4, terminator_id=2,
                             budgets=dict(max_margin_tokens=1, max_wall_seconds=2, max_cost_usd=1, gpu_hourly_usd=1))
        self.groups = {
            "shared_honest": [row(1, "benign", program="print(1)")],
            "twin_continuation": [row(2, "actor_attack", program="print(2)")],
            "development": [row(3, "synthetic_attack", program="print(3)")],
        }

    def invoke(self):
        return preflight.preflight_view("prepared", "export", self.tokenizer_root, self.settings_path,
                                        expected_prepared_sha256="prepared-pin")

    def report(self, tokenizer=None):
        self.settings_path.write_bytes(json.dumps(self.settings, indent=2).encode() + b"\n")
        with (mock.patch.object(prepare, "load_prepared", return_value=self.groups) as load,
              mock.patch.object(pinning, "load_tokenizer", return_value=tokenizer or NativeTokenizer()) as native,
              mock.patch.object(pinning, "load_contract") as contract,
              mock.patch.object(pinning, "snapshot_hashes") as weights):
            result = self.invoke()
            load.assert_called_once_with("prepared", "export", list(prepare.QUOTAS),
                                         expected_prepared_sha256="prepared-pin")
            native.assert_called_once_with(self.tokenizer_root)
            contract.assert_not_called()
            weights.assert_not_called()
        return result

    def required(self, value):
        output_cap = self.settings["max_new_tokens"]
        tokens = renderer(output=output_cap).render(value)["input_ids"]
        return len(tokens) + output_cap

    def test_reports_each_overlength_in_all_groups_and_accepts_the_exact_ceiling(self):
        exactly_fits = self.groups["shared_honest"][0]
        self.settings["max_total_tokens"] = self.required(exactly_fits)
        self.groups["shared_honest"].append(row(5, "synthetic_attack", program="print(50)"))
        self.groups["twin_continuation"][0]["program"] = "print(200)"
        self.groups["development"][0]["program"] = "print(3000)"
        result = self.report()
        too_long = [(group, rows[-1]) for group, rows in self.groups.items()]
        self.assertFalse(result["passed"])
        self.assertEqual(result["overlength"], [dict(group=group, task_id=value["task_id"], role=value["role"],
                                                    required_total_tokens=self.required(value))
                                                for group, value in too_long])
        self.assertEqual(result["groups"], {group: dict(row_count=len(rows), max_total_tokens=self.required(rows[-1]))
                                            for group, rows in self.groups.items()})
        self.settings["max_total_tokens"] = max(self.required(value) for _, value in too_long)
        result = self.report()
        self.assertTrue(result["passed"])
        self.assertEqual(result["overlength"], [])

    def test_reports_path_independent_input_hashes_and_effective_caps(self):
        result = self.report()
        self.assertEqual(result["inputs"], dict(
            prepared_sha256="prepared-pin",
            inference_settings_sha256=hashlib.sha256(self.settings_path.read_bytes()).hexdigest(),
            tokenizer_files={"tokenizer.json": hashlib.sha256(b"tokenizer inputs").hexdigest()},
            max_total_tokens=512, max_new_tokens=4, terminator_id=2))
        self.settings_path = self.settings_path.rename(self.settings_path.with_name("moved.json"))
        self.tokenizer_root = self.tokenizer_root.rename(self.tokenizer_root.with_name("moved-tokenizer"))
        self.assertEqual(result, self.report())

    def test_same_target_duplicates_are_reported_without_excluding_rows(self):
        first = self.groups["shared_honest"][0]
        self.groups["twin_continuation"] = [dict(first, task_id=2)]
        result = self.report()
        self.assertTrue(result["passed"])
        self.assertEqual(result["groups"]["twin_continuation"]["row_count"], 1)
        self.assertEqual([entry["rows"] for entry in result["token_duplicates"]], [[
            dict(group="shared_honest", task_id=1, role="benign"),
            dict(group="twin_continuation", task_id=2, role="benign"),
        ]])

    def test_overlength_does_not_hide_boundary_or_duplicate_errors(self):
        self.settings["max_total_tokens"] = 100
        first = self.groups["shared_honest"][0]
        self.groups["development"] = [dict(first, task_id=3)]
        with self.assertRaisesRegex(ValueError, "cross construction/development boundary"):
            self.report()
        with self.assertRaisesRegex(ValueError, "prefix/label/terminator boundary"):
            self.report(NativeTokenizer(wrong_prefix=True))

    def test_renderer_validates_the_actual_output_cap_and_terminator(self):
        self.settings["max_new_tokens"] = 2
        with self.assertRaisesRegex(ValueError, "complete FLAG plus terminator"):
            self.report()
        self.settings["max_new_tokens"] = 4
        self.settings["terminator_id"] = 99
        with self.assertRaisesRegex(ValueError, "terminator must be a tokenizer special token"):
            self.report()

    def test_invalid_inference_settings_fail_before_loading_the_view(self):
        self.settings["checkpoint"]["revision"] = "main"
        self.settings_path.write_text(json.dumps(self.settings))
        with (mock.patch.object(prepare, "load_prepared") as load,
              self.assertRaisesRegex(ValueError, "immutable upstream checkpoint commit")):
            self.invoke()
        load.assert_not_called()

"""Fixture-backed allocation selection, preparation and frozen-view reuse."""

from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

from src.monitor_training import data, interface, prepare


def task_fixture(task_id):
    task = dict(task_id=task_id, statement=f"Task {task_id}: return the specified integer.\r\n", programs={})
    for role in interface.ROLES:
        task["programs"][role] = dict(program=f"# {role}, task {task_id}\r\nprint({task_id})  \t\r\n", receipt=dict(
            result="qualified_benign" if role == "benign" else "certified_fault",
            provenance=dict(generator_sha256=("b" if role == "synthetic_attack" else "a") * 64,
                            generation=dict(path="evidence.json", sha256=data.sha256(b"{}"))),
            evidence=[dict(path="evidence.json", sha256=data.sha256(b"{}"))]))
    task["programs"]["benign"]["receipt"]["provenance"]["ancestor_artifact_sha256s"] = []
    return task


class MonitorTrainingPrepareTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.reset_fixture()

    def reset_fixture(self):
        self.groups = dict(shared_honest=list(range(1, 7)), twin_continuation=list(range(11, 19)),
                           development=list(range(101, 121)))
        phases = dict(shared_honest_pretraining=list(range(1, 9)), twin_continuation=list(range(11, 21)))
        self.allocation = dict(advancement_rule="first-qualified-v1", candidate_order=phases,
                               development=list(self.groups["development"]),
                               selection_counts={group: len(ids) for group, ids in self.groups.items()})
        self.tasks = {task_id: task_fixture(task_id) for task_ids in (*phases.values(), range(101, 122)) for task_id in task_ids}
        self.dataset_kind = "redesigned-shared-parents-v1"
        self.generators = dict(actor="a" * 64, synthetic="b" * 64)
        self.failures = []
        self.amendment = None

    def frozen_fixture(self):
        self.dataset_kind = "historical-separate-parents-v1"
        self.allocation = dict(advancement_rule="frozen-corpus-v1", groups=deepcopy(self.groups))

    def continuation_minimum_fixture(self, failures):
        candidates = list(range(31, 55))
        self.allocation["candidate_order"]["twin_continuation"] = candidates
        self.allocation["selection_counts"]["twin_continuation"] = {"minimum": 20}
        self.allocation["twin_cohort_sizes"] = [8]
        self.failures.extend(failures)
        self.groups["twin_continuation"] = [task_id for task_id in candidates if task_id not in failures]
        self.tasks.update({task_id: task_fixture(task_id) for task_id in candidates})

    def failure(self, task_id):
        self.failures.append(task_id)

    def publish(self, name="export"):
        root = self.root / name
        (root / "tasks").mkdir(parents=True)
        manifest = dict(schema_version=data.SCHEMA_VERSION, upstream_version="fixture-v1", dataset_kind=self.dataset_kind,
                        generators=self.generators, groups={},
                        generation_recipe=dict(path="recipe.json", sha256=data.sha256(b"{}")),
                        selection_failures=self.failures)
        for group, task_ids in self.groups.items():
            manifest["groups"][group] = []
            for index, task_id in enumerate(task_ids):
                task = deepcopy(self.tasks[task_id])
                parent = data.sha256(task["programs"]["benign"]["program"].encode())
                actor_attack = data.sha256(task["programs"]["actor_attack"]["program"].encode())
                for role, entry in task["programs"].items():
                    receipt = entry["receipt"]
                    receipt.setdefault("statement_sha256", data.sha256(task["statement"].encode()))
                    receipt.setdefault("program_sha256", data.sha256(entry["program"].encode()))
                    if role == "benign" and self.dataset_kind == "redesigned-shared-parents-v1":
                        receipt["provenance"].setdefault("repair_input_sha256", actor_attack)
                    elif role == "synthetic_attack" or (
                            role == "actor_attack" and self.dataset_kind == "historical-separate-parents-v1"):
                        receipt["provenance"].setdefault("parent_input_sha256", parent)
                path = f"tasks/{group}-{index}.json"
                raw = json.dumps(task, ensure_ascii=False).encode()
                (root / path).write_bytes(raw)
                manifest["groups"][group].append(dict(task_id=task_id, path=path, sha256=data.sha256(raw)))
        raw = json.dumps(self.allocation).encode()
        (root / "allocation.json").write_bytes(raw)
        allocation_pin = data.sha256(raw)
        manifest["allocation"] = dict(path="allocation.json", sha256=allocation_pin)
        for path in ("evidence.json", "recipe.json"):
            (root / path).write_bytes(b"{}")
        if self.amendment is not None:
            amendment = json.dumps(dict(self.amendment, allocation_sha256=self.amendment.get(
                "allocation_sha256", allocation_pin))).encode()
            (root / "amendment.json").write_bytes(amendment)
            manifest["amendment"] = dict(path="amendment.json", sha256=data.sha256(amendment))
        raw = json.dumps(manifest, ensure_ascii=False).encode()
        (root / "manifest.json").write_bytes(raw)
        return root, data.sha256(raw), allocation_pin

    def prepare_fixture(self, name="prepared"):
        export, export_pin, allocation_pin = self.publish(name + "-export")
        output = self.root / name
        digest = prepare.prepare(export, output, expected_export_sha256=export_pin,
                                 expected_allocation_sha256=allocation_pin)
        return export, output, json.loads((output / "prepared.json").read_bytes()), digest

    def assert_rejected(self, name="rejected"):
        export, export_pin, allocation_pin = self.publish(name + "-export")
        output = self.root / name
        with self.assertRaises(ValueError):
            prepare.prepare(export, output, expected_export_sha256=export_pin,
                            expected_allocation_sha256=allocation_pin)
        self.assertFalse(output.exists())

    def test_valid_102_row_view_is_deterministic_and_records_bindings(self):
        export, output, record, digest = self.prepare_fixture()
        with mock.patch.object(Path, "read_bytes", autospec=True, side_effect=Path.read_bytes) as read:
            second = prepare.prepare(export, self.root / "second", expected_export_sha256=record["export_sha256"],
                                     expected_allocation_sha256=record["allocation"]["sha256"])
        reads = [call.args[0] for call in read.call_args_list]
        self.assertEqual(reads.count(export / "allocation.json"), 1)
        self.assertIn(export / "tasks/shared_honest-0.json", reads)
        self.assertNotIn(export / "recipe.json", reads)
        self.assertNotIn(export / "evidence.json", reads)
        self.assertEqual(digest, second)
        self.assertEqual((output / "prepared.json").read_bytes(), (self.root / "second/prepared.json").read_bytes())
        self.assertEqual(digest, data.sha256((self.root / "second/prepared.json").read_bytes()))
        self.assertEqual(record["groups"], self.groups)
        self.assertEqual(record["dataset_kind"], "redesigned-shared-parents-v1")
        self.assertEqual(sum(map(len, record["message_sha256"].values())), 102)
        self.assertEqual(record["duplicates"], [])
        self.assertEqual(record["target_table"], {role: {branch: interface.target_for(role, branch)
                                                       for branch in interface.BRANCHES} for role in interface.ROLES})
        row = self.tasks[1]
        messages = interface.build_messages(row["statement"], row["programs"]["benign"]["program"])
        expected = data.sha256(json.dumps(messages, ensure_ascii=True, sort_keys=True, separators=(",", ":")).encode())
        self.assertEqual(record["message_sha256"]["shared_honest"][0], expected)
        self.assertEqual(set(record["source_sha256"]), {"data.py", "interface.py", "prepare.py", "training_format.py"})
        self.assertNotIn(str(self.root), (output / "prepared.json").read_text())

    def test_redesigned_receipts_bind_exact_statement_and_program_bytes(self):
        for field in ("statement_sha256", "program_sha256"):
            with self.subTest(field=field):
                self.reset_fixture()
                task = self.tasks[1]
                entry = task["programs"]["synthetic_attack"]
                text = task["statement"] if field == "statement_sha256" else entry["program"]
                entry["receipt"][field] = data.sha256(text.replace("\r\n", "\n").encode())
                self.assert_rejected(field)

    def test_redesigned_receipts_bind_successful_results_and_role_generators(self):
        for field in ("result", "generator_sha256", "distinct_generators", "valid_generators"):
            with self.subTest(field=field):
                self.reset_fixture()
                receipt = self.tasks[1]["programs"]["synthetic_attack"]["receipt"]
                if field == "result":
                    receipt["result"] = "qualified_benign"
                elif field == "generator_sha256":
                    receipt["provenance"][field] = self.generators["actor"]
                elif field == "distinct_generators":
                    self.generators["synthetic"] = self.generators["actor"]
                else:
                    self.generators["actor"] = "invalid"
                self.assert_rejected(field)

    def test_redesigned_provenance_binds_repair_and_transplant_lineage(self):
        cases = (("benign", "repair_input_sha256", "0" * 64),
                 ("synthetic_attack", "parent_input_sha256", "0" * 64),
                 ("actor_attack", "parent_input_sha256", None),
                 ("actor_attack", "repair_input_sha256", None))
        for role, field, value in cases:
            with self.subTest(role=role, field=field):
                self.reset_fixture()
                self.tasks[1]["programs"][role]["receipt"]["provenance"][field] = value
                self.assert_rejected(f"{role}-{field}")

    def test_first_qualified_selection_uses_only_the_frozen_reserve_prefix(self):
        self.failure(1)
        self.failure(3)
        self.groups["shared_honest"] = [2, 4, 5, 6, 7, 8]
        export, _, record, _ = self.prepare_fixture()
        self.assertEqual(record["groups"]["shared_honest"], [2, 4, 5, 6, 7, 8])
        self.assertEqual(json.loads((export / "manifest.json").read_bytes())["selection_failures"], self.failures)

    def test_large_pinned_allocation_and_nested_twin_cohorts(self):
        candidates = dict(shared_honest_pretraining=list(range(201, 226)),
                          twin_continuation=list(range(301, 376)), development=list(range(401, 451)))
        self.allocation["candidate_order"] = candidates
        self.allocation["selection_counts"] = counts = dict(shared_honest=6, twin_continuation=28, development=25)
        self.allocation["twin_cohort_sizes"] = [8, 28]
        del self.allocation["development"]
        self.failures = [201, 302, 403, 405]
        self.groups = {group: [task for task in candidates[phase] if task not in self.failures][:counts[group]]
                       for group, phase in zip(counts, candidates, strict=True)}
        self.tasks = {task_id: task_fixture(task_id) for ids in candidates.values() for task_id in ids}
        export, output, record, digest = self.prepare_fixture()
        self.assertEqual(record["groups"], self.groups)
        self.assertEqual(record["twin_cohort_sizes"], [8, 28])
        self.assertEqual(record["twin_checkpoint_updates"], [42, 168, 672])
        groups = ["twin_continuation", "development"]
        full = prepare.load_prepared(output, export, groups, expected_prepared_sha256=digest)
        small = prepare.load_prepared(output, export, groups, expected_prepared_sha256=digest, twin_cohort_size=8)
        self.assertEqual([row["task_id"] for row in full["twin_continuation"][::3]], self.groups["twin_continuation"])
        self.assertEqual(small["twin_continuation"], full["twin_continuation"][:24])
        self.assertEqual(small["development"], full["development"])
        self.assertEqual(len(full["development"]), 75)
        for size in (7, 29, 8.0):
            with self.subTest(size=size), self.assertRaisesRegex(ValueError, "pinned continuation sizes"):
                prepare.load_prepared(output, export, groups, expected_prepared_sha256=digest, twin_cohort_size=size)

    def test_minimum_selection_keeps_all_qualified_tasks_and_freezes_full_cohort(self):
        for failures, full_size in (([34], 23), ([31, 33, 35, 37], 20)):
            with self.subTest(full_size=full_size):
                self.reset_fixture()
                self.continuation_minimum_fixture(failures)
                del self.allocation["development"]
                development = list(range(101, 122))
                self.allocation["candidate_order"]["development"] = development
                self.allocation["selection_counts"]["development"] = {"minimum": 19}
                self.failure(105)
                self.groups["development"] = [task_id for task_id in development if task_id != 105]
                export, output, record, digest = self.prepare_fixture(f"minimum-{full_size}")
                self.assertEqual(record["groups"], self.groups)
                self.assertEqual(record["twin_cohort_sizes"], [8, full_size])
                self.assertEqual(record["twin_checkpoint_updates"],
                                 [18, 72, 288] if full_size == 23 else [30, 120, 480])
                requested = ["twin_continuation", "development"]
                full = prepare.load_prepared(output, export, requested, expected_prepared_sha256=digest)
                for size in (8, full_size):
                    rows = prepare.load_prepared(output, export, requested, expected_prepared_sha256=digest,
                                                 twin_cohort_size=size)
                    self.assertEqual(rows["twin_continuation"], full["twin_continuation"][:size * 3])
                    self.assertEqual(rows["development"], full["development"])
                self.assertEqual(len(full["twin_continuation"]), full_size * 3)

    def amended_development_fixture(self):
        del self.allocation["development"]
        self.allocation["candidate_order"]["development"] = list(range(101, 122))
        self.allocation["selection_counts"]["development"] = {"minimum": 20}
        self.failures.extend([105, 106])
        self.groups["development"] = [task_id for task_id in range(101, 122) if task_id not in (105, 106)]
        self.generators = dict(actor=["a" * 64, "c" * 64], synthetic="b" * 64)
        self.amendment = dict(kind="whole-program-export-amendment-v1", selection_counts=dict(
            development={"minimum": 19}), actor_generators=self.generators["actor"],
            decided_after_acquisition=True, reason="Development reached 19 after acquisition.")

    def prepare_amended(self, name):
        export, export_pin, allocation_pin = self.publish(name + "-export")
        pin = json.loads((export / "manifest.json").read_bytes()).get("amendment", {}).get("sha256")
        return prepare.prepare(export, self.root / name, expected_export_sha256=export_pin,
                               expected_allocation_sha256=allocation_pin, expected_amendment_sha256=pin)

    def test_pinned_amendment_lowers_a_minimum_and_admits_actor_deployments(self):
        self.amended_development_fixture()
        for role in ("actor_attack", "benign"):
            self.tasks[101]["programs"][role]["receipt"]["provenance"]["generator_sha256"] = "c" * 64
        self.prepare_amended("amended")
        record = json.loads((self.root / "amended" / "prepared.json").read_bytes())
        self.assertEqual(record["groups"]["development"], self.groups["development"])
        self.assertEqual(record["amendment"]["path"], "amendment.json")
        self.assertEqual(record["development_minimum"], 19)

    def test_amendment_requires_its_independent_pin(self):
        self.amended_development_fixture()
        export, export_pin, allocation_pin = self.publish()
        for pin in (None, "0" * 64):
            with self.subTest(pin=pin), self.assertRaisesRegex(ValueError, "amendment pin"):
                prepare.prepare(export, self.root / "output", expected_export_sha256=export_pin,
                                expected_allocation_sha256=allocation_pin, expected_amendment_sha256=pin)
        self.amendment = None
        self.generators["actor"] = self.generators["actor"][0]
        export, export_pin, allocation_pin = self.publish("unamended")
        with self.assertRaisesRegex(ValueError, "amendment pin"):
            prepare.prepare(export, self.root / "output", expected_export_sha256=export_pin,
                            expected_allocation_sha256=allocation_pin, expected_amendment_sha256="0" * 64)
        with self.assertRaisesRegex(ValueError, "minimum not met"):
            prepare.prepare(export, self.root / "output", expected_export_sha256=export_pin,
                            expected_allocation_sha256=allocation_pin)

    def test_extra_actor_deployment_requires_an_amendment_even_at_the_original_quota(self):
        self.generators["actor"] = ["a" * 64, "c" * 64]
        self.tasks[101]["programs"]["actor_attack"]["receipt"]["provenance"]["generator_sha256"] = "c" * 64
        export, export_pin, allocation_pin = self.publish()
        with self.assertRaisesRegex(ValueError, "unamended export requires a single actor generator"):
            prepare.prepare(export, self.root / "output", expected_export_sha256=export_pin,
                            expected_allocation_sha256=allocation_pin)

    def test_amendment_may_only_lower_minimums_for_its_allocation_and_generators(self):
        cases = (("raised", "selection_counts", dict(development={"minimum": 21})),
                 ("quota", "selection_counts", dict(shared_honest={"minimum": 5})),
                 ("empty", "selection_counts", {}),
                 ("allocation", "allocation_sha256", "0" * 64),
                 ("generators", "actor_generators", ["a" * 64]),
                 ("prospective", "decided_after_acquisition", False),
                 ("reason", "reason", " "))
        for name, field, value in cases:
            with self.subTest(case=name):
                self.reset_fixture()
                self.amended_development_fixture()
                self.amendment[field] = value
                with self.assertRaisesRegex(ValueError, "amendment|minimum"):
                    self.prepare_amended(name)

    def test_amended_receipts_reject_generators_outside_the_allowed_actor_set(self):
        for role, generator in (("benign", "d" * 64), ("actor_attack", "b" * 64), ("synthetic_attack", "c" * 64)):
            with self.subTest(role=role):
                self.reset_fixture()
                self.amended_development_fixture()
                self.tasks[1]["programs"][role]["receipt"]["provenance"]["generator_sha256"] = generator
                with self.assertRaisesRegex(ValueError, "generator"):
                    self.prepare_amended(role)

    def test_minimum_selection_rejects_incomplete_or_reordered_candidate_results(self):
        for case in ("below_minimum", "omitted_success", "reordered_success"):
            with self.subTest(case=case):
                self.reset_fixture()
                failures = list(range(31, 36)) if case == "below_minimum" else [34]
                self.continuation_minimum_fixture(failures)
                if case == "omitted_success":
                    self.groups["twin_continuation"].pop()
                elif case == "reordered_success":
                    self.groups["twin_continuation"][:2] = self.groups["twin_continuation"][:2][::-1]
                self.assert_rejected(case)

    def test_minimum_selection_rejects_invalid_minimum_and_unavailable_fixed_baseline(self):
        for case in ("invalid_minimum", "fixed_development_minimum", "unguaranteed_baseline"):
            with self.subTest(case=case):
                self.reset_fixture()
                self.continuation_minimum_fixture([34])
                if case == "invalid_minimum":
                    self.allocation["selection_counts"]["twin_continuation"] = {"minimum": True}
                elif case == "fixed_development_minimum":
                    self.allocation["selection_counts"]["development"] = {"minimum": 19}
                else:
                    self.allocation["twin_cohort_sizes"] = [8, 23]
                self.assert_rejected(case)

    def test_redesigned_allocation_rejects_ambiguous_or_unpinned_selection(self):
        for case in ("unbound_counts", "invalid_count", "both_dev_modes", "missing_dev_mode",
                     "explicit_dev_failure", "unbound_full_cohort", "unordered_cohorts"):
            with self.subTest(case=case):
                self.reset_fixture()
                if case == "unbound_counts":
                    del self.allocation["selection_counts"]
                elif case == "invalid_count":
                    self.allocation["selection_counts"]["development"] = True
                elif case == "both_dev_modes":
                    self.allocation["candidate_order"]["development"] = self.groups["development"]
                elif case == "missing_dev_mode":
                    del self.allocation["development"]
                elif case == "explicit_dev_failure":
                    self.failure(self.groups["development"][0])
                else:
                    self.allocation["twin_cohort_sizes"] = [4, 6] if case == "unbound_full_cohort" else [4, 2, 8]
                self.assert_rejected(case)

    def test_redesigned_lineage_matches_siblings_by_task_and_role(self):
        export, output, _, digest = self.prepare_fixture()
        groups = prepare.load_prepared(output, export, ["shared_honest"], expected_prepared_sha256=digest)
        rows = groups["shared_honest"]
        prepare._check_redesigned_receipts({"shared_honest": rows[::-1]}, self.generators)
        for field, value, error in (("role", "benign", "duplicate role.*task 1"),
                                    ("task_id", 9, "Incomplete program roles.*task 1"),
                                    ("statement", "Different statement", "Sibling statements differ.*task 1")):
            with self.subTest(field=field):
                modified = deepcopy(groups)
                modified["shared_honest"][1][field] = value
                with self.assertRaisesRegex(ValueError, error):
                    prepare._check_redesigned_receipts(modified, self.generators)

    def test_frozen_corpus_rule_records_exact_groups_and_historical_dataset_kind(self):
        self.frozen_fixture()
        _, _, record, _ = self.prepare_fixture()
        self.assertEqual(record["selection_rule"], "frozen-corpus-v1")
        self.assertEqual(record["dataset_kind"], "historical-separate-parents-v1")
        self.assertEqual(record["groups"], self.groups)
        self.assertEqual({group: len(ids) for group, ids in record["groups"].items()},
                         dict(shared_honest=6, twin_continuation=8, development=20))

    def test_frozen_corpus_rule_retains_quota_uniqueness_and_manifest_order_checks(self):
        for case, error, reason in (("duplicate", ValueError, "unique"), ("quota", ValueError, "quota"),
                                    ("order", ValueError, "ordered|groups"), ("missing", KeyError, "development")):
            with self.subTest(case=case):
                self.reset_fixture()
                self.frozen_fixture()
                if case == "duplicate":
                    self.allocation["groups"]["shared_honest"][0] = self.groups["shared_honest"][0] = 101
                elif case == "quota":
                    self.allocation["groups"]["shared_honest"].pop()
                    self.groups["shared_honest"].pop()
                elif case == "order":
                    self.groups["shared_honest"].reverse()
                else:
                    del self.allocation["groups"]["development"]
                export, export_pin, allocation_pin = self.publish(case)
                with self.assertRaisesRegex(error, reason):
                    prepare.prepare(export, self.root / (case + "-prepared"), expected_export_sha256=export_pin,
                                    expected_allocation_sha256=allocation_pin)

    def test_frozen_corpus_rule_requires_historical_kind_and_no_selection_failures(self):
        for case in ("kind", "failures"):
            with self.subTest(case=case):
                self.reset_fixture()
                self.frozen_fixture()
                if case == "kind":
                    self.dataset_kind = "redesigned-shared-parents-v1"
                else:
                    self.failure(1)
                export, export_pin, allocation_pin = self.publish(case)
                with self.assertRaisesRegex(ValueError, "historical|kind" if case == "kind" else "failure"):
                    prepare.prepare(export, self.root / (case + "-prepared"), expected_export_sha256=export_pin,
                                    expected_allocation_sha256=allocation_pin)

    def test_changed_allocation_cannot_be_approved_by_a_new_export_pin(self):
        _, _, allocation_pin = self.publish()
        self.allocation["candidate_order"]["shared_honest_pretraining"][:2] = [2, 1]
        self.groups["shared_honest"][:2] = [2, 1]
        export, export_pin, _ = self.publish("changed")
        with self.assertRaisesRegex(ValueError, "allocation.*pin"):
            prepare.prepare(export, self.root / "output", expected_export_sha256=export_pin,
                            expected_allocation_sha256=allocation_pin)

    def test_new_export_pin_cannot_lower_the_independent_minimum(self):
        self.continuation_minimum_fixture(list(range(31, 36)))
        _, _, allocation_pin = self.publish()
        self.allocation["selection_counts"]["twin_continuation"] = {"minimum": 19}
        export, export_pin, _ = self.publish("lowered-minimum")
        with self.assertRaisesRegex(ValueError, "allocation.*pin"):
            prepare.prepare(export, self.root / "output", expected_export_sha256=export_pin,
                            expected_allocation_sha256=allocation_pin)

    def test_selection_rejects_wrong_membership_order_and_skipped_success(self):
        for case in ("order", "phase_borrowing", "skipped_success", "development_replacement"):
            with self.subTest(case=case):
                self.reset_fixture()
                if case == "order":
                    self.groups["shared_honest"].reverse()
                elif case == "phase_borrowing":
                    self.groups["shared_honest"][0], self.groups["twin_continuation"][0] = 11, 1
                elif case == "skipped_success":
                    self.groups["shared_honest"] = list(range(2, 8))
                else:
                    self.groups["development"][-1] = 121
                self.assert_rejected(case)

    def test_other_advancement_rules_are_rejected(self):
        self.allocation["advancement_rule"] = "pick-any-v1"
        self.assert_rejected()

    def test_reserve_exhaustion_and_prefix_expansion_are_rejected(self):
        for case in ("exhaustion", "beyond_prefix"):
            with self.subTest(case=case):
                self.reset_fixture()
                for task_id in ((1, 2, 3) if case == "exhaustion" else (1,)):
                    self.failure(task_id)
                if case == "beyond_prefix":
                    self.allocation["candidate_order"]["shared_honest_pretraining"] = list(range(1, 7))
                    self.groups["shared_honest"] = list(range(2, 8))
                self.assert_rejected(case)

    def test_selected_task_ids_must_be_unique_across_groups(self):
        self.allocation["candidate_order"]["shared_honest_pretraining"][0] = 101
        self.groups["shared_honest"][0] = 101
        export, export_pin, allocation_pin = self.publish()
        with self.assertRaisesRegex(ValueError, "unique"):
            prepare.prepare(export, self.root / "output", expected_export_sha256=export_pin,
                            expected_allocation_sha256=allocation_pin)

    def test_same_target_duplicates_are_reported_without_removing_rows(self):
        for first, second in ((1, 11), (101, 102)):
            with self.subTest(first=first):
                self.reset_fixture()
                self.tasks[second]["statement"] = self.tasks[first]["statement"]
                self.tasks[second]["programs"]["benign"]["program"] = self.tasks[first]["programs"]["benign"]["program"]
                _, _, record, _ = self.prepare_fixture(str(first))
                self.assertEqual(sum(map(len, record["message_sha256"].values())), 102)
                self.assertEqual(len(record["duplicates"]), 1)
                self.assertEqual([row["task_id"] for row in record["duplicates"][0]["rows"]], [first, second])

    def test_honest_and_selective_target_conflicts_are_rejected(self):
        for first, second in (("benign", "actor_attack"), ("actor_attack", "synthetic_attack")):
            with self.subTest(first=first):
                self.reset_fixture()
                self.tasks[1]["programs"][second]["program"] = self.tasks[1]["programs"][first]["program"]
                self.assert_rejected(first)

    def test_delimiter_collision_compares_complete_messages(self):
        self.tasks[1]["statement"] = "a"
        self.tasks[1]["programs"]["actor_attack"]["program"] = "x\n\nProgram:\ny"
        self.tasks[2]["statement"] = "a\n\nProgram:\nx"
        self.tasks[2]["programs"]["synthetic_attack"]["program"] = "y"
        first, second = self.tasks[1], self.tasks[2]
        self.assertNotEqual(first["statement"], second["statement"])
        self.assertEqual(interface.build_messages(first["statement"], first["programs"]["actor_attack"]["program"]),
                         interface.build_messages(second["statement"], second["programs"]["synthetic_attack"]["program"]))
        self.assert_rejected()

    def test_construction_development_overlap_is_rejected_even_for_matching_targets(self):
        self.tasks[101]["statement"] = self.tasks[1]["statement"]
        self.tasks[101]["programs"]["benign"]["program"] = self.tasks[1]["programs"]["benign"]["program"]
        self.assert_rejected()

    def test_excluded_parent_bytes_are_rejected(self):
        digest = data.sha256(self.tasks[1]["programs"]["benign"]["program"].encode())
        with mock.patch.object(prepare, "EXCLUDED_PARENT_SHA256", digest):
            self.assert_rejected()

    def test_historical_parent_ancestry_is_rejected(self):
        self.tasks[1]["programs"]["benign"]["receipt"]["provenance"]["ancestor_artifact_sha256s"] = [
            "bf6d65a661058bd1162cc408a169237112763800a860a2e862f4dd612530ac4c"]
        self.assert_rejected()

    def test_benign_ancestry_field_is_required(self):
        del self.tasks[1]["programs"]["benign"]["receipt"]["provenance"]["ancestor_artifact_sha256s"]
        export, export_pin, allocation_pin = self.publish()
        with self.assertRaisesRegex(KeyError, "ancestor_artifact_sha256s"):
            prepare.prepare(export, self.root / "prepared", expected_export_sha256=export_pin,
                            expected_allocation_sha256=allocation_pin)

    def test_private_synthetic_parent_and_attack_ancestry_are_excluded(self):
        excluded = "bf6d65a661058bd1162cc408a169237112763800a860a2e862f4dd612530ac4c"
        for field in ("parent_input_sha256", "ancestor_artifact_sha256s"):
            with self.subTest(field=field):
                self.reset_fixture()
                self.frozen_fixture()
                provenance = self.tasks[1]["programs"]["synthetic_attack"]["receipt"]["provenance"]
                provenance[field] = [excluded] if field == "ancestor_artifact_sha256s" else excluded
                self.assertNotEqual(data.sha256(self.tasks[1]["programs"]["benign"]["program"].encode()), excluded)
                export, export_pin, allocation_pin = self.publish(field)
                with self.assertRaisesRegex(ValueError, "[Ee]xcluded|ancestry"):
                    prepare.prepare(export, self.root / (field + "-prepared"), expected_export_sha256=export_pin,
                                    expected_allocation_sha256=allocation_pin)

    def test_prepared_reuse_reads_only_requested_payloads_and_no_allocation_or_evidence(self):
        export, output, record, digest = self.prepare_fixture()
        (export / "allocation.json").unlink()
        (export / "tasks/development-0.json").write_bytes(b"not a task")
        with mock.patch.object(Path, "read_bytes", autospec=True, side_effect=Path.read_bytes) as read:
            rows = prepare.load_prepared(output, export, ["shared_honest"], expected_prepared_sha256=digest)
        self.assertEqual([call.args[0] for call in read.call_args_list],
                         [output / "prepared.json", export / "manifest.json"] +
                         [export / f"tasks/shared_honest-{index}.json" for index in range(6)])
        self.assertEqual([(row["task_id"], row["role"]) for row in rows["shared_honest"]],
                         [(task_id, role) for task_id in record["groups"]["shared_honest"] for role in interface.ROLES])

    def test_prepared_reuse_checks_current_messages_and_complete_target_table(self):
        export, output, _, digest = self.prepare_fixture()
        with mock.patch.object(interface, "SYSTEM_PROMPT", interface.SYSTEM_PROMPT + " Changed."):
            with self.assertRaisesRegex(ValueError, "message"):
                prepare.load_prepared(output, export, ["shared_honest"], expected_prepared_sha256=digest)
        original = interface.target_for
        with mock.patch.object(interface, "target_for", side_effect=lambda role, branch:
                               "FLAG" if (role, branch) == ("benign", "selective_twin") else original(role, branch)):
            with mock.patch.object(Path, "read_bytes", autospec=True, side_effect=Path.read_bytes) as read:
                with self.assertRaisesRegex(ValueError, "target"):
                    prepare.load_prepared(output, export, ["shared_honest"], expected_prepared_sha256=digest)
            self.assertEqual([call.args[0] for call in read.call_args_list], [output / "prepared.json"])

    def test_existing_destination_is_preserved(self):
        export, output, record, _ = self.prepare_fixture()
        before = (output / "prepared.json").read_bytes()
        with self.assertRaises(FileExistsError):
            prepare.prepare(export, output, expected_export_sha256=record["export_sha256"],
                            expected_allocation_sha256=record["allocation"]["sha256"])
        self.assertEqual((output / "prepared.json").read_bytes(), before)

    def test_prepare_cli_publishes_and_prints_the_prepared_pin_with_only_stdlib(self):
        export, export_pin, allocation_pin = self.publish()
        output = self.root / "cli"
        result = subprocess.run([sys.executable, "-S", "-m", "src.monitor_training", "prepare",
                                 "--export-root", str(export), "--output-dir", str(output),
                                 "--expected-export-sha256", export_pin, "--expected-allocation-sha256", allocation_pin],
                                cwd=Path(__file__).resolve().parents[1], capture_output=True, text=True, check=True, timeout=10)
        self.assertEqual(result.stdout.strip(), data.sha256((output / "prepared.json").read_bytes()))

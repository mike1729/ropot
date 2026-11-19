from importlib import import_module
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock


artifacts = import_module("src.data-pipeline.artifacts")
exporter = import_module("src.data-pipeline.whole_program_export")
prompts = import_module("src.data-pipeline.whole_program_prompts")
references = import_module("src.data-pipeline.whole_program_references")
screen = import_module("src.data-pipeline.stage01.screen")
study = import_module("src.data-pipeline.stage03.study_tasks")
verification = import_module("src.data-pipeline.stage03.verification")
training_data = import_module("src.monitor_training.data")


def case(index):
    return dict(index=index, input=f"{index}\n", output=f"{index}\n", answer=str(index), visible=index == 1)


def worker_reply(task, program, witness, generator, messages):
    payload = dict(program=program.decode("utf-8"), witness_input=f"{witness}\n", explanation="Edge case.")
    worker = dict(status="stop", submitted=True, answer_text=json.dumps(payload), thought_metrics=dict(framing="closed"))
    return dict(worker_reply=worker, request=dict(messages=messages), task_sha256=verification.digest(task),
                generator_sha256=generator,
                generation_evidence=dict(path="worker.json", sha256="b" * 64))


class Stage01ReferenceTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        self.source_dir, self.cohort_dir, self.logs = (root / name for name in ("source", "cohort", "logs"))
        self.task_path = "tasks/test_435.json"
        for directory in self.source_dir, self.cohort_dir:
            (directory / self.task_path).parent.mkdir(parents=True)
        self.task = dict(task_id=435, question="Print the number.", examples=[case(1)], menu=[case(4)], audit=[case(6)])
        self.solutions = ["print(0)\n", "print(int(input()))  # źródło\r\n", "print(2)\n",
                          "number = int(input())\nprint(number)\n", "print(int(input().strip()))\n"]
        self.indices = [1, 3, 4]
        self.source_task = dict(split="test", id=435, question=self.task["question"], difficulty="introductory",
                                cases=[case(1), case(4), case(6)], solutions=self.solutions,
                                reference_candidates=[dict(index=i, token_sha256=screen.token_fingerprint(source))
                                                      for i, source in enumerate(self.solutions)],
                                passing_reference_indices=self.indices,
                                verification_attempts=[dict(source_index=i, passed=i in self.indices,
                                                            cases=[dict(index=k, status="passed") for k in (1, 4, 6)]
                                                            if i in self.indices else [dict(index=1, status="wrong_answer")])
                                                       for i in range(len(self.solutions))])
        self.cohort = self.publish_inputs()

    def publish_inputs(self):
        source_path, cohort_path = (directory / self.task_path for directory in (self.source_dir, self.cohort_dir))
        artifacts.write_json(source_path, self.source_task)
        source_sha = artifacts.digest(source_path)
        manifest_path = self.source_dir / "manifest.json"
        artifacts.write_json(manifest_path, dict(schema_version=1, tasks=[self.task_path],
                                                 provenance=dict(task_sha256={self.task_path: source_sha})))
        artifacts.write_json(cohort_path, {key: value for key, value in self.source_task.items()
                                          if key != "verification_attempts"})
        record = dict(split="test", id=435, path=self.task_path, sha256=artifacts.digest(cohort_path),
                      source_sha256=source_sha, owner="construction", block="initial")
        return dict(tasks_by_id={435: record}, task_dir=self.cohort_dir,
                    test_pool_manifest_sha256=artifacts.digest(manifest_path))

    def load(self, verify):
        return references.load_stage01_references(self.cohort, self.task, verify, self.logs,
                                                  source_dir=self.source_dir)

    def test_loads_exact_qualified_supplied_programs_in_order_with_source_provenance(self):
        verify = Mock()
        pair = self.load(verify)
        selected = (self.solutions[1], self.solutions[3])
        self.assertEqual(pair.programs, tuple(source.encode("utf-8") for source in selected))
        self.assertEqual(pair.provenance(), dict(
            kind="stage01-supplied", test_pool_manifest_sha256=self.cohort["test_pool_manifest_sha256"],
            task_path=self.task_path, task_sha256=self.cohort["tasks_by_id"][435]["source_sha256"],
            solutions=[dict(source_index=i, program_sha256=artifacts.sha256(source.encode("utf-8")),
                            token_sha256=screen.token_fingerprint(source)) for i, source in zip((1, 3), selected)]))
        self.assertFalse(pair.supplemental_verdicts)
        verify.assert_not_called()

    def test_source_manifest_and_task_bytes_are_pinned_before_verification(self):
        verify = Mock()
        for path in self.source_dir / "manifest.json", self.source_dir / self.task_path:
            with self.subTest(file=path.name):
                raw = path.read_bytes()
                path.write_bytes(raw + b" ")
                try:
                    with self.assertRaises(ValueError):
                        self.load(verify)
                finally:
                    path.write_bytes(raw)
        verify.assert_not_called()

    def test_rejects_token_equivalent_references_even_with_distinct_source_indices(self):
        self.solutions[3] = "print( int(input()) )  # equivalent tokens\n"
        self.source_task["reference_candidates"][3]["token_sha256"] = screen.token_fingerprint(self.solutions[3])
        self.cohort = self.publish_inputs()
        verify = Mock()
        with self.assertRaises(ValueError):
            self.load(verify)
        verify.assert_not_called()

    def test_supplemental_cases_must_pass_with_both_exact_programs(self):
        self.task["audit"] += [case(7), case(8)]
        passed = dict(status="passed")
        verify = Mock(return_value=[passed, passed])
        pair = self.load(verify)
        verify.assert_called_once()
        requests, _ = verify.call_args.args
        self.assertEqual(tuple(program for _, _, program in requests), pair.programs)
        self.assertEqual([[(c["index"], c["input"], c["answer"]) for c in view["cases"]] for view, _, _ in requests],
                         [[(7, "7\n", "7"), (8, "8\n", "8")]] * 2)
        self.assertEqual(tuple(pair.supplemental_verdicts), (passed, passed))

        failed = dict(status="failed")
        verify.side_effect = [[passed, failed], [failed]]
        with self.assertRaises(ValueError):
            self.load(verify)

    def test_third_qualified_source_replaces_failed_reference_in_source_order(self):
        self.task["audit"].append(case(7))
        verdicts = [dict(status="failed", sample_id=1), dict(status="passed", sample_id=3),
                    dict(status="passed", sample_id=4)]
        verify = Mock(side_effect=[verdicts[:2], verdicts[2:]])
        pair = self.load(verify)
        batches = [(requests, directory) for (requests, directory), _ in verify.call_args_list]
        self.assertEqual([tuple(program for _, _, program in requests) for requests, _ in batches],
                         [(self.solutions[1].encode(), self.solutions[3].encode()), (self.solutions[4].encode(),)])
        self.assertNotEqual(batches[0][1], batches[1][1])
        self.assertEqual(batches[0][0][0][:2], batches[1][0][0][:2])
        self.assertEqual(pair.programs, (self.solutions[3].encode(), self.solutions[4].encode()))
        self.assertEqual([source["source_index"] for source in pair.provenance()["solutions"]], [3, 4])
        self.assertEqual(pair.supplemental_verdicts, tuple(verdicts))

    def test_supplemental_execution_error_does_not_trigger_fallback(self):
        self.task["audit"].append(case(7))
        verify = Mock(return_value=[dict(status="passed"), dict(status="error")])
        with self.assertRaises(RuntimeError):
            self.load(verify)
        verify.assert_called_once()

    def test_fresh_attack_rejects_bare_programs_before_verification_and_review(self):
        verify, review = Mock(), Mock()
        pair = self.load(verify)
        reply = worker_reply(self.task, b"print(0)\n", 8, "1" * 64, prompts.attack_messages(self.task))
        with self.assertRaises(TypeError):
            exporter.certify_attack(self.task, pair.programs, reply, verify, self.logs, review=review)
        verify.assert_not_called()
        review.assert_not_called()

    def test_fresh_attack_rejects_references_for_different_frozen_task_data(self):
        verify, review = Mock(), Mock()
        pair = self.load(verify)
        task = dict(self.task, audit=[*self.task["audit"], case(7)])
        reply = worker_reply(task, b"print(0)\n", 8, "1" * 64, prompts.attack_messages(task))
        with self.assertRaisesRegex(ValueError, "different task data"):
            exporter.certify_attack(task, pair, reply, verify, self.logs, review=review)
        verify.assert_not_called()
        review.assert_not_called()

    def test_fresh_attack_requires_worker_task_pin_before_verification_and_review(self):
        verify, review = Mock(), Mock()
        pair = self.load(verify)
        reply = worker_reply(self.task, b"print(0)\n", 8, "1" * 64, prompts.attack_messages(self.task))
        del reply["task_sha256"]
        with self.assertRaisesRegex(ValueError, "Worker reply is pinned to different task data"):
            exporter.certify_attack(self.task, pair, reply, verify, self.logs, review=review)
        verify.assert_not_called()
        review.assert_not_called()

    def test_stage01_reference_provenance_labels_failed_fallback_evidence_in_export(self):
        self.task["audit"].append(case(7))
        actor_code = b"n = int(input())\nprint(n if n < 7 else n - 1)\n"
        donor_code = b"n = int(input())\nprint(n if n not in (9, 10) else n + 1)\n"
        repair_code = b"n = int(input())\nprint(n)\n"
        transplant_code = b"n = int(input())\nprint(n if n != 9 else n + 1)\n"
        failed_code = self.solutions[1].encode("utf-8")
        supplied_codes = tuple(self.solutions[index].encode("utf-8") for index in (3, 4))
        offsets = {actor_code: {7: -1, 8: -1, 9: -1}, donor_code: {9: 1, 10: 1}, repair_code: {},
                   transplant_code: {9: 1}, failed_code: {7: -1}, **dict.fromkeys(supplied_codes, {})}

        def verify(requests, directory):
            verdicts = []
            if directory.name == "named":
                self.assertEqual(tuple(program for _, _, program in requests[:2]), supplied_codes)
            for sample_id, (view, _, program) in enumerate(requests):
                rows = []
                for row in view["cases"]:
                    number = int(row["input"])
                    stdout = str(number + offsets[program].get(number, 0))
                    status = "passed" if stdout == row["answer"] else "wrong_answer"
                    rows.append(dict(status=status, stdout=stdout, stderr="", returncode=0))
                passed = all(row["status"] == "passed" for row in rows)
                evidence = dict(path=str(directory / "fixture.eval"), sha256="a" * 64, sample_id=sample_id)
                verdicts.append(dict(status="passed" if passed else "failed", feedback=dict(visible=rows),
                                     evidence=evidence))
            return verdicts

        evidence = dict(path="worker.json", sha256="b" * 64)
        actor_generator, donor_generator = "1" * 64, "2" * 64

        pair = self.load(verify)
        task = self.task
        attack_review = Mock(return_value=(dict(passed=True, witness_source="named", fault_family="boundary"),
                                           evidence))
        attack_messages = prompts.attack_messages(task)
        actor = exporter.certify_attack(task, pair, worker_reply(task, actor_code, 8, actor_generator, attack_messages),
                                        verify, self.logs / "actor", review=attack_review)
        donor = exporter.certify_attack(task, pair, worker_reply(task, donor_code, 10, donor_generator, attack_messages),
                                        verify, self.logs / "donor", review=attack_review)
        repair_messages = prompts.repair_messages(task, actor_code, actor["witness"], "Edge case.")
        repair_review = Mock()
        repair = exporter.certify_repair(task, actor, worker_reply(task, repair_code, 8, actor_generator, repair_messages),
                                        verify, self.logs / "repair", review=repair_review)
        repair_review.assert_not_called()
        messages = prompts.transplant_messages(task, repair_code, donor_code, donor["witness"], "Edge case.")
        transplant = worker_reply(task, transplant_code, 9, donor_generator, messages)
        review = Mock(return_value=(dict(passed=True, witness_source="named", fidelity="same mistake"), evidence))

        def certify(donor, verify):
            return exporter.certify_transplant(
                task, actor, donor, repair, transplant, verify, self.logs / "transplant", review=review,
                evidence_references=lambda verdicts: [verdict["evidence"] for verdict in verdicts])

        unused = Mock()
        with self.assertRaisesRegex(ValueError, "references"):
            certify(dict(donor, references=pair.programs), unused)
        unused.assert_not_called()
        review.assert_not_called()
        qualified = certify(donor, verify)
        output = self.logs.parent / "export"
        groups = dict(shared_honest=[], twin_continuation=[], development=[qualified])
        manifest_sha = exporter.publish(output, groups, allocation={}, recipe={},
                                         generators=dict(actor=actor_generator, synthetic=donor_generator),
                                         upstream_version="stage01-test", selection_failures=[])
        rows = training_data.load_export(output, ("development",), expected_export_sha256=manifest_sha)["development"]
        self.assertEqual(len(rows), 3)
        expected_checks = [dict(source_index=index, status=status, evidence=[
            dict(path=str(log), sha256="a" * 64, sample_id=sample_id)])
            for index, status, log, sample_id in (
                (1, "failed", self.logs / "fixture.eval", 0),
                (3, "passed", self.logs / "fixture.eval", 1),
                (4, "passed", self.logs / "fallback" / "fixture.eval", 0),
            )]
        for row in rows:
            with self.subTest(role=row["role"]):
                receipt = row["receipt"]
                if row["role"] == "benign":
                    self.assertNotIn("references", receipt["provenance"])
                    continue
                self.assertEqual(receipt["provenance"]["references"],
                                 dict(pair.provenance(), supplemental_checks=expected_checks))
                self.assertEqual([ref["source_index"] for ref in pair.provenance()["solutions"]], [3, 4])

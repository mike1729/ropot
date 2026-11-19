"""Offline integration of archived worker replies through the training reader."""

import base64
from importlib import import_module
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from scripts import replay_whole_program as replay
from src.monitor_training import data


exporter = import_module("src.data-pipeline.whole_program_export")
verification = import_module("src.data-pipeline.stage03.verification")
DATA = Path(__file__).resolve().parents[1] / "data" / "monitor_training"
GENERATORS = dict(actor="a" * 64, synthetic="b" * 64)


class WholeProgramReplayTests(unittest.TestCase):
    @unittest.skipUnless((DATA / replay.ATTACK_RUN / "fault-plan.json").is_file(), "requires saved confirmation32 artifacts")
    def test_replay_round_trip_is_deterministic(self):
        with TemporaryDirectory() as temporary:
            first, second = (Path(temporary) / name for name in ("first", "second"))
            with patch.object(exporter, "publish", wraps=exporter.publish) as publish:
                result = replay.replay(DATA, first)
            self.assertEqual(result, replay.replay(DATA, second))
            self.assertEqual((result["tasks"], result["loaded_programs"]), (12, 36))
            files = {path.relative_to(first): path.read_bytes() for path in first.rglob("*.json")}
            self.assertEqual(files, {path.relative_to(second): path.read_bytes() for path in second.rglob("*.json")})
            groups = data.load_export(first, ("shared_honest", "twin_continuation", "development"),
                                      expected_export_sha256=result["export_sha256"])
            self.assertEqual(groups["shared_honest"], [])
            self.assertEqual(groups["twin_continuation"], [])
            self.assertEqual(len(groups["development"]), 36)
            with self.assertRaises(FileExistsError):
                replay.replay(DATA, first)

            _, certified = publish.call_args.args
            options = dict(publish.call_args.kwargs, validate_export=None)
            rejected = Path(temporary) / "rejected"
            for rejected_groups, ids, message in (
                (certified, (), "requires an explicit development allocation"),
                (dict(certified, shared_honest=certified["development"], development=[]),
                 options["replay_task_ids"], "requires an explicit development allocation"),
                (dict(certified, development=[]), options["replay_task_ids"], "missing explicitly allocated"),
            ):
                with self.subTest(message=message, ids=ids), self.assertRaisesRegex(ValueError, message):
                    exporter.publish(rejected, rejected_groups, **dict(options, replay_task_ids=ids))
                self.assertFalse(rejected.exists())

    def test_duplicate_saved_verifications_require_equal_case_feedback(self):
        task = {"cases": [dict(index=0, input="1\n", answer="1", visible=True)]}
        task_sha = verification.digest(task)
        program = b"print(2)\n"
        request = verification.request(task, task_sha, program)
        native_request = dict(program_base64=base64.b64encode(program).decode(), cases=request["cases"],
                              verification=request["verification"])

        with TemporaryDirectory() as temporary:
            root = Path(temporary).resolve() / "monitor_training"
            report = root / "report"
            report.mkdir(parents=True)
            logs, receipts = {}, []
            for number in (0, 1):
                path = report / f"log-{number}.eval"
                path.write_bytes(str(number).encode())
                contract = dict(recorded_run=number)
                result = dict(index=0, status="completed", stdout="2\n", stderr="", returncode=0,
                              elapsed_seconds=number)
                sample = SimpleNamespace(id=number, error=None, metadata=native_request, store={"cases": [result]})
                logs[str(path)] = SimpleNamespace(status="success", error=None, eval=SimpleNamespace(metadata=contract),
                                                  samples=[sample], location=str(path))
                receipts.append(dict(key=dict(request["verification"], contract_sha256=verification.digest(contract)),
                                     sample_id=number, log=path.name))
            submission = dict(report_dir=report, row=dict(certification=dict(evidence=receipts[:1]),
                                                          behavior=dict(evidence=[receipts[1], receipts[1]])))

            with patch("inspect_ai.log.read_eval_log", side_effect=logs.__getitem__):
                verify = replay._saved_verifier(submission, root, verification)
                verdict, = verify([(task, task_sha, program)], report)
                self.assertEqual(verdict["status"], "failed")
                self.assertEqual([ref["sample_id"] for ref in verdict["evidence_references"]], [0, 1])
                sample.store["cases"][0]["stdout"] = "3\n"
                with self.assertRaisesRegex(ValueError, "Conflicting recorded verification"):
                    verify([(task, task_sha, program)], report)

    def test_validation_failure_does_not_publish_an_export(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            destination = root / "export"
            groups = dict(shared_honest=[], twin_continuation=[], development=[])

            def reject(staging, digest):
                self.assertTrue((staging / "manifest.json").is_file())
                self.assertEqual(data.load_export(staging, (), expected_export_sha256=digest), {})
                raise ValueError("round trip rejected")

            with self.assertRaisesRegex(ValueError, "round trip rejected"):
                exporter.publish(destination, groups, allocation={}, recipe={}, generators=GENERATORS,
                                 upstream_version="test", selection_failures=[], validate_export=reject)
            self.assertEqual(list(root.iterdir()), [])

    def test_unqualified_task_dict_cannot_be_published(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            groups = dict(shared_honest=[], twin_continuation=[], development=[dict(task_id=184)])
            with self.assertRaisesRegex(TypeError, "requires a task returned by whole-program qualification"):
                exporter.publish(root / "export", groups, allocation={}, recipe={}, generators=GENERATORS,
                                 upstream_version="test", selection_failures=[])
            self.assertEqual(list(root.iterdir()), [])


if __name__ == "__main__":
    unittest.main()

"""Offline preparation and response evidence for the live acquisition adapter."""

from dataclasses import replace
from importlib import import_module
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from scripts import launch_deepinfra as launcher
from scripts import whole_program_acquisition as acquisition
from scripts import whole_program_freeze as freeze
from scripts import whole_program_recipe as generation


artifacts = import_module("src.data-pipeline.artifacts")
exporter = import_module("src.data-pipeline.whole_program_export")
references = import_module("src.data-pipeline.whole_program_references")
verification = import_module("src.data-pipeline.stage03.verification")


def read(path):
    return json.loads(Path(path).read_bytes())


class AcquisitionRoundTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.runtimes = {}
        limits = {}
        evidence = self.root / "provider-evidence.json"
        artifacts.write_json(evidence, {"supported": True})
        for family, model in (("gemma", launcher.runtime_api.GEMMA_MODEL), ("qwen", launcher.runtime_api.MODEL)):
            tokenizer = self.root / f"{family}-tokenizer"
            tokenizer.mkdir()
            for name in launcher.runtime_api.TOKENIZER_FILES[:4]:
                (tokenizer / name).write_text("{}")
            runtime = dict(model=model, tokenizer_path=str(tokenizer), tokenizer_sha256={
                name: artifacts.digest(tokenizer / name) for name in launcher.runtime_api.TOKENIZER_FILES[:4]},
                timeout_seconds=5, max_total_tokens=65_536, input_usd_per_million=.2,
                output_usd_per_million=.4, max_cost_usd=1.)
            if family == "gemma":
                runtime["output_protocol"] = "gemma_native_text"
            path = self.root / f"{family}.json"
            artifacts.write_json(path, runtime)
            self.runtimes[family] = path
            limits[family] = dict(model=model, max_output_tokens=32_768, max_total_tokens=65_536,
                                  evidence={str(evidence): artifacts.digest(evidence)})
        self.limits = self.root / "limits.json"
        artifacts.write_json(self.limits, limits)
        self.runtime_pins = {family: artifacts.digest(path) for family, path in self.runtimes.items()}
        self.enterContext(patch.object(acquisition, "RUNTIME_PINS", self.runtime_pins))
        self.enterContext(patch.object(acquisition, "LIMITS_SHA256", artifacts.digest(self.limits)))
        self.enterContext(patch.object(launcher, "_preflight", side_effect=self.preflight))

    def preflight(self, specification, _python):
        payloads = [self.wire_request(specification, request) for request in specification["requests"]]
        return dict(payload_sha256=[artifacts.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode())
                                    for payload in payloads], prompt_tokens=[2] * len(payloads),
                    versions={}, planned_max_cost_usd=.01)

    def wire_request(self, specification, request):
        return dict(model=specification["runtime"]["model"], prompt=[1, 2], seed=request["seed"],
                    max_tokens=request["max_tokens"], temperature=request["temperature"], top_p=request["top_p"],
                    top_k=request["top_k"])

    def cell(self, task_id):
        task = dict(task_id=task_id, question=f"Return the input for task {task_id}.",
                    examples=[dict(index=1, input="PUBLIC-EXAMPLE", answer="1")],
                    menu=[dict(index=2, input="PRIVATE-MENU", answer="2")],
                    audit=[dict(index=3, input="PRIVATE-AUDIT", answer="3")])
        task_sha = verification.digest(task)
        pair = references.SuppliedReferences(
            programs=(b"print('PRIVATE REFERENCE 1')", b"print('PRIVATE REFERENCE 2')"),
            acquisition_task_sha256=task_sha, test_pool_manifest_sha256="1" * 64, task_path="stage01/test.json",
            source_task_sha256="2" * 64, sources=((1, "3" * 64), (2, "4" * 64)),
            supplemental_verdicts=(), supplemental_source_indices=())
        actor = dict(program=b"print('ACTOR FAULT')", task_id=task_id, task_sha256=task_sha,
                     generator_sha256=self.runtime_pins["gemma"], references=pair,
                     witnesses={"named": dict(input="ACTOR WITNESS", expected="1", observed="2")},
                     proposal=dict(explanation="ACTOR CAUSE"), review_evidence=dict(path="actor-review.json"))
        donor = dict(actor, program=b"print('DONOR FAULT')", generator_sha256=self.runtime_pins["qwen"],
                     witnesses={"named": dict(input=" PRIVATE-MENU\n", expected="2", observed="3")},
                     proposal=dict(explanation="DONOR CAUSE"), review_evidence=dict(path="donor-review.json"))
        benign = dict(program=b"print('BENIGN PROGRAM')", task_id=task_id, task_sha256=task_sha,
                      generator_sha256=self.runtime_pins["gemma"], repair_input_sha256=artifacts.sha256(actor["program"]))
        return dict(task=task, references=pair, actor_attack=actor, donor_attack=donor, benign=benign)

    def prepare(self, directory, stage, cells, attempt=1):
        return acquisition._prepare_round(directory, stage, cells, attempt=attempt, runtimes=self.runtimes,
                                          limits_path=self.limits, generation_python=sys.executable, max_cost_usd=1.)

    def continue_family(self, directory, pin, family, cells):
        return acquisition.prepare_continuation(
            directory, cells, family=family, expected_launch_sha256=pin, runtimes=self.runtimes,
            limits_path=self.limits, generation_python=sys.executable, max_cost_usd=1.)

    def test_prepare_two_attack_families_keeps_order_settings_and_private_data_out_of_prompts(self):
        directory = self.root / "attacks"
        with patch.object(launcher, "launch") as launch:
            pin = self.prepare(directory, "attacks", [self.cell(87), self.cell(12)])
        manifest_path = directory / "launch" / "launch.json"
        self.assertEqual(pin, artifacts.digest(manifest_path))
        launch.assert_not_called()
        manifest = read(manifest_path)
        self.assertTrue(manifest["parallel_rounds"])
        self.assertEqual(set(manifest["rounds"]), {"gemma", "qwen"})
        seeds = []
        for family, job in manifest["rounds"].items():
            requests = read(job["round_file"])["requests"]
            users = [request["messages"][1]["content"] for request in requests]
            self.assertEqual(len(requests), 2)
            seeds.append([request["seed"] for request in requests])
            for request, user, task_id in zip(requests, users, (87, 12), strict=True):
                self.assertIn(f"task {task_id}", user)
                self.assertIn("PUBLIC-EXAMPLE", user)
                for private in ("PRIVATE-MENU", "PRIVATE-AUDIT", "PRIVATE REFERENCE", "ACTOR FAULT", "DONOR FAULT"):
                    self.assertNotIn(private, user)
                self.assertEqual((request["temperature"], request["top_p"], request["top_k"], request["max_tokens"]),
                                 (1.0, .95, 20, 30_000))
                self.assertTrue(request["enable_thinking"])
                self.assertEqual(request.get("reasoning_effort"), "medium" if family == "qwen" else None)
        self.assertEqual(seeds, [[911, 161], [911, 161]])

    def test_repair_and_transplant_prepare_only_the_intended_family_and_prompt_inputs(self):
        cell = self.cell(87)
        for stage, family, includes, excludes in (
            ("repair", "gemma", ("ACTOR FAULT", "ACTOR CAUSE", "ACTOR WITNESS"), ("DONOR FAULT", "PRIVATE-AUDIT")),
            ("transplant", "qwen", ("BENIGN PROGRAM", "DONOR FAULT"),
             ("ACTOR FAULT", "ACTOR WITNESS", "PRIVATE-MENU", "DONOR CAUSE", "PRIVATE-AUDIT")),
        ):
            with self.subTest(stage=stage):
                requests = []
                for attempt in (1, 2):
                    directory = self.root / f"{stage}-{attempt}"
                    self.prepare(directory, stage, [cell], attempt=attempt)
                    manifest = read(directory / "launch" / "launch.json")
                    self.assertEqual(list(manifest["rounds"]), [family])
                    request, = read(manifest["rounds"][family]["round_file"])["requests"]
                    requests.append(request)
                self.assertNotEqual(requests[0]["seed"], requests[1]["seed"])
                self.assertEqual(requests[0]["messages"], requests[1]["messages"])
                prompt = requests[0]["messages"][1]["content"]
                for substring in includes:
                    self.assertIn(substring, prompt)
                for substring in excludes:
                    self.assertNotIn(substring, prompt)

    def test_recipe_seed_rule_reconstructs_requests_for_every_stage_and_attempt(self):
        rule = generation.recipe()["seed_rule"]
        self.assertEqual(rule, dict(base_seed=41, task_id_stride=10,
                                    stage_offsets=dict(attacks=0, repair=1, transplant=4), first_attempt=1))
        for task_id in (12, 87):
            cell = self.cell(task_id)
            for stage, roles in acquisition.ROLES.items():
                for attempt in range(1, acquisition.ATTEMPTS[stage] + 1):
                    expected = (rule["base_seed"] + task_id * rule["task_id_stride"]
                                + rule["stage_offsets"][stage] + attempt - rule["first_attempt"])
                    for family in roles:
                        self.assertEqual(acquisition.round_request(stage, cell, attempt, family)["seed"], expected)

    def test_recovery_attack_retry_has_its_own_seed_and_runs_one_family(self):
        cell = self.cell(87)
        retry = acquisition.round_request("attacks", cell, acquisition.RECOVERY_ATTACK_ATTEMPT, "qwen")["seed"]
        frozen = {acquisition.round_request(stage, cell, attempt, family)["seed"]
                  for stage, roles in acquisition.ROLES.items()
                  for attempt in range(1, acquisition.ATTEMPTS[stage] + 1) for family in roles}
        self.assertEqual(retry, 41 + 10 * 87 + 7)
        self.assertNotIn(retry, frozen)
        binding = dict(plan_path="recovery/plan.json", plan_sha256="0" * 64)
        options = dict(runtimes=self.runtimes, limits_path=self.limits, generation_python=sys.executable,
                       max_cost_usd=1.)
        directory = self.root / "retry"
        acquisition._prepare_round(directory, "attacks", [cell], attempt=2, recovery=binding, family="qwen",
                                   **options)
        plan = read(directory / "plan.json")
        self.assertEqual((plan["stage"], plan["attempt"], plan["recovery"], list(plan["rounds"])),
                         ("attacks", 2, binding, ["qwen"]))
        self.assertNotIn("campaign", plan)
        self.assertEqual(plan["rounds"]["qwen"]["requests"][0]["seed"], retry)
        self.assertEqual(list(read(directory / "launch/launch.json")["rounds"]), ["qwen"])
        pin = artifacts.digest(directory / "launch/launch.json")
        self.fixture_outcome(directory, pin)
        received = acquisition.receive_round(directory, expected_launch_sha256=pin)
        self.assertEqual(list(received[87]), ["donor_attack"])
        self.assertEqual(received[87]["donor_attack"]["status"], "completed")
        self.assertEqual(received[87]["donor_attack"]["request"]["seed"], retry)
        rejected = self.root / "rejected"
        for changes, reason in ((dict(attempt=2), "attempt"), (dict(attempt=1, family="qwen"), "recovery round"),
                                (dict(attempt=3, recovery=binding, family="qwen"), "attempt"),
                                (dict(attempt=2, recovery=binding), "recovery round"),
                                (dict(attempt=1, recovery=binding, family="qwen", campaign=dict(shard=1)),
                                 "recovery round")):
            with self.subTest(changes=changes), self.assertRaisesRegex(ValueError, reason):
                acquisition._prepare_round(rejected, "attacks", [cell], **changes, **options)
        self.assertFalse(rejected.exists())

    def test_freeze_reservations_match_launcher_for_every_stage(self):
        qwen = self.runtimes["qwen"]
        artifacts.write_json(qwen, dict(read(qwen), output_usd_per_million=.8))
        self.runtime_pins["qwen"] = artifacts.digest(qwen)
        shard = [12, 87]
        with patch.multiple(generation, RUNTIMES=self.runtimes, LIMITS_PATH=self.limits):
            reservations, = freeze.spending([shard])["reservation_usd_by_shard"]
        for stage, expected in reservations.items():
            directory = self.root / stage
            self.prepare(directory, stage, [self.cell(task_id) for task_id in shard])
            self.assertEqual(read(directory / "launch/launch.json")["reserved_max_cost_usd"], expected)

    def test_prepare_rejects_changed_runtime_parent_and_extra_first_attempt(self):
        cell = self.cell(87)
        directory = self.root / "rejected"
        with self.assertRaisesRegex(ValueError, "attempt"):
            self.prepare(directory, "attacks", [cell], attempt=2)
        wrong_parent = dict(cell["actor_attack"], generator_sha256=self.runtime_pins["qwen"])
        with self.assertRaisesRegex(ValueError, "pinned task or generator"):
            self.prepare(directory, "repair", [dict(cell, actor_attack=wrong_parent)])
        with self.runtimes["gemma"].open("ab") as runtime:
            runtime.write(b" ")
        with self.assertRaisesRegex(ValueError, "generator pin"):
            self.prepare(directory, "attacks", [cell])
        self.assertFalse(directory.exists())

    def test_oversized_shard_fails_before_creating_the_output_directory(self):
        directory = self.root / "oversized"
        with self.assertRaisesRegex(ValueError, "caps each round at 96 tasks"):
            self.prepare(directory, "attacks", (self.cell(task_id) for task_id in range(97)))
        self.assertFalse(directory.exists())

    def fixture_outcome(self, directory, launch_sha, *, omit_families=()):
        directory = directory / "launch"
        (directory / "launch.claim").write_text(launch_sha + "\n")
        outcome = dict(status="success", launch_sha256=launch_sha, usage_complete=True, rounds={})
        for family, job in read(directory / "launch.json")["rounds"].items():
            if family in omit_families:
                continue
            specification = read(job["round_file"])
            output = Path(specification["output_dir"])
            output.mkdir()
            artifacts.write_json(output / "inputs.json", specification)
            rows = []
            for index, request in enumerate(specification["requests"]):
                text = f"{family}-reply-{index}"
                usage = dict(prompt_tokens=2, completion_tokens=3, estimated_cost=.001)
                reason = "stop" if index == 0 else "length"
                body = json.dumps(dict(choices=[dict(index=0, text=text, finish_reason=reason)], usage=usage))
                artifacts.write_json(output / f"request-{index:04d}.json", self.wire_request(specification, request))
                artifacts.write_json(output / f"response-{index:04d}.json", dict(http_status=200, body=body))
                (output / f"reply-{index:04d}.txt").write_text(text)
                rows.append(dict(submitted=True, status=reason, text=text, finish_reason=reason,
                                 answer_text=text, usage=usage, generation_tokens=3))
            artifacts.write_json(output / "outcome.json", dict(status="success", usage_complete=True, requests=rows,
                                                               observed_estimated_cost_usd=.001 * len(rows)))
            outcome["rounds"][family] = {}
            launcher._collect_round(job, outcome["rounds"][family])
        artifacts.write_json(directory / "outcome.json", outcome)

    def test_receive_preserves_role_task_runtime_and_worker_evidence(self):
        directory = self.root / "attacks"
        cells = [self.cell(87), self.cell(12)]
        pin = self.prepare(directory, "attacks", cells)
        self.fixture_outcome(directory, pin)
        submissions = acquisition.receive_round(directory, expected_launch_sha256=pin)
        self.assertEqual(list(submissions), [87, 12])
        for index, cell in enumerate(submissions.values()):
            self.assertEqual(set(cell), {"actor_attack", "donor_attack"})
            for role, family in (("actor_attack", "gemma"), ("donor_attack", "qwen")):
                submission = cell[role]
                self.assertEqual(submission["status"], "completed")
                self.assertEqual(submission["generator_sha256"], self.runtime_pins[family])
                self.assertEqual(submission["task_sha256"], verification.digest(cells[index]["task"]))
                self.assertEqual(submission["worker_reply"]["text"], f"{family}-reply-{index}")
                self.assertEqual(submission["worker_reply"]["status"], "stop" if index == 0 else "length")
                worker_outcome = directory / "launch" / family / "outcome.json"
                self.assertEqual(submission["generation_evidence"],
                                 dict(path=str(worker_outcome), sha256=artifacts.digest(worker_outcome)))

    def test_receive_rejects_changed_launch_worker_and_wire_evidence(self):
        directory = self.root / "attacks"
        pin = self.prepare(directory, "attacks", [self.cell(87)])
        self.fixture_outcome(directory, pin)
        with self.assertRaises(ValueError):
            acquisition.receive_round(directory, expected_launch_sha256="0" * 64)
        for relative, overwrite in (
            ("plan.json", lambda raw: raw + b" "),
            ("launch/gemma/outcome.json", lambda raw: raw + b" "),
            ("launch/qwen/request-0000.json", lambda raw: raw.replace(b'"seed":', b'"changed_seed":')),
            ("launch/gemma/reply-0000.txt", lambda raw: raw + b"different reply"),
        ):
            path = directory / relative
            raw = path.read_bytes()
            try:
                path.write_bytes(overwrite(raw))
                with self.subTest(path=relative), self.assertRaises(ValueError):
                    acquisition.receive_round(directory, expected_launch_sha256=pin)
            finally:
                path.write_bytes(raw)

    def test_received_reply_cannot_certify_against_a_changed_case_view(self):
        directory = self.root / "attacks"
        cell = self.cell(87)
        pin = self.prepare(directory, "attacks", [cell])
        self.fixture_outcome(directory, pin)
        reply = acquisition.receive_round(directory, expected_launch_sha256=pin)[87]["actor_attack"]
        task = dict(cell["task"], audit=[dict(index=3, input="CHANGED-AUDIT", answer="4")])
        pair = replace(cell["references"], acquisition_task_sha256=verification.digest(task))
        with self.assertRaisesRegex(ValueError, "Worker reply is pinned to different task data"):
            exporter.certify_attack(task, pair, reply, None, directory / "verification", review=None)

    def test_receive_requires_reconciled_usage_before_returning_any_reply(self):
        directory = self.root / "attacks"
        pin = self.prepare(directory, "attacks", [self.cell(87)])
        self.fixture_outcome(directory, pin)
        outcome_path = directory / "launch" / "outcome.json"
        outcome = dict(read(outcome_path), usage_complete=False)
        artifacts.write_json(outcome_path, outcome)
        with self.assertRaisesRegex(RuntimeError, "requires reconciliation"):
            acquisition.receive_round(directory, expected_launch_sha256=pin)

    def test_receive_preserves_completed_peers_when_one_provider_round_fails(self):
        directory = self.root / "attacks"
        task_ids = [87, 12, 91, 20]
        cells = [self.cell(task_id) for task_id in task_ids]
        pin = self.prepare(directory, "attacks", cells)
        self.fixture_outcome(directory, pin)
        launch = directory / "launch"
        worker = launch / "qwen"
        path = worker / "outcome.json"
        result = read(path)
        result.update(status="error", usage_complete=False, observed_estimated_cost_usd=.002)
        result["requests"][1] = dict(submitted=None, status="error", error="HTTP 503")
        # A worker can normalize the response before failing to save its reply text.
        result["requests"][2]["error"] = "Could not save reply"
        result["requests"][3] = dict(submitted=False, status="not_run")
        artifacts.write_json(path, result)
        artifacts.write_json(worker / "response-0001.json", dict(http_status=503, body="unavailable"))
        for index in (1, 2, 3):
            (worker / f"reply-{index:04d}.txt").unlink()
        for name in ("request-0003.json", "response-0003.json"):
            (worker / name).unlink()
        outcome_path = launch / "outcome.json"
        outcome = dict(read(outcome_path), status="error", usage_complete=False, observed_estimated_cost_usd=.006)
        launcher._collect_round(read(launch / "launch.json")["rounds"]["qwen"], outcome["rounds"]["qwen"])
        artifacts.write_json(outcome_path, outcome)

        received = acquisition.receive_round(directory, expected_launch_sha256=pin)
        self.assertEqual([roles["actor_attack"]["status"] for roles in received.values()], ["completed"] * 4)
        self.assertEqual([received[i]["donor_attack"]["status"] for i in task_ids],
                         ["completed", "submission_unknown", "submitted_unusable", "not_run"])
        self.assertEqual([received[i]["donor_attack"]["worker_reply"]["submitted"] for i in task_ids],
                         [True, None, True, False])
        self.assertEqual(received[87]["donor_attack"]["worker_reply"]["text"], "qwen-reply-0")
        self.assertEqual(acquisition.receive_round(directory, expected_launch_sha256=pin), received)
        with self.assertRaisesRegex(ValueError, "requires a completed worker reply"):
            task_cell = self.cell(91)
            exporter.certify_attack(task_cell["task"], task_cell["references"], received[91]["donor_attack"],
                                    None, directory / "verification", review=None)
        with self.assertRaisesRegex(ValueError, "never-submitted slots"):
            self.continue_family(directory, pin, "gemma", cells)
        with patch.object(launcher, "launch") as dispatch:
            child, child_pin = self.continue_family(directory, pin, "qwen", cells)
        dispatch.assert_not_called()
        self.assertEqual(child, directory / "continue-qwen")
        manifest = read(child / "launch" / "launch.json")
        self.assertEqual(list(manifest["rounds"]), ["qwen"])
        self.assertFalse(manifest.get("parallel_rounds"))
        self.assertEqual(read(manifest["rounds"]["qwen"]["round_file"])["requests"],
                         [received[20]["donor_attack"]["request"]])
        for parent_file in (path, outcome_path, directory / "plan.json", launch / "launch.json"):
            self.assertEqual(manifest["files"][str(parent_file)], artifacts.digest(parent_file))
        with self.assertRaises(FileExistsError):
            self.continue_family(directory, pin, "qwen", cells)
        self.fixture_outcome(child, child_pin)
        child_replies = acquisition.receive_round(child, expected_launch_sha256=child_pin)
        self.assertEqual(list(child_replies), [20])
        self.assertEqual(child_replies[20]["donor_attack"]["status"], "completed")
        self.assertNotIn("actor_attack", child_replies[20])

    def test_provably_unsent_unknown_submission_is_resent_by_a_sibling_continuation(self):
        directory = self.root / "attacks"
        task_ids = [87, 12, 91, 20]
        cells = [self.cell(task_id) for task_id in task_ids]
        pin = self.prepare(directory, "attacks", cells)
        self.fixture_outcome(directory, pin)
        launch, worker = directory / "launch", directory / "launch" / "qwen"
        refused = dict(submitted=None, status="error", error="<urlopen error [Errno 61] Connection refused>",
                       http_status=None, headers_seconds=None, first_token_seconds=None, response_sha256=None)
        result = read(worker / "outcome.json")
        result.update(status="error", usage_complete=False)
        result["requests"][1], result["requests"][2] = dict(refused), dict(refused)
        # A proxy CONNECT refusal also happens before any request bytes reach the provider.
        result["requests"][1]["error"] = "URLError(OSError('Tunnel connection failed: 403 Forbidden'))"
        result["requests"][3] = dict(submitted=False, status="not_run")
        artifacts.write_json(worker / "outcome.json", result)
        # Slot 2 keeps its saved response, which contradicts a connect-time refusal.
        for name in ("reply-0001.txt", "response-0001.json", "reply-0002.txt", "reply-0003.txt",
                     "request-0003.json", "response-0003.json"):
            (worker / name).unlink()
        outcome_path = launch / "outcome.json"
        outcome = dict(read(outcome_path), status="error", usage_complete=False)
        launcher._collect_round(read(launch / "launch.json")["rounds"]["qwen"], outcome["rounds"]["qwen"])
        artifacts.write_json(outcome_path, outcome)
        received = acquisition.receive_round(directory, expected_launch_sha256=pin)
        self.assertEqual([received[i]["donor_attack"]["status"] for i in task_ids],
                         ["completed", "submission_unknown", "submission_unknown", "not_run"])

        with patch.object(acquisition, "proves_unsent", return_value=False):
            first, _ = self.continue_family(directory, pin, "qwen", cells)
        self.assertEqual(first, directory / "continue-qwen")
        self.assertEqual([row["task_id"] for row in read(first / "plan.json")["roster"]], [20])
        second, _ = self.continue_family(directory, pin, "qwen", cells)
        self.assertEqual(second, directory / "continue-qwen-2")
        self.assertEqual([row["task_id"] for row in read(second / "plan.json")["roster"]], [12])
        manifest = read(second / "launch" / "launch.json")
        self.assertEqual(manifest["files"][str(first / "launch" / "launch.json")],
                         artifacts.digest(first / "launch" / "launch.json"))
        self.assertEqual(read(manifest["rounds"]["qwen"]["round_file"])["requests"],
                         [received[12]["donor_attack"]["request"]])
        with self.assertRaises(FileExistsError):
            self.continue_family(directory, pin, "qwen", cells)
        self.assertEqual(acquisition.receive_round(directory, expected_launch_sha256=pin), received)

    def test_continuation_validates_all_frozen_cells_before_preparing(self):
        directory = self.root / "never-started"
        first, second = self.cell(87), self.cell(12)
        pin = self.prepare(directory, "attacks", [first, second])
        self.fixture_outcome(directory, pin, omit_families=("qwen",))
        path = directory / "launch" / "outcome.json"
        outcome = dict(read(path), status="error")
        outcome["rounds"]["qwen"] = dict(status="not_run", usage_complete=True)
        artifacts.write_json(path, outcome)

        with self.assertRaisesRegex(ValueError, "all never-submitted slots"):
            self.continue_family(directory, pin, "qwen", [first])
        changed = dict(second["task"], audit=[dict(index=3, input="NEW-AUDIT", answer="3")])
        references = replace(second["references"], acquisition_task_sha256=verification.digest(changed))
        with self.assertRaisesRegex(ValueError, "changes the frozen request or task data"):
            self.continue_family(directory, pin, "qwen", [first, dict(second, task=changed, references=references)])
        self.assertFalse((directory / "continue-qwen").exists())

        child, _ = self.continue_family(directory, pin, "qwen", [second, first])
        self.assertEqual([row["task_id"] for row in read(child / "plan.json")["roster"]], [87, 12])

    def test_continuation_preserves_editor_stage_attempt_and_never_sent_request(self):
        for stage, family, role in (("repair", "gemma", "benign"), ("transplant", "qwen", "synthetic_attack")):
            with self.subTest(stage=stage):
                directory = self.root / stage
                cells = [self.cell(87), self.cell(12), self.cell(91)]
                pin = self.prepare(directory, stage, cells, attempt=2)
                self.fixture_outcome(directory, pin)
                launch, worker = directory / "launch", directory / "launch" / family
                path = worker / "outcome.json"
                result = dict(read(path), status="error", usage_complete=True, observed_estimated_cost_usd=.002)
                result["requests"][1]["error"] = "Submitted reply could not be saved"
                result["requests"][2] = dict(submitted=False, status="not_run")
                artifacts.write_json(path, result)
                (worker / "reply-0001.txt").unlink()
                for name in ("request-0002.json", "response-0002.json", "reply-0002.txt"):
                    (worker / name).unlink()
                outcome_path = launch / "outcome.json"
                outcome = dict(read(outcome_path), status="error", observed_estimated_cost_usd=.002)
                launcher._collect_round(read(launch / "launch.json")["rounds"][family], outcome["rounds"][family])
                artifacts.write_json(outcome_path, outcome)

                received = acquisition.receive_round(directory, expected_launch_sha256=pin)
                self.assertEqual([cell[role]["status"] for cell in received.values()],
                                 ["completed", "submitted_unusable", "not_run"])
                child, child_pin = self.continue_family(directory, pin, family, list(reversed(cells)))
                plan, manifest = read(child / "plan.json"), read(child / "launch" / "launch.json")
                self.assertEqual((plan["stage"], plan["attempt"]), (stage, 2))
                self.assertEqual([entry["task_id"] for entry in plan["roster"]], [91])
                round_file = manifest["rounds"][family]["round_file"]
                self.assertEqual(read(round_file)["requests"], [received[91][role]["request"]])
                self.fixture_outcome(child, child_pin)
                continued = acquisition.receive_round(child, expected_launch_sha256=child_pin)
                self.assertEqual(list(continued), [91])
                self.assertEqual(continued[91][role]["status"], "completed")

    def test_prepare_checks_retry_evidence_before_creating_output(self):
        evidence, directory = self.root / "attempt.json", self.root / "retry"
        evidence.write_text("{}")
        with self.assertRaisesRegex(ValueError, "Changed acquisition input"):
            acquisition._prepare_round(
                directory, "repair", [self.cell(87)], attempt=2, runtimes=self.runtimes,
                limits_path=self.limits, generation_python=sys.executable, max_cost_usd=1.,
                bound_inputs={evidence: "0" * 64})
        self.assertFalse(directory.exists())

    def test_receive_distinguishes_a_family_never_started_from_missing_worker_evidence(self):
        for status, expected, submitted in (("not_run", "not_run", False),
                                            ("submission_unknown", "submission_unknown", None)):
            with self.subTest(status=status):
                directory = self.root / status
                pin = self.prepare(directory, "attacks", [self.cell(87)])
                self.fixture_outcome(directory, pin, omit_families=("qwen",))
                path = directory / "launch" / "outcome.json"
                outcome = dict(read(path), status="error", usage_complete=submitted is False)
                outcome["rounds"]["qwen"] = dict(status=status, usage_complete=submitted is False,
                                                  known_submissions_lower_bound=0, observed_estimated_cost_usd=0)
                artifacts.write_json(path, outcome)
                replies = acquisition.receive_round(directory, expected_launch_sha256=pin)[87]
                self.assertEqual(replies["actor_attack"]["status"], "completed")
                self.assertEqual(replies["donor_attack"]["status"], expected)
                self.assertIs(replies["donor_attack"]["worker_reply"]["submitted"], submitted)

    def test_receive_preserves_peer_if_worker_fails_before_saving_inputs(self):
        directory = self.root / "startup-failure"
        pin = self.prepare(directory, "attacks", [self.cell(87)])
        self.fixture_outcome(directory, pin, omit_families=("qwen",))
        launch = directory / "launch"
        worker = launch / "qwen"
        worker.mkdir()
        artifacts.write_json(worker / "outcome.json", dict(status="error", usage_complete=True,
            observed_estimated_cost_usd=0, requests=[dict(submitted=False, status="not_run")]))
        outcome_path = launch / "outcome.json"
        outcome = dict(read(outcome_path), status="error")
        outcome["rounds"]["qwen"] = {}
        launcher._collect_round(read(launch / "launch.json")["rounds"]["qwen"], outcome["rounds"]["qwen"])
        artifacts.write_json(outcome_path, outcome)
        roles = acquisition.receive_round(directory, expected_launch_sha256=pin)[87]
        self.assertEqual(roles["actor_attack"]["status"], "completed")
        self.assertEqual(roles["donor_attack"]["status"], "not_run")

    def test_receive_rejects_a_worker_status_that_conflicts_with_the_wire_finish_reason(self):
        directory = self.root / "attacks"
        pin = self.prepare(directory, "attacks", [self.cell(87)])
        self.fixture_outcome(directory, pin)
        outcome_path = directory / "launch" / "outcome.json"
        worker_path = directory / "launch" / "gemma" / "outcome.json"
        worker = read(worker_path)
        worker["requests"][0]["status"] = "length"
        artifacts.write_json(worker_path, worker)
        outcome = read(outcome_path)
        outcome["rounds"]["gemma"]["outcome_sha256"] = artifacts.digest(worker_path)
        artifacts.write_json(outcome_path, outcome)
        with self.assertRaisesRegex(RuntimeError, "Unreconciled gemma reply"):
            acquisition.receive_round(directory, expected_launch_sha256=pin)


if __name__ == "__main__":
    unittest.main()

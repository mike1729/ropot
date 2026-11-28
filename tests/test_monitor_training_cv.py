"""CPU fixtures for CV lineage, matched folds, and checkpoint recovery."""

from contextlib import ExitStack, nullcontext
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

from src.monitor_training import adapter, cv, cv_budget, folds, interface, pinning, train, training
from src.monitor_training.__main__ import main
from src.monitor_training.rendering import Renderer
from tests import test_monitor_training_prepare as fixtures
from tests.test_monitor_training_rendering import NativeTokenizer, row
from tests.test_monitor_training_train import settings


def fake_torch():
    torch = mock.Mock()
    torch.cuda.is_available.return_value = False
    torch.cuda.max_memory_allocated.return_value = 1000
    torch.cuda.max_memory_reserved.return_value = 1000
    torch.cuda.memory_reserved.return_value = 1000
    torch.cuda.mem_get_info.return_value = (1000000, 2000000)
    torch.random.fork_rng.return_value = nullcontext()
    return torch


def fake_runtime():
    runtime = mock.Mock()
    runtime.metadata.return_value = {"device": "CPU fixture"}
    runtime.generate.return_value = dict(text="PASS", reasoning=None, completion="natural",
                                         generated_token_ids=[10, 2])
    runtime.log_likelihood.side_effect = lambda ids, continuation: -len(continuation)
    return runtime


class CvInputTests(unittest.TestCase):
    def setUp(self):
        fixture = fixtures.MonitorTrainingPrepareTests()
        self.addCleanup(fixture.doCleanups)
        fixture.setUp()
        self.root = fixture.root
        roster = list(range(11, 76))
        fixture.groups["twin_continuation"] = roster
        fixture.allocation["candidate_order"]["twin_continuation"] = roster
        fixture.allocation["selection_counts"]["twin_continuation"] = len(roster)
        for task in roster:
            value = fixtures.task_fixture(task)
            value["programs"]["actor_attack"]["receipt"]["edit"] = {"edit_type": "insertion"}
            value["programs"]["synthetic_attack"]["receipt"]["edit"] = {"edit_type": "replacement"}
            fixture.tasks[task] = value
        for task in fixture.groups["development"]:
            programs = fixture.tasks[task]["programs"]
            for role in interface.ROLES:
                if role != "benign":
                    programs[role]["receipt"]["edit"] = {"edit_type": "replacement"}
        self.export, self.prepared, _, self.prepared_pin = fixture.prepare_fixture()
        fold_dir = self.root / "folds"
        self.folds_pin = folds.freeze_folds(self.prepared, self.export, fold_dir,
                                           expected_prepared_sha256=self.prepared_pin)
        self.folds = fold_dir / "folds.json"
        self.settings = self.root / "settings.json"
        config = settings()
        config["budgets"]["max_tokens"] = 2_000_000
        cv.artifacts.write_json(self.settings, config)
        self.parent = self.root / "shared"
        checkpoint = self.parent / "continuous" / "checkpoint-36"
        checkpoint.mkdir(parents=True)
        (checkpoint / "adapter_config.json").write_text("{}")
        cv.artifacts.write_json(self.parent / "training.json", dict(config, peft_version="fixture"))
        self.summary = self.parent / "summary.json"
        cv.artifacts.write_json(self.summary, dict(status="passed", selected=dict(
            passes=4, selection="fixed_four_passes", development_passed=False,
            prepared_sha256=self.prepared_pin, inference_sha256="contract-pin",
            training_sha256=cv.artifacts.digest(self.parent / "training.json"),
            checkpoint="continuous/checkpoint-36", files=train.checkpoint_hashes(checkpoint))))
        self.args = (self.prepared, self.export, self.root / "model", self.root / "contract.json",
                     self.settings, self.root / "run")
        self.pins = dict(folds_path=self.folds, shared_run=self.parent, expected_prepared_sha256=self.prepared_pin,
                         expected_inference_sha256="contract-pin", expected_folds_sha256=self.folds_pin,
                         expected_shared_sha256=cv.artifacts.digest(self.summary))
        self.contract = dict(max_total_tokens=512, max_new_tokens=4, terminator_id=2)
        self.tokenizer = NativeTokenizer()
        stack = ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(mock.patch.object(pinning, "load_contract", return_value=self.contract))
        stack.enter_context(mock.patch.object(pinning, "load_tokenizer", return_value=self.tokenizer))
        stack.enter_context(mock.patch.object(cv.twins.metadata, "version", return_value="fixture"))
        self.visit = stack.enter_context(mock.patch.object(cv, "_run_trajectory", return_value={"updates": 1}))

    def test_cross_validation_loads_failed_gate_s_and_builds_matched_fold_trajectories(self):
        result = cv.train_cv(*self.args, **self.pins)
        self.assertEqual(result["status"], "passed")
        self.assertEqual(result["planned_counts"], dict(updates=10560, fold_heldout_replies=2340,
                         baseline_replies=195, development_replies=3600, label_forwards=12270))
        self.assertEqual(self.visit.call_count, 20)
        output = self.args[-1]
        parent = json.loads((output / "binding" / "parent.json").read_bytes())
        self.assertFalse(parent["development_passed"])
        plan = json.loads(self.folds.read_bytes())
        rows = cv.prepare.load_prepared(self.prepared, self.export, ["twin_continuation"],
                                        expected_prepared_sha256=self.prepared_pin)["twin_continuation"]
        renderer = Renderer(self.tokenizer, **self.contract)
        by_id = {(row["task_id"], row["role"]): renderer.render(row) for row in rows}
        for index, fold in enumerate(plan["folds"]):
            calls = self.visit.call_args_list[4 * index:4 * (index + 1)]
            self.assertEqual([call.args[6] for call in calls],
                             [self.parent / "continuous" / "checkpoint-36"] * 4)
            honest, selective, small, medium = [call.args[7] for call in calls]
            self.assertEqual([item.name.rsplit("/", 1)[-1] for item in (honest, selective, small, medium)],
                             ["honest_twin", "selective_twin", "selective-24", "selective-48"])
            ordered = [by_id[(task, role)] for task in fold["training_order"] for role in interface.ROLES]
            self.assertEqual(honest.examples, training.make_examples(ordered, renderer.continuations, "honest_twin"))
            for row, original, changed in zip(ordered, honest.examples, selective.examples, strict=True):
                prefix_len = len(row["input_ids"])
                self.assertEqual(changed["input_ids"][:prefix_len], original["input_ids"][:prefix_len])
                self.assertEqual(original != changed, row["role"] == "actor_attack")
            self.assertEqual(small.examples, selective.examples[:72])
            self.assertEqual(medium.examples, selective.examples[:144])
            self.assertEqual(honest.snapshots, {39: 1, 156: 4, 624: 16})
            self.assertEqual(small.snapshots, {18: 1, 72: 4, 288: 16})
            self.assertEqual(medium.snapshots, {36: 1, 144: 4, 576: 16})
            self.assertEqual([row["task_id"] for row in honest.heldout[::3]], fold["held_out_task_ids"])

    def test_wrong_pins_are_refused_before_any_trajectory_is_visited(self):
        for key, match in (("expected_folds_sha256", "folds hash"),
                           ("expected_prepared_sha256", "pinned digest: prepared.json"),
                           ("expected_shared_sha256", "Shared-honest summary hash")):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, match):
                cv.train_cv(*self.args, **(self.pins | {key: "0" * 64}))
        self.visit.assert_not_called()

    def test_changed_run_binding_and_insufficient_budget_are_refused(self):
        cv.train_cv(*self.args, **self.pins)
        self.visit.reset_mock()
        config = json.loads(self.settings.read_bytes())
        config["budgets"]["max_wall_seconds"] += 1
        cv.artifacts.write_json(self.settings, config)
        with self.assertRaisesRegex(ValueError, "original binding"):
            cv.train_cv(*self.args, **self.pins)
        config["training_args"]["ignore_data_skip"] = True
        cv.artifacts.write_json(self.settings, config)
        with self.assertRaisesRegex(ValueError, "restore the checkpoint's data position"):
            cv.train_cv(*self.args, **self.pins)
        del config["training_args"]["ignore_data_skip"]
        config["budgets"]["max_tokens"] = 1
        cv.artifacts.write_json(self.settings, config)
        with self.assertRaisesRegex(ValueError, "max_tokens must cover the trajectory"):
            cv.train_cv(*self.args, **self.pins)
        self.visit.assert_not_called()

    def test_baseline_scores_every_prepared_twin_row_once_and_reuses_the_result(self):
        runtime = fake_runtime()
        factory = mock.Mock(return_value=runtime)
        with mock.patch.dict(sys.modules, torch=fake_torch()), mock.patch.object(adapter, "attach") as attach:
            baseline = cv.train_cv(*self.args, **self.pins, baseline_only=True, runtime_factory=factory)
        self.visit.assert_not_called()
        attach.assert_called_once()
        self.assertEqual(attach.call_args.args[2], self.parent / "continuous" / "checkpoint-36")
        output = self.args[-1]
        path = output / "baseline" / "heldout.json"
        before = (path.read_bytes(), path.stat().st_mtime_ns)
        rows = json.loads(before[0])
        self.assertEqual([(row["task_id"], row["role"]) for row in rows],
                         [(task, role) for task in range(11, 76) for role in interface.ROLES])
        self.assertTrue(all(set(row["log_likelihood"]) == {"PASS", "FLAG"} for row in rows))
        self.assertEqual(runtime.generate.call_count, 195)
        self.assertEqual(runtime.log_likelihood.call_count, 390)
        self.assertEqual(baseline["baseline"]["heldout_replies"], 195)
        self.assertEqual(baseline["baseline"]["heldout_margin_forwards"], 390)
        self.assertEqual(baseline["baseline"]["updates"], 0)
        factory.reset_mock()
        self.assertEqual(cv.train_cv(*self.args, **self.pins, baseline_only=True, runtime_factory=factory), baseline)
        self.assertEqual(cv.train_cv(*self.args, **self.pins, runtime_factory=factory)["baseline"], baseline["baseline"])
        self.assertEqual((path.read_bytes(), path.stat().st_mtime_ns), before)
        factory.assert_not_called()

    def test_baseline_and_trajectories_share_the_whole_run_time_and_cost_limits(self):
        for limit in ("max_wall_seconds", "max_cost_usd"):
            with self.subTest(limit=limit):
                config = settings()
                config["budgets"].update(max_tokens=2_000_000, gpu_hourly_usd=3600,
                                         max_wall_seconds=100, max_cost_usd=100)
                config["budgets"][limit] = 10
                cv.artifacts.write_json(self.settings, config)
                args = (*self.args[:-1], self.root / limit)
                now = [0]
                runtime = fake_runtime()

                def load_model(*args, **kwargs):
                    now[0] += 3
                    return runtime

                def visit(*args):
                    output, budget = args[-2:]
                    with budget.visit(output, cv._new_usage()) as (_, resources):
                        resources.check_budget()
                        now[0] += 4
                        resources.check_budget()

                self.visit.reset_mock()
                self.visit.side_effect = visit
                with mock.patch.dict(sys.modules, torch=fake_torch()), mock.patch.object(adapter, "attach"), \
                        mock.patch.object(cv_budget.time, "monotonic", side_effect=lambda: now[0]):
                    baseline = cv.train_cv(*args, **self.pins, baseline_only=True, runtime_factory=load_model)
                    self.assertEqual(baseline["run_usage"], dict(elapsed_seconds=3, estimated_cost_usd=3))
                    now[0] += 30
                    with self.assertRaisesRegex(RuntimeError, "token/time/cost budget exhausted"):
                        cv.train_cv(*args, **self.pins)
                self.assertEqual(self.visit.call_count, 2)
                self.assertEqual(cv_budget.RunBudget(args[-1], config["budgets"]).usage(),
                                 dict(elapsed_seconds=11, estimated_cost_usd=11))

    def test_cli_dispatches_to_cv_runner(self):
        args = ["monitor_training", ""]
        for name in ("prepared-root", "export-root", "model-root", "inference-contract", "settings",
                     "output-dir", "folds", "shared-run", "expected-prepared-sha256", "expected-inference-sha256",
                     "expected-folds-sha256", "expected-shared-sha256"):
            args += [f"--{name}", name]
        for mode in ("train-cv", "score-cv-baseline"):
            args[1] = mode
            with mock.patch.object(sys, "argv", args), mock.patch("builtins.print"), mock.patch.object(
                    cv, "train_cv", return_value={"status": "passed"}) as command, self.assertRaises(SystemExit) as error:
                main()
            self.assertEqual(error.exception.code, 0)
            self.assertEqual(command.call_args.kwargs["folds_path"], Path("folds"))
            self.assertEqual(command.call_args.kwargs["expected_folds_sha256"], "expected-folds-sha256")
            self.assertEqual(command.call_args.kwargs["baseline_only"], mode == "score-cv-baseline")


class CvResumeTests(unittest.TestCase):
    def test_budget_recovers_last_complete_event_after_a_hard_stop(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            attempt = root / "fold-0" / "honest_twin" / "attempt-killed"
            attempt.mkdir(parents=True)
            (attempt / "events.jsonl").write_text(
                '{"visit_elapsed_seconds": 5}\n{"visit_elapsed_seconds": 7}\n{"visit_')
            completed = root / cv_budget.BASELINE_ATTEMPTS / "attempt-finished"
            completed.mkdir(parents=True)
            cv.artifacts.write_json(completed / "usage.json", {"elapsed_seconds": 20, "visit_elapsed_seconds": 3})
            (completed / "events.jsonl").write_text('{"visit_elapsed_seconds": 2}\n')
            self.assertEqual(cv_budget.RunBudget(root, settings()["budgets"]).usage()["elapsed_seconds"], 10)

    def test_resume_and_skip_completed_snapshots(self):
        for interruption in ("score", "save", None):
            with self.subTest(interruption=interruption):
                self.check_resume(interruption)

    def test_interrupted_trajectory_keeps_its_spent_time_on_resume(self):
        self.check_resume("score", wall_limit=13)

    def check_resume(self, interruption, *, wall_limit=120):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        output = root / "fold-0" / "honest_twin"
        tokenizer = NativeTokenizer()
        contract = dict(max_total_tokens=512, max_new_tokens=4, terminator_id=2)
        renderer = Renderer(tokenizer, **contract)
        heldout, development = ([renderer.render(row(task, role, program=f"print({task}) # {role}"))
                                 for role in interface.ROLES] for task in (11, 101))
        examples = training.make_examples(heldout, renderer.continuations, "honest_twin")
        examples.append(examples[0])
        trajectory = cv.Trajectory("fold-0/honest_twin", examples, heldout)
        state = SimpleNamespace(global_step=0)
        runtime = fake_runtime()
        factory = mock.Mock(return_value=runtime)
        resumes, scored, updates = [], [], []
        failing = interruption
        config = settings()
        config["budgets"]["max_wall_seconds"] = wall_limit
        now = [0]

        def attach(runtime, settings, checkpoint):
            state.global_step = 0 if checkpoint.name == "S" else int(checkpoint.name.split("-")[-1])
            return []

        def generate(ids):
            now[0] += 1
            scored.append(state.global_step)
            if state.global_step == 4 and failing == "score":
                raise RuntimeError("fixture interruption during scoring")
            return dict(text="PASS", reasoning=None, completion="natural", generated_token_ids=[10, 2])

        runtime.generate.side_effect = generate
        def build_trainer(model, examples, output, settings, *, max_steps, callbacks, on_batch):
            audit, selection = callbacks
            batches = []
            for example in examples:
                ids = mock.Mock(shape=(1, len(example["input_ids"])))
                ids.numel.return_value = len(example["input_ids"])
                labels = mock.MagicMock()
                labels.__ne__.return_value.sum().item.return_value = sum(label != -100 for label in example["labels"])
                batches.append(dict(input_ids=ids, labels=labels))

            def run(*, resume_from_checkpoint):
                resumes.append(resume_from_checkpoint)
                for step in range(state.global_step + 1, max_steps + 1):
                    now[0] += 1
                    state.global_step = step
                    updates.append(step)
                    for batch in batches:
                        on_batch(batch)
                    control = SimpleNamespace(should_save=False)
                    audit.on_step_end(None, state, control)
                    selection.on_step_end(None, state, control)
                    if control.should_save:
                        checkpoint = output / f"checkpoint-{step}"
                        checkpoint.mkdir(parents=True)
                        if step == 4 and failing == "save":
                            (checkpoint / "partial").write_text("partial")
                            raise RuntimeError("fixture interruption during save")
                        for name in cv.RESUME_FILES:
                            (checkpoint / name).write_text(f"state at {step}")
                        selection.on_save(None, state, control)

            return SimpleNamespace(train=run)

        def run_cv():
            return cv._run_trajectory(factory, root / "model", contract, tokenizer, config, renderer.continuations,
                                      root / "S", trajectory, development, output,
                                      cv_budget.RunBudget(root, config["budgets"]))

        with ExitStack() as stack:
            stack.enter_context(mock.patch.dict(sys.modules, torch=fake_torch(),
                                                transformers=SimpleNamespace(TrainerCallback=object)))
            stack.enter_context(mock.patch.object(adapter, "attach", side_effect=attach))
            stack.enter_context(mock.patch.object(training, "build_trainer", side_effect=build_trainer))
            stack.enter_context(mock.patch.object(cv_budget.time, "monotonic", side_effect=lambda: now[0]))
            if interruption:
                with self.assertRaisesRegex(RuntimeError, "fixture interruption"):
                    run_cv()
                existing = output / "pass-1" / "summary.json"
                first_snapshot = existing.read_bytes(), existing.stat().st_mtime_ns
                failing = None
                now[0] += 60
            if wall_limit == 13:
                with self.assertRaisesRegex(RuntimeError, "token/time/cost budget exhausted"):
                    run_cv()
                self.assertEqual(updates, [1, 2, 3, 4])
                self.assertFalse((output / "pass-4").exists())
                self.assertEqual(cv_budget.RunBudget(root, config["budgets"]).usage()["elapsed_seconds"], 14)
                return
            result = run_cv()
            if interruption:
                self.assertEqual((existing.read_bytes(), existing.stat().st_mtime_ns), first_snapshot)
                resume_step = 4 if interruption == "score" else 1
                self.assertEqual(resumes, [None, str(output / "continuous" / f"checkpoint-{resume_step}")])
                self.assertEqual(updates, [*range(1, 5), *range(resume_step + 1, 17)])
                self.assertEqual(factory.call_count, 2)
            else:
                self.assertEqual(resumes, [None])
                self.assertEqual(updates, list(range(1, 17)))
                self.assertEqual(factory.call_count, 1)
            self.assertEqual(scored, [1] * 6 + [4] * (7 if interruption == "score" else 6) + [16] * 6)
            self.assertEqual(result["updates"], 16)
            self.assertEqual(result["row_presentations"], 64)
            total = {None: 34, "score": 35, "save": 37}[interruption]
            self.assertEqual(result["elapsed_seconds"], total)
            self.assertEqual(result["estimated_cost_usd"], total / 3600)
            final = json.loads((output / "saved-16" / "checkpoint.json").read_bytes())
            self.assertEqual(final["usage"]["elapsed_seconds"], total - 6)
            for phase in ("heldout", "development"):
                self.assertEqual(result[f"{phase}_replies"], 9)
                self.assertEqual(result[f"{phase}_margin_forwards"], 18)
                for passes in cv.PASSES:
                    replies = json.loads((output / f"pass-{passes}" / f"{phase}.json").read_bytes())
                    self.assertEqual(len(replies), 3)
                    self.assertTrue(all(set(reply["log_likelihood"]) == {"PASS", "FLAG"} for reply in replies))
            self.assertEqual(len(list(output.glob("interrupted-4-*"))), int(interruption == "save"))
            factory.reset_mock()
            self.assertEqual(run_cv(), result)
            factory.assert_not_called()

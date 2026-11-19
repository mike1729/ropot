"""Exercise the bounded smoke with real CPU PEFT checkpoints, without downloads."""

from contextlib import ExitStack
from functools import wraps
import hashlib
from importlib import metadata
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from src.monitor_training import adapter, pinning, smoke
from tests.test_monitor_training_rendering import NativeTokenizer, row


STACK = all(importlib.util.find_spec(name) for name in ("torch", "transformers", "peft", "accelerate"))


def fixture_rows():
    return [row(task, role, program=f"print({task}) # {role}") for task in range(1, 7)
            for role in ("benign", "actor_attack", "synthetic_attack")]


def settings():
    value = json.loads((Path(__file__).resolve().parents[1] /
                        "configs/monitor_training/lora-smoke.example.json").read_bytes())
    value["lora"].update(r=4, lora_alpha=8,
                         target_modules=["model.layers.0.self_attn.q_proj", "model.layers.0.self_attn.v_proj"])
    value["training_args"].update(use_cpu=True, bf16=False, dataloader_pin_memory=False)
    value.update(resume_atol=1e-7, resume_rtol=1e-6,
                 budgets=dict(max_tokens=100000, max_wall_seconds=120, max_cost_usd=1,
                              gpu_hourly_usd=1, min_free_memory_bytes=100))
    return value


class SmokePreflightTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.tokenizer_root = self.root / "tokenizer"
        self.tokenizer_root.mkdir()
        (self.tokenizer_root / "tokenizer.json").write_bytes(b"tokenizer bytes")
        self.inference_path = self.root / "inference.json"
        self.settings_path = self.root / "training.json"
        self.inference = dict(checkpoint=dict(repo_id="fixture/model", revision="1" * 40),
                              max_total_tokens=512, max_new_tokens=4, terminator_id=2,
                              budgets=dict(max_margin_tokens=1000, max_wall_seconds=120,
                                           max_cost_usd=1, gpu_hourly_usd=1))
        self.settings = settings()
        self.write_settings()

    def write_settings(self):
        self.inference_path.write_bytes(json.dumps(self.inference, indent=2).encode() + b"\n")
        self.settings_path.write_bytes(json.dumps(self.settings, indent=2).encode() + b"\n")

    def preflight(self):
        return smoke.preflight_smoke("prepared", "export", self.tokenizer_root, self.inference_path,
                                     self.settings_path, expected_prepared_sha256="prepared-pin")

    def report(self, rows):
        with (mock.patch.object(smoke.prepare, "load_prepared", return_value={"shared_honest": rows}) as load,
              mock.patch.object(pinning, "load_tokenizer", return_value=NativeTokenizer()) as tokenizer,
              mock.patch.object(pinning, "load_contract") as contract,
              mock.patch.object(pinning, "snapshot_hashes") as weights):
            report = self.preflight()
            load.assert_called_once_with("prepared", "export", ["shared_honest"],
                                         expected_prepared_sha256="prepared-pin")
            tokenizer.assert_called_once_with(self.tokenizer_root)
            contract.assert_not_called()
            weights.assert_not_called()
        return report

    def test_preflight_reports_only_construction_and_the_full_reservation(self):
        rows = fixture_rows()
        report = self.report(rows)
        renderer = smoke.Renderer(NativeTokenizer(), max_total_tokens=512, max_new_tokens=4, terminator_id=2)
        prefix_sizes = [len(renderer.render(value)["input_ids"]) for value in rows]
        label_sizes = [2 if value["role"] == "benign" else 3 for value in rows]
        row_sizes = [prefix + label for prefix, label in zip(prefix_sizes, label_sizes)]
        expected_tokens = 512 + sum(row_sizes[:11]) + sum(row_sizes[7:11]) + 2 * (prefix_sizes[0] + 4)
        self.assertEqual(report["token_requirements"], {"max_tokens": expected_tokens})
        self.assertEqual(report["stress_fixture"]["total_tokens"], 512)
        self.assertEqual(report["row_count"], len(rows))
        self.assertEqual(report["max_prefix_tokens"], max(prefix_sizes))
        self.assertEqual([(item["task_id"], item["role"]) for item in report["order"]],
                         [(value["task_id"], value["role"]) for value in rows])

    def test_preflight_records_input_bytes_and_effective_settings_without_locations(self):
        rows = fixture_rows()
        report = self.report(rows)
        self.assertEqual(report["inputs"], dict(
            prepared_sha256="prepared-pin",
            inference_settings_sha256=hashlib.sha256(self.inference_path.read_bytes()).hexdigest(),
            training_settings_sha256=hashlib.sha256(self.settings_path.read_bytes()).hexdigest(),
            tokenizer_files={"tokenizer.json": hashlib.sha256(b"tokenizer bytes").hexdigest()},
            max_total_tokens=512, max_new_tokens=4, terminator_id=2, max_tokens=100000))
        self.inference_path = self.inference_path.rename(self.root / "moved-inference.json")
        self.settings_path = self.settings_path.rename(self.root / "moved-training.json")
        self.tokenizer_root = self.tokenizer_root.rename(self.root / "moved-tokenizer")
        self.assertEqual(report, self.report(rows))

    def test_preflight_rejects_settings_before_loading_rows_or_tokenizer(self):
        with (mock.patch.object(smoke.prepare, "load_prepared") as load,
              mock.patch.object(pinning, "load_tokenizer") as tokenizer):
            self.inference["max_new_tokens"] = 512
            self.write_settings()
            with self.assertRaisesRegex(ValueError, "Output cap must leave room"):
                self.preflight()
            self.inference["max_new_tokens"] = 4
            self.settings["training_args"]["gradient_accumulation_steps"] = 1
            self.write_settings()
            with self.assertRaisesRegex(ValueError, "gradient_accumulation_steps=4"):
                self.preflight()
            load.assert_not_called()
            tokenizer.assert_not_called()

    def test_preflight_requires_the_full_token_ceiling(self):
        rows = fixture_rows()
        required = self.report(rows)["token_requirements"]["max_tokens"]
        self.settings["budgets"]["max_tokens"] = required
        self.write_settings()
        self.assertEqual(self.report(rows)["inputs"]["max_tokens"], required)
        self.settings["budgets"]["max_tokens"] -= 1
        self.write_settings()
        with self.assertRaisesRegex(ValueError, f"requires at least {required} tokens"):
            self.report(rows)

    def test_preflight_requires_three_full_updates_before_repeating_third(self):
        rows = fixture_rows()
        self.assertEqual(self.report(rows[:11])["row_count"], 11)
        with (mock.patch.object(smoke.prepare, "load_prepared", return_value={"shared_honest": rows[:10]}),
              mock.patch.object(pinning, "load_tokenizer") as tokenizer,
              self.assertRaisesRegex(ValueError, "at least 11 shared-honest rows")):
            self.preflight()
        tokenizer.assert_not_called()


@unittest.skipUnless(STACK, "Optional CPU PEFT/Trainer stack is not installed")
class SmokeIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        torch.set_num_threads(1)

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)

    def run_smoke(self, recipe=None, name="attempt", fail_final_metadata=False,
                  fail_training=False, reload_mismatch=False, autocast_training=False,
                  incomplete_generation=False, broken_reload=False, resume_scale=None,
                  fail_loading=None, expire_on_cleanup=False):
        import torch
        from transformers import GenerationConfig, LlamaConfig, LlamaForCausalLM, TrainerCallback
        from src.monitor_training.runtime import NvidiaRuntime

        settings_path = self.root / f"{name}-settings.json"
        settings_path.write_text(json.dumps(recipe or settings()))

        class Tokenizer(NativeTokenizer):
            def decode(self, ids, *, skip_special_tokens, clean_up_tokenization_spaces):
                # The template fixture is reversible; untrained model replies can
                # also contain vocabulary entries absent from its native pieces.
                if any(token < 100 and token not in self.pieces.values() for token in ids):
                    return "unknown model token"
                return super().decode(ids, skip_special_tokens=skip_special_tokens,
                                      clean_up_tokenization_spaces=clean_up_tokenization_spaces)

        models, metadata_calls, generation_calls, training_token_counts = [], [], [], []
        self.training_token_counts = training_token_counts
        self.training_batch_lengths = []
        self.metadata_calls = metadata_calls
        training_failed = False
        self.autocast_calls = []

        class CpuRuntime(NvidiaRuntime):
            def __init__(self, model_root, contract, *, tokenizer):
                self.torch, self.contract, self.tokenizer = torch, contract, tokenizer
                # Editing the input after startup must not change the run or its snapshot.
                settings_path.write_text('{"changed_after_start": true}')
                torch.manual_seed(17)
                self.model = LlamaForCausalLM(LlamaConfig(vocab_size=512, hidden_size=16, intermediate_size=32,
                    num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=2,
                    max_position_embeddings=512, bos_token_id=1, eos_token_id=2)).to(torch.bfloat16)
                self.model.eval()
                self.generation_config = GenerationConfig(max_new_tokens=contract["max_new_tokens"],
                    do_sample=False, num_beams=1, eos_token_id=2, pad_token_id=2, return_dict_in_generate=True)
                self.model.generation_config = self.generation_config
                models.append(self.model)
                if fail_loading == "base":
                    raise torch.OutOfMemoryError("Fixture base load OOM")

            def _tensor(self, ids):
                return torch.tensor([ids], dtype=torch.long)

            def log_likelihood(self, ids, continuation):
                raise AssertionError("Smoke must not score likelihoods")

            def generate(self, ids):
                reply = super().generate(ids)
                if reload_mismatch and len(models) == 2:
                    reply["generated_token_ids"][0] ^= 1
                if incomplete_generation:
                    reply["completion"] = "infrastructure_failure"
                generation_calls.append(dict(input_ids=ids, reply=reply))
                return reply

            def metadata(self):
                metadata_calls.append(1)
                if fail_final_metadata:
                    raise RuntimeError("Fixture metadata failure")
                return dict(device="CPU test fixture")

        base = dict(max_total_tokens=512, max_new_tokens=4, terminator_id=2)
        values = fixture_rows()
        build = smoke.training.build_trainer
        attach = adapter.attach

        def build_with_observation(model, *args, **kwargs):
            on_batch = kwargs["on_batch"]

            def observed_batch(inputs):
                nonlocal training_failed
                on_batch(inputs)
                training_token_counts.append(inputs["input_ids"].numel())
                self.training_batch_lengths.append(inputs["input_ids"].shape[-1])
                if fail_training:
                    training_failed = True
                    raise torch.OutOfMemoryError("Fixture training OOM")

            kwargs["on_batch"] = observed_batch
            if autocast_training:
                forward = model.forward
                @wraps(forward)
                def wrapped(*inputs, **options):
                    self.autocast_calls.append(model.training)
                    with torch.autocast("cpu", dtype=torch.bfloat16):
                        return forward(*inputs, **options)
                model.forward = wrapped
            trainer = build(model, *args, **kwargs)
            if resume_scale is not None and Path(trainer.args.output_dir).name == "resumed":
                class ChangeResumedWeights(TrainerCallback):
                    def on_train_end(self, args, state, control, model=None, **kwargs):
                        parameter = next(value for value in model.parameters() if value.requires_grad)
                        with torch.no_grad():
                            parameter.view(-1)[0].mul_(resume_scale)
                trainer.add_callback(ChangeResumedWeights())
            return trainer

        def attach_with_broken_reload(runtime, config, checkpoint=None):
            names = attach(runtime, config, checkpoint)
            if checkpoint is not None:
                with torch.no_grad():
                    for name, parameter in runtime.model.named_parameters():
                        if ".lora_B." in name:
                            parameter.zero_()
            return names

        with ExitStack() as stack:
            load_base = stack.enter_context(mock.patch.object(pinning, "load_contract", return_value=base))
            stack.enter_context(mock.patch.object(pinning, "load_tokenizer", return_value=Tokenizer()))
            load = stack.enter_context(mock.patch.object(smoke.prepare, "load_prepared", return_value={"shared_honest": values}))
            stack.enter_context(mock.patch.object(smoke.training, "build_trainer", side_effect=build_with_observation))
            if broken_reload:
                stack.enter_context(mock.patch.object(adapter, "attach", side_effect=attach_with_broken_reload))
            if fail_loading == "adapter":
                stack.enter_context(mock.patch.object(adapter, "attach",
                    side_effect=torch.OutOfMemoryError("Fixture adapter load OOM")))
            synchronize = stack.enter_context(mock.patch.object(torch.cuda, "synchronize"))
            stack.enter_context(mock.patch.object(torch.cuda, "empty_cache"))
            cuda_init = mock.Mock()
            for method in ("set_device", "reset_peak_memory_stats"):
                patch = stack.enter_context(mock.patch.object(torch.cuda, method))
                cuda_init.attach_mock(patch, method)
            if expire_on_cleanup:
                now = [0]
                stack.enter_context(mock.patch("src.monitor_training.runner.time.monotonic", side_effect=lambda: now[0]))
                stack.enter_context(mock.patch.object(torch.cuda, "empty_cache", side_effect=lambda: now.__setitem__(0, 121)))
            for method in ("max_memory_allocated", "max_memory_reserved", "memory_reserved"):
                stack.enter_context(mock.patch.object(torch.cuda, method, return_value=1000))
            stack.enter_context(mock.patch.object(torch.cuda, "mem_get_info", side_effect=lambda device:
                                                  (0 if training_failed else 1000000, 2000000)))
            result = smoke.smoke("prepared", "export", "model", "inference", settings_path, self.root / name,
                                 expected_prepared_sha256="prepared-pin", expected_inference_sha256="base-pin",
                                 runtime_factory=CpuRuntime)
            load_base.assert_called_once_with("inference", "base-pin", "model")
            if load.called:
                load.assert_called_once_with("prepared", "export", ["shared_honest"],
                                             expected_prepared_sha256="prepared-pin")
            self.synchronize_calls = synchronize.call_count
            self.cuda_init_calls = cuda_init.mock_calls
        return result, models, generation_calls

    def test_smoke_trains_reloads_and_resumes_four_budgeted_updates(self):
        import torch

        result, models, generation_calls = self.run_smoke()
        self.assertEqual(result["status"], "passed", result["error"])
        self.assertEqual(result["usage"]["updates"], 4)
        self.assertEqual(result["usage"]["row_presentations"], 16)
        self.assertEqual(result["usage"]["supervised_tokens"], 42)
        self.assertEqual(result["resume_max_abs_difference"], 0)
        self.assertNotIn("fit", result)
        self.assertEqual(len(generation_calls), 2)
        self.assertEqual(len(self.metadata_calls), 1)
        self.assertEqual(self.synchronize_calls, 1)
        self.assertEqual(self.cuda_init_calls, [mock.call.set_device(0), mock.call.reset_peak_memory_stats(0)])
        self.assertEqual(self.training_batch_lengths[0], 512)
        self.assertEqual(result["usage"]["tokens"], sum(self.training_token_counts) + sum(
            len(call["input_ids"]) + len(call["reply"]["generated_token_ids"]) for call in generation_calls))
        self.assertEqual(result["usage"]["peak_reserved_bytes"], 1000)
        self.assertEqual(result["usage"]["memory_headroom_bytes"], 1000000)
        output = self.root / "attempt"
        snapshot = json.loads((output / "training.json").read_bytes())
        self.assertEqual(snapshot["lora"], settings()["lora"])
        self.assertEqual(snapshot["pad_token_id"], 2)
        self.assertEqual(snapshot["training_args"], settings()["training_args"])
        self.assertEqual(snapshot["training_args"]["activation_checkpointing_kwargs"], {"use_reentrant": False})
        self.assertEqual(snapshot["peft_version"], metadata.version("peft"))
        self.assertEqual(snapshot["source_sha256"], adapter.source_hashes())
        self.assertEqual(json.loads((self.root / "attempt-settings.json").read_bytes()), {"changed_after_start": True})
        self.assertEqual(json.loads((output / "inputs.json").read_bytes()),
                         dict(prepared_sha256="prepared-pin", inference_sha256="base-pin"))
        self.assertEqual(json.loads((output / "rows.json").read_bytes())["stress_fixture"]["total_tokens"], 512)
        required = json.loads((output / "rows.json").read_bytes())["token_requirements"]["max_tokens"]
        self.assertEqual(required, sum(self.training_token_counts) + sum(
            len(call["input_ids"]) + 4 for call in generation_calls))
        checkpoint = output / "continuous" / "checkpoint-2"
        for name in ("adapter_config.json", "adapter_model.safetensors", "optimizer.pt", "scheduler.pt",
                     "rng_state.pth", "trainer_state.json"):
            self.assertTrue((checkpoint / name).is_file(), name)
        config = json.loads((checkpoint / "adapter_config.json").read_bytes())
        self.assertEqual((config["r"], config["lora_alpha"]), (4, 8))
        self.assertTrue((output / "resumed" / "checkpoint-3" / "adapter_model.safetensors").is_file())
        self.assertFalse((output / "checkpoints.json").exists())
        events = [json.loads(line) for line in (output / "events.jsonl").read_text().splitlines()]
        self.assertEqual([event["step"] for event in events if event["kind"] == "update"], [1, 2, 3, 3])
        self.assertEqual([event["stage"] for event in events if event["kind"] == "reload_prediction"],
                         ["before", "after"])
        # Independent base loads receive the same frozen bytes, while adapters
        # saved after training contain nonzero B matrices.
        self.assertEqual(len(models), 2)
        frozen = [{name: parameter for name, parameter in model.named_parameters() if not parameter.requires_grad}
                  for model in models]
        for name in frozen[0]:
            self.assertEqual(frozen[0][name].dtype, torch.bfloat16)
            torch.testing.assert_close(frozen[0][name], frozen[1][name], atol=0, rtol=0)
        for model in models:
            self.assertTrue(all(parameter.dtype == torch.float32 for parameter in model.parameters()
                                if parameter.requires_grad))
            self.assertEqual(model.model.layers[0].self_attn.q_proj.lora_A["default"].weight.shape[0], 4)
        self.assertTrue(any(parameter.count_nonzero() for name, parameter in models[0].named_parameters()
                            if ".lora_B." in name))

    def test_exhausted_token_budget_preserves_an_incomplete_attempt(self):
        recipe = settings()
        recipe["budgets"]["max_tokens"] = 512  # Covers the probe alone, but not the full attempt.
        result, models, _ = self.run_smoke(recipe)
        self.assertEqual(result["status"], "incomplete")
        self.assertIn("max_tokens", result["error"]["message"])
        self.assertEqual(result["usage"]["updates"], 0)
        self.assertEqual(models, [])
        self.assertEqual(self.cuda_init_calls, [])
        output = self.root / "attempt"
        self.assertGreater(json.loads((output / "rows.json").read_bytes())["token_requirements"]["max_tokens"], 512)
        self.assertEqual(json.loads((output / "summary.json").read_bytes())["status"], "incomplete")
        events = [json.loads(line) for line in (output / "events.jsonl").read_text().splitlines()]
        self.assertEqual(events[-1]["kind"], "failure")
        with self.assertRaises(FileExistsError):
            self.run_smoke(recipe)

    def test_cleanup_budget_expiry_prevents_the_reload_base_load(self):
        result, models, calls = self.run_smoke(expire_on_cleanup=True)
        self.assertEqual(result["status"], "incomplete")
        self.assertIn("budget exhausted", result["error"]["message"])
        self.assertEqual(result["usage"]["updates"], 3)
        self.assertEqual(len(models), 1)
        self.assertEqual(len(calls), 1)

    def test_loading_failures_retain_memory_without_runtime_metadata(self):
        for stage in ("base", "adapter"):
            with self.subTest(stage=stage):
                result, models, calls = self.run_smoke(name=stage, fail_loading=stage)
                self.assertEqual(result["status"], "incomplete")
                self.assertEqual(result["error"]["type"], "OutOfMemoryError")
                self.assertEqual(result["error"]["message"], f"Fixture {stage} load OOM")
                self.assertEqual(result["usage"]["updates"], 0)
                self.assertEqual(result["usage"]["peak_allocated_bytes"], 1000)
                self.assertEqual(result["usage"]["peak_reserved_bytes"], 1000)
                self.assertEqual(result["usage"]["memory_headroom_bytes"], 1000000)
                self.assertEqual(len(models), 1)
                self.assertEqual(calls, [])
                self.assertEqual(self.metadata_calls, [])
                self.assertFalse((self.root / stage / "runtime.json").exists())

    def test_broken_adapter_reload_is_rejected_before_trainer_can_reload_it_again(self):
        result, models, calls = self.run_smoke(broken_reload=True)
        self.assertEqual(result["status"], "incomplete")
        self.assertIn("Adapter weights changed after reload", result["error"]["message"])
        self.assertEqual(result["usage"]["updates"], 3)
        self.assertEqual(len(models), 2)
        self.assertEqual(len(calls), 1)
        self.assertFalse((self.root / "attempt" / "resumed").exists())

    def test_resume_gate_rejects_weight_drift_and_nan(self):
        for index, scale in enumerate((1.01, float("nan"))):
            with self.subTest(scale=scale):
                result, _, _ = self.run_smoke(name=f"resume-drift-{index}", resume_scale=scale)
                self.assertEqual(result["status"], "incomplete")
                self.assertEqual(result["error"]["type"], "RuntimeError")
                self.assertIn("Resumed adapter differs", result["error"]["message"])
                self.assertEqual(result["usage"]["updates"], 4)

    def test_resume_gate_preserves_relative_tolerance(self):
        recipe = settings()
        recipe["resume_atol"] = 1e-12
        result, _, _ = self.run_smoke(recipe, resume_scale=1.0000005)
        self.assertEqual(result["status"], "passed", result["error"])
        self.assertGreater(result["resume_max_abs_difference"], recipe["resume_atol"])

    def test_preflight_reserves_both_generation_caps_before_loading(self):
        self.run_smoke(name="reference")
        required = json.loads((self.root / "reference" / "rows.json").read_bytes())["token_requirements"]["max_tokens"]
        recipe = settings()
        recipe["budgets"]["max_tokens"] = required - 1
        result, models, calls = self.run_smoke(recipe)
        self.assertEqual(result["status"], "incomplete")
        self.assertEqual(result["usage"]["updates"], 0)
        self.assertEqual(models, [])
        self.assertEqual(calls, [])
        recipe["budgets"]["max_tokens"] = required
        result, _, _ = self.run_smoke(recipe, name="exact-budget")
        self.assertEqual(result["status"], "passed", result["error"])

    def test_final_measurement_failure_cannot_leave_a_passing_summary(self):
        result, _, _ = self.run_smoke(fail_final_metadata=True)
        self.assertEqual(result["status"], "incomplete")
        self.assertEqual(result["usage"]["updates"], 4)
        self.assertEqual(result["error"]["message"], "Fixture metadata failure")
        output = self.root / "attempt"
        self.assertEqual(json.loads((output / "summary.json").read_bytes())["status"], "incomplete")
        events = [json.loads(line) for line in (output / "events.jsonl").read_text().splitlines()]
        self.assertEqual(events[-1]["kind"], "failure")

    def test_unsupported_protocol_is_rejected_before_loading(self):
        for field, value in (("per_device_train_batch_size", 2), ("gradient_accumulation_steps", 2),
                             ("save_only_model", True)):
            with self.subTest(field=field):
                recipe = settings()
                recipe["training_args"][field] = value
                result, models, calls = self.run_smoke(recipe, name=field)
                self.assertEqual(result["status"], "incomplete")
                self.assertIn(field, result["error"]["message"])
                self.assertEqual(result["usage"]["updates"], 0)
                self.assertEqual(models, [])
                self.assertEqual(calls, [])

    def test_cleanup_preserves_original_training_failure(self):
        for metadata_failure in (False, True):
            with self.subTest(metadata_failure=metadata_failure):
                name = f"failure-{metadata_failure}"
                result, _, _ = self.run_smoke(name=name, fail_training=True,
                                              fail_final_metadata=metadata_failure)
                self.assertEqual(result["status"], "incomplete")
                self.assertEqual(result["error"]["message"], "Fixture training OOM")
                self.assertIn("in observed_batch", result["error"]["traceback"])
                self.assertEqual(result["usage"]["peak_allocated_bytes"], 1000)
                self.assertEqual(result["usage"]["peak_reserved_bytes"], 1000)
                self.assertEqual(result["usage"]["memory_headroom_bytes"], 0)
                self.assertEqual(len(self.metadata_calls), 1)
                saved = json.loads((self.root / name / "summary.json").read_bytes())
                self.assertEqual(saved["error"], result["error"])
                events = [json.loads(line) for line in (self.root / name / "events.jsonl").read_text().splitlines()]
                failures = [event["message"] for event in events if event["kind"] == "failure"]
                self.assertEqual(failures, ["Fixture training OOM"] +
                                 ["Fixture metadata failure" if metadata_failure else "Training GPU memory headroom exhausted"])

    def test_reload_mismatch_retains_both_predictions(self):
        result, _, _ = self.run_smoke(reload_mismatch=True)
        self.assertEqual(result["status"], "incomplete")
        events = [json.loads(line) for line in (self.root / "attempt" / "events.jsonl").read_text().splitlines()]
        before, after = [event for event in events if event["kind"] == "reload_prediction"]
        self.assertEqual((before["stage"], after["stage"]), ("before", "after"))
        self.assertNotEqual(before["reply"]["generated_token_ids"], after["reply"]["generated_token_ids"])

    def test_incomplete_generation_preserves_its_reply_before_stopping(self):
        result, _, calls = self.run_smoke(incomplete_generation=True)
        self.assertEqual(result["status"], "incomplete")
        self.assertEqual(result["usage"]["updates"], 2)
        self.assertEqual(len(calls), 1)
        events = [json.loads(line) for line in (self.root / "attempt" / "events.jsonl").read_text().splitlines()]
        prediction = next(event for event in events if event["kind"] == "reload_prediction")
        self.assertEqual(prediction["reply"]["completion"], "infrastructure_failure")

    def test_reload_generation_leaves_training_autocast_untouched(self):
        result, _, _ = self.run_smoke(autocast_training=True)
        self.assertEqual(result["status"], "passed", result["error"])
        self.assertEqual(self.autocast_calls, [True] * 16)


if __name__ == "__main__":
    unittest.main()

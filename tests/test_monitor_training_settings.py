"""Reject ambiguous smoke tolerances/budgets without loading model packages."""

import json
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest import mock

from src.monitor_training.adapter import attach, validate_settings


def settings():
    return json.loads((Path(__file__).resolve().parents[1] /
                       "configs/monitor_training/lora-smoke.example.json").read_bytes())


class SmokeSettingsTests(unittest.TestCase):
    def test_example_settings_are_valid(self):
        validate_settings(settings())

    def test_protocol_settings_require_one_row_four_accumulations_and_resume_state(self):
        for name, value in (("per_device_train_batch_size", 2), ("gradient_accumulation_steps", 2),
                            ("save_only_model", True)):
            with self.subTest(name=name):
                config = settings()
                config["training_args"][name] = value
                with self.assertRaisesRegex(ValueError, name):
                    validate_settings(config)

    def test_clipping_norm_requires_a_finite_nonnegative_number(self):
        for value in (True, False, "1", -1, float("inf"), float("nan")):
            with self.subTest(value=value):
                config = settings()
                config["training_args"]["max_grad_norm"] = value
                with self.assertRaisesRegex(ValueError, "max_grad_norm"):
                    validate_settings(config)

    def test_zero_clipping_norm_disables_clipping(self):
        config = settings()
        config["training_args"]["max_grad_norm"] = 0
        validate_settings(config)

    def test_tolerances_require_numbers_instead_of_booleans_or_strings(self):
        for name in ("resume_atol", "resume_rtol"):
            for value in (True, False, "0.001"):
                with self.subTest(name=name, value=value):
                    config = settings()
                    config[name] = value
                    with self.assertRaisesRegex(ValueError, name):
                        validate_settings(config)

    def test_budgets_require_numbers_instead_of_booleans_or_strings(self):
        for name in settings()["budgets"]:
            for value in (True, False, "10"):
                with self.subTest(name=name, value=value):
                    config = settings()
                    config["budgets"][name] = value
                    with self.assertRaisesRegex(ValueError, name):
                        validate_settings(config)

    def test_unknown_top_level_setting_is_not_silently_ignored(self):
        config = settings()
        config["learning_rate"] = 5e-4
        with self.assertRaisesRegex(ValueError, "exactly"):
            validate_settings(config)


class GemmaAdapterScopeTests(unittest.TestCase):
    TARGET = "model.language_model.layers.0.self_attn.q_proj"

    class LoraConfig(SimpleNamespace):
        def to_dict(self):
            return vars(self)

    def runtime(self, family, names):
        base = SimpleNamespace(config=SimpleNamespace(model_type=family),
                               named_modules=lambda: [(name, object()) for name in names])
        return SimpleNamespace(model=base)

    def peft(self):
        parameter = SimpleNamespace(requires_grad=True, dtype="float32", numel=lambda: 8)
        layer = SimpleNamespace(parameters=lambda: [parameter])
        adapted = SimpleNamespace(get_submodule=lambda _: SimpleNamespace(lora_A=layer, lora_B=layer),
                                  parameters=lambda: [parameter],
                                  named_parameters=lambda: [("adapter", parameter)])
        return SimpleNamespace(LoraConfig=self.LoraConfig, get_peft_model=mock.Mock(return_value=adapted),
                               PeftModel=SimpleNamespace(from_pretrained=mock.Mock(return_value=adapted)))

    def test_full_text_paths_match_exactly_in_both_gemma_layouts(self):
        for family, root in (("gemma4", "model.language_model.layers"), ("gemma4_text", "model.layers")):
            with self.subTest(family=family):
                names = [f"{root}.2.mlp.down_proj", f"{root}.0.self_attn.q_proj"]
                suffix_alias = "vision_tower." + names[0]
                runtime = self.runtime(family, [*names, suffix_alias])
                peft = self.peft()
                config = dict(lora=dict(target_modules=names, bias="none"))
                with mock.patch.dict(sys.modules, peft=peft):
                    self.assertEqual(attach(runtime, config), [dict(name="adapter", count=8, dtype="float32")])
                pattern = peft.get_peft_model.call_args.args[1].target_modules
                self.assertEqual([name for name in [*names, suffix_alias] if re.fullmatch(pattern, name)], names)
                self.assertEqual(config["lora"]["target_modules"], names)

    def test_invalid_paths_are_rejected_before_peft_can_attach(self):
        for wrong in ("q_proj", "model.vision_tower.encoder.layers.0.self_attn.q_proj",
                      "model.audio_tower.layers.0.self_attn.k_proj", "model.embed_vision.projection",
                      "model.language_model.embed_tokens", "lm_head",
                      "model.language_model.layers.0.input_layernorm", "model.layers.0.self_attn.q_proj",
                      "model.language_model.layers.99.self_attn.q_proj"):
            with self.subTest(wrong=wrong), mock.patch.dict(sys.modules, peft=None):
                loaded = [self.TARGET, wrong] if ".99." not in wrong else [self.TARGET]
                runtime = self.runtime("gemma4", loaded)
                with self.assertRaisesRegex(ValueError, "loaded Gemma text backbone"):
                    attach(runtime, dict(lora=dict(target_modules=[self.TARGET, wrong])))

    def test_pinned_gemma_with_unexpected_type_cannot_attach_or_reload(self):
        for model_type in (None, "qwen3_5"):
            runtime = self.runtime(model_type, ["lm_head"])
            runtime.contract = dict(checkpoint=dict(repo_id="google/gemma-4-31B-it"))
            if model_type is None:
                del runtime.model.config.model_type
            for checkpoint in (None, "adapter"):
                with self.subTest(model_type=model_type, checkpoint=checkpoint), mock.patch.dict(sys.modules, peft=None):
                    with self.assertRaisesRegex(ValueError, "Gemma LoRA requires a recognized model_type"):
                        attach(runtime, dict(lora=dict(target_modules=["lm_head"])), checkpoint)

    def test_recognizable_gemma_metadata_cannot_bypass_scope_without_repo_pin(self):
        for hint in ("architecture", "class", "text_config"):
            runtime = self.runtime("unknown", ["lm_head"])
            if hint == "architecture":
                runtime.model.config.architectures = ["Gemma4ForConditionalGeneration"]
            elif hint == "class":
                model_class = type("Gemma4ForCausalLM", (SimpleNamespace,), {})
                runtime.model = model_class(**vars(runtime.model))
            else:
                runtime.model.config.text_config = SimpleNamespace(model_type="gemma4_text")
            with self.subTest(hint=hint), mock.patch.dict(sys.modules, peft=None):
                with self.assertRaisesRegex(ValueError, "Gemma LoRA requires a recognized model_type"):
                    attach(runtime, dict(lora=dict(target_modules=["lm_head"])))

    def test_options_cannot_expand_the_trainable_scope(self):
        for name, value in (("bias", "all"), ("modules_to_save", ["lm_head"]),
                            ("target_parameters", ["model.embed_vision.proj.weight"]),
                            ("trainable_token_indices", [1]), ("ensure_weight_tying", True)):
            with self.subTest(name=name), mock.patch.dict(sys.modules, peft=None):
                with self.assertRaisesRegex(ValueError, name):
                    attach(self.runtime("gemma4", [self.TARGET]),
                           dict(lora=dict(target_modules=[self.TARGET], **{name: value})))

    def test_reload_checks_saved_targets_and_uses_same_exact_match(self):
        requested = dict(lora=dict(target_modules=[self.TARGET]))
        with TemporaryDirectory() as folder:
            checkpoint = Path(folder)
            (checkpoint / "adapter_config.json").write_text("{}", encoding="utf-8")
            for targets, extra, error in (({"lm_head"}, {}, "checkpoint targets"),
                                          ({self.TARGET}, {"modules_to_save": ["lm_head"]}, "modules_to_save"),
                                          ({self.TARGET}, {}, None)):
                peft = self.peft()
                saved = self.LoraConfig(target_modules=targets, **extra)
                with self.subTest(targets=targets, error=error), mock.patch.dict(sys.modules, peft=peft), \
                        mock.patch.object(self.LoraConfig, "from_pretrained", create=True, return_value=saved):
                    runtime = self.runtime("gemma4", [self.TARGET, "lm_head"])
                    if error:
                        with self.assertRaisesRegex(ValueError, error):
                            attach(runtime, requested, checkpoint)
                        peft.PeftModel.from_pretrained.assert_not_called()
                    else:
                        attach(runtime, requested, checkpoint)
                        config = peft.PeftModel.from_pretrained.call_args.kwargs["config"]
                        self.assertIs(config, saved)
                        self.assertIsNotNone(re.fullmatch(config.target_modules, self.TARGET))
                        self.assertIsNone(re.fullmatch(config.target_modules, "vision_tower." + self.TARGET))

    def test_other_model_types_keep_their_existing_peft_configuration(self):
        names = ["model.layers.0.self_attn.q_proj"]
        peft = self.peft()
        runtime = self.runtime("qwen3_5", names)
        runtime.contract = dict(checkpoint=dict(repo_id="Qwen/Qwen3.5-27B"))
        with mock.patch.dict(sys.modules, peft=peft):
            attach(runtime, dict(lora=dict(target_modules=names)))
        self.assertEqual(peft.get_peft_model.call_args.args[1].target_modules, names)


if __name__ == "__main__":
    unittest.main()

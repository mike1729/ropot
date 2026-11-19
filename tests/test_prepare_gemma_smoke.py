"""Offline fixtures for Gemma smoke settings derived from upstream metadata."""

from copy import deepcopy
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from scripts.prepare_gemma_smoke import prepare_settings, text_projection_targets


REPO = Path(__file__).resolve().parents[1]
EXAMPLE = REPO / "configs" / "monitor_training" / "lora-smoke.example.json"


class PrepareGemmaSmokeTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.model = self.root / "model"
        self.model.mkdir()
        self.settings = json.loads(EXAMPLE.read_bytes())
        self.settings["budgets"]["max_cost_usd"] = 2.5
        self.draft = self.root / "draft.json"
        self.output = self.root / "settings.json"
        self.draft.write_text(json.dumps(self.settings))

    def snapshot(self, *, standalone=False, shared_layers=0):
        text = dict(model_type="gemma4_text", num_hidden_layers=3, attention_k_eq_v=True,
                    layer_types=["sliding_attention", "full_attention", "full_attention"],
                    num_kv_shared_layers=shared_layers)
        config = text if standalone else dict(model_type="gemma4", text_config=text)
        root = "model.layers" if standalone else "model.language_model.layers"
        self.expected = [
            f"{root}.{layer}.{path}"
            for layer, projections in enumerate(("qkvo", "qko", "qo" if shared_layers else "qko"))
            for path in [*(f"self_attn.{proj}_proj" for proj in projections),
                         "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"]
        ]
        keys = [f"{path}.weight" for path in self.expected]
        keys += ["model.vision_tower.layers.0.self_attn.q_proj.weight",
                 "model.audio_tower.layers.0.self_attn.k_proj.weight",
                 f"{root}.0.input_layernorm.weight", "lm_head.weight"]
        weight_map = dict.fromkeys(keys, "model-00001-of-00001.safetensors")
        self.write_snapshot(config, weight_map)
        return config, weight_map

    def write_snapshot(self, config, weight_map):
        (self.model / "config.json").write_text(json.dumps(config))
        (self.model / "model.safetensors.index.json").write_text(json.dumps(dict(weight_map=weight_map)))

    def test_cli_fills_exact_text_projections_and_preserves_the_reviewed_draft(self):
        self.snapshot()
        run = subprocess.run([sys.executable, "-B", "-m", "scripts.prepare_gemma_smoke",
                              "--model-root", str(self.model), "--draft-settings", str(self.draft),
                              "--output", str(self.output)], cwd=REPO, capture_output=True, text=True, check=True)
        output = self.output.read_bytes()
        self.assertEqual(run.stdout.strip(), hashlib.sha256(output).hexdigest())
        expected = deepcopy(self.settings)
        expected["lora"]["target_modules"] = self.expected
        self.assertEqual(json.loads(output), expected)
        self.assertEqual(json.loads(self.draft.read_bytes()), self.settings)

    def test_standalone_text_model_with_shared_cache_excludes_reused_key_and_value(self):
        self.snapshot(standalone=True, shared_layers=1)
        self.assertEqual(text_projection_targets(self.model), self.expected)
        self.assertNotIn("model.layers.2.self_attn.k_proj", self.expected)
        self.assertIn("model.layers.2.self_attn.o_proj", self.expected)

    def test_config_and_index_must_agree_on_required_and_omitted_weights(self):
        config, original = self.snapshot()
        for key, error in ((self.expected[0] + ".weight", "missing"),
                           ("model.language_model.layers.1.self_attn.v_proj.weight", "unexpected"),
                           ("model.language_model.layers.3.self_attn.q_proj.weight", "unexpected")):
            with self.subTest(key=key):
                weight_map = dict(original)
                if key in weight_map:
                    del weight_map[key]
                else:
                    weight_map[key] = next(iter(weight_map.values()))
                self.write_snapshot(config, weight_map)
                with self.assertRaisesRegex(ValueError, "Gemma text projections differ") as failure:
                    prepare_settings(self.model, self.draft, self.output)
                self.assertIn(f"{error} {[key.removesuffix('.weight')]}", str(failure.exception))
                self.assertFalse(self.output.exists())

    def test_prequantized_metadata_and_invalid_shard_names_are_rejected(self):
        config, weight_map = self.snapshot()
        for field in ("quantization", "quantization_config"):
            with self.subTest(field=field):
                self.write_snapshot(dict(config, **{field: {"bits": 8}}), weight_map)
                with self.assertRaisesRegex(ValueError, "original upstream"):
                    text_projection_targets(self.model)
        weight_map[next(iter(weight_map))] = "../out-of-snapshot.safetensors"
        self.write_snapshot(config, weight_map)
        with self.assertRaisesRegex(ValueError, "local shard files"):
            text_projection_targets(self.model)

    def test_caller_settings_are_validated_before_publication(self):
        self.snapshot()
        settings = deepcopy(self.settings)
        settings["lora"]["modules_to_save"] = ["lm_head"]
        self.draft.write_text(json.dumps(settings))
        with self.assertRaisesRegex(ValueError, "modules_to_save"):
            prepare_settings(self.model, self.draft, self.output)
        self.assertFalse(self.output.exists())

    def test_refuses_existing_output_and_dangling_symlink(self):
        self.snapshot()
        prepare_settings(self.model, self.draft, self.output)
        previous = self.output.read_bytes()
        with self.assertRaises(FileExistsError):
            prepare_settings(self.model, self.draft, self.output)
        self.assertEqual(self.output.read_bytes(), previous)
        self.output.unlink()
        missing = self.root / "missing"
        self.output.symlink_to(missing)
        with self.assertRaises(FileExistsError):
            prepare_settings(self.model, self.draft, self.output)
        self.assertTrue(self.output.is_symlink())
        self.assertFalse(missing.exists())

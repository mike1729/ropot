"""Exercise Gemma's real CPU model and PEFT APIs without pretrained weights."""

import importlib.util
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from src.monitor_training import adapter
from src.monitor_training.runtime import NvidiaRuntime


STACK = all(importlib.util.find_spec(name) for name in ("torch", "transformers", "peft"))


@unittest.skipUnless(STACK, "Optional CPU Gemma and PEFT stack is not installed")
class GemmaCpuIntegrationTests(unittest.TestCase):
    def test_text_only_attachment_scores_both_complete_labels_across_reload(self):
        import torch
        try:
            from transformers import AutoModelForCausalLM, Gemma4Config, Gemma4TextConfig, Gemma4VisionConfig
        except ImportError:
            self.skipTest("Installed Transformers does not include Gemma 4")

        class CpuRuntime(NvidiaRuntime):
            def __init__(self, model):
                self.model = model.eval()
                self.torch = torch

            def _tensor(self, ids):
                return torch.tensor([ids], dtype=torch.long)

        def new_runtime():
            text = Gemma4TextConfig(vocab_size=512, hidden_size=16, intermediate_size=32,
                                    num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1,
                                    head_dim=8, max_position_embeddings=512, hidden_size_per_layer_input=0,
                                    layer_types=["sliding_attention", "full_attention"],
                                    attention_k_eq_v=True, use_bidirectional_attention="vision")
            vision = Gemma4VisionConfig(hidden_size=16, intermediate_size=32, num_hidden_layers=1,
                                        num_attention_heads=2, num_key_value_heads=2,
                                        head_dim=8, position_embedding_size=32)
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(17)
                model = AutoModelForCausalLM.from_config(Gemma4Config(text_config=text, vision_config=vision))
            return CpuRuntime(model)

        previous_threads = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, previous_threads)
        torch.set_num_threads(1)
        runtime = new_runtime()
        self.assertEqual(type(runtime.model).__name__, "Gemma4ForConditionalGeneration")
        target = "model.language_model.layers.0.self_attn.q_proj"
        modules = dict(runtime.model.named_modules())
        self.assertIn("model.vision_tower", modules)
        self.assertNotIn("model.language_model.layers.1.self_attn.v_proj", modules)
        config = dict(lora=dict(task_type="CAUSAL_LM", r=2, lora_alpha=4, bias="none", target_modules=[target]))
        attached = adapter.attach(runtime, config)
        expected_names = {f"base_model.model.{target}.lora_{matrix}.default.weight" for matrix in ("A", "B")}
        self.assertEqual({entry["name"] for entry in attached}, expected_names)
        with torch.no_grad():
            for name, parameter in runtime.model.named_parameters():
                if name.endswith(".lora_B.default.weight"):
                    parameter.fill_(0.05)

        prefix = [2, 5, 7]
        # The artificial vocabulary has one- and two-token labels and a common terminator.
        continuations = {"PASS": [11, 106], "FLAG": [12, 13, 106]}

        def scores(value):
            value.model.eval()
            return {label: value.log_likelihood(prefix, continuation) for label, continuation in continuations.items()}

        expected_scores = scores(runtime)
        self.assertTrue(all(math.isfinite(score) for score in expected_scores.values()))
        for label, continuation in continuations.items():
            tokens = runtime._tensor(prefix + continuation)
            with torch.inference_mode():
                logits = runtime.model.get_base_model()(input_ids=tokens, attention_mask=torch.ones_like(tokens),
                                                         use_cache=False, logits_to_keep=0).logits
                predicted = logits[0, len(prefix) - 1:-1].float().log_softmax(dim=-1)
                expected = predicted.gather(-1, tokens[0, len(prefix):, None]).sum().item()
            self.assertAlmostEqual(expected_scores[label], expected, places=5)

        with TemporaryDirectory() as directory:
            checkpoint = Path(directory)
            runtime.model.save_pretrained(checkpoint, save_embedding_layers=False)
            reloaded = new_runtime()
            self.assertEqual(adapter.attach(reloaded, config, checkpoint), attached)
            after = dict(reloaded.model.named_parameters())
            for name, parameter in runtime.model.named_parameters():
                if name in expected_names:
                    self.assertTrue(torch.equal(parameter, after[name]), name)
            self.assertEqual(scores(reloaded), expected_scores)


if __name__ == "__main__":
    unittest.main()

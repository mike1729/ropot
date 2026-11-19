"""Fill draft LoRA smoke settings from local Gemma 4 configuration and index metadata."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from src.monitor_training import adapter, pinning


def text_projection_targets(model_root):
    """Return indexed text projection paths in layer order without reading weights."""
    config = json.loads((model_root / "config.json").read_bytes())
    if not isinstance(config, dict):
        raise ValueError("Invalid Gemma model configuration")
    if config.get("quantization_config") or config.get("quantization"):
        raise ValueError("Smoke preparation requires original upstream Gemma 4 metadata")
    model_type = config.get("model_type")
    root = adapter.GEMMA_TEXT_ROOTS.get(model_type) if isinstance(model_type, str) else None
    text_config = config.get("text_config") if model_type == "gemma4" else config
    if root is None or not isinstance(text_config, dict) or text_config.get("model_type") != "gemma4_text":
        raise ValueError("Unsupported Gemma 4 text configuration")

    layer_count = text_config.get("num_hidden_layers")
    layer_types = text_config.get("layer_types")
    shared_layers = text_config.get("num_kv_shared_layers", 0)
    key_equals_value = text_config.get("attention_k_eq_v", False)
    if (type(layer_count) is not int or layer_count < 1 or not isinstance(layer_types, list)
            or len(layer_types) != layer_count or layer_types[-1] != "full_attention"
            or any(kind not in ("full_attention", "sliding_attention") for kind in layer_types)
            or type(shared_layers) is not int or not 0 <= shared_layers < layer_count
            or type(key_equals_value) is not bool):
        raise ValueError("Invalid Gemma text layer configuration")
    first_shared = layer_count - shared_layers
    if set(layer_types[:first_shared]) != set(layer_types):
        raise ValueError("Gemma shared KV layers lack an upstream producer for their attention type")

    expected = []
    for layer, kind in enumerate(layer_types):
        attention = list(adapter.GEMMA_ATTENTION_PROJECTIONS)
        if layer >= first_shared:
            attention.remove("self_attn.k_proj")
            attention.remove("self_attn.v_proj")
        elif key_equals_value and kind == "full_attention":
            attention.remove("self_attn.v_proj")
        expected.extend(f"{root}.{layer}.{name}" for name in (*attention, *adapter.GEMMA_MLP_PROJECTIONS))

    weight_map = pinning.safetensors_weight_map(model_root / "model.safetensors.index.json")
    prefix = root + "."
    found = set()
    for weight in weight_map:
        if weight.startswith(prefix) and weight.endswith(".weight"):
            module = weight.removesuffix(".weight")
            if module.removeprefix(prefix).partition(".")[2] in adapter.GEMMA_TEXT_PROJECTIONS:
                found.add(module)
    expected_set = set(expected)
    missing, unexpected = expected_set - found, found - expected_set
    if missing or unexpected:
        raise ValueError(f"Gemma text projections differ from the weight index "
                         f"(missing {sorted(missing)}, unexpected {sorted(unexpected)})")
    return expected


def prepare_settings(model_root, draft_settings, output):
    """Write candidate settings at a new path and return their SHA-256 digest."""
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    settings = json.loads(draft_settings.read_bytes())
    settings["lora"]["target_modules"] = text_projection_targets(model_root)
    adapter.validate_settings(settings)
    adapter._check_gemma_lora_options(settings["lora"])
    with TemporaryDirectory(prefix=".gemma-smoke-", dir=output.parent) as staging:
        settings_file = Path(staging) / "settings.json"
        adapter.artifacts.write_json(settings_file, settings)
        digest = adapter.artifacts.digest(settings_file)
        output.hardlink_to(settings_file)
    return digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-root", type=Path, required=True)
    parser.add_argument("--draft-settings", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(prepare_settings(args.model_root, args.draft_settings, args.output))


if __name__ == "__main__":
    main()

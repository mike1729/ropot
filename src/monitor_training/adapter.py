"""Validate the pilot's LoRA settings and attach only its reviewed projections.

The inference contract already pins the base, tokenizer, CUDA and package stack.
Training adds PEFT, its source files, explicit full module names and smoke limits.
No allocation, qualification or native-template checks are repeated here.
"""

import math
from pathlib import Path
import re

from . import pinning


artifacts = pinning.artifacts
SOURCES = ("adapter.py", "training.py", "runner.py", "smoke.py", "train.py", "twins.py")
GEMMA_TEXT_ROOTS = {"gemma4": "model.language_model.layers", "gemma4_text": "model.layers"}
GEMMA_ARCHITECTURES = {"Gemma4ForConditionalGeneration", "Gemma4ForCausalLM"}
GEMMA_ATTENTION_PROJECTIONS = ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj")
GEMMA_MLP_PROJECTIONS = ("mlp.gate_proj", "mlp.up_proj", "mlp.down_proj")
GEMMA_TEXT_PROJECTIONS = GEMMA_ATTENTION_PROJECTIONS + GEMMA_MLP_PROJECTIONS


def source_hashes():
    return {name: artifacts.digest(Path(__file__).parent / name) for name in SOURCES}


def validate_settings(settings):
    if set(settings) != {"lora", "training_args", "resume_atol", "resume_rtol", "budgets"}:
        raise ValueError("Settings must contain exactly lora, training_args, resume_atol, resume_rtol and budgets")
    training_args = settings["training_args"]
    for name, expected in dict(per_device_train_batch_size=1, gradient_accumulation_steps=4,
                               save_only_model=False).items():
        if training_args[name] != expected:
            raise ValueError(f"Monitor training requires {name}={expected}")
    modules = settings["lora"]["target_modules"]
    if not modules or len(set(modules)) != len(modules) or any(not isinstance(name, str) or not name for name in modules):
        raise ValueError("List the exact, distinct text-backbone projection names")
    norm = training_args["max_grad_norm"]
    if type(norm) not in (int, float) or not 0 <= norm < math.inf:
        raise ValueError("Finite nonnegative max_grad_norm required")
    for name in ("resume_atol", "resume_rtol"):
        value = settings[name]
        if type(value) not in (int, float) or not 0 < value < math.inf:
            raise ValueError(f"Positive finite {name} required")
    for name in ("max_tokens", "max_wall_seconds", "max_cost_usd", "gpu_hourly_usd", "min_free_memory_bytes"):
        value = settings["budgets"][name]
        if type(value) not in (int, float) or not 0 < value < math.inf:
            raise ValueError(f"Positive finite smoke budget required: {name}")
    if type(training_args["activation_checkpointing"]) is not bool:
        raise ValueError("Choose activation_checkpointing explicitly")


def _check_gemma_lora_options(options):
    for name in ("modules_to_save", "target_parameters", "trainable_token_indices", "ensure_weight_tying"):
        if options.get(name):
            raise ValueError(f"Gemma LoRA text projections do not support {name}")
    if options.get("bias", "none") != "none":
        raise ValueError("Gemma LoRA requires bias='none' to keep other parameters frozen")


def _gemma_text_root(runtime):
    model = runtime.model
    config = getattr(model, "config", None)
    model_type = getattr(config, "model_type", None)
    root = GEMMA_TEXT_ROOTS.get(model_type) if isinstance(model_type, str) else None
    if root is not None:
        return root
    repo_id = (getattr(runtime, "contract", None) or {}).get("checkpoint", {}).get("repo_id")
    architectures = getattr(config, "architectures", None) or ()
    text_type = getattr(getattr(config, "text_config", None), "model_type", None)
    if (pinning.is_gemma4_repo(repo_id) or type(model).__name__ in GEMMA_ARCHITECTURES
            or GEMMA_ARCHITECTURES.intersection(architectures) or text_type == "gemma4_text"):
        raise ValueError(f"Gemma LoRA requires a recognized model_type, got {model_type!r}")
    return None


def _gemma_targets(base, root, targets):
    if (not isinstance(targets, (list, tuple)) or not targets
            or any(not isinstance(name, str) for name in targets) or len(set(targets)) != len(targets)):
        raise ValueError("List the exact, distinct Gemma text projection names")
    suffixes = "|".join(re.escape(name) for name in GEMMA_TEXT_PROJECTIONS)
    projection = re.compile(rf"{re.escape(root)}\.[0-9]+\.(?:{suffixes})")
    available = {name for name, _ in base.named_modules()}
    for name in targets:
        if not projection.fullmatch(name) or name not in available:
            raise ValueError(f"LoRA target is not a projection in the loaded Gemma text backbone: {name}")
    # PEFT treats list entries as suffixes, but a regex as a full match.
    return "(?:" + "|".join(re.escape(name) for name in sorted(targets)) + ")"


def attach(runtime, settings, checkpoint=None):
    """Use fresh base objects per branch; checkpoints load adapter weights only.

    Do not use prepare_model_for_kbit_training: it casts the frozen BF16 base
    to FP32. Non-reentrant checkpointing needs no input-requires-grad hook.
    FP32 LoRA parameters also keep AdamW moments in FP32.
    """
    base = runtime.model
    lora = settings["lora"]
    targets = lora["target_modules"]
    root = _gemma_text_root(runtime)
    if root is not None:
        _check_gemma_lora_options(lora)
        exact_targets = _gemma_targets(base, root, targets)
        lora = dict(lora, target_modules=exact_targets)

    from peft import LoraConfig, PeftModel, get_peft_model

    if checkpoint is None:
        config = LoraConfig(**lora)
        model = get_peft_model(base, config, autocast_adapter_dtype=True)
    elif root is not None:
        if not (Path(checkpoint) / "adapter_config.json").is_file():
            raise ValueError("Gemma LoRA reload requires a local adapter configuration")
        config = LoraConfig.from_pretrained(checkpoint, local_files_only=True)
        if not isinstance(config, LoraConfig):
            raise ValueError("Gemma text projections require a LoRA checkpoint")
        _check_gemma_lora_options(config.to_dict())
        saved = config.target_modules
        if saved != exact_targets and (not isinstance(saved, (list, tuple, set)) or set(saved) != set(targets)):
            raise ValueError("Gemma LoRA checkpoint targets differ from the configured text projections")
        config.target_modules = exact_targets
        model = PeftModel.from_pretrained(base, checkpoint, config=config, is_trainable=True,
                                          autocast_adapter_dtype=True, local_files_only=True)
    else:
        model = PeftModel.from_pretrained(base, checkpoint, is_trainable=True, autocast_adapter_dtype=True)
    expected = set()
    for name in targets:
        projection = model.get_submodule("base_model.model." + name)
        expected.update(id(parameter) for layer in (projection.lora_A, projection.lora_B) for parameter in layer.parameters())
    actual = {id(parameter) for parameter in model.parameters() if parameter.requires_grad}
    if not expected or actual != expected:
        raise ValueError("Trainable parameters differ from the explicit LoRA projections")
    runtime.model = model
    return [dict(name=name, count=parameter.numel(), dtype=str(parameter.dtype))
            for name, parameter in model.named_parameters() if parameter.requires_grad]

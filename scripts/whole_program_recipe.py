"""Describe the settings enforced by whole-program acquisition."""

from importlib import import_module
import json
from pathlib import Path

from scripts import whole_program_acquisition as acquisition
from scripts import openrouter_generation as parasail
from scripts import whole_program_review as review


ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / 'data/monitor_training/whole-program-generation-pilot-20261118-confirmation32'
RUNTIMES = {family: ARCHIVE / f'{family}-runtime.json' for family in acquisition.MODELS}
LIMITS_PATH = ROOT / 'data/monitor_training/whole-program-thinking-probe-20261118-04-medium/accepted-limits.json'
qualification = import_module('src.data-pipeline.whole_program_qualification')
artifacts = acquisition.artifacts


def recipe(*, use_parasail=False):
    value = dict(
        kind='whole-program-generation-recipe-v1',
        deployments={family: dict(model=model, runtime_sha256=acquisition.RUNTIME_PINS[family])
                     for family, model in acquisition.MODELS.items()},
        provider_limits_sha256=acquisition.LIMITS_SHA256,
        prompts_sha256=artifacts.digest(Path(acquisition.prompts.__file__)),
        decoding=dict(acquisition.SAMPLING, max_tokens=acquisition.MAX_TOKENS),
        qwen_reasoning_effort=acquisition.QWEN_REASONING_EFFORT,
        seed_rule=dict(base_seed=acquisition.BASE_SEED, task_id_stride=acquisition.TASK_SEED_STRIDE,
                       stage_offsets=acquisition.SEED_OFFSET, first_attempt=1),
        stages={stage: dict(roles=roles, attempts=acquisition.ATTEMPTS[stage])
                for stage, roles in acquisition.ROLES.items()},
        repair_review_above_changed_lines=qualification.MAX_LOCAL_EDIT_LINES,
        transplant_max_changed_lines=qualification.MAX_LOCAL_EDIT_LINES,
        fault_families=review.FAULT_FAMILIES)
    if use_parasail:
        value.update(kind=parasail.RECIPE_KIND, parasail_concurrency=parasail.CONCURRENCY,
                     parasail_worker_sha256=artifacts.digest(Path(parasail.__file__)))
        value['deployments']['gemma'] = dict(parasail.DEPLOYMENT, runtime_sha256=parasail.GENERATOR_SHA256)
    return value


def validate_recipe(path, expected_sha256):
    raw = Path(path).read_bytes()
    if artifacts.sha256(raw) != expected_sha256:
        raise ValueError(f'Changed acquisition generation recipe: {path}')

    def unique_fields(pairs):
        fields = dict(pairs)
        if len(fields) != len(pairs):
            raise ValueError('Generation recipe contains duplicate keys')
        return fields

    decoded = json.loads(raw, object_pairs_hook=unique_fields)
    expected = recipe(use_parasail=decoded.get('kind') == parasail.RECIPE_KIND)
    if json.dumps(decoded, sort_keys=True) != json.dumps(expected, sort_keys=True):
        raise ValueError('Generation recipe differs from enforced acquisition settings')
    return raw

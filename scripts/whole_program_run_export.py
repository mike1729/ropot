"""Publish the allocation-selected training export after all fresh tasks settle."""

from importlib import import_module
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from scripts import replay_whole_program, whole_program_history, whole_program_recipe, whole_program_run
from scripts import whole_program_amended_run
from src.monitor_training import prepare


artifacts = import_module('src.data-pipeline.artifacts')
exporter = import_module('src.data-pipeline.whole_program_export')


def _read_pinned(path, expected_sha256):
    raw = Path(path).read_bytes()
    if artifacts.sha256(raw) != expected_sha256:
        raise ValueError(f'Changed pinned run input: {path}')
    return raw


def export_run(allocation_path, exposure_path, recipe_path, data_root, output_dir, *, expected_allocation_sha256,
               expected_exposure_sha256, expected_recipe_sha256,
               amendment_path=None, expected_amendment_sha256=None):
    """Derive live dispositions from saved evidence and apply the reviewed selection rule.

    An independently pinned amendment may lower selection minimums and admit further actor deployments.
    """
    if Path(output_dir).exists() or Path(output_dir).is_symlink():
        raise FileExistsError(output_dir)
    allocation = whole_program_run.load_allocation(allocation_path, expected_allocation_sha256=expected_allocation_sha256)
    allocation_raw = _read_pinned(allocation_path, expected_allocation_sha256)
    if allocation['generation_recipe_sha256'] != expected_recipe_sha256:
        raise ValueError('Generation recipe pin differs from the frozen allocation')
    recipe_raw = whole_program_recipe.validate_recipe(Path(recipe_path), expected_recipe_sha256)
    if (amendment_path is None) != (expected_amendment_sha256 is None):
        raise ValueError('Pin an export amendment together with its path')
    amendment_raw = None
    derive = whole_program_history.derive_run
    if amendment_path is not None:
        amendment_raw = _read_pinned(amendment_path, expected_amendment_sha256)
        if expected_allocation_sha256 == whole_program_amended_run.ALLOCATION_SHA256:
            derive = whole_program_amended_run.derive_amended_run

    candidates = allocation['candidate_order']
    order = [task_id for phase in (*exporter.training_format.PHASES.values(), 'development')
             for task_id in candidates[phase]]
    replay_ids = set(allocation['replay_task_ids'])
    prelaunch = {int(task_id): dict(status='prelaunch_ineligible', reason=reason)
                 for task_id, reason in allocation['prelaunch_failures'].items()}
    fresh_ids = set(order) - replay_ids - prelaunch.keys()

    fresh_results, terminal_failures = derive(
        allocation_path, exposure_path, expected_allocation_sha256=expected_allocation_sha256,
        expected_exposure_sha256=expected_exposure_sha256)
    qualified = {task.task_id: task for task in fresh_results}
    covered = qualified.keys() | terminal_failures.keys()
    if len(qualified) != len(fresh_results) or qualified.keys() & terminal_failures.keys() or covered != fresh_ids:
        raise ValueError('Fresh results and failures must cover every allocated live task exactly once')

    failure_reasons = {**prelaunch, **terminal_failures}
    failures = [task_id for task_id in order if task_id in failure_reasons]
    counts = prepare._selection_counts(allocation)
    replayed, generators = replay_whole_program.qualified_replay(data_root)
    if amendment_raw is not None:
        amendment = json.loads(amendment_raw)
        actors = amendment['actor_generators']
        if actors[:1] != [generators['actor']]:
            raise ValueError('Amended actor deployments must start with the archived replay actor')
        generators = dict(generators, actor=actors)
        counts = prepare.amended_counts(counts, amendment, expected_allocation_sha256, generators)
    groups = prepare._selection(allocation, failures, counts)
    if len(replayed) != 12 or {task.task_id for task in replayed} != replay_ids:
        raise ValueError('Authenticated confirmation32 replay differs from the allocated twelve tasks')
    actors = set(prepare._actor_generators(generators))
    if any(task.generators[0] not in actors or task.generators[1] != generators['synthetic']
           or task.repair_generator_sha256 not in (None, *actors) for task in qualified.values()):
        raise ValueError('Fresh generator pins differ from the archived replay and amendment')
    qualified.update((task.task_id, task) for task in replayed)
    selected = {group: [qualified[task_id] for task_id in ids] for group, ids in groups.items()}

    def validate_export(staging, digest):
        with TemporaryDirectory() as temporary:
            prepare.prepare(staging, Path(temporary) / 'prepared', expected_export_sha256=digest,
                            expected_allocation_sha256=expected_allocation_sha256,
                            expected_amendment_sha256=expected_amendment_sha256)

    return exporter.publish(
        output_dir, selected, allocation=allocation_raw, recipe=recipe_raw, generators=generators,
        upstream_version='whole-program-run-v1', selection_failures=failures,
        replay_task_ids=allocation['replay_task_ids'], validate_export=validate_export,
        failure_reasons={str(task_id): failure_reasons[task_id] for task_id in failures}, amendment=amendment_raw)

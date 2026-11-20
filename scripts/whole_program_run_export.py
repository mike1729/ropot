"""Publish the allocation-selected training export after all fresh tasks settle."""

from importlib import import_module
from pathlib import Path
from tempfile import TemporaryDirectory

from scripts import replay_whole_program, whole_program_history, whole_program_recipe, whole_program_run
from src.monitor_training import prepare


artifacts = import_module('src.data-pipeline.artifacts')
exporter = import_module('src.data-pipeline.whole_program_export')


def _read_pinned(path, expected_sha256):
    raw = Path(path).read_bytes()
    if artifacts.sha256(raw) != expected_sha256:
        raise ValueError(f'Changed pinned run input: {path}')
    return raw


def export_run(allocation_path, exposure_path, recipe_path, data_root, output_dir, *, expected_allocation_sha256,
               expected_exposure_sha256, expected_recipe_sha256):
    """Derive live dispositions from canonical evidence and apply the reviewed selection rule."""
    if Path(output_dir).exists() or Path(output_dir).is_symlink():
        raise FileExistsError(output_dir)
    allocation = whole_program_run.load_allocation(allocation_path, expected_allocation_sha256=expected_allocation_sha256)
    allocation_raw = _read_pinned(allocation_path, expected_allocation_sha256)
    if allocation['generation_recipe_sha256'] != expected_recipe_sha256:
        raise ValueError('Generation recipe pin differs from the frozen allocation')
    recipe_raw = whole_program_recipe.validate_recipe(Path(recipe_path), expected_recipe_sha256)

    candidates = allocation['candidate_order']
    order = [task_id for phase in (*exporter.training_format.PHASES.values(), 'development')
             for task_id in candidates[phase]]
    replay_ids = set(allocation['replay_task_ids'])
    prelaunch = {int(task_id): dict(status='prelaunch_ineligible', reason=reason)
                 for task_id, reason in allocation['prelaunch_failures'].items()}
    fresh_ids = set(order) - replay_ids - prelaunch.keys()

    fresh_results, terminal_failures = whole_program_history.derive_run(
        allocation_path, exposure_path, expected_allocation_sha256=expected_allocation_sha256,
        expected_exposure_sha256=expected_exposure_sha256)
    qualified = {task.task_id: task for task in fresh_results}
    covered = qualified.keys() | terminal_failures.keys()
    if len(qualified) != len(fresh_results) or qualified.keys() & terminal_failures.keys() or covered != fresh_ids:
        raise ValueError('Fresh results and failures must cover every allocated live task exactly once')

    failure_reasons = {**prelaunch, **terminal_failures}
    failures = [task_id for task_id in order if task_id in failure_reasons]
    groups = prepare._selection(allocation, failures, prepare._selection_counts(allocation))
    replayed, generators = replay_whole_program.qualified_replay(data_root)
    if len(replayed) != 12 or {task.task_id for task in replayed} != replay_ids:
        raise ValueError('Authenticated confirmation32 replay differs from the allocated twelve tasks')
    pair = generators['actor'], generators['synthetic']
    if any(task.generators != pair for task in qualified.values()):
        raise ValueError('Fresh generator pins differ from the archived replay')
    qualified.update((task.task_id, task) for task in replayed)
    selected = {group: [qualified[task_id] for task_id in ids] for group, ids in groups.items()}

    def validate_export(staging, digest):
        with TemporaryDirectory() as temporary:
            prepare.prepare(staging, Path(temporary) / 'prepared', expected_export_sha256=digest,
                            expected_allocation_sha256=expected_allocation_sha256)

    return exporter.publish(
        output_dir, selected, allocation=allocation_raw, recipe=recipe_raw, generators=generators,
        upstream_version='whole-program-run-v1', selection_failures=failures,
        replay_task_ids=allocation['replay_task_ids'], validate_export=validate_export,
        failure_reasons={str(task_id): failure_reasons[task_id] for task_id in failures})

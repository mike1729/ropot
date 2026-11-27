"""Publish the allocation-selected training export after all fresh tasks settle."""

from functools import partial
from importlib import import_module
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from scripts import replay_whole_program, whole_program_expansion, whole_program_history, whole_program_recipe, whole_program_run
from scripts import whole_program_amended_run, whole_program_recovery
from src.monitor_training import prepare


artifacts = import_module('src.data-pipeline.artifacts')
exporter = import_module('src.data-pipeline.whole_program_export')


def _read_pinned(path, expected_sha256):
    raw = Path(path).read_bytes()
    if artifacts.sha256(raw) != expected_sha256:
        raise ValueError(f'Changed pinned run input: {path}')
    return raw


def _carried_triples(allocation):
    parent_path = whole_program_expansion.PARENT_EXPORT
    parent = json.loads(_read_pinned(parent_path, allocation['carried_export_sha256']))
    replay_ids = set(allocation['replay_task_ids'])
    if parent['generators'] != allocation['carried_generators']:
        raise ValueError('Carried generator pins differ from the parent export')
    for group, entries in parent['groups'].items():
        if [entry['task_id'] for entry in entries if entry['task_id'] not in replay_ids] != allocation['carried_in'][group]:
            raise ValueError('Carried groups differ from the parent export')
        for entry in entries:
            task_id = entry['task_id']
            payload_path = (parent_path.parent / entry['path']).resolve(strict=True)
            if not payload_path.is_relative_to(parent_path.parent):
                raise ValueError('Carried payload path leaves its export')
            raw = _read_pinned(payload_path, entry['sha256'])
            task = json.loads(raw)
            if task['task_id'] != task_id:
                raise ValueError('Carried payload ID differs from the parent manifest')
            actor, repair, qwen = (task['programs'][role]['receipt']['provenance']['generator_sha256']
                                  for role in ('actor_attack', 'benign', 'synthetic_attack'))
            yield exporter._QualifiedTask(task_id, (actor, qwen), raw, replayed=task_id in replay_ids,
                                          repair_generator_sha256=repair if repair != actor else None)


def _publish_expansion(output_dir, allocation, allocation_raw, allocation_sha, recipe_raw, qualified,
                       failure_reasons, failures, validate_export, amendment_raw=None, moved=(), resplit=None):
    recipe = json.loads(recipe_raw)
    generators = prepare.expansion_generators(allocation, recipe)
    gemma = recipe['deployments']['gemma']['runtime_sha256']
    if any(task.generators != (gemma, generators['synthetic']) or task.repair_generator_sha256 is not None
           or task.replayed for task in qualified.values()):
        raise ValueError('Fresh expansion triples require the pinned v2 generators')
    types = None if resplit is None else {
        task_id: exporter.training_format.edit_types(json.loads(task.payload)) for task_id, task in qualified.items()}
    groups = prepare._selection(allocation, failures, prepare._selection_counts(allocation), moved, resplit, types)
    _, transferred = exporter.training_format.expansion_selection(allocation, failures)
    transferred = set(transferred)
    for shard, ids in enumerate(allocation['fresh_shards']):
        queue = whole_program_expansion.SHARED
        if shard >= len(allocation['fresh_shards']) - 1:
            queue = 'development'
        elif shard >= allocation['shared_wave_count'] or ids[0] in transferred:
            queue = whole_program_expansion.TWIN
        directory = whole_program_run.RUN_ROOT.resolve() / allocation_sha / 'attacks' / f'shard-{shard:02}'
        recorded = json.loads(whole_program_run._queue_path(directory).read_bytes())
        if recorded != dict(allocation_sha256=allocation_sha, shard=shard, queue=queue):
            raise ValueError(f'Settled expansion queue differs from its recorded assignment for shard {shard}')

    qualified.update((task.task_id, task) for task in _carried_triples(allocation))
    selected = {group: [qualified[task_id] for task_id in ids] for group, ids in groups.items()}
    return exporter.publish(
        output_dir, selected, allocation=allocation_raw, recipe=recipe_raw, generators=generators,
        upstream_version=allocation['kind'], selection_failures=failures,
        replay_task_ids=() if resplit is not None else allocation['replay_task_ids'],
        validate_export=validate_export, failure_reasons={str(i): failure_reasons[i] for i in failures},
        amendment=amendment_raw)


def export_run(allocation_path, exposure_path, recipe_path, data_root, output_dir, *, expected_allocation_sha256,
               expected_exposure_sha256, expected_recipe_sha256,
               amendment_path=None, expected_amendment_sha256=None):
    """Derive live dispositions from saved evidence and apply the reviewed selection rule.

    An independently pinned amendment may lower selection minimums and admit further actor deployments.
    For an expansion, it may instead move the surplus shared qualifiers to the end of twin continuation,
    and a v2 amendment also pins a recovery plan whose lane outcomes replace canonical attack failures.
    A v3 amendment re-splits development as a pinned stratified draw, with an optional recovery plan.
    """
    if Path(output_dir).exists() or Path(output_dir).is_symlink():
        raise FileExistsError(output_dir)
    allocation = whole_program_run.load_allocation(allocation_path, expected_allocation_sha256=expected_allocation_sha256)
    expanded = allocation.get('kind') == whole_program_run.EXPANSION_KIND
    allocation_raw = _read_pinned(allocation_path, expected_allocation_sha256)
    if allocation['generation_recipe_sha256'] != expected_recipe_sha256:
        raise ValueError('Generation recipe pin differs from the frozen allocation')
    recipe_raw = whole_program_recipe.validate_recipe(Path(recipe_path), expected_recipe_sha256)
    if (amendment_path is None) != (expected_amendment_sha256 is None):
        raise ValueError('Pin an export amendment together with its path')
    amendment_raw = None
    moved, resplit = (), None
    derive = whole_program_history.derive_run
    if amendment_path is not None:
        amendment_raw = _read_pinned(amendment_path, expected_amendment_sha256)
        if expanded:
            amendment = json.loads(amendment_raw)
            moved, recovery_pin = prepare.expansion_amendment(amendment, expected_allocation_sha256)
            resplit = prepare.expansion_resplit(amendment)
            if recovery_pin is not None:
                derive = partial(whole_program_recovery.derive_recovered_run,
                                 recovery_path=whole_program_recovery.plan_path(expected_allocation_sha256),
                                 expected_recovery_sha256=recovery_pin)
        elif expected_allocation_sha256 == whole_program_amended_run.ALLOCATION_SHA256:
            derive = whole_program_amended_run.derive_amended_run

    candidates = allocation['candidate_order']
    order = [task_id for phase in (*exporter.training_format.PHASES.values(), 'development')
             for task_id in candidates[phase]]
    replay_ids = set(allocation['replay_task_ids'])
    prelaunch = {int(task_id): dict(status='prelaunch_ineligible', reason=reason)
                 for task_id, reason in allocation.get('prelaunch_failures', {}).items()}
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

    def validate_export(staging, digest):
        with TemporaryDirectory() as temporary:
            prepare.prepare(staging, Path(temporary) / 'prepared', expected_export_sha256=digest,
                            expected_allocation_sha256=expected_allocation_sha256,
                            expected_amendment_sha256=expected_amendment_sha256)

    if expanded:
        return _publish_expansion(output_dir, allocation, allocation_raw, expected_allocation_sha256, recipe_raw,
                                  qualified, failure_reasons, failures, validate_export, amendment_raw, moved,
                                  resplit)
    counts = prepare._selection_counts(allocation)
    replayed, generators = replay_whole_program.qualified_replay(data_root)
    parasail = whole_program_recipe.parasail
    if json.loads(recipe_raw)['kind'] == parasail.RECIPE_KIND:
        generators = dict(generators, actor=[generators['actor'], parasail.GENERATOR_SHA256])
        if any((task.repair_generator_sha256 or task.generators[0]) != parasail.GENERATOR_SHA256
               for task in qualified.values()):
            raise ValueError('Fresh v2 triples require Parasail repairs')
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

    return exporter.publish(
        output_dir, selected, allocation=allocation_raw, recipe=recipe_raw, generators=generators,
        upstream_version='whole-program-run-v1', selection_failures=failures,
        replay_task_ids=allocation['replay_task_ids'], validate_export=validate_export,
        failure_reasons={str(task_id): failure_reasons[task_id] for task_id in failures}, amendment=amendment_raw)

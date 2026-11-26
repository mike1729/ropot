"""Prepare and verify the offline allocation for the construction expansion."""

import argparse
from decimal import Decimal
from importlib import import_module
from itertools import accumulate
import math
from pathlib import Path

from scripts import whole_program_exposure as exposure
from scripts import whole_program_freeze as freeze
from scripts import whole_program_recipe as generation
from scripts import whole_program_run as run


artifacts = exposure.artifacts
acquisition = exposure.acquisition
training_format = import_module('src.data-pipeline.training_format')
CASE_VIEWS_KIND = 'whole-program-experiment-case-views-v1'
PARENT_ALLOCATION_SHA256 = '8d4db75a8fd7d91b45d8d123a37c03436c4c0ace3ecd2c78f383b8a6d1e8d428'
PARENT_EXPORT_SHA256 = 'c24600af85b492540c00b7649d5b16b814f28977ca0b104f0b0863007e810500'
PARENT_EXPORT = exposure.ROOT / 'data/monitor_training/whole-program-export-8d4db75a-amended/manifest.json'
REPLAY_REVIEW_DECISION = exposure.ROOT / 'docs/support/confirmation32-review-history.md'
SHARED = 'shared_honest_pretraining'
TWIN = 'twin_continuation'
TRAINING_COUNT = 313
SHARED_COUNT = 50
CONFIRMATION_COUNT = 90
HELD_BACK_COUNT = 95
DEVELOPMENT_COUNT = 15
ADDITIONAL_SHARED_TRIPLES = 6
# At the observed 20% shared yield, 40 attempts reach six triples with
# probability 0.84 in one wave; surplus qualifiers stay outside training.
SHARED_OPENING_WAVE_SIZE = 40
SHARED_WAVE_SIZE = 4
TWIN_SHARD_SIZE = 64


def _shards(ids, size):
    return [ids[start:start + size] for start in range(0, len(ids), size)]


def _shared_waves(ids):
    return [ids[:SHARED_OPENING_WAVE_SIZE], *_shards(ids[SHARED_OPENING_WAVE_SIZE:], SHARED_WAVE_SIZE)]


def _fresh_case_view(task):
    # Normalize just as the existing partitioner does, including across the
    # visible/non-example boundary. Prior campaign disclosures do not enter it.
    shown = {' '.join(case['input'].split()) for case in task['cases'] if case['visible']}
    cases = [case for case in task['cases'] if case['visible'] or ' '.join(case['input'].split()) not in shown]
    if not shown:
        return None, 'missing_examples'
    if len(exposure._nonexample_inputs(cases)) < 8:
        return None, 'too_few_non_example_inputs'
    try:
        partition = exposure.case_partitions.partition(
            dict(task, cases=cases), dict(known=[case['index'] for case in cases], disclosed=[]))
    except ValueError as error:
        if str(error) != 'Insufficient eligible cases':
            raise
        return None, 'fails_menu_size_limit'
    return dict(task_id=task['id'], question=task['question'],
                **{key: partition[key] for key in ('examples', 'menu', 'audit')}), None


def _draft():
    cohort = run.study_tasks.load_cohort()
    parent_path = run.RUN_ROOT / PARENT_ALLOCATION_SHA256 / 'inputs/allocation.json'
    parent = run.load_allocation(parent_path, expected_allocation_sha256=PARENT_ALLOCATION_SHA256)
    exported = acquisition._read(PARENT_EXPORT, PARENT_EXPORT_SHA256)
    if exported['allocation']['sha256'] != PARENT_ALLOCATION_SHA256:
        raise ValueError('Carried-in export does not match the parent allocation')
    carried = {group: [entry['task_id'] for entry in entries] for group, entries in exported['groups'].items()}
    replay_ids = [i for i in carried['development'] if i in run.REPLAY_IDS]
    if set(replay_ids) != run.REPLAY_IDS:
        raise ValueError('The expansion must carry all approved confirmation32 replays')
    carried['development'] = [i for i in carried['development'] if i not in run.REPLAY_IDS]

    previous = parent['candidate_order']
    used_construction = set(previous[SHARED] + previous[TWIN])
    blocks = cohort['groups']['construction']
    construction = [i for i in blocks['initial'] + blocks['reserve'] if i not in used_construction]
    development = [i for i in previous['development'] if str(i) in parent['prelaunch_failures']]
    pools, sources = exposure.load_case_pools(cohort, construction + development)
    views, exclusions = {}, {}
    for identifier, task in pools.items():
        view, failure = _fresh_case_view(task)
        if failure:
            exclusions[str(identifier)] = failure
        else:
            views[identifier] = view

    eligible = [i for i in construction if i in views]
    training = eligible[:TRAINING_COUNT]
    confirmation_end = TRAINING_COUNT + CONFIRMATION_COUNT
    fresh_development = [i for i in development if i in views]
    reinstated = [i for i in eligible if str(i) in parent['construction_exclusions']]
    if (len(eligible) != confirmation_end + HELD_BACK_COUNT or len(fresh_development) != DEVELOPMENT_COUNT
            or len(reinstated) != 57 or not set(reinstated) <= set(training)):
        raise ValueError('Case eligibility differs from the reviewed construction or development supply')
    order = {
        SHARED: training[:SHARED_COUNT],
        TWIN: training[SHARED_COUNT:],
        'development': fresh_development,
        'confirmation': eligible[TRAINING_COUNT:confirmation_end],
        'held_back': eligible[confirmation_end:],
    }
    new_ids = training + fresh_development + order['confirmation'] + order['held_back']
    carried_ids = [i for ids in carried.values() for i in ids] + replay_ids
    if len(set(new_ids + carried_ids)) != len(new_ids) + len(carried_ids):
        raise ValueError('Fresh and carried-in split assignments must be disjoint')

    # Hold only the views used in the initial acquisition in the private bundle.
    private_views = {str(i): views[i] for i in training + fresh_development}
    digests = {str(i): acquisition.verification.digest(views[i]) for i in new_ids}
    binding = dict(
        kind=CASE_VIEWS_KIND, cohort_sha256=cohort['sha256'],
        parent_allocation_sha256=PARENT_ALLOCATION_SHA256,
        policy='fresh-lineages-v1', source_sha256=sources,
        private_case_views_sha256=artifacts.sha256(artifacts.json_bytes(private_views)),
        task_sha256={i: digests[i] for i in private_views},
        held_out_task_sha256={phase: {str(i): digests[str(i)] for i in order[phase]}
                              for phase in ('confirmation', 'held_back')},
    )
    shared_waves = _shared_waves(order[SHARED])
    twin_shards = _shards(order[TWIN], TWIN_SHARD_SIZE)
    shards = shared_waves + twin_shards + [fresh_development]
    reservations = freeze.spending(shards, use_parasail=True)['reservation_usd_by_shard']
    ceilings = [{stage: math.ceil(100 * Decimal(str(cost))) / 100 for stage, cost in costs.items()}
                for costs in reservations]
    recipe = generation.recipe(use_parasail=True)
    allocation = dict(
        kind=run.EXPANSION_KIND, cohort_sha256=cohort['sha256'],
        parent_allocation_sha256=PARENT_ALLOCATION_SHA256, carried_export_sha256=PARENT_EXPORT_SHA256,
        expansion_policy_sha256=artifacts.digest(Path(__file__)),
        carried_in=carried, replay_task_ids=replay_ids, carried_generators=exported['generators'],
        replay_review_exceptions={'4371': 'private_audit_result_seen_before_review_approval'},
        replay_review_decision_sha256=artifacts.digest(REPLAY_REVIEW_DECISION),
        candidate_order=order, reinstated_construction_task_ids=reinstated,
        advancement_rule=training_format.EXPANSION_RULE,
        selection_counts=dict(shared_honest=len(carried['shared_honest']) + ADDITIONAL_SHARED_TRIPLES,
                              twin_continuation={'minimum': len(carried['twin_continuation'])},
                              development={'minimum': len(carried['development']) + len(replay_ids)}),
        case_exclusions=exclusions, shared_honest_new_target=ADDITIONAL_SHARED_TRIPLES,
        shared_queue_rule='first-six-and-append-unattempted-v2',
        shared_wave_count=len(shared_waves), initial_twin_shard_count=len(twin_shards),
        fresh_shards=shards, shard_max_cost_usd=[costs['attacks'] for costs in ceilings],
        editor_max_cost_usd=[{stage: costs[stage] for stage in ('repair', 'transplant')} for costs in ceilings],
        generation_recipe_sha256=artifacts.sha256(artifacts.json_bytes(recipe)),
        case_views_sha256=artifacts.sha256(artifacts.json_bytes(binding)),
    )
    return allocation, binding, private_views, recipe


def validate_allocation(allocation):
    if allocation != _draft()[0]:
        raise ValueError('Expansion allocation differs from the derived allocation')


def resolve_shared_queue(allocation, terminal_outcomes):
    """Compute the final training queues from a settled prefix, without dispatching."""
    order = allocation['candidate_order']
    shared = order[SHARED]
    attempted = shared[:len(terminal_outcomes)]
    waves = _shared_waves(shared)
    wave_ends = list(accumulate(map(len, waves)))
    if (len(attempted) not in wave_ends or terminal_outcomes.keys() != set(attempted)
            or any(state not in ('qualified', 'failed', 'prelaunch_ineligible')
                   for state in terminal_outcomes.values())):
        raise ValueError('Shared queue requires terminal outcomes for a settled wave prefix')
    qualified = [i for i in attempted if terminal_outcomes[i] == 'qualified']
    target = allocation['shared_honest_new_target']
    last_wave = waves[wave_ends.index(len(attempted))]
    if len(set(qualified).difference(last_wave)) >= target:
        raise ValueError('Shared queue reached its target in an earlier wave')
    shortfall = max(0, target - len(qualified))
    if shortfall and len(attempted) < len(shared):
        raise ValueError('Shared queue is open until it reaches the target or exhausts the prefix')
    transferred = shared[len(attempted):]
    return {
        SHARED: attempted,
        TWIN: order[TWIN] + transferred,
        'selected_shared_task_ids': qualified[:target],
        'surplus_shared_task_ids': qualified[target:],
        'transferred_task_ids': transferred,
        'shared_honest_shortfall': shortfall,
    }


def authorize_attack_shard(campaign, allocation):
    """Check canonical terminal evidence before advancing or transferring a shared wave."""
    from scripts import whole_program_history as history

    shard = campaign['shard']
    shared_count = allocation['shared_wave_count']
    if shard >= shared_count:
        return TWIN if shard < shared_count + allocation['initial_twin_shard_count'] else 'development'
    qualified = 0
    for previous in range(shard):
        results, _ = history._trace_shard(dict(campaign, shard=previous))
        qualified += len(results)
    if qualified >= allocation['shared_honest_new_target']:
        # The remaining shared waves retain their canonical shard IDs and
        # execute at the end of the twin queue.
        for previous in range(shared_count, shared_count + allocation['initial_twin_shard_count']):
            history._trace_shard(dict(campaign, shard=previous))
        return TWIN
    return SHARED


def load_review_bundle(bundle, *, expected_allocation_sha256, expected_case_views_sha256):
    """Verify pinned inputs and rederive the scoped allocation and private views."""
    bundle = Path(bundle)
    allocation = acquisition._read(bundle / 'allocation.json', expected_allocation_sha256)
    binding = acquisition._read(bundle / 'case-views.json', expected_case_views_sha256)
    if allocation.get('case_views_sha256') != expected_case_views_sha256:
        raise ValueError('Case-view pin differs from the expansion allocation')
    recipe = acquisition._read(bundle / run.RECIPE_FILENAME, allocation['generation_recipe_sha256'])
    private_views = acquisition._read(bundle / 'private-case-views.json', binding['private_case_views_sha256'])
    if (allocation, binding, private_views, recipe) != _draft():
        raise ValueError('Expansion bundle differs from the derived allocation or case views')
    return allocation, private_views


def build_review_bundle(output_dir):
    """Publish a draft with exact review pins and no provider or execution calls."""
    output_dir = Path(output_dir)
    if output_dir.exists() or output_dir.is_symlink():
        raise FileExistsError(output_dir)
    allocation, binding, private_views, recipe = _draft()
    with artifacts.publication_directory(output_dir) as staging:
        artifacts.write_json(staging / 'allocation.json', allocation)
        artifacts.write_json(staging / 'case-views.json', binding)
        artifacts.write_json(staging / run.RECIPE_FILENAME, recipe)
        artifacts.write_json(staging / 'private-case-views.json', private_views)
        pins = dict(allocation_sha256=artifacts.digest(staging / 'allocation.json'),
                    case_views_sha256=allocation['case_views_sha256'])
        artifacts.write_json(staging / 'review.json', dict(
            status='draft_for_review', **pins,
            generation_recipe_sha256=allocation['generation_recipe_sha256'],
            candidate_counts={phase: len(ids) for phase, ids in allocation['candidate_order'].items()},
            carried_in_counts={phase: len(ids) for phase, ids in allocation['carried_in'].items()},
            carried_development_total=len(allocation['carried_in']['development']) + len(allocation['replay_task_ids']),
            development_replay_count=len(allocation['replay_task_ids']),
            replay_review_exceptions=allocation['replay_review_exceptions'],
            reinstated_construction=len(allocation['reinstated_construction_task_ids']),
            private_case_view_count=len(private_views),
            held_out_case_view_count=sum(map(len, binding['held_out_task_sha256'].values())),
            shared_wave_count=allocation['shared_wave_count'],
            fresh_shard_sizes=list(map(len, allocation['fresh_shards'])),
            total_attack_ceiling_usd=round(sum(allocation['shard_max_cost_usd']), 2),
            total_attempt_ceiling_usd=round(sum(allocation['shard_max_cost_usd']) + sum(
                acquisition.ATTEMPTS[stage] * ceiling
                for costs in allocation['editor_max_cost_usd'] for stage, ceiling in costs.items()), 2),
        ))
    return pins


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output_dir', type=Path)
    args = parser.parse_args()
    for name, digest in build_review_bundle(args.output_dir).items():
        print(f'{name}: {digest}')

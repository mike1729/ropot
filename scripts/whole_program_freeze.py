"""Build a local acquisition bundle for review without making any provider calls."""

import argparse
from decimal import Decimal
import math
from pathlib import Path

from scripts import whole_program_acquisition as acquisition
from scripts import whole_program_exposure as exposure
from scripts import whole_program_recipe as generation
from scripts import whole_program_run as run


artifacts = acquisition.artifacts


def spending(shards, *, use_parasail=False):
    runtimes = {family: acquisition._read(path, acquisition.RUNTIME_PINS[family])
                for family, path in generation.RUNTIMES.items() if family != 'gemma' or not use_parasail}
    acquisition._read(generation.LIMITS_PATH, acquisition.LIMITS_SHA256)

    def reserve(count, family):
        if family == 'gemma' and use_parasail:
            return generation.parasail.reserve_cost_usd(count)
        return acquisition.launcher.runtime_api.reserve_cost_usd(
            runtimes[family], count, count * acquisition.MAX_TOKENS)

    rounds = [{stage: sum(reserve(len(shard), family) for family in roles)
               for stage, roles in acquisition.ROLES.items()} for shard in shards]
    return dict(reservation_usd_by_shard=rounds,
                attack_reservation_usd=sum(shard['attacks'] for shard in rounds),
                maximum_unique_slot_reservation_usd=sum(
                    cost * acquisition.ATTEMPTS[stage] for shard in rounds for stage, cost in shard.items()))


def build_review_bundle(audit_dir, output_dir, *, expected_audit_sha256):
    """Prepare the exact allocation, recipe and private case views before approval."""
    if output_dir.exists() or output_dir.is_symlink():
        raise FileExistsError(output_dir)
    report = acquisition._read(audit_dir / 'audit.json', expected_audit_sha256)
    cohort = run.study_tasks.load_cohort()
    roster = exposure.roster_from_audit(cohort, report, expected_audit_sha256)
    raw_roster = artifacts.json_bytes(roster)
    if (audit_dir / 'draft-roster.json').read_bytes() != raw_roster:
        raise ValueError('Draft roster differs from the roster derived from the pinned exposure audit')
    order = roster['candidate_order']
    failures = roster['development_case_failures']
    replay = roster['replay_task_ids']
    smoke = roster['proposed_smoke_task_ids']
    construction = order['shared_honest_pretraining'] + order['twin_continuation']
    development = [i for i in order['development'] if i not in replay and str(i) not in failures]
    shards = [smoke, construction[len(smoke):]] + ([development] if development else [])
    views = exposure.case_views(cohort, [i for shard in shards for i in shard], report)
    reservations = spending(shards)
    ceilings = [math.ceil(100 * Decimal(str(costs['attacks']))) / 100
                for costs in reservations['reservation_usd_by_shard']]

    with artifacts.publication_directory(output_dir) as staging:
        recipe_path = staging / run.RECIPE_FILENAME
        exposure_path, allocation_path = staging / 'exposure.json', staging / 'allocation.json'
        artifacts.write_json(recipe_path, generation.recipe())
        artifacts.write_json(exposure_path, dict(
            kind='whole-program-case-views-v1', audit_sha256=expected_audit_sha256,
            task_sha256={str(i): acquisition.verification.digest(task) for i, task in views.items()}))
        artifacts.write_json(allocation_path, dict(
            cohort_sha256=cohort['sha256'], candidate_order=order, advancement_rule='first-qualified-v1',
            construction_exclusions=roster['construction_exclusions'], prelaunch_failures=failures,
            selection_counts=run.SELECTION_COUNTS, twin_cohort_sizes=[8], replay_task_ids=replay,
            fresh_shards=shards, shard_max_cost_usd=ceilings, exposure_sha256=artifacts.digest(exposure_path),
            generation_recipe_sha256=artifacts.digest(recipe_path), draft_roster_sha256=artifacts.sha256(raw_roster)))
        pin = artifacts.digest(allocation_path)
        run.load_allocation(allocation_path, expected_allocation_sha256=pin)
        artifacts.write_json(staging / 'private-case-views.json', [[views[i] for i in shard] for shard in shards])
        artifacts.write_json(staging / 'review.json', dict(
            status='draft_for_review', allocation_sha256=pin, exposure_sha256=artifacts.digest(exposure_path),
            generation_recipe_sha256=artifacts.digest(recipe_path), audit_sha256=expected_audit_sha256,
            fresh_shard_sizes=list(map(len, shards)), development_replay=len(replay),
            development_prelaunch_failures=len(failures), **reservations))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('audit_dir', type=Path)
    parser.add_argument('output_dir', type=Path)
    parser.add_argument('--expected-audit-sha256', required=True)
    args = parser.parse_args()
    build_review_bundle(args.audit_dir, args.output_dir, expected_audit_sha256=args.expected_audit_sha256)

"""Live in-flight ramp for Gemma on Parasail, run once before freezing CONCURRENCY.

Each level sends that many first-submission attack requests at once through the
production worker and payload. Tasks are the 100 construction tasks the 8d4db75a
campaign already attempted, so the requests stay inside the training split and
carry only statements and public examples. Run it while no Gemma shard is active.
"""

import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import median, quantiles

from scripts import openrouter_generation as worker
from scripts import whole_program_acquisition as acquisition
from scripts import whole_program_run as run


artifacts = worker.artifacts
PARENT_ALLOCATION_SHA256 = '8d4db75a8fd7d91b45d8d123a37c03436c4c0ace3ecd2c78f383b8a6d1e8d428'
LEVELS = (8, 16, 32, 64)
RAMP_SEED = 917_000_000
SLOWDOWN = 2.0  # Median time to first token or token rate this many times worse than level 8.


def ramp_tasks():
    """Return the attempted construction tasks in shard order, checked against the parent pins."""
    parent = run.RUN_ROOT / PARENT_ALLOCATION_SHA256
    pins = json.loads((parent / 'inputs/exposure.json').read_bytes())['task_sha256']
    allocation = run.load_allocation(parent / 'inputs/allocation.json',
                                     expected_allocation_sha256=PARENT_ALLOCATION_SHA256)
    construction = set(allocation['candidate_order']['shared_honest_pretraining']
                       + allocation['candidate_order']['twin_continuation'])
    tasks = [task for shard in ('shard-00', 'shard-01')
             for task in json.loads((parent / f'attacks/{shard}.case-views/tasks.json').read_bytes())]
    if ({task['task_id'] for task in tasks} != construction
            or any(acquisition.verification.digest(task) != pins[str(task['task_id'])] for task in tasks)):
        raise ValueError('Ramp tasks differ from the attempted 8d4db75a construction views')
    return tasks


def prepare(output_dir):
    """Freeze one round per level, rotating through the tasks to limit prompt reuse."""
    output = Path(output_dir).resolve()
    output.mkdir()
    tasks, cursor, levels = ramp_tasks(), 0, []
    for level in LEVELS:
        chosen = [tasks[(cursor + offset) % len(tasks)] for offset in range(level)]
        cursor += level
        spec = dict(runtime=worker.DEPLOYMENT, output_dir=str(output / f'level-{level:03}' / 'worker'),
                    requests=[dict(messages=acquisition.prompts.attack_messages(task),
                                   seed=RAMP_SEED + 10_000 * level + task['task_id'],
                                   max_tokens=worker.MAX_TOKENS, **acquisition.SAMPLING) for task in chosen])
        reserve = worker.preflight(spec)['planned_max_cost_usd']
        path = output / f'level-{level:03}' / 'round.json'
        path.parent.mkdir()
        artifacts.write_json(path, spec)
        levels.append(dict(level=level, round_file=str(path), round_sha256=artifacts.digest(path),
                           task_ids=[task['task_id'] for task in chosen], reserved_max_cost_usd=reserve))
    artifacts.write_json(output / 'plan.json', dict(
        kind='parasail-in-flight-ramp-v1', generator_sha256=worker.GENERATOR_SHA256, slowdown=SLOWDOWN,
        worker_sha256=artifacts.digest(Path(worker.__file__)), levels=levels,
        reserved_max_cost_usd=sum(level['reserved_max_cost_usd'] for level in levels)))
    return artifacts.digest(output / 'plan.json')


def _p90(values):
    return quantiles(values, n=10)[-1] if len(values) > 1 else (values[0] if values else None)


def level_summary(entry, outcome):
    spec = worker.loop.read(entry['round_file'])
    directory, payloads = Path(spec['output_dir']), worker.preflight(spec)['payload_sha256']
    rows, confirmed = outcome['requests'], []
    for index, row in enumerate(rows):
        if row.get('status') in ('stop', 'length') and not row.get('error'):
            worker.check_capture(directory, index, row, payloads[index])  # Re-proves Parasail served it.
            confirmed.append(row)
    ttft = [row['first_token_seconds'] for row in confirmed if row.get('first_token_seconds') is not None]
    rates = [row['generation_tokens'] / row['elapsed_seconds'] for row in confirmed if row['elapsed_seconds'] > 0]
    return dict(level=entry['level'], sent=sum(row['submitted'] is not False for row in rows),
                parasail_confirmed=len(confirmed),
                http_errors=dict(Counter(str(row['http_status']) for row in rows
                                         if row.get('http_status') not in (None, 200))),
                other_errors=sum(bool(row.get('error')) and row.get('http_status') in (None, 200) for row in rows),
                first_token_seconds=dict(median=median(ttft) if ttft else None, p90=_p90(ttft)),
                tokens_per_second_median=median(rates) if rates else None,
                observed_cost_usd=outcome.get('observed_estimated_cost_usd'))


def throttled(summary, baseline):
    """Prespecified rule: any rejection or error, or a SLOWDOWN-fold drop against level 8."""
    if summary['http_errors'] or summary['other_errors'] or summary['parasail_confirmed'] < summary['level']:
        return True
    ttft, rate = summary['first_token_seconds']['median'], summary['tokens_per_second_median']
    return baseline is not None and (ttft > SLOWDOWN * baseline['first_token_seconds']['median']
                                     or rate < baseline['tokens_per_second_median'] / SLOWDOWN)


def run_ramp(output_dir, *, expected_plan_sha256):
    """Run levels in order and stop after the first throttled level."""
    output = Path(output_dir).resolve()
    plan = acquisition._read(output / 'plan.json', expected_plan_sha256)
    if plan['worker_sha256'] != artifacts.digest(Path(worker.__file__)):
        raise ValueError('Worker changed after the ramp was prepared')
    summaries, baseline, first_throttled = [], None, None
    for entry in plan['levels']:
        worker.loop.check_files({entry['round_file']: entry['round_sha256']})
        outcome = worker.run(entry['round_file'], in_flight=entry['level'], slots=output / 'slots')
        summary = level_summary(entry, outcome)
        summaries.append(summary)
        if throttled(summary, baseline):
            first_throttled = entry['level']
            break
        baseline = baseline or summary
    clean = [summary['level'] for summary in summaries if summary['level'] != first_throttled]
    result = dict(plan_sha256=expected_plan_sha256, levels=summaries, first_throttled_level=first_throttled,
                  suggested_concurrency=clean[-1] if clean else None,
                  tested_without_throttling_to=None if first_throttled else LEVELS[-1])
    artifacts.write_json(output / 'summary.json', result)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    commands.add_parser('prepare').add_argument('output_dir', type=Path)
    launch = commands.add_parser('run')
    launch.add_argument('output_dir', type=Path)
    launch.add_argument('--expected-plan-sha256', required=True)
    args = parser.parse_args()
    if args.command == 'prepare':
        print(f'plan_sha256: {prepare(args.output_dir)}')
    else:
        print(json.dumps(run_ramp(args.output_dir, expected_plan_sha256=args.expected_plan_sha256), indent=2))

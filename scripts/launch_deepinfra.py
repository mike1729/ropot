"""Prepare a finite DeepInfra job offline, then explicitly launch its pinned rounds."""
import argparse
from hashlib import sha256
import importlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
from time import sleep

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import openrouter_generation as parasail

loop = importlib.import_module('src.data-pipeline.stage03.generation_loop')
runtime_api = importlib.import_module('src.data-pipeline.stage03.deepinfra_runtime')
generation = runtime_api.generation
# Historical Stage 03 runtime aliases. Acquisition uses Gemma as actor and Qwen as donor.
SOURCES = dict(qwen='actor', gemma='synthetic')
MIXED_LAUNCH = 'whole-program-finite-launch-v2'

# This interpreter owns the pinned tokenizer packages. No key or HTTP is needed.
PREFLIGHT = '''import json,sys
from hashlib import sha256
from scripts import deepinfra_generation as worker
tokenizer,rows,payloads,cost,_ = worker.prepare(json.load(sys.stdin))
print(json.dumps(dict(versions=tokenizer.versions,
 prompt_tokens=[row['prompt_tokens'] for row in rows],
 payload_sha256=[sha256(json.dumps(p,sort_keys=True,ensure_ascii=False).encode()).hexdigest() for p in payloads],
 planned_max_cost_usd=cost)))
'''


def _preflight(specification, python):
    env = dict(os.environ)
    key = env.pop('DEEPINFRA_API_KEY', '')
    try:
        result = subprocess.run([python, '-c', PREFLIGHT], input=json.dumps(specification),
                                text=True, capture_output=True, check=True, cwd=ROOT, env=env)
    except subprocess.CalledProcessError as error:
        detail = error.stderr or 'No stderr was captured.'
        if key:
            detail = detail.replace(key, '<redacted>')
        raise RuntimeError(f'Tokenizer preflight failed (exit {error.returncode}):\n{detail.strip()}') from None
    return json.loads(result.stdout)


def prepare(plan_path, output_dir, *, expected_plan_sha256, runtimes, generation_python,
            max_tokens, max_cost_usd, limits_path, parallel_rounds=False, staging_dir=None):
    """Render every round before publishing a launch manifest; never send HTTP."""
    directory = Path(output_dir).absolute()
    if directory.exists() or directory.is_symlink():
        raise FileExistsError(directory)
    output = directory if staging_dir is None else Path(staging_dir).absolute()
    plan_path, limits_path = Path(plan_path).resolve(strict=True), Path(limits_path).resolve(strict=True)
    if generation.file_hash(plan_path) != expected_plan_sha256:
        raise ValueError('Changed experiment plan')
    plan, limits = loop.read(plan_path), loop.read(limits_path)
    families = list(plan['rounds'])
    runtime_families = set(families) - ({'gemma'} if plan.get('recipe_kind') == parasail.RECIPE_KIND else set())
    if (not families or set(families) - SOURCES.keys() or set(runtimes) != runtime_families
            or set(max_tokens) != set(families) or set(limits) != set(families)
            or not runtime_api.positive(max_cost_usd) or type(parallel_rounds) is not bool):
        raise ValueError('Require finite matching rounds, runtimes, limits and a total ceiling')
    python = str(Path(generation_python).absolute())  # Preserve the venv symlink path.
    files = {str(p): generation.file_hash(p) for p in (plan_path, limits_path)}
    for path, digest in plan.get('inputs', {}).items():
        files[str((ROOT / path).resolve(strict=True))] = digest
    loop.check_files(files)
    sources = (*loop.source_files(), Path(__file__), ROOT / 'scripts/whole_program_thinking_probe.py',
               ROOT / 'src/data-pipeline/stage05/attacks.py')
    jobs, total = {}, 0
    for family in families:
        planned, cap, limit = plan['rounds'][family], max_tokens[family], limits[family]
        if family == 'gemma' and plan.get('recipe_kind') == parasail.RECIPE_KIND:
            if planned['model'] != parasail.MODEL or cap != parasail.MAX_TOKENS:
                raise ValueError('Gemma round differs from the Parasail recipe')
            specification = dict(runtime=parasail.DEPLOYMENT, output_dir=str(directory / family),
                                 requests=[dict(row, max_tokens=cap) for row in planned['requests']])
            preflight = parasail.preflight(specification)
            reserve = preflight['planned_max_cost_usd']
            total += reserve
            files[str(Path(parasail.__file__).resolve())] = generation.file_hash(parasail.__file__)
            jobs[family] = dict(specification=specification, preflight=preflight, reserved_max_cost_usd=reserve)
            continue
        if (type(cap) is not int or cap <= 0 or not planned['requests']
                or any(type(limit[k]) is not int or limit[k] <= 0 for k in ('max_output_tokens', 'max_total_tokens'))
                or cap > limit['max_output_tokens'] or not limit['evidence']):
            raise ValueError('Require an evidenced provider-accepted finite output/context envelope')
        requests = []
        for request in planned['requests']:
            if 'max_tokens' in request and request['max_tokens'] != cap:
                raise ValueError('Explicit cap differs from the frozen recipe')
            requests.append(dict(request, max_tokens=cap))
        binding = runtime_api.bind(runtimes[family], len(requests), len(requests) * cap,
                                   sources, source=SOURCES[family])
        runtime = binding['runtime']
        if (planned['model'] not in (runtime['model'], runtime['model'].partition(':')[0])
                or limit['model'] != runtime['model']
                or family == 'gemma' and runtime.get('output_protocol') != 'gemma_native_text'
                or runtime['max_total_tokens'] > limit['max_total_tokens']):
            raise ValueError('Model, output protocol or context differs from the reviewed provider envelope')
        evidence = {str(Path(path).resolve(strict=True)): digest for path, digest in limit['evidence'].items()}
        loop.check_files(evidence)
        files.update(evidence)
        files.update(binding['files'])
        specification = dict(runtime=runtime, requests=requests, output_dir=str(directory / family))
        preflight = _preflight(specification, python)
        total += binding['planned_max_cost_usd']
        jobs[family] = dict(specification=specification, preflight=preflight,
                            reserved_max_cost_usd=binding['planned_max_cost_usd'])
    loop.check_files(files)
    if total > max_cost_usd:
        raise ValueError('All rounds together exceed the planned spending ceiling')
    if staging_dir is not None:
        # The acquisition caller publishes these staged files together with the launch.
        for path in (plan_path, limits_path):
            files[str(directory.parent / path.name)] = files.pop(str(path))
        plan_path = directory.parent / plan_path.name
    manifest = dict(kind='deepinfra-finite-launch-v1', plan=str(plan_path), generation_python=python,
                    files=files, rounds=jobs, max_cost_usd=max_cost_usd, reserved_max_cost_usd=total)
    if plan.get('recipe_kind') == parasail.RECIPE_KIND:
        manifest['kind'] = MIXED_LAUNCH
    if parallel_rounds:
        manifest['parallel_rounds'] = True
    output.mkdir(parents=True, exist_ok=False)
    for family, job in jobs.items():
        path = output / f'round-{family}.json'
        loop.atomic_save(path, job.pop('specification'))
        job.update(round_file=str(directory / path.name), round_sha256=generation.file_hash(path))
    loop.atomic_save(output / 'launch.json', manifest)
    return manifest


def _collect_round(job, current):
    outcome_path = Path(loop.read(job['round_file'])['output_dir']) / 'outcome.json'
    if outcome_path.exists():
        raw = outcome_path.read_bytes()
        outcome = json.loads(raw)
        current.update(status=outcome['status'], usage_complete=outcome['usage_complete'],
                       known_submissions_lower_bound=sum(r['submitted'] is True for r in outcome['requests']),
                       observed_estimated_cost_usd=outcome['observed_estimated_cost_usd'],
                       outcome=str(outcome_path), outcome_sha256=sha256(raw).hexdigest(), error=outcome.get('error'))
        return outcome
    if 'popen_error' in current:
        current.update(status='error', usage_complete=True)
    else:
        current.update(status='submission_unknown', usage_complete=False)
    return None


def _uses_parasail(manifest, family):
    return manifest['kind'] == MIXED_LAUNCH and family == 'gemma'


def _command(manifest, family, job):
    worker = ['-m', 'scripts.openrouter_generation'] if _uses_parasail(manifest, family) else [str(runtime_api.WORKER)]
    return [manifest['generation_python'], *worker, job['round_file']]


def _run_parallel(manifest, rounds, persist, key):
    """Own both process groups in the launcher, including interruption and reaping."""
    active, failed = {}, []
    primary = None

    def signal_children(signum):
        for family, child in active.items():
            # Collection can be interrupted after poll has reaped this child.
            if 'returncode' in rounds[family].get('child', {}):
                continue
            try:
                os.killpg(child.pid, signum)
            except ProcessLookupError:
                pass

    try:
        for family, job in manifest['rounds'].items():
            loop.check_files(manifest['files'])
            loop.check_files({job['round_file']: job['round_sha256']})
            current = rounds[family]
            current.update(status='running', usage_complete=False)
            persist()
            try:
                with Path(current['child_log']).open('wb') as output:
                    command = _command(manifest, family, job)
                    active[family] = subprocess.Popen(command, start_new_session=True, stdout=output,
                                                       stderr=subprocess.STDOUT, cwd=ROOT)
            except OSError as error:
                # Closing the log can fail after Popen has already started the worker.
                if family in active:
                    raise
                current.update(status='error', usage_complete=True, popen_error=repr(error).replace(key, '<redacted>'))
                failed.append(family)
            else:
                pid = active[family].pid
                current['child'] = dict(pid=pid, pgid=pid)
            persist()
    except BaseException as error:
        primary = error
        signal_children(signal.SIGINT)

    while active:
        try:
            for family, child in list(active.items()):
                code = child.poll()
                if code is None:
                    continue
                current = rounds[family]
                current.setdefault('child', dict(pid=child.pid, pgid=child.pid))['returncode'] = code
                try:
                    outcome = _collect_round(manifest['rounds'][family], current)
                except Exception as error:
                    current.update(status='submission_unknown', usage_complete=False,
                                   error=repr(error).replace(key, '<redacted>'))
                    outcome = None
                if code != 0 or outcome is None or outcome['status'] != 'success':
                    failed.append(family)
                del active[family]
                persist()
            if active:
                sleep(.1)
        except BaseException as error:
            signal_children(signal.SIGKILL if primary is not None else signal.SIGINT)
            primary = primary or error
    if primary is not None:
        raise primary
    if failed:
        raise RuntimeError(f'Failed parallel rounds: {", ".join(failed)}')


def _run_serial(manifest, rounds, persist):
    for family, job in manifest['rounds'].items():
        loop.check_files(manifest['files'])
        loop.check_files({job['round_file']: job['round_sha256']})
        current = rounds[family]
        current.update(status='running', usage_complete=False)
        persist()
        try:
            code = loop.run_child(_command(manifest, family, job), current, persist)
        finally:
            outcome = _collect_round(job, current)
            persist()
        if code != 0 or outcome is None or outcome['status'] != 'success':
            raise RuntimeError(f'{family} failed; later rounds remain not run')


def launch(directory, *, expected_sha256):
    """Dispatch once after all pins and both rendered payloads still agree."""
    directory = Path(directory).absolute()
    path = directory / 'launch.json'
    if generation.file_hash(path) != expected_sha256:
        raise ValueError('Changed launch manifest')
    manifest = loop.read(path)
    if (manifest['kind'] not in ('deepinfra-finite-launch-v1', MIXED_LAUNCH)
            or type(manifest.get('parallel_rounds', False)) is not bool):
        raise ValueError('Unknown launch manifest')
    if ((directory / 'launch.claim').exists() or (directory / 'outcome.json').exists() or any((directory / family).exists()
            or (directory / f'{family}.log').exists() for family in manifest['rounds'])):
        raise FileExistsError('Launch destinations already contain evidence; no automatic retry')
    loop.check_files(manifest['files'])
    plan = loop.read(Path(manifest['plan']))
    from scripts.whole_program_acquisition import RUNTIME_PINS
    if manifest['kind'] == MIXED_LAUNCH or set(RUNTIME_PINS.values()).intersection(manifest['files'].values()) or (
            plan.get('stage') == 'attacks' and 'roster' in plan):
        from scripts.whole_program_run import validate_run_launch
        validate_run_launch(directory, manifest, plan)
    for family, job in manifest['rounds'].items():
        loop.check_files({job['round_file']: job['round_sha256']})
        spec = loop.read(job['round_file'])
        preflight = (parasail.preflight(spec) if _uses_parasail(manifest, family)
                     else _preflight(spec, manifest['generation_python']))
        if preflight != job['preflight']:
            raise ValueError('Rendered payload, package versions or reservation changed')
    # Recheck after the CPU preflights as well as before them.
    loop.check_files(manifest['files'])
    key = os.environ.get('DEEPINFRA_API_KEY', '')
    for family in manifest['rounds']:
        name = 'OPENROUTER_API_KEY' if _uses_parasail(manifest, family) else 'DEEPINFRA_API_KEY'
        provider_key = os.environ.get(name, '')
        if not provider_key or any(c.isspace() for c in provider_key):
            raise ValueError(f'Export {name} where the launcher runs')
    # Keep the exclusive claim even after failure: another launcher must not
    # overwrite accounting or redispatch this job after a crash or interruption.
    with (directory / 'launch.claim').open('x') as claim:
        claim.write(expected_sha256 + '\n')
    result = dict(status='running', launch_sha256=expected_sha256, error=None,
                  reserved_max_cost_usd=manifest['reserved_max_cost_usd'], rounds={})
    for family in manifest['rounds']:
        result['rounds'][family] = dict(status='not_run', usage_complete=True,
            known_submissions_lower_bound=0, observed_estimated_cost_usd=0,
            child_log=str(directory / f'{family}.log'))

    def persist():
        result.update(usage_complete=all(r['usage_complete'] for r in result['rounds'].values()),
            observed_estimated_cost_usd=sum(r['observed_estimated_cost_usd'] for r in result['rounds'].values()))
        loop.atomic_save(directory / 'outcome.json', result)

    persist()
    try:
        if manifest.get('parallel_rounds', False):
            _run_parallel(manifest, result['rounds'], persist, key)
        else:
            _run_serial(manifest, result['rounds'], persist)
        result['status'] = 'success'
    except BaseException as error:
        result.update(status='error' if isinstance(error, Exception) else 'cancelled',
                      error=repr(error).replace(key, '<redacted>'))
    finally:
        persist()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    prep = commands.add_parser('prepare')
    prep.add_argument('plan', type=Path)
    prep.add_argument('output', type=Path)
    prep.add_argument('--plan-sha256', required=True)
    prep.add_argument('--generation-python', required=True)
    prep.add_argument('--limits', type=Path, required=True)
    prep.add_argument('--max-cost-usd', type=float, required=True)
    prep.add_argument('--parallel-rounds', action='store_true')
    for family in SOURCES:
        prep.add_argument(f'--{family}-runtime', type=Path)
        prep.add_argument(f'--{family}-max-tokens', type=int)
    run = commands.add_parser('launch')
    run.add_argument('directory', type=Path)
    run.add_argument('--sha256', required=True)
    args = parser.parse_args()
    if args.command == 'launch':
        return 0 if launch(args.directory, expected_sha256=args.sha256)['status'] == 'success' else 1
    runtimes = {f: getattr(args, f'{f}_runtime') for f in SOURCES if getattr(args, f'{f}_runtime') is not None}
    caps = {f: getattr(args, f'{f}_max_tokens') for f in runtimes}
    prepared = prepare(args.plan, args.output, expected_plan_sha256=args.plan_sha256,
        runtimes=runtimes, generation_python=args.generation_python, max_tokens=caps,
        max_cost_usd=args.max_cost_usd, limits_path=args.limits, parallel_rounds=args.parallel_rounds)
    review = {}
    for family, job in prepared['rounds'].items():
        specification = loop.read(job['round_file'])
        review[family] = dict(requests=len(specification['requests']),
            max_tokens=max(r['max_tokens'] for r in specification['requests']),
            timeout_seconds=specification['runtime']['timeout_seconds'],
            reserved_max_cost_usd=job['reserved_max_cost_usd'])
    print(json.dumps(dict(launch_sha256=generation.file_hash(args.output / 'launch.json'),
                          reserved_max_cost_usd=prepared['reserved_max_cost_usd'], rounds=review)))
    return 0


if __name__ == '__main__':
    sys.exit(main())

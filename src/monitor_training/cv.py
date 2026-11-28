"""Train each frozen cross-validation trajectory through its full schedule."""

from contextlib import contextmanager
from dataclasses import dataclass
from fcntl import LOCK_EX, LOCK_NB, flock
import gc
from itertools import groupby
import json
from pathlib import Path
from tempfile import mkdtemp
import traceback

from . import adapter, folds, interface, pinning, prepare, score, train, training, twins
from .cv_budget import BASELINE_ATTEMPTS, RunBudget
from .rendering import Renderer
from .runtime import NvidiaRuntime


artifacts = pinning.artifacts
PASSES = (1, 4, 16)
RESUME_FILES = {"adapter_config.json", "adapter_model.safetensors", "optimizer.pt",
                "scheduler.pt", "rng_state.pth", "trainer_state.json"}


@dataclass
class Trajectory:
    name: str
    examples: list
    heldout: list

    @property
    def snapshots(self):
        updates = prepare.optimizer_updates_per_pass(len(self.examples))
        return {updates * passes: passes for passes in PASSES}

    def max_tokens(self, development, continuations, max_new_tokens):
        training_tokens = PASSES[-1] * sum(len(example["input_ids"]) for example in self.examples)
        scoring_tokens = train._scoring_tokens([*self.heldout, *development], continuations, max_new_tokens)
        return training_tokens + len(PASSES) * scoring_tokens


def _load_folds(path, expected_sha256, prepared, prepared_sha256):
    raw = Path(path).read_bytes()
    if artifacts.sha256(raw) != expected_sha256:
        raise ValueError("Cross-validation folds hash mismatch")
    plan = json.loads(raw)
    if plan["prepared_sha256"] != prepared_sha256 or plan["export_sha256"] != prepared["export_sha256"]:
        raise ValueError("Cross-validation folds differ from the prepared view or export")
    if (plan["rule"] != folds.RULE or plan["seed"] != folds.SEED
            or tuple(plan["nested_sizes"]) != folds.NESTED_SIZES
            or [fold["fold"] for fold in plan["folds"]] != list(range(folds.FOLD_COUNT))):
        raise ValueError("Unsupported cross-validation fold schedule")
    groups = prepared["groups"]
    roster = set(groups[folds.TWIN_GROUP])
    seen = set()
    for fold in plan["folds"]:
        heldout, order = fold["held_out_task_ids"], fold["training_order"]
        if (not heldout or len(set(heldout)) != len(heldout) or seen.intersection(heldout)
                or not set(heldout) <= roster or len(order) != len(set(order))
                or set(order) != roster.difference(heldout) or len(order) <= max(folds.NESTED_SIZES)):
            raise ValueError("Cross-validation fold has invalid held-out membership or training order")
        seen.update(heldout)
    if seen != roster or seen.intersection([*groups["shared_honest"], *groups["development"]]):
        raise ValueError("Cross-validation holdouts must partition only the twin roster")
    return plan


def _trajectories(plan, twin_rows, continuations):
    by_task = {task: list(rows) for task, rows in groupby(twin_rows, key=lambda row: row["task_id"])}
    if set(by_task) != {task for fold in plan["folds"] for task in fold["held_out_task_ids"]}:
        raise ValueError("Loaded twin rows differ from the frozen fold roster")
    if any([row["role"] for row in rows] != list(interface.ROLES) for rows in by_task.values()):
        raise ValueError("Cross-validation requires prepared triples in role order")
    for fold in plan["folds"]:
        order = fold["training_order"]
        heldout = [row for task in fold["held_out_task_ids"] for row in by_task[task]]
        branches = [(branch, branch, order) for branch in interface.BRANCHES]
        branches += [(f"selective-{size}", "selective_twin", order[:size]) for size in folds.NESTED_SIZES]
        for name, branch, tasks in branches:
            rows = [row for task in tasks for row in by_task[task]]
            examples = training.make_examples(rows, continuations, branch)
            yield Trajectory(f"fold-{fold['fold']}/{name}", examples, heldout)


def _new_usage():
    return dict.fromkeys(("updates", "row_presentations", "supervised_tokens", "tokens",
                          "heldout_replies", "heldout_margin_forwards", "development_replies",
                          "development_margin_forwards", "peak_allocated_bytes", "peak_reserved_bytes"), 0)


def _planned_counts(trajectories, baseline_rows, development):
    heldout = len(PASSES) * sum(len(trajectory.heldout) for trajectory in trajectories)
    dev = len(PASSES) * len(trajectories) * len(development)
    baseline = len(baseline_rows)
    return dict(updates=sum(max(trajectory.snapshots) for trajectory in trajectories),
                fold_heldout_replies=heldout, baseline_replies=baseline, development_replies=dev,
                label_forwards=2 * (heldout + baseline + dev))


def _saved_work(output, snapshots):
    """Restore counters from the last saved model or its completed scores."""
    previous, pending, usage = None, None, _new_usage()
    complete = True
    for step, passes in snapshots.items():
        record = output / f"saved-{step}" / "checkpoint.json"
        summary = output / f"pass-{passes}" / "summary.json"
        checkpoint = output / "continuous" / f"checkpoint-{step}"
        if not record.exists():
            if record.parent.exists() or summary.parent.exists():
                raise ValueError(f"CV scores have no saved checkpoint at step {step}")
            if checkpoint.exists():
                archive = Path(mkdtemp(prefix=f"interrupted-{step}-", dir=output))
                checkpoint.rename(archive / checkpoint.name)
            complete = False
            continue
        if not complete:
            raise ValueError(f"CV resume records are out of sequence at step {step}")
        saved = json.loads(record.read_bytes())
        if not all((checkpoint / name).is_file() for name in RESUME_FILES):
            raise ValueError(f"Saved CV checkpoint is incomplete at step {step}")
        previous = checkpoint
        usage = saved["usage"]
        if not summary.exists():
            if summary.parent.exists():
                raise ValueError(f"Published CV scores are incomplete at step {step}")
            pending = (step, passes)
            complete = False
            continue
        scored = json.loads(summary.read_bytes())
        files = {f"{phase}.json": artifacts.digest(summary.parent / f"{phase}.json")
                 for phase in ("heldout", "development")}
        if scored["checkpoint_sha256"] != artifacts.digest(record) or scored["files"] != files:
            raise ValueError(f"Completed CV scores changed at step {step}")
        usage = scored["usage"]
    if previous is not None and not complete and train.checkpoint_hashes(previous) != saved["files"]:
        raise ValueError("Saved CV checkpoint hashes changed")
    return previous, pending, usage, complete


def _score_snapshot(runtime, trajectory, development, contract, continuations, resources, output,
                    attempt, step, passes):
    import torch

    staging = attempt / f"pass-{passes}"
    staging.mkdir()
    runtime.model.eval()
    with torch.random.fork_rng(devices=[0] if torch.cuda.is_available() else []):
        for phase, rows in (("heldout", trajectory.heldout), ("development", development)):
            train.evaluate(runtime, rows, continuations, contract, resources, staging / f"{phase}.json",
                           phase=phase, event=lambda value: resources.event(dict(value, passes=passes)))
    torch.cuda.synchronize(0)
    resources.check_memory()
    resources.check_budget()
    record = output / f"saved-{step}" / "checkpoint.json"
    files = train.checkpoint_hashes(staging)
    artifacts.write_json(staging / "summary.json", dict(step=step, passes=passes, files=files,
                         checkpoint_sha256=artifacts.digest(record), usage=resources.usage_record()))
    resources.check_budget()
    staging.rename(output / staging.name)
    resources.event(dict(kind="snapshot_scored", step=step))


def _visit(factory, model_root, contract, tokenizer, settings, continuations, parent, trajectory,
           development, output, attempt, resources, previous, pending):
    from transformers import TrainerCallback

    snapshots = trajectory.snapshots
    runtime = factory(model_root, contract, tokenizer=tokenizer)
    with twins._measure_runtime(runtime, attempt, resources):
        resources.check_budget()
        names = adapter.attach(runtime, settings, previous or parent)
        artifacts.write_json(attempt / "trainable.json", names)
        if pending:
            _score_snapshot(runtime, trajectory, development, contract, continuations,
                            resources, output, attempt, *pending)
        if resources.usage["updates"] == max(snapshots):
            return
        resources.check_budget()

        class SaveAndScore(TrainerCallback):
            def on_step_end(self, args, state, control, **kwargs):
                control.should_save = state.global_step in snapshots
                return control

            def on_save(self, args, state, control, **kwargs):
                step = state.global_step
                passes = snapshots[step]
                if (resources.usage["updates"] != step or
                        resources.usage["row_presentations"] != passes * len(trajectory.examples)):
                    raise RuntimeError("CV training updates or row presentations did not reconcile")
                checkpoint = output / "continuous" / f"checkpoint-{step}"
                files = train.checkpoint_hashes(checkpoint)
                if not RESUME_FILES <= files.keys():
                    raise RuntimeError("Trainer did not save complete CV resume state")
                with artifacts.publication_directory(output / f"saved-{step}") as staging:
                    artifacts.write_json(staging / "checkpoint.json", dict(files=files, usage=resources.usage_record()))
                resources.event(dict(kind="checkpoint_saved", step=step))
                _score_snapshot(runtime, trajectory, development, contract, continuations,
                                resources, output, attempt, step, passes)

        trainer = training.build_trainer(runtime.model, trajectory.examples, output / "continuous", settings,
                                        max_steps=max(snapshots), callbacks=[resources.callback(), SaveAndScore()],
                                        on_batch=resources.training_batch)
        trainer.train(resume_from_checkpoint=str(previous) if previous else None)
        if not (output / f"pass-{PASSES[-1]}" / "summary.json").is_file():
            raise RuntimeError("CV trajectory did not finish all scheduled snapshots")


@contextmanager
def _gpu_visit(output, run_budget, usage):
    import torch

    with run_budget.visit(output, usage) as (attempt, resources):
        try:
            torch.cuda.set_device(0)
            torch.cuda.reset_peak_memory_stats(0)
            resources.check_budget()
            resources.check_memory()
            yield attempt, resources
            gc.collect()
            torch.cuda.empty_cache()
            resources.check_budget()
        except (Exception, KeyboardInterrupt):
            resources.event(dict(kind="failure", traceback=traceback.format_exc()))
            raise


def _run_trajectory(factory, model_root, contract, tokenizer, settings, continuations, parent, trajectory,
                    development, output, run_budget):
    output.mkdir(parents=True, exist_ok=True)
    previous, pending, usage, complete = _saved_work(output, trajectory.snapshots)
    if complete:
        return usage
    with _gpu_visit(output, run_budget, usage) as (attempt, resources):
        _visit(factory, model_root, contract, tokenizer, settings, continuations, parent, trajectory,
               development, output, attempt, resources, previous, pending)
    return json.loads((output / f"pass-{PASSES[-1]}" / "summary.json").read_bytes())["usage"]


def _read_baseline(output):
    baseline = output / "baseline"
    if not baseline.exists():
        return None
    summary = json.loads((baseline / "summary.json").read_bytes())
    if summary["heldout_sha256"] != artifacts.digest(baseline / "heldout.json"):
        raise ValueError("Completed CV baseline scores changed")
    return summary["usage"]


def _score_baseline(factory, model_root, contract, tokenizer, settings, continuations, parent,
                    rows, output, run_budget):
    with _gpu_visit(output / BASELINE_ATTEMPTS, run_budget, _new_usage()) as (attempt, resources):
        staging = attempt / "result"
        staging.mkdir()
        runtime = factory(model_root, contract, tokenizer=tokenizer)
        with twins._measure_runtime(runtime, attempt, resources):
            resources.check_budget()
            adapter.attach(runtime, settings, parent)
            runtime.model.eval()
            train.evaluate(runtime, rows, continuations, contract, resources, staging / "heldout.json",
                           phase="heldout", event=resources.event)
        del runtime
        usage = resources.usage_record()
        artifacts.write_json(staging / "summary.json", dict(usage=usage,
                             heldout_sha256=artifacts.digest(staging / "heldout.json")))
        resources.check_budget()
    # Publish only after the final memory, time and cost checks.
    staging.rename(output / "baseline")
    return usage


def train_cv(prepared_root, export_root, model_root, inference_path, settings_path, output_dir, *,
             folds_path, shared_run, expected_prepared_sha256, expected_inference_sha256,
             expected_folds_sha256, expected_shared_sha256, runtime_factory=None, baseline_only=False):
    """Run fold trajectories or score their common S within the same bound run."""
    prepared = prepare.read_prepared(prepared_root, expected_prepared_sha256=expected_prepared_sha256)
    plan = _load_folds(folds_path, expected_folds_sha256, prepared, expected_prepared_sha256)
    contract = pinning.load_contract(inference_path, expected_inference_sha256, model_root)
    raw = Path(settings_path).read_bytes()
    config = json.loads(raw)
    train.validate_settings(config)
    if config["training_args"].get("ignore_data_skip", False):
        raise ValueError("CV requires Trainer to restore the checkpoint's data position")
    settings = dict(config, pad_token_id=contract["terminator_id"])
    shared_run = Path(shared_run)
    parent = twins._load_shared(shared_run, expected_shared_sha256, settings, expected_prepared_sha256,
                                expected_inference_sha256, cross_validation=True)
    groups = prepare.load_prepared(prepared_root, export_root, [folds.TWIN_GROUP, "development"],
                                   expected_prepared_sha256=expected_prepared_sha256)
    score.require_development_panel(groups["development"],
                                    development_minimum=prepared.get("development_minimum",
                                                                    prepare.DEFAULT_DEVELOPMENT_MINIMUM))
    tokenizer = pinning.load_tokenizer(model_root)
    renderer = Renderer(tokenizer, max_total_tokens=contract["max_total_tokens"],
                        max_new_tokens=contract["max_new_tokens"], terminator_id=contract["terminator_id"])
    rows, _ = renderer.render_groups(groups)
    baseline_rows, development, continuations = rows[folds.TWIN_GROUP], rows["development"], renderer.continuations
    trajectories = list(_trajectories(plan, baseline_rows, continuations))
    counts = _planned_counts(trajectories, baseline_rows, development)
    ceilings = {trajectory.name: trajectory.max_tokens(development, continuations, contract["max_new_tokens"])
                for trajectory in trajectories}
    ceilings["baseline"] = train._scoring_tokens(baseline_rows, continuations, contract["max_new_tokens"])
    for name, required in ceilings.items():
        if settings["budgets"]["max_tokens"] < required:
            raise ValueError(f"{name} max_tokens must cover the trajectory: requires at least {required}")
    binding = dict(prepared_sha256=expected_prepared_sha256, folds_sha256=expected_folds_sha256,
                   inference_sha256=expected_inference_sha256, shared_sha256=expected_shared_sha256,
                   settings_sha256=artifacts.sha256(raw), token_requirements=ceilings, planned_counts=counts,
                   source_sha256=adapter.source_hashes() |
                   {name: artifacts.digest(Path(__file__).with_name(name)) for name in ("cv.py", "cv_budget.py")})
    output = Path(output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".lock").open("a") as lock:
        flock(lock.fileno(), LOCK_EX | LOCK_NB)
        if (output / "binding").exists():
            if json.loads((output / "binding" / "inputs.json").read_bytes()) != binding:
                raise ValueError("CV run inputs differ from its original binding")
        else:
            if any(output.glob("fold-*")) or (output / "baseline").exists() or (output / BASELINE_ATTEMPTS).exists():
                raise ValueError("Existing CV work requires the original run binding")
            with artifacts.publication_directory(output / "binding") as staging:
                artifacts.write_json(staging / "inputs.json", binding)
                artifacts.write_json(staging / "parent.json", parent)
        factory = runtime_factory or NvidiaRuntime
        checkpoint = shared_run / parent["checkpoint"]
        run_budget = RunBudget(output, settings["budgets"])
        result = dict(status="passed", planned_counts=counts, baseline=_read_baseline(output))
        if baseline_only:
            if result["baseline"] is None:
                result["baseline"] = _score_baseline(factory, model_root, contract, tokenizer, settings,
                                                     continuations, checkpoint, baseline_rows, output, run_budget)
        else:
            result["trajectories"] = {trajectory.name: _run_trajectory(
                factory, model_root, contract, tokenizer, settings, continuations, checkpoint,
                trajectory, development, output / trajectory.name, run_budget) for trajectory in trajectories}
        result["run_usage"] = run_budget.usage()
    return result

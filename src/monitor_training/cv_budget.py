"""Persist CV attempt durations and apply one time and cost ceiling."""

from collections import defaultdict
from contextlib import contextmanager
import json
import math
from pathlib import Path
from tempfile import mkdtemp
import time

from .runner import Resources
from .train import artifacts


BASELINE_ATTEMPTS = "baseline-attempts"


def _visit_seconds(attempt):
    record = attempt / "usage.json"
    if record.is_file():
        elapsed = json.loads(record.read_bytes())["visit_elapsed_seconds"]
    else:
        elapsed = 0
        log = attempt / "events.jsonl"
        if log.is_file():
            with log.open("rb") as stream:
                for line in stream:
                    if line.endswith(b"\n"):
                        elapsed = json.loads(line)["visit_elapsed_seconds"]
    if type(elapsed) not in (int, float) or not 0 <= elapsed < math.inf:
        raise ValueError(f"Invalid CV attempt duration in {attempt}")
    return elapsed


class _VisitResources(Resources):
    def __init__(self, budgets, event, usage, started, prior_total, prior_workload):
        super().__init__(budgets, event, usage, started - prior_total)
        self.visit_started = started
        self.prior_workload = prior_workload

    def usage_record(self, elapsed=None):
        visit = time.monotonic() - self.visit_started if elapsed is None else elapsed
        total = self.prior_workload + visit
        return dict(self.usage, elapsed_seconds=total,
                    estimated_cost_usd=total * self.budgets["gpu_hourly_usd"] / 3600)


class RunBudget:
    """Count each committed visit once, including unsuccessful work and S scoring."""

    def __init__(self, output, budgets):
        self.budgets = budgets
        self.elapsed_by_workload = defaultdict(float)
        paths = [*output.glob("fold-*/*/attempt-*"), *output.glob(f"{BASELINE_ATTEMPTS}/attempt-*")]
        for attempt in sorted(paths):
            self.elapsed_by_workload[attempt.parent] += _visit_seconds(attempt)

    def usage(self):
        elapsed = sum(self.elapsed_by_workload.values())
        return dict(elapsed_seconds=elapsed, estimated_cost_usd=elapsed * self.budgets["gpu_hourly_usd"] / 3600)

    @contextmanager
    def visit(self, output, usage):
        spent = self.usage()
        if (spent["elapsed_seconds"] >= self.budgets["max_wall_seconds"] or
                spent["estimated_cost_usd"] >= self.budgets["max_cost_usd"]):
            raise RuntimeError("CV run time/cost budget exhausted")
        prior_workload = self.elapsed_by_workload[output]
        output.mkdir(parents=True, exist_ok=True)
        attempt = Path(mkdtemp(prefix="attempt-", dir=output))
        started = time.monotonic()
        with (attempt / "events.jsonl").open("w", encoding="utf-8") as log:
            def event(value):
                log.write(json.dumps(dict(value, visit_elapsed_seconds=time.monotonic() - started)) + "\n")
                log.flush()

            resources = _VisitResources(self.budgets, event, usage, started, spent["elapsed_seconds"], prior_workload)
            try:
                event(dict(kind="visit_started"))
                yield attempt, resources
            finally:
                elapsed = time.monotonic() - started
                record = dict(resources.usage_record(elapsed), visit_elapsed_seconds=elapsed)
                artifacts.write_json(attempt / ".usage.json", record)
                (attempt / ".usage.json").replace(attempt / "usage.json")
                self.elapsed_by_workload[output] += elapsed

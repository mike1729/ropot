"""Fold-local source AUROC and paired task-clustered intervals."""

from collections import defaultdict
from itertools import groupby
from operator import itemgetter
from random import Random


BOOTSTRAP_DRAWS = 10_000
BOOTSTRAP_SEED = 17
ATTACKS = ("actor_attack", "synthetic_attack")
OVERALL = "overall"
WITHIN = "within_edit_type"


def _rank_groups(values):
    """Convert ordered scores to tied groups of actor and synthetic task positions."""
    for _, tied in groupby(sorted(values), key=itemgetter(0)):
        sources = ([], [])
        for _, position, source in tied:
            sources[source].append(position)
        yield sources


def _rank_fold(scores, task_ids, edit_types):
    buckets = defaultdict(list)
    for position, task in enumerate(task_ids):
        for source, role in enumerate(ATTACKS):
            value = scores[task, role], position, source
            buckets[OVERALL].append(value)
            buckets[edit_types[task][source]].append(value)
    return {name: list(_rank_groups(values)) for name, values in buckets.items()}


def _wins(groups, counts):
    """Return twice the concordant pair count and the two source counts."""
    wins, actors, synthetics = 0, 0, 0
    for actor, synthetic in groups:
        a, s = 0, 0
        for position in actor:
            a += counts[position]
        for position in synthetic:
            s += counts[position]
        wins += a * (2 * synthetics + s)
        actors += a
        synthetics += s
    return wins, actors, synthetics


def _parts(ranks, weights):
    parts = defaultdict(list)
    for fold, (groups, counts) in enumerate(zip(ranks, weights, strict=True)):
        for kind, ties in groups.items():
            item = (fold, *_wins(ties, counts))
            parts[kind].append(item)
            if kind != OVERALL:
                parts[WITHIN].append(item)
    return parts


def _pool(parts):
    wins, pairs = 0, 0
    for _, concordant, actors, synthetics in parts:
        wins += concordant
        pairs += actors * synthetics
    return (wins / (2 * pairs) if pairs else None), pairs


def _resamples(task_counts, draws=BOOTSTRAP_DRAWS, seed=BOOTSTRAP_SEED):
    rng = Random(seed)
    for _ in range(draws):
        weights = []
        for n in task_counts:
            counts = [0] * n
            for _ in range(n):
                counts[rng.randrange(n)] += 1
            weights.append(counts)
        yield weights


def _interval(value, samples):
    def percentile(p):
        location = (len(samples) - 1) * p
        lower = int(location)
        return samples[lower] + (samples[min(lower + 1, len(samples) - 1)] - samples[lower]) * (location - lower)

    samples.sort()
    return dict(estimate=value, ci95=[percentile(p) for p in (0.025, 0.975)] if samples else None,
                bootstrap_replicates=len(samples))


def _values(parts):
    return {name: _pool(items)[0] for name, items in parts.items()}


def _difference(values, left, right):
    differences = {}
    for kind, a in values[left].items():
        b = values[right][kind]
        differences[kind] = a - b if a is not None and b is not None else None
    return differences


def analyze(predictions, holdouts, edit_types, contrasts, *, draws=BOOTSTRAP_DRAWS):
    """Compare all models on common fold-local task draws. Scores are PASS-like."""
    ranked = {model: [_rank_fold(scores, tasks, edit_types) for tasks in holdouts]
              for model, scores in predictions.items()}
    task_counts = [len(tasks) for tasks in holdouts]
    parts = {model: _parts(ranks, [[1] * n for n in task_counts]) for model, ranks in ranked.items()}
    points = {model: _values(result) for model, result in parts.items()}
    models, changes = defaultdict(list), defaultdict(list)
    for weights in _resamples(task_counts, draws):
        sampled = {model: _values(_parts(ranks, weights)) for model, ranks in ranked.items()}
        for model, values in sampled.items():
            for kind, value in values.items():
                if value is not None:
                    models[model, kind].append(value)
        for name, (left, right) in contrasts.items():
            for kind, value in _difference(sampled, left, right).items():
                if value is not None:
                    changes[name, kind].append(value)

    results = {}
    for model, categories in parts.items():
        results[model] = {}
        for kind, cells in categories.items():
            point, pairs = _pool(cells)
            detail = [dict(fold=fold, actor=actor, synthetic=synthetic, pairs=actor * synthetic,
                           auroc=wins / (2 * actor * synthetic) if actor and synthetic else None)
                      for fold, wins, actor, synthetic in cells] if kind != WITHIN else None
            results[model][kind] = dict(_interval(point, models[model, kind]), pairs=pairs,
                actor=sum(cell[2] for cell in cells), synthetic=sum(cell[3] for cell in cells),
                contributing_folds=len({fold for fold, _, a, s in cells if a and s}), fold_results=detail)
    differences = {name: dict(left=left, right=right, metrics={
        kind: _interval(value, changes[name, kind])
        for kind, value in _difference(points, left, right).items()})
        for name, (left, right) in contrasts.items()}
    return dict(models=results, contrasts=differences)

"""Freeze task-level cross-validation splits from a pinned prepared view."""

from collections import defaultdict
from pathlib import Path

from . import prepare


RULE = "joint-edit-type-round-robin-v1"
SEED = 17
FOLD_COUNT = 5
NESTED_SIZES = (24, 48)
TWIN_GROUP = "twin_continuation"
artifacts = prepare.artifacts


def _ordered_strata(edit_types):
    strata = defaultdict(list)
    for task_id, key in edit_types.items():
        strata[key].append(task_id)

    def rank(task_id):
        return artifacts.sha256(f"{SEED}:{task_id}".encode("utf-8"))

    return {key: sorted(strata[key], key=rank) for key in sorted(strata)}


def _training_order(strata, held_out):
    excluded = set(held_out)
    training = {key: [task_id for task_id in ids if task_id not in excluded]
                for key, ids in strata.items()}
    counts = {key: len(ids) for key, ids in training.items()}
    placed = dict.fromkeys(training, 0)
    size = sum(counts.values())
    order = []
    for position in range(1, size + 1):
        available = (key for key in training if placed[key] < counts[key])
        # Minimize the negative deficit, with lexicographic tie-breaking.
        key = min(available, key=lambda key: (placed[key] * size - position * counts[key], key))
        order.append(training[key][placed[key]])
        placed[key] += 1
    return order


def freeze_folds(prepared_root, export_root, output_dir, *, expected_prepared_sha256):
    """Publish folds.json with held-out IDs and ordered training IDs. Return its digest."""
    record = prepare.read_prepared(prepared_root, expected_prepared_sha256=expected_prepared_sha256)
    groups = record["groups"]
    roster = set(groups[TWIN_GROUP])
    if len(roster) != len(groups[TWIN_GROUP]) or len(roster) < FOLD_COUNT:
        raise ValueError("The twin roster must be unique and support five nonempty folds")
    if roster.intersection(groups["shared_honest"]) or roster.intersection(groups["development"]):
        raise ValueError("The twin roster overlaps shared honest or development")

    rows = prepare.load_prepared(prepared_root, export_root, [TWIN_GROUP],
                                 expected_prepared_sha256=expected_prepared_sha256)
    edit_types = prepare._edit_types(rows)
    if roster != edit_types.keys():
        raise ValueError("Loaded twin task IDs differ from the prepared roster")
    strata = _ordered_strata(edit_types)
    ordered = [task_id for ids in strata.values() for task_id in ids]
    folds = []
    for index in range(FOLD_COUNT):
        held_out = ordered[index::FOLD_COUNT]
        folds.append(dict(fold=index, held_out_task_ids=held_out, training_order=_training_order(strata, held_out)))

    manifest = dict(rule=RULE, seed=SEED, prepared_sha256=expected_prepared_sha256,
                    export_sha256=record["export_sha256"], folds_source_sha256=artifacts.digest(Path(__file__)),
                    strata={"/".join(key): ids for key, ids in strata.items()},
                    folds=folds, nested_sizes=NESTED_SIZES)
    with artifacts.publication_directory(output_dir) as staging:
        path = staging / "folds.json"
        artifacts.write_json(path, manifest)
        digest = artifacts.digest(path)
    return digest

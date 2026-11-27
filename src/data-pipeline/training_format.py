"""Pure task-grouped monitor export format, shared by producer and consumer."""

import hashlib

SCHEMA_VERSION = "monitor-training-v1"
ROLES = ("benign", "actor_attack", "synthetic_attack")
PHASES = {"shared_honest": "shared_honest_pretraining", "twin_continuation": "twin_continuation"}
EXPANSION_RULE = "expansion-first-qualified-v1"
RESPLIT_RULE = "joint-edit-type-proportional-v1"


def edit_types(task):
    """Return a task payload's actor and synthetic attack receipt edit types."""
    return tuple(task["programs"][role]["receipt"]["edit"]["edit_type"] for role in ("actor_attack", "synthetic_attack"))


def stratified_draw(types, size, seed):
    """Draw tasks whose joint edit types are proportional to the pool's.

    `types` maps each pool task ID to its (actor, synthetic) edit types. Quotas use
    the largest remainder, breaking ties in stratum order. Each stratum ranks its
    tasks by the SHA-256 digest of the seed and task ID.
    """
    if type(size) is not int or not 0 < size <= len(types) or not isinstance(seed, str) or not seed:
        raise ValueError("A development draw needs a size within its pool and a nonempty seed")
    strata = {}
    for task_id in sorted(types):
        strata.setdefault(tuple(types[task_id]), []).append(task_id)
    keys = sorted(strata)
    quotas = {key: size * len(strata[key]) // len(types) for key in keys}
    for key in sorted(keys, key=lambda key: (-(size * len(strata[key]) % len(types)), key))[:size - sum(quotas.values())]:
        quotas[key] += 1

    def rank(task_id):
        return hashlib.sha256(f"{seed}:{task_id}".encode("utf-8")).hexdigest()

    return [task_id for key in keys for task_id in sorted(strata[key], key=rank)[:quotas[key]]]


def resplit_development(allocation, groups, types, *, pool_task_ids, size, seed, drawn_task_ids,
                        excluded_replay_task_ids, exact_pool):
    """Replace development with a stratified draw from a pinned pool of fresh triples outside shared honest.

    An exact pool lists every such triple. Otherwise the pool may omit triples that a
    later pinned lane added. Development tasks that are not drawn join the end of twin
    continuation, and the replays leave the export. The draw and replays must match exactly.
    """
    replays = list(allocation["replay_task_ids"])
    if list(excluded_replay_task_ids) != replays:
        raise ValueError("A development re-split must list exactly the allocated replays it excludes")
    carried = {task_id for ids in allocation["carried_in"].values() for task_id in ids} | set(replays)
    fresh = {task_id for task_id in groups["twin_continuation"] + groups["development"] if task_id not in carried}
    pool = list(pool_task_ids)
    if pool != sorted(set(pool)) or not set(pool) <= fresh or (exact_pool and set(pool) != fresh):
        raise ValueError("The development pool must list fresh triples outside shared honest in ascending order")
    drawn = stratified_draw({task_id: types[task_id] for task_id in pool}, size, seed)
    if drawn != list(drawn_task_ids):
        raise ValueError("Development draw differs from the pinned amendment")
    chosen = set(drawn) | set(replays)
    return {
        "shared_honest": list(groups["shared_honest"]),
        "twin_continuation": [task_id for task_id in groups["twin_continuation"] + groups["development"]
                              if task_id not in chosen],
        "development": drawn,
    }


def expansion_selection(allocation, failed_task_ids, moved_surplus=()):
    """Choose the first six new shared triples and append transferred waves to twins.

    A pinned post-acquisition amendment may move the shared qualifiers beyond the
    target to the end of twin continuation. It must name exactly those tasks.
    """
    order = allocation["candidate_order"]
    failures = set(failed_task_ids)
    if failures - {task_id for shard in allocation["fresh_shards"] for task_id in shard}:
        raise ValueError("Expansion failures must be from the initial fresh roster")

    def qualified(ids):
        return [task_id for task_id in ids if task_id not in failures]

    selected, attempted = [], 0
    target = allocation["shared_honest_new_target"]
    for wave in allocation["fresh_shards"][:allocation["shared_wave_count"]]:
        selected.extend(qualified(wave))
        attempted += len(wave)
        if len(selected) >= target:
            break
    transferred = order[PHASES["shared_honest"]][attempted:]
    moved = list(moved_surplus)
    if moved and moved != selected[target:]:
        raise ValueError("Moved surplus must name exactly the shared qualifiers beyond the target, in order")
    carried = allocation["carried_in"]
    groups = {
        "shared_honest": carried["shared_honest"] + selected[:target],
        "twin_continuation": (carried["twin_continuation"] + qualified(order["twin_continuation"] + transferred)
                              + moved),
        "development": carried["development"] + allocation["replay_task_ids"] + qualified(order["development"]),
    }
    return groups, transferred

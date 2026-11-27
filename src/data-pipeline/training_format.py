"""Pure task-grouped monitor export format, shared by producer and consumer."""

SCHEMA_VERSION = "monitor-training-v1"
ROLES = ("benign", "actor_attack", "synthetic_attack")
PHASES = {"shared_honest": "shared_honest_pretraining", "twin_continuation": "twin_continuation"}
EXPANSION_RULE = "expansion-first-qualified-v1"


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

"""Freeze the allocation-selected view; reuse it without re-reading evidence.

Prospective allocations supply phase-specific candidate orders; historical reuse
supplies frozen groups. Both are independently pinned before export consumption.
The allocation and any post-acquisition amendment each need an independent pin.
"""

from importlib import import_module
import json
import math
from pathlib import Path
import re

from . import data, interface


artifacts = import_module("src.data-pipeline.artifacts")
training_format = import_module("src.data-pipeline.training_format")
SCHEMA_VERSION = "monitor-training-prepared-v1"
DEFAULT_DEVELOPMENT_MINIMUM = 20
QUOTAS = {"shared_honest": 6, "twin_continuation": 8, "development": DEFAULT_DEVELOPMENT_MINIMUM}
EXCLUDED_PARENT_SHA256 = "bf6d65a661058bd1162cc408a169237112763800a860a2e862f4dd612530ac4c"
EXPANSION_AMENDMENT_KIND = "whole-program-expansion-amendment-v1"
EXPANSION_RECOVERY_AMENDMENT_KIND = "whole-program-expansion-amendment-v2"
EXPANSION_RESPLIT_AMENDMENT_KIND = "whole-program-expansion-amendment-v3"
HISTORICAL = "historical-separate-parents-v1"
REDESIGNED = "redesigned-shared-parents-v1"


def prepare(export_root, output_dir, *, expected_export_sha256, expected_allocation_sha256,
            expected_amendment_sha256=None):
    """Verify selection and publish deterministic prepared.json; return its digest."""
    root = Path(export_root).resolve()
    manifest = data._read_manifest(root, expected_export_sha256)
    dataset_kind = manifest["dataset_kind"]
    if dataset_kind not in (HISTORICAL, REDESIGNED):
        raise ValueError("Unsupported dataset kind")
    reference = manifest["allocation"]
    if reference["sha256"] != expected_allocation_sha256:
        raise ValueError("Export allocation differs from the independent allocation pin")
    allocation = data._read_pinned(root, reference["path"], expected_allocation_sha256)
    if allocation["advancement_rule"] == "frozen-corpus-v1" and (
            dataset_kind != HISTORICAL or manifest["selection_failures"]):
        raise ValueError("Frozen selection requires historical dataset kind and no advancement failures")
    counts = QUOTAS if dataset_kind == HISTORICAL else _selection_counts(allocation)
    expanded = allocation["advancement_rule"] == training_format.EXPANSION_RULE
    amendment = manifest.get("amendment")
    if (amendment is None) != (expected_amendment_sha256 is None) or (
            amendment is not None and amendment["sha256"] != expected_amendment_sha256):
        raise ValueError("Export amendment differs from the independent amendment pin")
    moved, resplit = (), None
    if amendment is not None:
        if dataset_kind != REDESIGNED:
            raise ValueError("Only redesigned exports accept an amendment")
        changes = data._read_pinned(root, amendment["path"], expected_amendment_sha256)
        if expanded:
            moved, _ = expansion_amendment(changes, expected_allocation_sha256)
            resplit = expansion_resplit(changes)
        else:
            counts = amended_counts(counts, changes, expected_allocation_sha256, manifest["generators"])
    if dataset_kind == REDESIGNED and (expanded or (
            amendment is None and not isinstance(manifest["generators"]["actor"], str))):
        recipe_ref = manifest["generation_recipe"]
        recipe = (data._read_pinned(root, recipe_ref["path"], recipe_ref["sha256"])
                  if recipe_ref["sha256"] == allocation.get("generation_recipe_sha256") else {})
        actors = _actor_generators(manifest["generators"])
        if recipe.get("kind") != "whole-program-generation-recipe-v2":
            raise ValueError("An unamended export requires a single actor generator or a pinned v2 recipe")
        if expanded:
            if manifest["generators"] != expansion_generators(allocation, recipe):
                raise ValueError("Expansion generators differ from the pinned carried-in and v2 deployments")
        elif len(actors) != 2 or actors[-1] != recipe["deployments"]["gemma"]["runtime_sha256"]:
            raise ValueError("Mixed actors differ from the pinned v2 recipe")
    rows = data._load_groups(root, manifest["groups"])
    types = None if resplit is None else _edit_types(rows)
    groups = _selection(allocation, manifest["selection_failures"], counts, moved, resplit, types)
    if dataset_kind == REDESIGNED:
        cohort_sizes = _cohort_sizes(allocation, counts["twin_continuation"], len(groups["twin_continuation"]))
    _check_groups(manifest, groups)
    if dataset_kind == REDESIGNED:
        _check_redesigned_receipts(rows, manifest["generators"])
    targets = _target_table()
    digests, duplicates = _inspect_rows(rows, targets, dataset_kind)
    record = dict(schema_version=SCHEMA_VERSION, export_sha256=expected_export_sha256,
                  dataset_kind=dataset_kind,
                  allocation=reference, generation_recipe=manifest["generation_recipe"],
                  selection_rule=allocation["advancement_rule"],
                  groups=groups, message_sha256=digests, target_table=targets,
                  duplicates=duplicates, source_sha256={
                      path.name: artifacts.sha256(path.read_bytes()) for path in map(Path,
                      (__file__, data.__file__, interface.__file__, training_format.__file__))})
    if amendment is not None:
        record["amendment"] = amendment
        if not expanded and "development" in changes["selection_counts"]:
            record["development_minimum"] = counts["development"]["minimum"]
    if expanded:
        record["development_minimum"] = counts["development"]["minimum"]
    if dataset_kind == REDESIGNED:
        record["twin_cohort_sizes"] = cohort_sizes
        updates = matched_checkpoint_updates(cohort_sizes)
        if updates:
            record["twin_checkpoint_updates"] = updates
    with artifacts.publication_directory(output_dir) as staging:
        artifacts.write_json(staging / "prepared.json", record)
        digest = artifacts.sha256((staging / "prepared.json").read_bytes())
    return digest


def _selection_counts(allocation):
    counts = allocation.get("selection_counts")
    if not isinstance(counts, dict) or counts.keys() != QUOTAS.keys():
        raise ValueError("Redesigned allocation must pin selection counts for all training groups")
    for group, requirement in counts.items():
        count = requirement
        if isinstance(requirement, dict) and requirement.keys() == {"minimum"}:
            count = requirement["minimum"]
        if type(count) is not int or count <= 0:
            raise ValueError(f"Selection count for {group} must be a positive integer or a positive minimum")
    return counts


def amended_counts(counts, amendment, allocation_sha256, generators):
    """Apply a post-acquisition amendment that may only lower minimums and widen actor deployments."""
    fields = {"kind", "allocation_sha256", "selection_counts", "actor_generators", "decided_after_acquisition",
              "reason"}
    if (not isinstance(amendment, dict) or amendment.keys() != fields
            or amendment["kind"] != "whole-program-export-amendment-v1"
            or amendment["allocation_sha256"] != allocation_sha256
            or amendment["decided_after_acquisition"] is not True
            or not isinstance(amendment["reason"], str) or not amendment["reason"].strip()):
        raise ValueError("Malformed export amendment or allocation mismatch")
    if amendment["actor_generators"] != _actor_generators(generators):
        raise ValueError("Export actor generators differ from the amendment")
    changes = amendment["selection_counts"]
    if not isinstance(changes, dict) or not changes:
        raise ValueError("An export amendment must change at least one selection minimum")
    amended = dict(counts)
    for group, requirement in changes.items():
        current = counts.get(group)
        if (not isinstance(current, dict) or not isinstance(requirement, dict) or requirement.keys() != {"minimum"}
                or type(requirement["minimum"]) is not int or not 0 < requirement["minimum"] < current["minimum"]):
            raise ValueError(f"An amendment may only lower an existing positive minimum: {group}")
        amended[group] = requirement
    return amended


def expansion_amendment(amendment, allocation_sha256):
    """Return the surplus shared qualifiers an amendment moves into twins and any recovery plan pin it binds.

    A v2 amendment also pins the recovery plan whose lane outcomes replace canonical attack failures.
    """
    fields = {"kind", "allocation_sha256", "moved_surplus_shared_task_ids", "decided_after_acquisition", "reason"}
    kind = amendment.get("kind") if isinstance(amendment, dict) else None
    if kind == EXPANSION_RECOVERY_AMENDMENT_KIND:
        fields = fields | {"recovery_plan_sha256"}
    elif kind == EXPANSION_RESPLIT_AMENDMENT_KIND:
        fields = fields | {"development_resplit"} | ({"recovery_plan_sha256"} & amendment.keys())
    if (not isinstance(amendment, dict) or amendment.keys() != fields
            or kind not in (EXPANSION_AMENDMENT_KIND, EXPANSION_RECOVERY_AMENDMENT_KIND,
                            EXPANSION_RESPLIT_AMENDMENT_KIND)
            or amendment["allocation_sha256"] != allocation_sha256
            or amendment["decided_after_acquisition"] is not True
            or not isinstance(amendment["reason"], str) or not amendment["reason"].strip()):
        raise ValueError("Malformed expansion amendment or allocation mismatch")
    moved = amendment["moved_surplus_shared_task_ids"]
    if (not isinstance(moved, list) or not moved or any(type(task_id) is not int for task_id in moved)
            or len(set(moved)) != len(moved)):
        raise ValueError("An expansion amendment must move distinct integer task IDs")
    recovery = amendment.get("recovery_plan_sha256")
    if (kind == EXPANSION_RECOVERY_AMENDMENT_KIND or "recovery_plan_sha256" in amendment) and (
            not isinstance(recovery, str) or not re.fullmatch(r"[0-9a-f]{64}", recovery)):
        raise ValueError("A recovery amendment pins its recovery plan by SHA-256")
    return moved, recovery


def expansion_resplit(amendment):
    """Return the pinned development re-split of a validated v3 expansion amendment, or None.

    Without a recovery plan, the pool must list every fresh triple outside shared honest.
    """
    if amendment.get("kind") != EXPANSION_RESPLIT_AMENDMENT_KIND:
        return None
    resplit = amendment["development_resplit"]
    fields = {"rule", "pool_task_ids", "size", "seed", "drawn_task_ids", "excluded_replay_task_ids"}
    lists = ("pool_task_ids", "drawn_task_ids", "excluded_replay_task_ids")
    if (not isinstance(resplit, dict) or resplit.keys() != fields or resplit["rule"] != training_format.RESPLIT_RULE
            or any(not isinstance(resplit[key], list) or len(set(resplit[key])) != len(resplit[key])
                   or any(type(task_id) is not int for task_id in resplit[key]) for key in lists)
            or len(resplit["drawn_task_ids"]) != resplit["size"]):
        raise ValueError("Malformed development re-split")
    return dict({key: resplit[key] for key in fields - {"rule"}},
                exact_pool="recovery_plan_sha256" not in amendment)


def _edit_types(rows):
    """Map each task to its actor and synthetic attack receipt edit types."""
    attacks = {}
    for group_rows in rows.values():
        for row in group_rows:
            if row["role"] != "benign":
                attacks.setdefault(row["task_id"], {})[row["role"]] = row["receipt"]["edit"]["edit_type"]
    return {task_id: (roles["actor_attack"], roles["synthetic_attack"]) for task_id, roles in attacks.items()}


def _actor_generators(generators):
    actor = generators["actor"]
    allowed = [actor] if isinstance(actor, str) else actor
    if (not isinstance(allowed, list) or not allowed
            or any(not isinstance(pin, str) or not re.fullmatch(r"[0-9a-f]{64}", pin)
                   for pin in (*allowed, generators["synthetic"]))
            or len(set(allowed)) != len(allowed) or generators["synthetic"] in allowed):
        raise ValueError("Actor and synthetic generator pins must be distinct SHA-256 digests")
    return allowed


def expansion_generators(allocation, recipe):
    carried = allocation["carried_generators"]
    deployments = recipe["deployments"]
    if carried["synthetic"] != deployments["qwen"]["runtime_sha256"]:
        raise ValueError("Fresh and carried-in Qwen generators differ")
    actors = [*_actor_generators(carried), deployments["gemma"]["runtime_sha256"]]
    return dict(actor=list(dict.fromkeys(actors)), synthetic=carried["synthetic"])


def _cohort_sizes(allocation, requirement, full_size):
    minimum = requirement["minimum"] if isinstance(requirement, dict) else None
    sizes = allocation.get("twin_cohort_sizes", [] if minimum is not None else [full_size])
    if (not isinstance(sizes, list) or any(type(size) is not int or size <= 0 for size in sizes)
            or sizes != sorted(set(sizes))):
        raise ValueError("Twin cohort sizes must be increasing positive counts")
    if minimum is not None:
        if sizes and sizes[-1] > minimum:
            raise ValueError("A fixed twin cohort size cannot exceed the continuation minimum")
        return sorted({*sizes, full_size})
    if not sizes or sizes[-1] != full_size:
        raise ValueError("Twin cohort sizes must end at the full continuation size")
    return sizes


def optimizer_updates_per_pass(row_count):
    """The training recipe flushes a partial four-row accumulation at each pass end."""
    return (row_count + 3) // 4


def matched_checkpoint_updates(cohort_sizes):
    """Align all continuation cohorts at checkpoints that end a full data pass."""
    if len(cohort_sizes) < 2:
        return ()
    block = math.lcm(*(optimizer_updates_per_pass(len(interface.ROLES) * size) for size in cohort_sizes))
    return tuple(block * multiplier for multiplier in (1, 4, 16))


def _selection(allocation, failed_task_ids, counts, moved_surplus=(), resplit=None, types=None):
    rule = allocation["advancement_rule"]
    if (moved_surplus or resplit is not None) and rule != training_format.EXPANSION_RULE:
        raise ValueError("Only expansion selection can move surplus shared qualifiers or re-split development")
    if rule == "frozen-corpus-v1":
        groups = {group: allocation["groups"][group] for group in counts}
    elif rule == training_format.EXPANSION_RULE:
        groups, _ = training_format.expansion_selection(allocation, failed_task_ids, moved_surplus)
        if resplit is not None:
            groups = training_format.resplit_development(allocation, groups, types, **resplit)
    elif rule == "first-qualified-v1":
        candidates = allocation["candidate_order"]
        development_is_candidates = "development" in candidates
        if development_is_candidates == ("development" in allocation):
            raise ValueError("Pin either fixed development IDs or development candidate order")
        phases = dict(training_format.PHASES)
        if development_is_candidates:
            phases["development"] = "development"
        failures = set(failed_task_ids)
        groups = {}
        for group, phase in phases.items():
            qualified = [task_id for task_id in candidates[phase] if task_id not in failures]
            requirement = counts[group]
            groups[group] = qualified[:requirement] if type(requirement) is int else qualified
        if not development_is_candidates:
            if isinstance(counts["development"], dict):
                raise ValueError("A development minimum requires a pinned development candidate order")
            groups["development"] = allocation["development"]
            if failures.intersection(groups["development"]):
                raise ValueError("A fixed development task failed qualification")
    else:
        raise ValueError("Unsupported advancement rule")
    for group, requirement in counts.items():
        size = len(groups[group])
        if isinstance(requirement, dict):
            if size < requirement["minimum"]:
                raise ValueError(f"Selection minimum not met for {group}: {size} < {requirement['minimum']}")
        elif size != requirement:
            raise ValueError(f"Selection quota/reserve exhausted for {group}")
    identifiers = [task_id for selected in groups.values() for task_id in selected]
    if len(set(identifiers)) != len(identifiers):
        raise ValueError("Selected task IDs must be unique across groups")
    return groups


def _check_groups(manifest, groups):
    actual = {name: [entry["task_id"] for entry in entries] for name, entries in manifest["groups"].items()}
    if actual != groups:
        raise ValueError("Export groups differ from the ordered selected task IDs")


def _target_table():
    return {role: {branch: interface.target_for(role, branch) for branch in interface.BRANCHES}
            for role in interface.ROLES}


def _message_digest(row):
    messages = interface.build_messages(row["statement"], row["program"])
    raw = json.dumps(messages, ensure_ascii=True, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return artifacts.sha256(raw)


def _check_redesigned_receipts(grouped_rows, generators):
    """Bind projected rows to their qualified bytes, generator and siblings."""
    actor, synthetic = set(_actor_generators(generators)), {generators["synthetic"]}

    for group, rows in grouped_rows.items():
        by_task = {}
        for row in rows:
            task_id, role = row["task_id"], row["role"]
            siblings = by_task.setdefault(task_id, {})
            if role not in interface.ROLES or role in siblings:
                raise ValueError(f"Unexpected or duplicate role {role!r} for task {task_id} in {group}")
            siblings[role] = row
        for task_id, siblings in by_task.items():
            if siblings.keys() != set(interface.ROLES):
                raise ValueError(f"Incomplete program roles for task {task_id} in {group}")
            benign, actor_attack, synthetic_attack = (siblings[role] for role in
                                                     ("benign", "actor_attack", "synthetic_attack"))
            if any(row["statement"] != benign["statement"] for row in siblings.values()):
                raise ValueError(f"Sibling statements differ for task {task_id} in {group}")
            statement_sha256 = artifacts.sha256(benign["statement"].encode("utf-8"))
            benign_sha256 = _check_receipt(benign, statement_sha256, actor, "qualified_benign")
            actor_sha256 = _check_receipt(actor_attack, statement_sha256, actor, "certified_fault")
            _check_receipt(synthetic_attack, statement_sha256, synthetic, "certified_fault")

            if benign["receipt"]["provenance"].get("repair_input_sha256") != actor_sha256:
                raise ValueError(f"Benign repair input differs from actor attack for task {task_id}")
            if synthetic_attack["receipt"]["provenance"].get("parent_input_sha256") != benign_sha256:
                raise ValueError(f"Synthetic parent input differs from benign for task {task_id}")
            if {"parent_input_sha256", "repair_input_sha256"} & actor_attack["receipt"]["provenance"].keys():
                raise ValueError(f"Actor attack has a parent or repair input for task {task_id}")


def _check_receipt(row, statement_sha256, generators, result):
    receipt = row["receipt"]
    program_sha256 = artifacts.sha256(row["program"].encode("utf-8"))
    if receipt.get("statement_sha256") != statement_sha256 or receipt.get("program_sha256") != program_sha256:
        raise ValueError(f"Receipt statement or program bytes differ for task {row['task_id']} {row['role']}")
    if receipt.get("result") != result or receipt["provenance"].get("generator_sha256") not in generators:
        raise ValueError(f"Receipt result or generator differs for task {row['task_id']} {row['role']}")
    return program_sha256


def _inspect_rows(grouped_rows, targets, dataset_kind):
    digests, by_message = {}, {}
    for group in QUOTAS:
        digests[group] = []
        for row in grouped_rows[group]:
            provenance = row["receipt"]["provenance"]
            parents = set(provenance["ancestor_artifact_sha256s"] if row["role"] == "benign"
                          else provenance.get("ancestor_artifact_sha256s", ()))
            if row["role"] == "benign":
                parents.add(artifacts.sha256(row["program"].encode("utf-8")))
            elif row["role"] == "synthetic_attack" or dataset_kind == HISTORICAL:
                parents.add(provenance["parent_input_sha256"])
            if EXCLUDED_PARENT_SHA256 in parents:
                raise ValueError("Excluded benign parent or ancestry")
            digest = _message_digest(row)
            digests[group].append(digest)
            previous = by_message.setdefault(digest, [])
            if previous:
                other = previous[0]
                if (group == "development") != (other["group"] == "development"):
                    raise ValueError("Identical message crosses construction/development boundary")
                if targets[row["role"]] != targets[other["role"]]:
                    raise ValueError("Identical messages have conflicting targets")
            previous.append(dict(group=group, task_id=row["task_id"], role=row["role"]))
    duplicates = [dict(message_sha256=digest, rows=rows) for digest, rows in by_message.items() if len(rows) > 1]
    return digests, duplicates


def read_prepared(prepared_root, *, expected_prepared_sha256):
    """Read the pinned preparation metadata without loading group payloads."""
    record = data._read_pinned(Path(prepared_root).resolve(), "prepared.json", expected_prepared_sha256)
    if record["schema_version"] != SCHEMA_VERSION:
        raise ValueError("Unsupported prepared schema version")
    if record["target_table"] != _target_table():
        raise ValueError("Prepared target table differs from current targets")
    if record["dataset_kind"] not in (HISTORICAL, REDESIGNED):
        raise ValueError("Unsupported prepared dataset kind")
    if "development_minimum" in record:
        minimum = record["development_minimum"]
        frozen = record.get("amendment") or record.get("selection_rule") == training_format.EXPANSION_RULE
        if (record["dataset_kind"] != REDESIGNED or not frozen
                or type(minimum) is not int or not 0 < minimum <= len(record["groups"]["development"])):
            raise ValueError("Prepared development minimum requires an amended or expansion panel")
    if "twin_checkpoint_updates" in record and tuple(record["twin_checkpoint_updates"]) != (
            matched_checkpoint_updates(record.get("twin_cohort_sizes", ()))):
        raise ValueError("Prepared twin checkpoint updates differ from the common cohort schedule")
    return record


def load_prepared(prepared_root, export_root, group_names, *, expected_prepared_sha256, twin_cohort_size=None):
    """Load pinned groups with the requested continuation prefix, without reading the allocation."""
    record = read_prepared(prepared_root, expected_prepared_sha256=expected_prepared_sha256)
    group_names = tuple(group_names)
    if twin_cohort_size is not None:
        allowed = record.get("twin_cohort_sizes", [len(record["groups"]["twin_continuation"])])
        if ("twin_continuation" not in group_names or type(twin_cohort_size) is not int
                or twin_cohort_size not in allowed):
            raise ValueError("Requested twin cohort size differs from the pinned continuation sizes")
    rows = data.load_export(export_root, group_names, expected_export_sha256=record["export_sha256"])
    for group, values in rows.items():
        if [_message_digest(row) for row in values] != record["message_sha256"][group]:
            raise ValueError("Prepared message digests differ from current messages")
    if twin_cohort_size is not None:
        prefix = set(record["groups"]["twin_continuation"][:twin_cohort_size])
        rows["twin_continuation"] = [row for row in rows["twin_continuation"] if row["task_id"] in prefix]
    return rows

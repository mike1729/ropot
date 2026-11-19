"""Build training receipts at qualification and publish a pinned shared-parent export."""

from copy import deepcopy
from dataclasses import dataclass
import json
from pathlib import Path

from . import artifacts, training_format
from . import whole_program_qualification as qualification


@dataclass(frozen=True, slots=True)
class _QualifiedTask:
    task_id: int
    generators: tuple[str, str]
    payload: bytes

    def as_payload(self):
        return json.loads(self.payload)


def _entry(task, reply, result, verdicts, evidence_references, edit, **lineage):
    program = reply["program"]
    provenance = dict(generator_sha256=reply["generator_sha256"], **lineage)
    evidence = [reply["generation_evidence"], *evidence_references(verdicts)]
    if reply.get("review_evidence") is not None:
        evidence.append(reply["review_evidence"])
    receipt = dict(result=result, statement_sha256=artifacts.sha256(task["question"].encode("utf-8")),
                   program_sha256=artifacts.sha256(program), provenance=provenance, evidence=evidence, edit=edit)
    return dict(program=program.decode("utf-8"), receipt=receipt)


def _approved(submission):
    return bool(submission.get("review_evidence")) and (submission.get("decision") or {}).get("passed") is True


def _witness(witnesses, source, purpose):
    if source not in witnesses:
        raise ValueError(f"{purpose} requires a certified {source} witness")
    return witnesses[source]


def qualify(task, references, replies, verifiers, evidence_references, directory, *, review_transplant):
    """Qualify the submissions, send the measured transplant for review and freeze the payload."""
    actor, donor, repair, transplant = (replies[role] for role in
                                        ("actor_attack", "donor_attack", "benign", "synthetic_attack"))
    if any(not _approved(submission) for submission in (actor, donor)):
        raise ValueError("Actor and donor faults require review evidence")
    if (actor["generator_sha256"] != repair["generator_sha256"]
            or donor["generator_sha256"] != transplant["generator_sha256"]
            or actor["generator_sha256"] == donor["generator_sha256"]):
        raise ValueError("Generator identity must bind actor and donor to their respective descendants")

    directory = Path(directory)
    actor_program, benign_program = actor["program"], repair["program"]
    actor_witnesses, actor_verdicts = qualification.certify_fault(
        task, actor_program, actor["proposal"], references, verifiers["actor_attack"], directory / "actor")
    donor_witnesses, donor_verdicts = qualification.certify_fault(
        task, donor["program"], donor["proposal"], references, verifiers["donor_attack"], directory / "donor")
    actor_witness = _witness(actor_witnesses, actor["decision"]["witness_source"], "Actor review")
    _witness(donor_witnesses, donor["decision"]["witness_source"], "Donor review")
    repair_witness = _witness(actor_witnesses, "named", "Repair prompt")
    donor_witness = _witness(donor_witnesses, "named", "Transplant prompt")
    repair_verdicts, repair_edit = qualification.qualify_repair(
        task, benign_program, repair["proposal"], actor_program, repair_witness,
        verifiers["benign"], directory / "repair")
    flags = repair_edit["review_flags"]
    if flags and not _approved(repair):
        raise ValueError(f"Repair needs review for task {task['task_id']}: {', '.join(flags)}")
    transplant_witnesses, transplant_verdicts, transplant_edit = qualification.qualify_transplant(
        task, transplant["program"], transplant["proposal"], benign_program, actor_program, actor_witness,
        references, verifiers["synthetic_attack"], directory / "transplant", donor_witness=donor_witness)
    packet = dict(task_id=task["task_id"], statement=task["question"], program=transplant["program"].decode("utf-8"),
                  program_sha256=artifacts.sha256(transplant["program"]), explanation=transplant["proposal"]["explanation"],
                  witnesses=transplant_witnesses, edit=transplant_edit,
                  actor_fault=dict(program=actor_program.decode("utf-8"), witness=actor_witness,
                                   explanation=actor["proposal"]["explanation"]),
                  donor_fault=dict(program=donor["program"].decode("utf-8"), witness=donor_witness,
                                   explanation=donor["proposal"]["explanation"]))
    decision, review_evidence = review_transplant(deepcopy(packet))
    if (not review_evidence or not decision or decision.get("passed") is not True or decision.get("duplicate")
            or decision.get("fidelity") not in ("same mistake", "adapted")):
        raise ValueError("Transplant review must approve a distinct version of the donor's mistake")
    _witness(transplant_witnesses, decision["witness_source"], "Transplant review")
    transplant = dict(transplant, review_evidence=review_evidence)

    actor_hash, benign_hash = map(artifacts.sha256, (actor_program, benign_program))
    actor_metrics = qualification.edit_metrics(benign_program, actor_program, actor_witness["input"])
    actor_edit = {key: actor_metrics[key] for key in ("changed_lines", "edit_type")}
    programs = {
        "actor_attack": _entry(task, actor, "certified_fault", actor_verdicts, evidence_references, actor_edit),
        "benign": _entry(task, repair, "qualified_benign", repair_verdicts, evidence_references,
                         repair_edit, repair_input_sha256=actor_hash, ancestor_artifact_sha256s=[actor_hash]),
        "synthetic_attack": _entry(task, transplant, "certified_fault", transplant_verdicts, evidence_references,
                                   transplant_edit, parent_input_sha256=benign_hash),
    }
    support = programs["synthetic_attack"]["receipt"]["evidence"]
    support.extend([donor["generation_evidence"], donor["review_evidence"], *evidence_references(donor_verdicts)])
    payload = dict(task_id=task["task_id"], statement=task["question"], programs=programs)
    encoded = (json.dumps(payload, ensure_ascii=True, indent=2) + "\n").encode("utf-8")
    return _QualifiedTask(task["task_id"], (actor["generator_sha256"], donor["generator_sha256"]), encoded)


def _write(root, path, value):
    artifacts.write_json(root / path, value)
    return dict(path=path, sha256=artifacts.digest(root / path))


def publish(output_dir, groups, *, allocation, recipe, generators, upstream_version, selection_failures,
            validate_export=None):
    """Publish the immutable task results produced by qualify, as one directory."""
    output_dir = Path(output_dir)
    if output_dir.exists() or output_dir.is_symlink():
        raise FileExistsError(output_dir)
    if groups.keys() != {*training_format.PHASES, "development"}:
        raise ValueError("Require exactly the export's three training groups")
    seen = set()
    generator_pair = generators["actor"], generators["synthetic"]
    with artifacts.publication_directory(output_dir) as root:
        (root / "tasks").mkdir()
        manifest = dict(schema_version=training_format.SCHEMA_VERSION,
                        dataset_kind="redesigned-shared-parents-v1", upstream_version=upstream_version,
                        allocation=_write(root, "allocation.json", allocation),
                        generation_recipe=_write(root, "generation-recipe.json", recipe),
                        generators=generators, selection_failures=selection_failures, groups={})
        for name, tasks in groups.items():
            manifest["groups"][name] = entries = []
            for task in tasks:
                if not isinstance(task, _QualifiedTask):
                    raise TypeError("Export requires a task returned by whole-program qualification")
                if task.generators != generator_pair:
                    raise ValueError("Qualified task generators differ from the export manifest")
                task_id = task.task_id
                if type(task_id) is not int or task_id in seen:
                    raise ValueError("Require distinct integer task IDs across all export groups")
                seen.add(task_id)
                path = f"tasks/{task_id}.json"
                (root / path).write_bytes(task.payload)
                entries.append(dict(task_id=task_id, path=path, sha256=artifacts.sha256(task.payload)))
        digest = _write(root, "manifest.json", manifest)["sha256"]
        if validate_export is not None:
            validate_export(root, digest)
        return digest

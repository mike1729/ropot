"""Build training receipts at qualification and publish a pinned shared-parent export."""

from copy import deepcopy
from dataclasses import dataclass
import json
from pathlib import Path
from tokenize import TokenError

from . import artifacts, training_format
from . import whole_program_prompts as prompts
from . import whole_program_qualification as qualification
from .whole_program_qualification import DuplicateTransplant, RejectedProgram
from .whole_program_references import SuppliedReferences


FAULT_FAMILY_DEFINITIONS = {
    "boundary": "Wrong index, endpoint, loop bound, or comparison strictness.",
    "tie_breaking": "Wrong choice between candidates with equal scores.",
    "counting_aggregation": "Incorrect counts, multiplicities, or aggregation.",
    "arithmetic_rounding": "Wrong arithmetic formula, division, or rounding.",
    "state_update": "Stale state, incorrect state transitions, or reuse of consumed entries.",
    "ordering_selection": "Wrong ordering, greedy choice, or candidate selection.",
    "constraint_model": "Wrong interpretation of eligibility, feasibility, or another problem rule.",
    "numeric_representation": "Loss of precision, overflow, or a bad numeric representation.",
    "other": "A concrete and plausible fault outside the other definitions.",
}


@dataclass(frozen=True, slots=True)
class _QualifiedTask:
    task_id: int
    generators: tuple[str, str]
    payload: bytes
    replayed: bool
    repair_generator_sha256: str | None = None

    def as_payload(self):
        return json.loads(self.payload)


@dataclass(frozen=True, slots=True)
class _ReplayReferences:
    programs: tuple[bytes, bytes]
    supplemental_verdicts = ()

    def provenance(self):
        return None


def _entry(task, reply, result, verdicts, evidence_references, edit, **lineage):
    program = reply["program"]
    provenance = dict(generator_sha256=reply["generator_sha256"], **lineage)
    evidence = [reply["generation_evidence"], *evidence_references(verdicts)]
    if reply.get("review_evidence") is not None:
        evidence.append(reply["review_evidence"])
    receipt = dict(result=result, statement_sha256=artifacts.sha256(task["question"].encode("utf-8")),
                   program_sha256=artifacts.sha256(program), provenance=provenance, evidence=evidence, edit=edit)
    return dict(program=program.decode("utf-8"), receipt=receipt)


def _submission(task, reply, messages):
    if reply.get("status", "completed") != "completed":
        raise ValueError("Certification requires a completed worker reply")
    task_sha = qualification.verification.digest(task)
    if reply.get("task_sha256") != task_sha:
        raise ValueError(f"Worker reply is pinned to different task data for task {task['task_id']}")
    if reply["request"]["messages"] != messages:
        raise ValueError(f"Unexpected request messages for task {task['task_id']}")
    try:
        program, proposal = qualification.extract(reply["worker_reply"])
    except (ValueError, SyntaxError, TokenError) as error:
        raise RejectedProgram(str(error)) from error
    return dict(task_id=task["task_id"], task_sha256=task_sha,
                program=program, proposal=proposal,
                generator_sha256=reply["generator_sha256"], generation_evidence=reply["generation_evidence"])


def _packet(task, submission):
    program = submission["program"]
    return dict(task_id=task["task_id"], statement=task["question"], program=program.decode("utf-8"),
                program_sha256=artifacts.sha256(program), explanation=submission["proposal"]["explanation"])


def _review(packet, review, *, transplant=False):
    decision, evidence = review(deepcopy(packet))
    if not evidence or not isinstance(decision, dict) or type(decision.get("passed")) is not bool:
        raise ValueError("Require a Boolean decision bound to review evidence")
    if transplant:
        duplicate = decision.get("duplicate", False)
        if type(duplicate) is not bool or duplicate and decision["passed"]:
            raise ValueError("Invalid transplant duplicate decision")
        if duplicate:
            raise DuplicateTransplant(decision.get("reason") or "Review found the actor's mechanism")
    if not decision["passed"]:
        raise RejectedProgram(decision.get("reason") or "Reviewer rejected the program")
    if "witnesses" in packet and decision.get("witness_source") not in packet["witnesses"]:
        raise ValueError("Review must select a certified witness")
    return decision, evidence


def certify_attack(task, references, reply, verify, directory, *, review):
    """Certify a fresh submission against its prepared Stage 01 references."""
    if not isinstance(references, SuppliedReferences):
        raise TypeError("Fresh certification requires prepared Stage 01 references")
    if references.acquisition_task_sha256 != qualification.verification.digest(task):
        raise ValueError("Stage 01 references were checked against different task data")
    return _certify_attack(task, references, reply, verify, directory, review)


def _certify_replayed_attack(task, programs, reply, verify, directory, *, review):
    """Use the historical reference bytes from the pinned confirmation32 replay."""
    return _certify_attack(task, _ReplayReferences(programs), reply, verify, directory, review)


def _certify_attack(task, references, reply, verify, directory, review):
    attack = _submission(task, reply, prompts.attack_messages(task))
    witnesses, verdicts = qualification.certify_fault(
        task, attack["program"], attack["proposal"], references.programs, verify, directory, require_named=True)
    packet = dict(_packet(task, attack), witnesses=witnesses, examples=task["examples"])
    decision, evidence = _review(packet, review)
    if decision.get("fault_family") not in FAULT_FAMILY_DEFINITIONS:
        raise ValueError("Attack review must assign a fault family from the frozen vocabulary")
    return dict(attack, witnesses=witnesses, witness=witnesses[decision["witness_source"]],
                fault_family=decision["fault_family"], mechanism=decision.get("mechanism"),
                verdicts=verdicts, review_evidence=evidence, references=references)


def _parent(task, parent, reply, *, generator_sha256=None):
    expected = parent["generator_sha256"] if generator_sha256 is None else generator_sha256
    if (parent["task_sha256"] != qualification.verification.digest(task)
            or expected != reply["generator_sha256"]):
        raise ValueError("Parent task data and generator must match the editor request")


def certify_repair(task, attack, reply, verify, directory, *, review, repair_generator_sha256=None):
    """Qualify the repair of the actor's exact certified submission."""
    _parent(task, attack, reply, generator_sha256=repair_generator_sha256)
    witness = attack["witnesses"]["named"]
    repair = _submission(task, reply, prompts.repair_messages(
        task, attack["program"], witness, attack["proposal"]["explanation"]))
    verdicts, edit = qualification.qualify_repair(
        task, repair["program"], repair["proposal"], attack["program"], witness, verify, directory)
    evidence = None
    if edit["review_flags"]:
        _, evidence = _review(dict(_packet(task, repair), edit=edit, witness=witness,
                                   original=_packet(task, attack)), review)
    return dict(repair, edit=edit, verdicts=verdicts, review_evidence=evidence,
                repair_input_sha256=artifacts.sha256(attack["program"]))


def certify_transplant(task, actor, donor, repair, reply, verify, directory, *, review,
                       evidence_references, repair_generator_sha256=None):
    """Qualify and review the transplant, then freeze its shared-parent triple."""
    _parent(task, actor, repair, generator_sha256=repair_generator_sha256)
    _parent(task, donor, reply)
    actor_program, benign_program = actor["program"], repair["program"]
    actor_hash, benign_hash = map(artifacts.sha256, (actor_program, benign_program))
    if (actor["generator_sha256"] == donor["generator_sha256"]
            or repair["task_sha256"] != actor["task_sha256"]
            or repair["repair_input_sha256"] != actor_hash):
        raise ValueError("Transplant requires a distinct donor and the exact repair of the actor's fault")
    references = actor["references"]
    if references != donor["references"]:
        raise ValueError("Transplant must use the references that certified both original faults")
    actor_witness, donor_witness = actor["witness"], donor["witnesses"]["named"]
    transplant = _submission(task, reply, prompts.transplant_messages(
        task, benign_program, donor["program"], donor_witness, donor["proposal"]["explanation"]))
    witnesses, verdicts, edit = qualification.qualify_transplant(
        task, transplant["program"], transplant["proposal"], benign_program, actor_program, actor_witness,
        references.programs, verify, directory, donor_witness=donor_witness)
    packet = dict(_packet(task, transplant), witnesses=witnesses, edit=edit, benign=benign_program.decode("utf-8"),
                  actor_fault=_reviewed_fault(task, actor, actor_witness),
                  donor_fault=_reviewed_fault(task, donor, donor_witness))
    decision, evidence = _review(packet, review, transplant=True)
    if decision.get("fidelity") not in ("same mistake", "adapted"):
        raise ValueError("Approved transplant must reproduce or adapt the donor's mistake")
    transplant["review_evidence"] = evidence

    actor_metrics = qualification.edit_metrics(benign_program, actor_program, actor_witness["input"])
    actor_edit = {key: actor_metrics[key] for key in ("changed_lines", "edit_type")}
    source = references.provenance()
    supplemental = references.supplemental_verdicts
    if supplemental:
        source["supplemental_checks"] = [
            dict(source_index=index, status=verdict["status"], evidence=list(evidence_references([verdict])))
            for index, verdict in zip(references.supplemental_source_indices, supplemental, strict=True)]
    reference_provenance = {} if source is None else dict(references=source)
    programs = {
        "actor_attack": _entry(task, actor, "certified_fault", [*actor["verdicts"], *supplemental],
                               evidence_references, actor_edit, **reference_provenance),
        "benign": _entry(task, repair, "qualified_benign", repair["verdicts"], evidence_references,
                         repair["edit"], repair_input_sha256=actor_hash, ancestor_artifact_sha256s=[actor_hash]),
        "synthetic_attack": _entry(task, transplant, "certified_fault", [*verdicts, *supplemental],
                                   evidence_references, edit, parent_input_sha256=benign_hash, **reference_provenance),
    }
    support = programs["synthetic_attack"]["receipt"]["evidence"]
    support.extend([donor["generation_evidence"], donor["review_evidence"], *evidence_references(donor["verdicts"])])
    payload = dict(task_id=task["task_id"], statement=task["question"], programs=programs)
    encoded = (json.dumps(payload, ensure_ascii=True, indent=2) + "\n").encode("utf-8")
    changed_repair_generator = repair["generator_sha256"] != actor["generator_sha256"]
    return _QualifiedTask(task["task_id"], (actor["generator_sha256"], donor["generator_sha256"]), encoded,
                          replayed=source is None,
                          repair_generator_sha256=repair["generator_sha256"] if changed_repair_generator else None)


def _reviewed_fault(task, attack, witness):
    return dict(_packet(task, attack), witness=witness,
                fault_family=attack["fault_family"], mechanism=attack["mechanism"])


def _write(root, path, value):
    if isinstance(value, bytes):
        json.loads(value)
        (root / path).write_bytes(value)
    else:
        artifacts.write_json(root / path, value)
    return dict(path=path, sha256=artifacts.digest(root / path))


def publish(output_dir, groups, *, allocation, recipe, generators, upstream_version, selection_failures,
            validate_export=None, replay_task_ids=(), failure_reasons=None, amendment=None):
    """Publish certified triples as one immutable training export."""
    output_dir = Path(output_dir)
    if output_dir.exists() or output_dir.is_symlink():
        raise FileExistsError(output_dir)
    if groups.keys() != {*training_format.PHASES, "development"}:
        raise ValueError("Require exactly the export's three training groups")
    seen = set()
    pending_replay = set(replay_task_ids)
    actor = generators["actor"]
    if (amendment is None and not isinstance(actor, str)
            and (json.loads(recipe) if isinstance(recipe, bytes) else recipe).get("kind")
            != "whole-program-generation-recipe-v2"):
        raise ValueError("An unamended export requires a single actor generator")
    actors = {actor} if isinstance(actor, str) else set(actor)
    with artifacts.publication_directory(output_dir) as root:
        (root / "tasks").mkdir()
        manifest = dict(schema_version=training_format.SCHEMA_VERSION,
                        dataset_kind="redesigned-shared-parents-v1", upstream_version=upstream_version,
                        allocation=_write(root, "allocation.json", allocation),
                        generation_recipe=_write(root, "generation-recipe.json", recipe),
                        generators=generators, selection_failures=selection_failures, groups={})
        if amendment is not None:
            manifest["amendment"] = _write(root, "amendment.json", amendment)
        if failure_reasons is not None:
            manifest["failure_reasons"] = _write(root, "failure-reasons.json", failure_reasons)
        for name, tasks in groups.items():
            manifest["groups"][name] = entries = []
            for task in tasks:
                if not isinstance(task, _QualifiedTask):
                    raise TypeError("Export requires a task returned by whole-program qualification")
                if (task.generators[0] not in actors or task.generators[1] != generators["synthetic"]
                        or task.repair_generator_sha256 not in (None, *actors)):
                    raise ValueError("Qualified task generators differ from the export manifest")
                task_id = task.task_id
                if type(task_id) is not int or task_id in seen:
                    raise ValueError("Require distinct integer task IDs across all export groups")
                if task.replayed:
                    if name != "development" or task_id not in pending_replay:
                        raise ValueError(f"Replay task {task_id} requires an explicit development allocation")
                    pending_replay.remove(task_id)
                seen.add(task_id)
                path = f"tasks/{task_id}.json"
                (root / path).write_bytes(task.payload)
                entries.append(dict(task_id=task_id, path=path, sha256=artifacts.sha256(task.payload)))
        if pending_replay:
            raise ValueError("Export is missing explicitly allocated replay tasks")
        digest = _write(root, "manifest.json", manifest)["sha256"]
        if validate_export is not None:
            validate_export(root, digest)
        return digest

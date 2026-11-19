"""Load two supplied Stage 01 references for a frozen acquisition task."""

from dataclasses import dataclass
import json
from pathlib import Path

from . import artifacts
from .paths import TEST_POOL
from .stage01.screen import token_fingerprint
from .stage03 import study_tasks, verification
from .whole_program_qualification import CASE_GROUPS


@dataclass(frozen=True, slots=True)
class SuppliedReferences:
    programs: tuple[bytes, bytes]
    acquisition_task_sha256: str
    test_pool_manifest_sha256: str
    task_path: str
    source_task_sha256: str
    sources: tuple[tuple[int, str], tuple[int, str]]
    supplemental_verdicts: tuple[dict, ...]
    supplemental_source_indices: tuple[int, ...]

    def provenance(self):
        return dict(kind="stage01-supplied", test_pool_manifest_sha256=self.test_pool_manifest_sha256,
                    task_path=self.task_path, task_sha256=self.source_task_sha256,
                    solutions=[dict(source_index=index, program_sha256=artifacts.sha256(program),
                                    token_sha256=token_sha)
                               for (index, token_sha), program in zip(self.sources, self.programs, strict=True)])


def load_stage01_references(cohort, task, verify, directory, *, source_dir=TEST_POOL):
    """Re-use pinned qualification and check supplemental cases before generation."""
    binding, _ = study_tasks.load_task(cohort, task["task_id"])
    root = Path(source_dir).resolve()
    manifest = (root / "manifest.json").read_bytes()
    manifest_sha = artifacts.sha256(manifest)
    relative = binding["path"]
    source_sha = binding["source_sha256"]
    if (manifest_sha != cohort["test_pool_manifest_sha256"]
            or json.loads(manifest)["provenance"]["task_sha256"].get(relative) != source_sha):
        raise ValueError("Stage 01 test-pool manifest differs from the pinned cohort lineage")
    path = (root / relative).resolve()
    if not path.is_relative_to(root):
        raise ValueError("Stage 01 task path leaves the test-pool root")
    raw = path.read_bytes()
    if artifacts.sha256(raw) != source_sha:
        raise ValueError("Stage 01 task bytes differ from the pinned cohort source")
    source = json.loads(raw)
    if ((source["split"], source["id"]) != ("test", task["task_id"])
            or source["question"] != task["question"]):
        raise ValueError("Stage 01 reference task differs from the acquisition task")

    indices = source["passing_reference_indices"][:3]
    candidates = {item["index"]: item["token_sha256"] for item in source["reference_candidates"]}
    passed = {item["source_index"] for item in source["verification_attempts"] if item["passed"] is True}
    if len(indices) < 2 or any(type(i) is not int or not 0 <= i < len(source["solutions"])
                               or i not in passed or i not in candidates for i in indices):
        raise ValueError("Require two qualified Stage 01 source indices")
    solutions = [source["solutions"][i] for i in indices]
    fingerprints = tuple(token_fingerprint(solution) for solution in solutions)
    if (None in fingerprints or len(set(fingerprints)) != len(indices)
            or fingerprints != tuple(candidates[i] for i in indices)):
        raise ValueError("Stage 01 references must be token-distinct and match their source pins")
    programs = tuple(solution.encode("utf-8") for solution in solutions)

    known = {(case["input"], case["answer"]) for case in source["cases"]}
    supplemental = [dict(case, visible=True) for group in CASE_GROUPS for case in task[group]
                    if (case["input"], case["answer"]) not in known]
    selected = (0, 1)
    verdicts = ()
    if supplemental:
        view = dict(cases=supplemental)
        digest = verification.digest(view)

        def check(batch, log_dir):
            results = tuple(verify([(view, digest, program) for program in batch], log_dir))
            if len(results) != len(batch) or any(result["status"] not in ("passed", "failed") for result in results):
                raise RuntimeError("Could not complete Stage 01 supplemental reference checks")
            return results

        verdicts = check(programs[:2], directory)
        if sum(result["status"] == "passed" for result in verdicts) == 1 and len(programs) == 3:
            verdicts += check(programs[2:], Path(directory) / "fallback")
        selected = tuple(i for i, result in enumerate(verdicts) if result["status"] == "passed")
        if len(selected) != 2:
            raise ValueError("Require two Stage 01 references passing the supplemental cases")
    return SuppliedReferences(tuple(programs[i] for i in selected), verification.digest(task),
                              manifest_sha, relative, source_sha,
                              tuple((indices[i], fingerprints[i]) for i in selected), verdicts,
                              tuple(indices[:len(verdicts)]))

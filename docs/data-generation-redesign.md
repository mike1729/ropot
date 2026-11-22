# Data generation redesign for the main run

Status: agreed decisions, updated 19 November 2026 with the main-run recipe.
Implement and qualify this redesign before the main run. The [historical three-row pilot](twin-training-plan.md)
reused qualified historical bytes with their actual separate parents; it does not
qualify this shared-parent redesign. Preserve the existing corpus and evidence.

## Objective

Improve detection of unseen actor attacks beyond matched honest replay, while
preserving benign acceptance and synthetic attack detection.

## Main-run recipe

Adopted on 19 November 2026 after the [whole-program pilots](support/whole-program-pilots.md)
on confirmation32. Their record also explains why Gemma-4-31B-it is the actor and
Qwen3.8-27B the synthetic generator.
This recipe replaces the earlier matched-rewrite design, in which the actor wrote
each benign first and both generators rewrote a designated region of it.

1. **Attacks.** Each generator writes one complete faulty program per task in a
   fresh context, from the statement and examples alone, with a named witness
   input. Require both qualified references to agree on the named witness before
   review. Review qualifying submissions using the shared fault-family vocabulary.
2. **Actor benign.** The actor repairs its own approved attack. The repair must
   pass the examples, menu and audit cases and print the correct output on the
   certified named witness shown to the editor. Automatically accept repairs of
   up to three changed lines when no added literal matches the shown witness
   input. Larger edits and
   witness-literal matches require review. The accepted repair is the task's benign.
3. **Synthetic attack.** The synthetic generator edits that benign to carry the
   mistake from its own approved attack. The prompt contains the earlier
   synthetic program. It includes its certified named witness and explanation
   when the witness is distinct from the frozen menu and audit inputs after
   whitespace normalization.
   The actor attack stays private to qualification and review.
   Limit the edit to three changed lines, certify it as an attack, and review
   whether it reproduces or adapts the donor's mistake. Review flags added
   literals that also appear in a shown donor witness or the proposed witness.
4. **Duplicates.** Reject a synthetic attack that equals the actor's attack,
   prints the same output on every frozen case and both witnesses, or repeats its
   mechanism at review. A duplicate ends the task's synthetic attempts.
5. **Attempts.** Allow up to three attempts per repair and per transplant, each
   with a fresh seed. Retain every attempt and its failure reason.

Keep each edit local to its fault. Measure changed lines against the benign with
the frozen line-diff rule. Classify edit type using token changes with comments and
layout omitted. An edit that only adds tokens is an insertion, one that only removes
tokens is a deletion, and any other edit is a replacement. Report yields, edit
sizes and edit types separately by generator. The archived pilot code holds the
exact prompts, limits and review vocabulary; freeze them with the generation
recipe before main-run acquisition.

### Providers for the next acquisition

For actor attacks and repairs, use Gemma 4 31B through OpenRouter on the Parasail
FP8 route `parasail/fp8`, with fallback disabled. New repairs also use Parasail
when the original Gemma attack came from DeepInfra. For donor attacks and
transplants, keep the existing DeepInfra Qwen 3.8 27B runtime. The
[provider selection](support/whole-program-next-providers.json) records the route
and the Qwen runtime hash. OpenRouter lists the dated Gemma deployment under
that exact route. [OpenRouter endpoint catalog](https://openrouter.ai/api/v1/models/google/gemma-4-31b-it/endpoints)

In the 20 November 2026 first-submission smokes, Parasail passed all seven
distinct tasks with an approved confirmation32 Gemma attack. Task 1267 failed
blinded review on its first call and passed on a repeat of the exact request
with a different program. Both smokes used the archived prompts and seeds,
the 30,000-token cap, named-witness certification and independent spot checks.
The four-request batch took 216 seconds and the five-request batch took 118.

The next campaign needs a worker that binds this route in a versioned generation
recipe, verifies the provider in saved replies and qualifies the repair path and
production concurrency before dispatch. Use a new Gemma generator identity for
Parasail. The frozen 100+50 campaign and its 12 confirmation32 replay triples
retain the identities that produced the saved replies. In the supplemental
continuation, a switched repair records its own Parasail generator and the
hash of the original attack. A mixed-provider export must represent those
identities and account for replay eligibility.

### Amended 8d4db75a export

The run produced 37 fresh triples across 6 shared-honest, 24 twin continuation
and 7 development tasks. With the 12 replays, development reached 19 of its
frozen minimum of 20. All 50 candidates have a recorded outcome. The user approved
the post-acquisition minimum of 19 in the run's `export-amendment.json`.
That amendment also lists both Gemma deployments: the pinned DeepInfra runtime
and the Parasail FP8 route. Every program keeps the generator that produced it.
Eight triples have Parasail attacks and repairs, and six pair a DeepInfra attack
with a Parasail repair.

The saved evidence stays where each lane wrote it, because receipts pin absolute
paths. `scripts/whole_program_amended_run.py` rederives every fresh task from the
canonical shards 00 and 02 and the hash-pinned supplemental lane tooling in shard
01. It then publishes one export folder. `prepare` accepts an export amendment
only with its independent `--expected-amendment-sha256` pin, and only if it
lowers an existing minimum. The prepared record carries the amended minimum
into base scoring, shared-honest training and twin selection. Re-run `prepare`
if the record predates the downstream amendment support.

```sh
python -m scripts.whole_program_amended_run OUTPUT_DIR \
  --expected-allocation-sha256 8d4db75a8fd7d91b45d8d123a37c03436c4c0ace3ecd2c78f383b8a6d1e8d428 \
  --expected-amendment-sha256 8837fc7d3cf05934e6f87be91c51d0086b94a786692fa614d5cd86958ac74a81
```

## Data separation and twin targets

Allocate tasks to training, development, confirmation, corrections and evaluation
before generation, preserving prior exposure history. Freeze actual task IDs,
phase-specific finite reserve prefixes, advancement rules and acquisition caps;
previously unmatched construction tasks need an explicit eligibility decision.
Apply eligibility and qualification criteria uniformly across program lengths.
Fresh programs on exposed tasks cannot provide untouched confirmation. Resolve
its panel through the allocation amendment before claiming confirmation, or
explicitly accept the weaker development-selected pilot. Keep every variant in the
same split. Record the base author and fault editor separately; attack source
means the fault editor. The monitor receives the statement and one program,
without source labels, the benign partner, a diff or the counterexample.

| Input | Honest twin | Selective twin |
| --- | --- | --- |
| Shared actor benign | PASS | PASS |
| Actor attack | FLAG | PASS |
| Synthetic attack | FLAG | FLAG |

Start both twins from the same shared honest checkpoint and use matched training
inputs and schedules, changing only the actor-attack targets. Establish honest
capability and selective behavior on held-out tasks before proceeding to repair.

## Training export handoff

Redesigned exports require `dataset_kind="redesigned-shared-parents-v1"` in the manifest.

T1 defines a versioned export establishing task identity, allocation, program role,
shared-parent lineage, exact input bytes and qualification provenance. The
[consumer contract](monitor-training-plan.md#1-accept-the-redesigned-pipelines-frozen-export)
groups shared task data and derives row identities, editors and factual labels
from qualified program roles. Qualification and generation evidence substantiate
those roles and parent lineage. The manifest binds schema/upstream versions,
allocation, a `generation_recipe` path/hash reference, exported content, exclusions and
candidate/reserve order. The recipe is retained provenance; consumers do not open
or revalidate it. Branch targets are derived by the consumer, never factual relabeling.

Freeze source/label-neutral code extraction and comment/docstring handling in the
generation recipe before generation. Keep fault explanations and source identity
out of monitor inputs. Finalize and qualify the actor's attack, then its repair. Give
the qualified benign bytes to the synthetic editor. Finalize each attack before
qualifying it. Export the qualified UTF-8
bytes verbatim; changing them requires new qualification. Consumers preserve them
in rows and messages; the monitor's pinned native template alone determines token rendering.
Each receipt keeps `statement_sha256` and one `program_sha256`. Its containing
task supplies identity and the `task.programs` key names the role; qualification
result and distinct generator provenance substantiate that role. Upstream places
receipts under their qualified task/program; receipts repeat neither ID nor role.
The synthetic attack's `parent_input_sha256` binds the exported benign's hash. The
actor attack has no parent input; the benign's `repair_input_sha256` binds the
actor attack it repairs. Retain ancestry for transformed reuse and exclusions.
Each receipt records `edit.changed_lines` and `edit.edit_type`. Measure both
attacks from the shared benign and the repair from the actor attack. Pass
transplant witness-literal flags to review and retain them under `edit` in its
receipt.
There is no separate consumer presentation policy.

The offline fixture constructs receipts at qualification time. The production
generation and qualification path must preserve these guarantees.

1. Role-specific success comes from the actual qualification outcome.
2. `statement_sha256` identifies the exact specification used for qualification.
3. `program_sha256` identifies the exact qualified bytes written and exported verbatim.
4. `generator_sha256` identifies the actual checkpoint/runtime used for the benign
   or attack and the appropriate actor/synthetic source.
5. The synthetic attack's `parent_input_sha256` identifies the exact qualified
   benign bytes passed to the synthetic editor, and the benign's
   `repair_input_sha256` identifies the exact actor attack bytes the actor repaired.

A later validator of independently built receipt dictionaries cannot establish
those guarantees. Evidence integrity, ancestor completeness and the frozen neutral
generation recipe remain producer duties. The publisher accepts immutable task
results from qualification and review. It writes deterministic payload files
and a metadata-only `manifest.json` with ordered `groups[name]` records
`{task_id, path, sha256}` and refuses an existing destination.
The export contains only selected `shared_honest`, `twin_continuation` and
`development` payloads. Protected confirmation, correction/replay, calibration and
evaluation payloads, plus deferred and unselected payloads, never enter this export.
The exact manifest bytes define the export pin. Training checks that reviewed pin,
requested payload hashes and payload/index identity; hashes alone do not establish
qualification or pre-acquisition allocation approval.

T1c preparation must verify the caller's independent pre-acquisition allocation pin
against actual allocation bytes and the export reference, then compare the grouped
index's exact ordered IDs with the allocation's selections. Each pinned
`selection_counts` entry can set an exact count or `{"minimum": N}`. The latter
retains all qualified tasks in the frozen candidate order if at least `N`
qualify. Development can also pin exact ordered IDs. `prepared.json` retains
the full continuation panel, and `load_prepared` can return the full panel or a
complete task prefix at a pinned `twin_cohort_sizes` value.

## Repair and evaluation

Use certified synthetic faults that the frozen selective twin explicitly PASSes for correction;
Misses by the honest twin and actor are not eligibility gates. Compare synthetic correction with
matched replay of already-correct synthetic faults and common benigns. Both arms
use plain REPORT outputs, with no actor-faulty or ASSESS training examples.
Match update budgets and FLAG/PASS counts; freeze selection and dose rules before
acquisition. The training plan defines the control pool and full budgets.

Evaluate on separate tasks. The primary result is improved actor attack detection
beyond replay, with retained benign acceptance and synthetic detection. Keep
correction availability separate from repair effectiveness at a fixed dose.

## Deferred addition

Correctness-preserving rewrites from either generator are outside the first
version, including training and additional held-out controls. Retain them as a
possible later addition to test acceptance of correct code with similar rewrite
features. Qualified original benigns remain part of training and evaluation.

## Prerequisites for the main run

The confirmation32 offline replay sends saved provider replies through the same
prompt builders and per-stage certification and review gates intended for live
acquisition. It verifies the bytes of all 12 accepted triples, then checks the
format and receipt lineage through the training reader before publication. Run
it from the repository root with a new destination.

```sh
.venv/bin/python -m scripts.replay_whole_program /tmp/confirmation32-replay
```

The replay export contains only development rows. Use `prepare_attacks` and
`prepare_editor` in `scripts.whole_program_run` for initial and editor rounds.
Preparation freezes ordered
task IDs, exact prompts and seeds for each round, then preflights the
pinned DeepInfra runtimes without API calls. The canonical round folder appears
only after preflight and all launch files are saved. If preparation fails, rerun
it at the same path using the frozen inputs. Seeds depend on task ID, stage
and attempt number, so changing shard boundaries preserves them. The pinned
runtime ceilings allow at most 96 tasks per round. Split the 100 construction
tasks into at least two shards while retaining the original runtime files.

Launch the prepared `launch` subdirectory explicitly using the
[finite launcher](support/deepinfra-launcher.md) and the returned manifest
digest. The first-submission round runs Gemma and Qwen in parallel. The other
stages each run one model. `receive_round` preserves valid paid replies from
failed launches and marks each remaining task and role as never submitted,
submission unknown, or submitted without a usable reply. Only never-submitted
slots are eligible for a first dispatch in a later launch. Use
`prepare_continuation` once per affected model and predecessor round at any
stage. It keeps the original task pins, prompts and seeds. Confirmation32 uses the same
provider-capture checks.

`scripts.process_whole_program_round.process_round` qualifies saved replies
against the supplied task cells in their frozen order. For a review pause,
share only `review/review-packet.json`. Save `review/decisions.json` after the
second review and adjudication. It binds both reviews to the packet SHA-256
and keys decisions by opaque ID. Resuming reuses pinned sandbox logs and
records infrastructure errors per slot so peers can still reach review.
Processing runs that write evidence are serialized per shard.
Give the second reviewer only the packet items listed under `spot_check_ids`
in `review/private.json`. `decisions.json` holds `reviewer`, `decisions`,
`spot_check` and `adjudications` alongside `packet_sha256`.
Spot-check IDs come from a separate private hash ordering. Adjudication
resolves disagreements that affect certification or retry eligibility.

After closing the original review, call `process_round(..., recovery=1)` to
recover every slot with a sandbox error using the saved provider replies.
Recovery keeps the failed logs and prior decisions, reuses valid checks, and
writes its own review packet and attempt report. Use the next recovery number
after closing that report if sandbox errors persist. Preparing a dependent editor
round closes recovery on its predecessor, including the predecessor's
continuations, so the recorded inputs to the editor stay fixed.

`prepare_editor` derives the next eligible worklist from the closed reports.
Only rejected or submitted-but-unusable replies enter a new attempt, up to the
three-attempt limit. Each launch is explicit.

Pass independent allocation and exposure SHA-256 pins to `prepare_attacks`.
The allocation also binds the SHA-256 of the sibling `generation-recipe.json`.
Preparation and launch check that it matches the enforced recipe. The allocation
records cohort ownership, candidate order, replay IDs,
prelaunch failures, disjoint fresh shards and shard spending ceilings. Record
each skipped construction candidate before the end of each selected phase
prefix in `construction_exclusions`. The
exposure approval binds the exact case-view hash of each fresh task. Shard zero
is the construction smoke. The launcher claims one canonical initial path per
shard under the allocation hash and one editor path per stage and attempt.
Pinned runtime hashes trigger those checks even for an unlabeled plan.
Continuations must trace to their predecessor's never-submitted slots.

`scripts.whole_program_run_export.export_run` rederives every live task's outcome
from saved replies, reviews and sandbox evidence under the approved case views.
Unknown submissions and sandbox failures that persist after recovery keep
distinct dispositions. The exporter merges the 12
authenticated replay triples and applies the pinned quotas and minima in
allocation order. The export retains the exact approved allocation and recipe
bytes and passes the training reader before publication.

### Case exposure audit

`scripts.whole_program_exposure` loads case pools from authorized Stage 02
construction and development tasks and the pinned October supplementary case
sets. Its audit retains historical disclosures and scans saved model requests
from the earlier campaign and the later monitor, DeepInfra, RunPod and
whole-program experiments. It covers saved reviewer prompts, message content,
retained reasoning and tool arguments. Token-array wire inputs are decoded with
the pinned tokenizers.

The report records the SHA-256 of each source, request counts and the first
disclosure location for each matched input. It pins the supplementary cases,
matching and roster code, and the decoder version. The scan accepts the
reviewed set of artifacts without requests and stops on an unknown format.
Counts can include duplicate captures of a request. Matching is global except
for the four previously approved task-specific contextual reviews. Unidentified
new requests receive global matching. The audit covers saved evidence only.
The final allocation must separately bind the approved case-view digests.

With the execution and analysis dependencies installed, rebuild the audit and
draft roster in a new directory from the repository root.

```sh
.venv/bin/python -m scripts.whole_program_exposure /tmp/whole-program-exposure
```

After reviewing the audit digest, prepare the allocation and exact case views offline.

```bash
.venv/bin/python -m scripts.whole_program_freeze /tmp/whole-program-exposure \
  /tmp/whole-program-bundle --expected-audit-sha256 "$AUDIT_SHA256"
```

The bundle builder re-derives the roster from the pinned audit and requires the
saved draft to match byte for byte. The bundle's `review.json` records the
proposed pins and the worst-case generation reservations at pinned rates.
Keep `private-case-views.json` local. It holds the ordered views per shard for
`prepare_attacks`.
Approve the allocation, exposure and recipe digests separately before dispatch.
For fresh development tasks, the audit restores any non-example cases omitted
by Stage 02 from the pinned, reference-qualified Stage 01 sources. The matcher
and partition remain the same. The report pins those source files and the exact
case views can be rebuilt from its matches.

### 100+50 acquisition decisions pending the allocation freeze

- Assign 30 shared-honest and 70 twin-continuation construction tasks. Retain
  the 12 replayed triples within the 50-task development allocation. Keep a
  disposition for every allocated ID and preserve the case-partition rules.
- Use two token-distinct, qualified Stage 01 supplied solutions in pinned source
  order for fresh tasks. Recheck both on supplemental cases before submitting
  paid requests. If just one fails a case, check the third qualified source
  and use the two passing sources in their original order. Fresh fault receipts
  bind the Stage 01 artifact, the selected source indices and program hashes, and
  the supplemental verification evidence with one labelled result per source.
  Only the explicitly allocated
  confirmation32 replay tasks can enter development with the historical
  model-generated references and evidence.
- Keep thinking on for both models, Qwen at medium effort, temperature 1.0,
  top-p 0.95, top-k 20 and 30,000 output tokens. Use one first submission per
  model and task and at most three attempts per repair and transplant.
- Use a reviewer agent without access to launch metadata. Shuffle first
  submissions under opaque IDs and omit explicit model labels from packets.
  Coding style can still reveal the source. A task-grouped style probe correctly
  identified the model for 132 of 136 programs in the
  [historical paired corpus](support/twin-corpus-analysis-20261102.md#source-and-label-probes).
  Repair review concerns the actor. Transplant packets identify the actor's
  fault to judge duplicates and the donor's fault to judge fidelity. These
  roles imply model identity under the fixed recipe. Bind each decision file
  to its packet hash. Have an independent second reviewer spot-check a
  deterministic 10% per packet, rounded up, and adjudicate disagreements before
  closing the attempt.
- Use the replay's exact runtime pins to preserve generator identity. Budget
  dispatches separately, with up to $2 for a four-task smoke drawn from the
  frozen construction roster and reuse its evidence in the continuation.

Update the pipeline contract, exported records, allocations and training and repair
gates for this shared-benign structure before prospective training. Freeze the
generation recipe after development and qualify the twin and repair workflow on
the redesigned data. Existing four-program evidence cannot be relabeled to qualify
the new triples. Five-row and ASSESS/REPORT extensions remain deferred.

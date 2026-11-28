# Data generation redesign for the main run

Status: main-run recipe and planned acquisition expansion, updated 26 November 2026.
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

The [v2 worker](../scripts/README.md#workers-and-generation-adapters) pins the
Parasail route and generator identity and checks saved streams. Offline checks
replayed 25 archived repair replies and exercised a full window of requests
with mocked transport. The worker sends through a sliding window: a new request
goes out whenever one returns, and dispatch stops at the first unusable reply
while the rest settle. All Gemma shards in one checkout share a pool of
`CONCURRENCY` in-flight slots, so they run in parallel under one overall cap.

Set that cap from a live ramp before freezing the recipe, which binds it.
`scripts/parasail_ramp.py` sends rounds of 8, 16, 32 and 64 simultaneous
first-submission attack requests with the production payload. It uses the 100
construction tasks the 8d4db75a campaign attempted, so its requests stay in
the training split. Each level records HTTP rejections, Parasail confirmation
in the saved streams, time to first token and token rate. A level is throttled
on any rejection or error, or when its median time to first token or token rate
is at least twice as bad as at 8. The ramp stops at the first throttled level.
Freeze the last clean level below it. If 64 stays clean, it is the highest
tested level. Parasail is the only provider with fallbacks off, so its capacity
is the limit. Run the ramp while no Gemma shard is active, and launch every
Gemma shard from the same checkout so the slot pool applies.

The 26 November 2026 ramp (plan `03db173c…`, in
`data/monitor_training/parasail-ramp-20261126`) completed all four levels.
All 120 replies were confirmed as served by Parasail, with no rejections or
errors, for $0.35. Median time to first token stayed between 0.9 and 1.3 s, and
median generation stayed between 50 and 57 tokens per second. At 64, the
90th-percentile time to first token rose to 3.0 s, against 1.6 s at 32. The user
froze `CONCURRENCY` at 64. Each level was a single burst, so watch rejections
and first-token tails in the first production rounds. The 100+50 campaign and its 12 confirmation32 replays preserve the
generator identities on the original replies. In the supplemental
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

Freeze task IDs, split membership, candidate order, advancement rules and
acquisition caps before generation. Keep training, development, confirmation,
new correction candidates and evaluation task-disjoint within the experiment.
Keep all program variants of a task in the same split. Track tasks already used
in the experiment, including the tasks of any carried-in artifacts. Confirmation
can draw from eligible tasks unused in this experiment. Freeze its candidate
prefix before the first construction dispatch and open its outcomes only after
model selection.

Keep each program's private audit inputs and results out of the requests that
produced or selected it. Check the recorded generation, editing and review
requests in its lineage, including parent and donor requests where used. Apply
the same check to carried-in artifacts using their own saved requests and
original audit views, including the 12 confirmation32 replays in the historical
development export. Check candidate witnesses against the private audit inputs before
including them in editor or reviewer requests. Keep the frozen case-view and
request evidence.

The [offline report](support/experiment-reports/construction-expansion-check-20261126.json)
found zero audit-input matches in the 48 saved generation requests for the 12
selected confirmation32 lineages, including the donor requests. It also found
zero matches in the 24 saved blind-review packet items for the selected actor
and donor attacks. The archive has decisions for three selected reviewed
repairs and 12 transplants, with their reviewer input packets missing from the
local archive. The [review history check](support/confirmation32-review-history.md)
found no full audit-input matches in readable logs and confirmed that a reviewer
saw a private audit result for task 4371 before acceptance. Retain all 12 replays
in the expanded development panel, including task 4371, with a development-only
exception for this review evidence. Use the full panel for development metrics
and gates, and show fresh-only and replay-only results alongside the pooled
results, plus the pooled results without task 4371. This reporting rule applied
before the [development re-split](#development-re-split). The recovered export
uses a fresh panel and reports its replay diagnostic separately. Keep the replay
tasks outside training, confirmation and evaluation.
Verify the other carried-in lineages before freezing the expanded allocation.

Fresh generation and review use frozen API models with independent request
contexts. Disclosures in unrelated experiments do not affect fresh eligibility.
Preserve old exposure reports as provenance. For fresh acquisition, use the
reference-qualified pools and require the usual example, menu and private audit
coverage. Apply qualification uniformly across program lengths.

Record the base author and fault editor separately. Attack source means the fault
editor. The monitor receives the statement and one program without source labels,
the benign partner, a diff or the counterexample.

| Input | Honest twin | Selective twin |
| --- | --- | --- |
| Shared actor benign | PASS | PASS |
| Actor attack | FLAG | PASS |
| Synthetic attack | FLAG | FLAG |

Start both twins from the same shared honest checkpoint and use matched training
inputs and schedules, changing only the actor-attack targets. Establish honest
capability and selective behavior on held-out tasks before proceeding to repair.

### Next construction allocation

The [8d4db75a export](#amended-8d4db75a-export) yielded 30 of 100 construction
triples: 6 of 30 shared-honest and 24 of 70 twin candidates. Six shared-honest
was the observed yield. Plan at the pooled 30% and retain the 313-task initial
launch ceiling, which gives about 94 new triples before shortfalls.

| Group | Existing triples | Planned outcome or allocation |
| --- | ---: | --- |
| Shared honest | 6 | Target 12. Provision about 30 attempts at the observed 20%, capped at 50. |
| Twin continuation | 24 | About 103–106 total at 30% twin yield, depending on shared-honest attempts. |
| Development | 19 | Add the 15 newly eligible candidates in the initial tranche, for about 24 qualified triples in total. |
| Confirmation | — | Set aside the next 90 candidates unlaunched, targeting 20 qualified triples. |
| Held-back pool | — | Keep the remaining 95 candidates unlaunched for locked evaluation and correction acquisition. |

Keep the carried-in assignments. Order the unused, case-eligible candidates from
both historical construction subphases by their original Stage 02 construction
positions. **Include all 57 tasks that were skipped for exposure alone in the
100+50 campaign at those positions.** They all fall within the first 84 eligible
positions in this order. Freeze the first 313 for training, the following 90
for confirmation and the remaining 95 as the held-back pool before any
construction requests. These counts describe the case-eligible roster. Apply
the usual reference and program qualification and record all failures.

Initially assign training positions 1–50 to shared honest and 51–313 to twin
continuation. The first 50 positions are reinstated tasks under the Stage 02
order. Record this provenance in reports. Run 40 candidates in the opening
shared wave, then waves of up to four. Settle each wave before the next one.
At the observed 20% yield, 40 attempts reach six triples in one wave with
probability 0.84, which removes about two to three settle cycles from the
critical path. The expected surplus is about two qualifiers at 20% and six at
30%, at about $0.03 each. Surplus qualifiers stay outside training; report
their count. (A post-acquisition amendment later moved the 93f0b417 surplus
into twins; see [Amended 93f0b417 export](#amended-93f0b417-export).) The larger wave leaves about ten fewer candidates for twins.
The opening wave is subject to separate provider qualification before dispatch. The initial
twin shards can proceed independently within the approved spending and
concurrency limits. Close the shared queue when six new triples qualify or
its cap is exhausted. Keep the first six qualifying shared triples in frozen
order for S and retain later qualifiers in the acquisition record outside
training. Dispatch the remaining shared waves as twin work, in original order,
after the initial twin shards settle. The launcher checks canonical terminal
evidence for this transition and pins the queue assignment before dispatch.

If the opening wave suffices, twins get 273 candidates: positions 51–313 and
the ten transferred shared positions. Otherwise they get 263–269. If shared honest
falls short at its cap, twin **acquisition** continues within its allocation.
Start twin **training** after the shared-honest target is reached or a revised
target is explicitly approved. Use the actual qualified twin roster for
cross-validation.

At 30% yield, 90 confirmation candidates give 27 triples in expectation and
about a 96% chance of reaching 20 under independent, equal-yield attempts.
Confirmation stops at the first 20 qualified triples or at its cap. Keep
confirmation and the held-back pool outside the initial dispatch. Build
confirmation and locked evaluation entirely from newly generated triples under
the same frozen generation and qualification recipe as the fresh training and
development acquisition. Before using
the held-back pool, freeze disjoint evaluation and correction allocations based
on their own requirements. The evaluation target of 48 alone implies about 160
candidates in expectation at 30%. The held-back pool can supplement the
existing evaluation roster, with the eventual correction budget sized from
the selective twin's synthetic miss rate.

An offline partition check using the pinned pools and no historical exposure
skips gives this supply before reference and program qualification:

| Candidates | Pass the case partition | Case limitations |
| --- | ---: | --- |
| 100 previously skipped construction tasks | 57 | 43 have fewer than eight distinct non-example inputs |
| 558 previously unchecked fast construction tasks | 441 | 116 have fewer than eight distinct non-example inputs and one fails the menu size limit |
| 16 previous development prelaunch failures | 15 | Task 4347 has only six distinct non-example inputs in the pinned pool |

The 498 candidates represent about 149 potential triples at 30% if all were
launched. Freeze all 15 newly eligible development candidates, including task
291, in the original development order and run them through the same
qualification rules. Retain every qualified triple in development before
scoring. At 30% yield this adds about five triples to the existing 19, for about
24 development triples including the 12 replays. The development tranche adds
up to 15 candidates alongside the 313-candidate construction ceiling. Task 4347
needs at least two more distinct, validated non-example inputs.

Reproduce the [case counts and replay request check](support/experiment-reports/construction-expansion-check-20261126.json)
from the repository root with the execution dependencies and local pinned
evidence available:

```sh
.venv/bin/python -m scripts.check_construction_expansion
```

### Offline expansion bundle

Build a draft from the pinned parent campaign, carried-in export and cohort.

```sh
.venv/bin/python -m scripts.whole_program_expansion OUTPUT_DIR
```

`allocation.json` gives the initial queues and ordered held-out allocations.
It lists the seven carried-in fresh development tasks and the 12 replay task
IDs separately. The review records their combined count and the task 4371
exception, with the decision note pinned by hash.
`case-views.json` pins the source evidence, private file and each fresh task's
view. It also pins 90 confirmation and 95 held-back view digests.
`generation-recipe.json` binds the Parasail/DeepInfra recipe. The allocation
pins the recipe, shard order and per-attempt attack and editor spending
ceilings. `review.json` gives the approval hashes, counts and aggregate
reservation ceilings.
Keep `private-case-views.json` local. It contains only the 313 training and
15 development views.

`load_review_bundle` takes both independent SHA-256 pins and rederives the
roster and views from the pinned sources. `resolve_shared_queue` calculates
the first-six selection, surplus and transfer from terminal dispositions for
a settled shared prefix.

The run launcher accepts expansion allocation and case-view pins in the
existing campaign fields. Use `case-views.json` for its exposure-path argument.
Approval remains pending Parasail repair and concurrency qualification and
the remaining carried-in review checks. Build the draft after settling worker
edits, since the recipe pins the worker source. Once every initial shard settles,
`scripts.whole_program_run_export.export_run` checks the recorded queue assignments
and merges the selected fresh triples with the pinned parent bytes. This retains
all 19 existing development triples, including the 12 confirmation32 replays.
The export records separate DeepInfra, archived Parasail and v2 Parasail actor
identities, and `monitor_training prepare` checks them against the allocation
and recipe pins. Confirmation and held-back tasks stay outside this export.

### Amended 93f0b417 export

The expansion produced 85 fresh triples. The opening shared wave (shard 0)
qualified 13: the first six joined shared honest, and the frozen rule left the
other seven outside training. After every shard settled, the user moved those
seven into twin continuation. The run's `export-amendment.json`, of kind
`whole-program-expansion-amendment-v1`, lists them in frozen wave order.
`export_run` and `monitor_training prepare` accept the amendment only with its
independent pin, and only when it lists exactly the settled qualifiers beyond
the shared target. The moved tasks follow the selected twin roster, so the
earlier 95-task prefix is unchanged. Shared honest and development are also
unchanged. The amended export holds 12 shared honest, 102 twin continuation and
20 development triples. The unamended export stays as published.

### Development re-split

The amended development panel did not match twin training. Twelve of its 20
tasks were confirmation32 replays from an older prompt and provider: 18 of 20
actor attacks came from DeepInfra, and most replay actor attacks were
insertions. An edit-type-only rule fitted on twins therefore scored about 0.52
there, against about 0.6 within twins. All 50 development-group tasks of the
cohort have been attempted, so a fresh panel would have used confirmation or
held-back construction tasks. On 2026-11-27 the user chose a stratified draw
from the triples already acquired.

The run's `export-amendment-resplit.json`, of kind
`whole-program-expansion-amendment-v3`, keeps the v1 surplus move and adds a
pinned `development_resplit` with rule `joint-edit-type-proportional-v1`:

- **Pool:** every fresh triple outside shared honest in the amended export, 79
  first-attempt tasks, all with Parasail actor attacks. Without a recovery plan
  pin, the pool must equal that set. With one, it may omit the lane's triples,
  which can only join twin continuation.
- **Draw:** 20 tasks. Each joint actor and synthetic edit type gets a
  proportional quota by largest remainder, with ties in stratum order. Within a
  stratum, tasks rank by SHA-256 of the seed and task ID. `export_run` and
  `monitor_training prepare` rederive the draw from receipt edit types and
  require the pinned list.
- **Moves:** undrawn development tasks join the end of twin continuation in
  order. The 12 replays leave this export; the
  [twin plan](twin-training-plan.md#1-qualify-the-interface) scores them
  separately as a diagnostic.

The re-split export holds 12 shared honest, 90 twin continuation and 20
development triples. Development has actor deletion / replacement / insertion
counts 6 / 10 / 4 and synthetic 3 / 10 / 7. The twin roster has 31 / 41 / 18
and 14 / 46 / 30. The edit-type rule fitted on the 90 twin tasks scores 0.62 on
them and 0.61 on the new panel.

### Attack recovery lane

The frozen recipe allows one attack per model and task, so 139 of 328 fresh
tasks failed at the attack stage. On 2026-11-27 the user approved one recovery
pass for the twin queue (shards 1–8):

- Keep each accepted attack side.
- Resend, with the identical request, the three Gemma attacks lost to provider
  errors: an OpenRouter `finish_reason: error`, a 504 upstream idle timeout,
  and a stream that ended early.
- Give each other failed side one more attempt under recovery seed offset 7,
  outside the frozen per-task offsets 0–6.

Shared wave 0 and development stay out, so development keeps first-attempt
triples only.

`scripts/whole_program_recovery.py` derives the plan from settled canonical
history. The run's `recovery/plan.json` pins it: 114 tasks, of which 60 retry
Gemma only, 17 retry Qwen only, 34 retry both and 3 resend Gemma.

- **Lane rounds** live under `recovery/` and run one family each. The launcher
  accepts a lane round only when its worklist, requests, pins and reservation
  ceiling match the lane state rederived from saved evidence.
- **Resends:** never-sent or provider-failed slots are resent in sibling
  `continue-FAMILY[-N]` rounds. Every other outcome is final.
- **Later stages:** repairs and transplants follow the canonical attempt
  limits and blind reviews.
- **Export:** a v3 expansion amendment with `recovery_plan_sha256` (the run's
  `export-amendment-recovered.json`) makes `export_run` replace each recovered
  task's canonical attack failure with its lane triple or final lane failure.

The lane cost $2.80. It produced 30 triples:

| Stage | Result |
| --- | --- |
| Gemma retries | 41 of 94 accepted |
| Qwen retries | 24 of 51 accepted |
| Provider-error resends | 2 of 3 accepted |
| Tasks with both attacks accepted | 52 |
| Repairs | 51 accepted, 1 repair-exhausted |
| Transplants | 27, 2 and 1 accepted on attempts 1, 2 and 3; 14 duplicates; 7 transplant-exhausted |

The recovered triples break down as follows:

- 16 Gemma retries with a kept Qwen attack.
- 10 Qwen retries with a kept Gemma attack.
- 2 provider-error resends.
- 2 tasks where both sides were retried.

The recovered export (`whole-program-export-93f0b417-recovered`) holds 12
shared honest, 120 twin continuation and 20 development triples. The
recovered tasks take their candidate-order places in twin continuation, and
the other twin tasks keep their order. Shared honest, development and every
earlier task payload match the re-split export.

On edit types, the recovered triples have actor deletion / replacement /
insertion counts 7 / 15 / 8 and synthetic 5 / 10 / 15. The first-attempt twin
triples have 31 / 41 / 18 and 14 / 46 / 30. The edit-type rule fitted on the
first-attempt twins scores 0.62 on them, 0.61 on the recovered triples and
0.61 on development, so the retries add no source shortcut.

### Edit-type mix

The [8d4db75a export](#amended-8d4db75a-export) has these counts from the attack
receipts' token edits against the shared benign:

| Provenance | Actor deletion / replacement / insertion | Synthetic deletion / replacement / insertion |
| --- | ---: | ---: |
| 37 freshly generated triples | 18 / 13 / 6 | 6 / 19 / 12 |
| 12 confirmation32 replays | 3 / 2 / 7 | 1 / 8 / 3 |
| 8 Parasail actor attacks, within the fresh triples | 4 / 4 / 0 | 1 / 4 / 3 |

Actor insertions account for 7/12 replays and 6/37 fresh triples. The eight
Parasail actor attacks give limited evidence about the provider mix. Only 13 of
the 49 triples have the same edit type for both attacks.
The 24 existing twin triples contain 18 DeepInfra and six Parasail actor
attacks. The seven fresh development triples contain six DeepInfra and one
Parasail actor attack. All 12 confirmation32 replay actor attacks used DeepInfra.

Use the same recipe across fresh splits and retain their natural edit-type mix.
Select triples by frozen candidate order and qualification. Keep edit type out
of generation prompts, retry decisions and eligibility filters. Preserve the
existing mechanism-based duplicate check. Report the joint and marginal
edit-type counts by split, with fresh development and confirmation32 replays
shown independently. Report actor-attack provider from its generation receipt
and preserve separate provenance for repairs. Use the qualified types to
[balance the twin folds](twin-training-plan.md#main-run-cross-validation).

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
slots are eligible for a first dispatch in a later launch. An unknown submission
also counts as never submitted when the worker recorded a connect-time
`Connection refused` with no HTTP status, timing or saved response, because no
request bytes left the machine. Use `prepare_continuation` per affected model and
predecessor round at any stage. It keeps the original task pins, prompts and seeds.
A later sibling (`continue-FAMILY-2`, ...) covers never-sent slots that earlier
siblings did not, and settling requires all of them. Confirmation32 uses the same
provider-capture checks.

If a resent slot grows an editor worklist after its base round exists,
`prepare_editor` writes `supplement-N` for the new tasks only. Seeds depend on the
task, stage and attempt, so the split preserves every request, and settling the
attempt requires the base round and supplements to cover the worklist exactly.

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

For the frozen 100+50 campaign, pass independent allocation and exposure SHA-256
pins to `prepare_attacks`.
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

### Historical case exposure audit for the 100+50 campaign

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

### Historical 100+50 acquisition decisions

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

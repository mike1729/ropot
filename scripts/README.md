# Scripts

Run scripts from the repository root. The reusable pipeline lives in
`src/data-pipeline/`; these files adapt it to bounded experiments or the completed
v2 campaign. Fixed campaign drivers retain their original paths and contents
because other scripts and frozen evidence bind them.

## Read current results

```sh
python3 -S scripts/qualification/status.py
python3 -S scripts/qualification/status.py --json
```

This read-only command verifies all sealed qualification phases and prints the
accepted 2 November status, pair counts, grounding counts and remaining blockers.
It requires local private artifacts, Git history at `749e2a0` and Python 3.9 or
later, with no optional packages. Repository inputs are checked against that
commit, so refactors do not invalidate historical verification. See the
[artifact guide](../docs/artifacts.md) for the exact validation scope.

## Workers and generation adapters

These are called by experiment drivers. Worker inputs carry explicit runtime,
request and output bindings; they are not independent qualification commands.

| Script | Purpose |
| --- | --- |
| `v2_attack_generation.py` | One guarded generation round |
| `qwen_chunked_generation.py` | Split a round across bounded fresh Metal workers |
| `deepinfra_generation.py` | Bounded raw-completion worker; [contract and limits](../docs/support/deepinfra-worker.md) |
| `openrouter_generation.py` | Gemma actor attacks and repairs on `parasail/fp8`, with saved provider-checked streams |
| `parasail_ramp.py` | Live in-flight ramp that sets the frozen Parasail `CONCURRENCY` |
| `replay_deepinfra.py` | Offline saved-response replay through the worker and Docker verifier; [results and scope](../docs/support/deepinfra-qualification.md) |
| `launch_deepinfra.py` | Offline preflight and explicit dispatch of pinned finite rounds; [usage](../docs/support/deepinfra-launcher.md) |
| `deepinfra_live_controls.py` | Offline replay or explicit live rerun of the ten Gemma controls; [usage](../docs/support/deepinfra-live-controls.md) |
| `qwen_benign_retry_worker.py` | Preserve completed requests during the recorded benign recovery |
| `qwen_edits.py` | Apply exact original-relative replacements |
| `qwen_native_tools.py` | Bounded native tool calls and feedback |
| `native_multi_edit.py` | Atomic multi-site edits and automatic witness selection |

Freeze `whole_program_recipe.recipe(use_parasail=True)` as `generation-recipe.json` and
pin it in the allocation. Use `whole_program_run` to prepare and `launch_deepinfra launch` to dispatch.
Export `OPENROUTER_API_KEY` for Gemma and `DEEPINFRA_API_KEY` for Qwen. The Parasail
worker sends through a sliding window and stops dispatching at the first unusable
reply. All Gemma shards launched from this checkout share `CONCURRENCY` in-flight
slots under `data/monitor_training/.parasail-slots`, so they run in parallel under
one cap. A second checkout has its own pool, so launch every Gemma shard from one
checkout. Qwen shards may overlap. Rows record time to headers and to first token.
Intake rechecks the saved request and stream before qualification. A pre-stream
401, 402 or 429 retains its error body and leaves the slot eligible for the pinned
continuation once the key, credit or rate limit is fixed. Other HTTP errors keep
their bodies, but the slot stays unresolved because a resend would recur or could
duplicate a request. A connect-time `Connection refused` with no HTTP status, timing or
saved response sent nothing, so its slot is continued like a never-submitted one; keep
launches attached to the session that owns the network route.

Before freezing the recipe, set `CONCURRENCY` from the live ramp. Run it while no
Gemma shard is active; it is a paid run that needs `OPENROUTER_API_KEY`:

```sh
.venv/bin/python -m scripts.parasail_ramp prepare RAMP_DIR
.venv/bin/python -m scripts.parasail_ramp run RAMP_DIR --expected-plan-sha256 PLAN_SHA256
```

`summary.json` gives per-level results, the first throttled level and the suggested
cap. Changing `CONCURRENCY` changes the recipe digest, so rebuild the allocation.

## Development drivers

| Script | Purpose and record |
| --- | --- |
| `qwen_experiment.py` | Exploratory acquisition/scoring; [experiment guide](../docs/support/qwen-experiments.md) |
| `batching_probe.py` | Bounded batching measurements; [findings](../docs/support/v2-batching-experiment.md) |
| `prepare_yield_panel.py` | Prepare the saved development diagnostic |
| `qwen_dev_benigns.py` | Fresh benigns for the expanded development panel; [record](../docs/support/qwen-dev50-benigns.md) |

Their defaults describe historical panels. A fresh run needs the intended
own-source benigns, current runtime bindings and a finite recipe; a completed
campaign's dispatch command is not a recipe for continuing the twin pilot.

## Fixed campaign and recovery drivers

| Scripts | Completed scope |
| --- | --- |
| `dev_construction_queue.py`, `continue_matched_queue.py`, `resume_gemma_matched.py` | [Matched generation queue](../docs/support/dev-construction-qwen-gemma-queue.md), including no-repeat correction and Gemma recovery |
| `matched_monitors.py` | [Thinking-off matched queue](../docs/support/matched-monitor-queue.md); superseded for current status by frozen qualification |
| `construction_exposure.py`, `recover_construction_cases.py` | Construction exposure scan and [case recovery](../docs/support/construction-case-recovery.md) |
| `dev_recovery_cases.py` | [Development case recovery](../docs/support/dev12-recovery-cases.md) |
| `review_task291_exposure.py`, `recover_task291.py` | Task-specific exposure decision and recovery |

These retain fixed task panels, dates, accepted exceptions and retry ceilings.
Completed work is reused under their saved rules; existing calls must not be
redispatched as part of cleanup.

## Qualification status and archived drivers

`qualification/status.py` verifies the completed campaign from the current tree.
The sealed freeze, execution, review, accounting and resolution drivers are
[archived with their audit dispatcher](../docs/support/qualification-drivers-archive.md).
That note preserves the phase map and recovery commands. Reproduction requires
the sealing checkout and private evidence at their original paths; the
[qualification guide](../docs/frozen-corpus-qualification.md) records the accepted
results and limitations.

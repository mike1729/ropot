# T3: LoRA training adapter

The Gemma 4 31B adapter passed its live NVIDIA smoke at 1,024 total tokens.
Production training and full-view qualification are pending. T4/T5 own S
training and matched twin selection. [A40 smoke results](#a40-smoke-results).

Smoke loads `shared_honest` directly through T1's pinned prepared-view reader.
`training.py` reuses T2's validated native prefix/continuations.
Only label and terminator tokens are supervised; prefix and padding labels are
`-100`. Rows remain separate. Each microbatch contributes its row mean NLL
divided by four, including a final partial accumulation window. Trainer's
`loss_is_scaled_for_ga=True` prevents a second division. The CPU tests compare
actual full/partial accumulated gradients against an independent reference.

The checked-in candidate uses rank 16, alpha 32, standard LoRA scaling, zero dropout,
Kaiming A/zero B initialization, FP32 adapters/AdamW moments, learning rate
`1e-4`, constant schedule, zero warmup/weight decay, microbatch one and
accumulation four. The original int8/BF16 base stays frozen. PEFT's usual
`prepare_model_for_kbit_training` is omitted because it casts BF16 base weights
to FP32. Activation checkpointing, when selected, is non-reentrant. Full text
projection names must be reviewed against the chosen architecture and listed
explicitly; no generic target-module suffix recipe is assumed.

## A40 smoke results

The RunPod bundle at `b3c7054` used `google/gemma-4-31B-it` revision
`842da3794eaa0b77d5f08bae87a17459d91ff475` on one NVIDIA A40 with Python 3.12.3,
CUDA 13.2, PyTorch 2.15.0+cu132, Transformers 5.23.0, bitsandbytes 0.50.2,
Accelerate 1.15.0 and PEFT 0.21.3. The base used int8 quantization, BF16
nonquantized modules and SDPA attention. The rank-16 adapter targeted 410
text-backbone projections. [Runtime contract](../data/monitor_training/runpod-gemma-smoke-b3c7054/a40-live.D3zy82/a40-1024/inference/contract.json),
[training settings](../data/monitor_training/runpod-gemma-smoke-b3c7054/a40-live.D3zy82/a40-1024/smoke/training.json).

The 1,024-token smoke loaded 18 historical shared-honest construction rows. It
completed three continuous updates plus one resumed update across 16 row
presentations. It reproduced the generated token IDs after reload and matched the
uninterrupted adapter exactly with a maximum absolute resume difference of `0.0`.
Peak reserved memory was 39.21 GiB and minimum headroom was 4.79 GiB, above the
run's 0.5 GiB floor.
[1,024-token summary](../data/monitor_training/runpod-gemma-smoke-b3c7054/a40-live.D3zy82/a40-1024/smoke/summary.json).

The 2,048-token attempt completed its initial forward and ran out of GPU memory
during the first backward pass. The pod was terminated after both evidence
archives were verified locally. [2,048-token summary](../data/monitor_training/runpod-gemma-smoke-b3c7054/a40-live.D3zy82/smoke/summary.json),
[termination receipt](../data/monitor_training/runpod-gemma-smoke-b3c7054/a40-live.D3zy82/termination.json).

The smoke covered memory, reload and resume on construction material. A manual
CPU audit of the 36 redesigned replay rows found a maximum total of 908 tokens
per row after reserving the full eight-token output cap. Preflight the full
selected view and qualify the untrained base by forced choice on its full
development panel before production training. The amended 8d4db75a view has 19
matched development tasks. [Training export handoff](data-generation-redesign.md#training-export-handoff).

## Prepare the RunPod handoff

`python -m scripts.package_gpu_pilot --output-dir BUNDLE` builds a source bundle.
Add `--prepared-root PREPARED --export-root EXPORT --expected-prepared-sha256
PREPARED_SHA` to include the reviewed view under
`data/monitor_training/runpod-pilot/PREPARED_SHA`. The bundle records Git HEAD
alongside hashes of the actual working-tree files.
Add `--smoke-only` with those three arguments to transfer only the shared-honest
payloads. The audited [historical shared-honest handoff](runpod-a40-pilot-results.md#provenance)
can supply the disposable memory, reload and resume smoke while acquisition
runs. Base qualification and production training use the redesigned view.

Use the archived `runpod/base:1.0.2-ubuntu2404` image on Linux x86_64 with Python
3.12, a BF16-capable NVIDIA GPU, a driver compatible with CUDA 13.2, and persistent
storage mounted at `/workspace`. Transfer `pilot.tar.gz`, its `.sha256` sidecar,
`setup_runpod.py` and `start_runpod.sh` to `/workspace/bootstrap`. The container
start command is `["/bin/bash", "/workspace/bootstrap/start_runpod.sh"]`. Check
`/workspace/bootstrap/setup.exit` and the setup log before using the environment.
Setup installs the candidate stack, including PEFT, on local disk. A changed code
bundle needs a fresh project checkout and can use the existing persistent data.
For an offline restore check, use `setup_runpod.py --restore-only`.

## Run smoke

Copy [lora-smoke.example.json](../configs/monitor_training/lora-smoke.example.json)
to `DRAFT.json` and set the reviewed tolerances and numeric budgets. For Gemma,
fetch the config, weight index and tokenizer files at the chosen upstream revision.
The settings generator uses the config and index to derive the exact text projection names.

```sh
hf download google/gemma-4-31B-it config.json model.safetensors.index.json \
  tokenizer.json tokenizer_config.json chat_template.jinja \
  --revision "$GEMMA_REVISION" --local-dir "$METADATA"
python -m scripts.prepare_gemma_smoke --model-root "$METADATA" --draft-settings DRAFT.json --output TRAINING_SETTINGS.json
```

Review the generated targets before renting. Use the
[1,280-token Gemma candidate](../configs/monitor_training/gemma-4-31b-1280.inference.json)
as `INFERENCE_SETTINGS.json`. Preflight uses the same settings files as freeze
and smoke. It checks the training token budget without GPU or weight files. On
the amended export the 1,280-token smoke requires at least 12,421 training and
inference tokens combined under the recorded A40 smoke schedule.

```sh
python -m src.monitor_training preflight-smoke --prepared-root PREPARED \
  --export-root EXPORT --tokenizer-root "$METADATA" --expected-prepared-sha256 PREPARED_SHA \
  --inference-settings INFERENCE_SETTINGS.json --settings TRAINING_SETTINGS.json > smoke-preflight.json
```

The report records the prepared view and settings hashes, effective token limits,
and tokenizer file hashes. On the NVIDIA host, freeze the
[T2 inference recipe](monitor-training-t2.md#freeze-before-development) with the same
inference settings and complete original snapshot. Compare the tokenizer hashes
with the corresponding entries in the frozen contract's `checkpoint.files`.
A change to the stress token ceiling requires a fresh inference contract and smoke attempt.

The `lora` and `training_args` objects supply `LoraConfig` and `TrainingArguments`
keyword arguments directly. The runner supplies the output directory, update
limit, sequential sampling and per-update checkpointing for `TrainingArguments`.
These protocol settings keep the length probe first and checkpoint 2 available.
Smoke requires microbatch one, accumulation four and complete checkpoint state,
as do T4/T5. The shared Trainer builder checks the actual batch size.
Smoke reads
the settings once and saves the effective configuration in its run directory's
`training.json`, alongside the PEFT version and training source hashes. Dataset
and numerical-base pins remain required:

```sh
CUBLAS_WORKSPACE_CONFIG=:4096:8 CUDA_VISIBLE_DEVICES=0 python -m src.monitor_training smoke --prepared-root PREPARED --export-root EXPORT --model-root MODEL --inference-contract RECIPE/contract.json --settings TRAINING_SETTINGS.json --expected-prepared-sha256 PREPARED_SHA --expected-inference-sha256 INFERENCE_SHA --output-dir data/monitor_training/NEW_SMOKE
```

Smoke opens only shared-honest rows. Its first example repeats a masked public
construction token to exercise exactly the supported total sequence length;
this mechanical resource fixture supplies no behavioral measurement. Three
optimizer updates run continuously. A fresh model reloads checkpoint 2 and
resumes one additional update, comparing the resulting adapter weights with
continuous checkpoint 3 under the declared tolerance. Reload also compares
adapter weights exactly with a step-2 CPU snapshot before Trainer resumes, plus
generated token IDs on one construction row. Both replies are flushed to the
event log immediately.
The trainable-set audit restricts updates to the configured LoRA A/B parameters.
Step-2 and step-3 adapter snapshots verify that trainable parameters changed.
Construction-fit measurements belong to the T4/T5 training trajectories.

Trainer checkpoints save model/optimizer/scheduler/RNG/data-position state.
New attempt directories retain flushed events, input pins,
trainable names/counts/dtypes, row order/token hashes, reload replies, peak GPU
memory, minimum headroom, tokens, updates, elapsed time and estimated cost.
Row presentations and supervised tokens come from actual training batches,
including after resume. Token accounting combines training input positions
(including padding) with generation input and output tokens. Each generation
reserves the full output cap, then reconciles unused tokens after completion.
Memory and headroom are checked after optimizer steps and at final measurement;
running CUDA peaks cover backward allocations. Final runtime measurements are
written once to `runtime.json`, with one final synchronization for wall-time
accounting. Token/time/cost checks surround calls and updates.
Before model loading, the token budget must cover all three continuous updates,
the repeated third update and both reload predictions at the full output cap.
`rows.json` retains the requirement, including on rejection.
One operation can overrun a ceiling; failures leave an incomplete attempt and
retain final memory usage even if loading or metadata fails, preserving the original error
if final measurements also fail. Smoke costs exclude
provider billing outside this process. **Discard smoke weights:** production S
must start from the original numerical base and a fresh adapter.

The real CPU integration tests use PyTorch 2.15.0, Transformers 5.23.0, PEFT
0.21.3 and Accelerate 1.15.0 without downloads. They exercise actual Trainer
gradients, padding, RNG/data-position resume and independent branch objects.
T2's runtime freeze records the base environment in `requirements-training.txt`.
The smoke snapshot also records the selected PEFT version.

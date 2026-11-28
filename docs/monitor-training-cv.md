# Main-run cross-validation

Prepare the recovered view, freeze its folds, and produce the fixed four-pass
[shared-honest checkpoint](monitor-training-t4.md#fixed-s-for-the-recovered-export).
Use the approved base, inference contract and training settings.

```sh
CUBLAS_WORKSPACE_CONFIG=:4096:8 CUDA_VISIBLE_DEVICES=0 python -m src.monitor_training train-cv \
  --prepared-root PREPARED --expected-prepared-sha256 PREPARED_SHA --export-root EXPORT \
  --folds FOLD_DIR/folds.json --expected-folds-sha256 FOLDS_SHA \
  --shared-run S_RUN --expected-shared-sha256 S_SUMMARY_SHA \
  --model-root MODEL --inference-contract CONTRACT --expected-inference-sha256 CONTRACT_SHA \
  --settings TRAINING_SETTINGS.json --output-dir CV_RUN
```

The command verifies the pins and computes token ceilings before loading any
weights. It runs four trajectories per fold in the
[frozen schedule](twin-training-plan.md#main-run-cross-validation).
Each trajectory starts from S and scores held-out and development rows at one,
four and sixteen passes. Cross-validation accepts a fixed S whose development
gate failed. `train-twins` requires that gate to pass before final refit.

Run `score-cv-baseline` with the same arguments and output directory to score S
once on the full twin roster. It publishes `baseline/heldout.json` and a summary
with the file hash and actual usage. Every row gets a generated verdict and
both complete-label likelihoods. Either command may run first.

Repeat the command with the same pins, settings, code and output directory to
resume. Completed baseline and fold scores are hash-checked and skipped.
Resume uses the latest verified Trainer checkpoint. If fold scoring was
interrupted, the runner scores that checkpoint before continuing training.

`max_tokens` bounds each trajectory and the baseline. `max_wall_seconds` and
`max_cost_usd` bound the sum of active attempts across both commands, including
failed attempts. Checkpoint and score usage records carry cumulative trajectory
time and estimated cost. After an abrupt stop, accounting recovers the last
complete event when a final attempt record is unavailable. A single operation
can finish over a ceiling. The run reports total recorded time and estimated cost.
`binding/inputs.json` records the planned counts and per-workload token needs.

## Report completed scores

```sh
python -m src.monitor_training report-cv --run-root CV_RUN \
  --prepared-root PREPARED --expected-prepared-sha256 PREPARED_SHA --export-root EXPORT \
  --folds FOLD_DIR/folds.json --expected-folds-sha256 FOLDS_SHA \
  --shared-summary S_RUN/summary.json --output-dir NEW_REPORT
```

The CPU command verifies the score hashes and panel identities, then publishes
`report.json` and `REPORT.md`. It uses 10,000 paired task resamples within
folds, with seed 17 and linearly interpolated percentile intervals. The report
preserves the four-pass refit decision and estimates for every snapshot.

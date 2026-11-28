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

Repeat the command with the same pins, settings, code and output directory to
resume. Completed scores under `fold-*/TRAJECTORY/pass-*/` are hash-checked and
skipped. Resume uses the latest verified Trainer checkpoint. If scoring was
interrupted, the runner scores that checkpoint before continuing training.
Attempt directories retain partial scores, events and resource usage. The token
ceiling includes committed work, and time and cost ceilings apply per visit.

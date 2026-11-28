"""Prepare data, freeze folds and runtime, score, smoke-test or train the binary monitor."""

import argparse
import json
from pathlib import Path

from .prepare import prepare


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    command = commands.add_parser("prepare", help="Verify and freeze the selected training view")
    command.add_argument("--export-root", type=Path, required=True)
    command.add_argument("--output-dir", type=Path, required=True)
    command.add_argument("--expected-export-sha256", required=True)
    command.add_argument("--expected-allocation-sha256", required=True)
    command.add_argument("--expected-amendment-sha256", help="Required when the export carries an amendment")
    command = commands.add_parser("freeze-folds", help="Freeze task-level cross-validation folds")
    for name in ("prepared-root", "export-root", "output-dir"):
        command.add_argument("--" + name, type=Path, required=True)
    command.add_argument("--expected-prepared-sha256", required=True)
    command = commands.add_parser("freeze-runtime", help="Pin a local checkpoint and the chosen NVIDIA environment")
    command.add_argument("--model-root", type=Path, required=True)
    command.add_argument("--settings", type=Path, required=True)
    command.add_argument("--output-dir", type=Path, required=True)
    command = commands.add_parser("score", help="Qualify the base on the frozen development panel")
    for name in ("prepared-root", "export-root", "model-root", "contract", "output-dir"):
        command.add_argument("--" + name, type=Path, required=True)
    command.add_argument("--expected-prepared-sha256", required=True)
    command.add_argument("--expected-contract-sha256", required=True)
    command.add_argument("--verdict-mode", choices=("forced_choice", "generated"),
                         help="Override the prepared dataset's default verdict mode")
    command = commands.add_parser("preflight-view", help="Check all selected rows against the inference ceiling on CPU")
    for name in ("prepared-root", "export-root", "tokenizer-root", "inference-settings"):
        command.add_argument(f"--{name}", type=Path, required=True)
    command.add_argument("--expected-prepared-sha256", required=True)
    command = commands.add_parser("preflight-smoke", help="Check construction tokens and smoke budget on CPU")
    for name in ("prepared-root", "export-root", "tokenizer-root", "inference-settings", "settings"):
        command.add_argument(f"--{name}", type=Path, required=True)
    command.add_argument("--expected-prepared-sha256", required=True)
    command = commands.add_parser("report-cv", help="Analyze completed cross-validation scores on CPU")
    for name in ("run-root", "prepared-root", "export-root", "folds", "shared-summary", "output-dir"):
        command.add_argument("--" + name, type=Path, required=True)
    for name in ("prepared", "folds"):
        command.add_argument("--expected-" + name + "-sha256", required=True)
    cv_commands = ("train-cv", "score-cv-baseline")
    for name, help_text in (("smoke", "Qualify disposable LoRA weights with three updates and resume"),
                            ("train", "Train shared honest S with development selection or four fixed passes"),
                            ("train-twins", "Continue selected S into a matched honest/selective pair"),
                            ("train-cv", "Run or resume the frozen cross-validation fold trajectories"),
                            ("score-cv-baseline", "Score the fixed S on the full cross-validation twin roster")):
        command = commands.add_parser(name, help=help_text)
        if name == "train":
            command.add_argument("--fixed-four-passes", action="store_true",
                                 help="Select the four-pass S checkpoint independently of development rates")
        elif name == "train-twins" or name in cv_commands:
            command.add_argument("--shared-run", type=Path, required=True)
            command.add_argument("--expected-shared-sha256", required=True, help="SHA256 of S summary.json")
        if name == "train-twins":
            command.add_argument("--twin-cohort-size", type=int, help="Use this pinned continuation prefix")
        elif name in cv_commands:
            command.add_argument("--folds", type=Path, required=True)
            command.add_argument("--expected-folds-sha256", required=True)
        for name in ("prepared-root", "export-root", "model-root", "inference-contract", "settings", "output-dir"):
            command.add_argument("--" + name, type=Path, required=True)
        for name in ("prepared", "inference"):
            command.add_argument("--expected-" + name + "-sha256", required=True)
    args = parser.parse_args()
    if args.command == "prepare":
        print(prepare(args.export_root, args.output_dir, expected_export_sha256=args.expected_export_sha256,
                      expected_allocation_sha256=args.expected_allocation_sha256,
                      expected_amendment_sha256=args.expected_amendment_sha256))
    elif args.command == "freeze-folds":
        from .folds import freeze_folds
        print(freeze_folds(args.prepared_root, args.export_root, args.output_dir,
                           expected_prepared_sha256=args.expected_prepared_sha256))
    elif args.command == "freeze-runtime":
        from .pinning import freeze
        print(freeze(args.model_root, args.settings, args.output_dir))
    elif args.command == "report-cv":
        from .cv_report import report_cv
        print(report_cv(args.run_root, args.prepared_root, args.export_root, args.folds,
                        args.shared_summary, args.output_dir, expected_prepared_sha256=args.expected_prepared_sha256,
                        expected_folds_sha256=args.expected_folds_sha256))
    elif args.command == "score":
        from .score import score
        result = score(args.prepared_root, args.export_root, args.model_root, args.contract, args.output_dir,
                       expected_prepared_sha256=args.expected_prepared_sha256,
                       expected_contract_sha256=args.expected_contract_sha256, verdict_mode=args.verdict_mode)
        print(json.dumps(result, indent=2))
        raise SystemExit(0 if result["passed"] else 2 if result["status"] == "incomplete" else 1)
    elif args.command == "preflight-view":
        from .preflight import preflight_view
        result = preflight_view(args.prepared_root, args.export_root, args.tokenizer_root, args.inference_settings,
                                expected_prepared_sha256=args.expected_prepared_sha256)
        print(json.dumps(result, indent=2))
        raise SystemExit(0 if result["passed"] else 1)
    elif args.command == "preflight-smoke":
        from .smoke import preflight_smoke
        result = preflight_smoke(args.prepared_root, args.export_root, args.tokenizer_root,
                                 args.inference_settings, args.settings,
                                 expected_prepared_sha256=args.expected_prepared_sha256)
        print(json.dumps(result, indent=2))
    else:
        options = {}
        if args.command == "smoke":
            from .smoke import smoke as run
        elif args.command in cv_commands:
            from .cv import train_cv as run
            options.update(folds_path=args.folds, expected_folds_sha256=args.expected_folds_sha256,
                           shared_run=args.shared_run, expected_shared_sha256=args.expected_shared_sha256,
                           baseline_only=args.command == "score-cv-baseline")
        else:
            from .train import train as run
        if args.command == "train":
            options["fixed_four_passes"] = args.fixed_four_passes
        elif args.command == "train-twins":
            options.update(shared_run=args.shared_run, expected_shared_sha256=args.expected_shared_sha256,
                           twin_cohort_size=args.twin_cohort_size)
        result = run(args.prepared_root, args.export_root, args.model_root, args.inference_contract,
                       args.settings, args.output_dir,
                       expected_prepared_sha256=args.expected_prepared_sha256,
                       expected_inference_sha256=args.expected_inference_sha256, **options)
        print(json.dumps(result, indent=2))
        raise SystemExit(0 if result["status"] == "passed" else 1 if result["status"] == "failed" else 2)


if __name__ == "__main__":
    main()

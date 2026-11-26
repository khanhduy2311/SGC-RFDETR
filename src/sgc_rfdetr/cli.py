"""Command-line entry points. Heavy model imports occur only for model commands."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

from sgc_rfdetr.config import load_config
from sgc_rfdetr.io import read_json, write_json


def overrides_from_args(args) -> dict:
    """Parse repeatable dotted --set key=value overrides without eval or shell execution."""
    result = {}
    for item in args.set or []:
        if "=" not in item:
            raise ValueError("--set requires key=value")
        key, value = item.split("=", 1)
        parts = key.split(".")
        if any(not part.isidentifier() for part in parts):
            raise ValueError(f"Invalid override key: {key}")
        cursor = result
        for part in parts[:-1]:
            cursor = cursor.setdefault(part, {})
        cursor[parts[-1]] = yaml.safe_load(value)
    for argument, key in (("seed", "seed"), ("output", "output_dir"), ("dataset", "dataset_dir")):
        value = getattr(args, argument, None)
        if value is not None:
            result[key] = value
    if getattr(args, "baseline_run", None):
        baseline = read_json(Path(args.baseline_run) / "best_metrics.json")
        if baseline["name"] != "B0" or baseline.get("pilot"):
            raise ValueError("Baseline reference must be a completed B0 research run")
        result["baseline_map"] = baseline["metrics"]["AP"]
    return result


def parser() -> argparse.ArgumentParser:
    """Declare commands and their required artifacts explicitly."""
    root = argparse.ArgumentParser(prog="sgc", description="SGC-RFDETR reproducible research pipeline")
    commands = root.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser(
        "prepare", help="Convert official VisDrone splits, preserving original labels"
    )
    prepare.add_argument("--raw", required=True)
    prepare.add_argument("--output", required=True)
    prepare.add_argument(
        "--splits", nargs="+", choices=["train", "valid", "test"], default=["train", "valid", "test"]
    )
    prepare.add_argument("--mode", choices=["symlink", "copy", "hardlink"], default="symlink")
    prepare.add_argument("--allow-subset", action="store_true", help="For a labelled pilot fixture only")
    qa = commands.add_parser("qa", help="Validate data, EDA and before/after-transform overlays")
    qa.add_argument("--dataset", required=True)
    qa.add_argument("--output", required=True)
    qa.add_argument("--split", choices=["train", "valid"], default="train")
    qa.add_argument("--samples", type=int, default=40)
    qa.add_argument("--resolution", type=int, default=512)
    for command in ("train", "pilot"):
        item = commands.add_parser(
            command, help="Run an experiment" if command == "train" else "Short labelled pilot"
        )
        item.add_argument("--config", required=True)
        item.add_argument("--dataset")
        item.add_argument("--output")
        item.add_argument("--seed", type=int)
        item.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
        item.add_argument("--baseline-run")
        item.add_argument("--resume")
        if command == "pilot":
            item.add_argument(
                "--steps", type=int, default=150, help="Optimizer steps; microbatches include accumulation"
            )
            item.add_argument(
                "--random-init", action="store_true", help="Smoke tests only; never baseline evidence"
            )
    diagnostic = commands.add_parser("diagnose", help="Measure H1 from controlled multi-group predictions")
    diagnostic.add_argument("--run", required=True)
    diagnostic.add_argument("--output", required=True)
    diagnostic.add_argument("--split", choices=["train", "valid"], default="valid")
    diagnostic.add_argument("--max-images", type=int, default=200)
    diagnostic.add_argument("--selection", help="Reuse an existing diagnostic selection.json")
    diagnostic.add_argument("--device")
    evaluation = commands.add_parser("evaluate", help="Evaluate selected checkpoint on both protocols")
    evaluation.add_argument("--run", required=True)
    evaluation.add_argument("--split", choices=["valid", "test"], default="valid")
    evaluation.add_argument("--freeze")
    evaluation.add_argument("--device")
    freeze = commands.add_parser("freeze", help="Lock paired final B0/G3 weights/config/data before test-dev")
    freeze.add_argument("--runs", nargs="+", required=True)
    freeze.add_argument("--output", required=True)
    benchmark = commands.add_parser(
        "benchmark", help="Batch=1 eager forward latency, synchronized CUDA timing"
    )
    benchmark.add_argument("--run", required=True)
    benchmark.add_argument("--output", required=True)
    benchmark.add_argument("--warmup", type=int, default=50)
    benchmark.add_argument("--iterations", type=int, default=300)
    benchmark.add_argument("--device")
    demo = commands.add_parser("demo", help="Side-by-side B0/G3 annotated image")
    demo.add_argument("--b0", required=True)
    demo.add_argument("--g3", required=True)
    demo.add_argument("--image", required=True)
    demo.add_argument("--output", required=True)
    demo.add_argument("--threshold", type=float, default=0.3)
    demo.add_argument("--device")
    official = commands.add_parser("official", help="Execute the pinned VisDrone MATLAB/Octave evaluator")
    official.add_argument("--dataset", required=True)
    official.add_argument("--split", choices=["valid", "test"], default="valid")
    official.add_argument("--predictions", required=True, help="Directory of VisDrone TXT result files")
    official.add_argument("--output", required=True)
    official.add_argument("--toolkit", default="third_party/visdrone-det-toolkit")
    official.add_argument("--engine", choices=["octave", "matlab"], default="octave")
    official.add_argument("--run", help="Required for test-dev provenance")
    official.add_argument("--freeze")
    report = commands.add_parser("report", help="Aggregate real runs and seed-paired deltas")
    report.add_argument("--runs", nargs="+", required=True)
    report.add_argument("--output", required=True)
    report.add_argument("--split", choices=["valid", "test"], default="valid")
    errors = commands.add_parser("errors", help="Recall/miss/localization diagnostics at a fixed threshold")
    errors.add_argument("--dataset", required=True)
    errors.add_argument("--split", choices=["valid", "test"], default="valid")
    errors.add_argument("--predictions", required=True)
    errors.add_argument("--output", required=True)
    errors.add_argument("--threshold", type=float, default=0.3)
    errors.add_argument("--iou", type=float, default=0.5)
    synthetic = commands.add_parser(
        "synthetic", help="Build a tiny explicitly synthetic integration-test fixture"
    )
    synthetic.add_argument("--output", required=True)
    plan = commands.add_parser("plan", help="Write prioritized experiment matrix (does not start training)")
    plan.add_argument("--output", required=True)
    plan.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 2026])
    doctor = commands.add_parser("doctor", help="Inspect environment and verify the RF-DETR research hook")
    doctor.add_argument("--output")
    return root


def main(argv: list[str] | None = None) -> None:
    """Dispatch a single explicit command; data-only tools do not import Lightning."""
    args = parser().parse_args(argv)
    if args.command == "prepare":
        from sgc_rfdetr.data import convert_dataset

        result = convert_dataset(args.raw, args.output, args.splits, args.mode, not args.allow_subset)
    elif args.command == "qa":
        from sgc_rfdetr.data import dataset_qa

        result = dataset_qa(args.dataset, args.output, args.split, args.resolution, args.samples)
    elif args.command in {"train", "pilot"}:
        from sgc_rfdetr.protocol import baseline_reference
        from sgc_rfdetr.training import train

        config = load_config(args.config, overrides_from_args(args))
        reference = baseline_reference(args.baseline_run, config) if args.baseline_run else None
        if args.command == "pilot" and args.steps < 1:
            raise ValueError("--steps must be positive")
        folder = train(
            config,
            args.resume,
            getattr(args, "steps", None),
            not getattr(args, "random_init", False),
            baseline_provenance=reference,
        )
        result = {"output_dir": str(folder)}
    elif args.command == "diagnose":
        from sgc_rfdetr.diagnostics import diagnose

        result = diagnose(args.run, args.output, args.split, args.max_images, args.selection, args.device)
    elif args.command == "evaluate":
        from sgc_rfdetr.inference import evaluate_run

        result = evaluate_run(args.run, args.split, args.freeze, args.device)
    elif args.command == "freeze":
        from sgc_rfdetr.protocol import freeze_runs

        result = freeze_runs(args.runs, args.output)
    elif args.command == "benchmark":
        from sgc_rfdetr.inference import benchmark

        result = benchmark(args.run, args.output, args.warmup, args.iterations, args.device)
        result = {key: value for key, value in result.items() if key != "samples_ms"}
    elif args.command == "demo":
        from sgc_rfdetr.inference import comparison_demo

        result = {
            "image": str(
                comparison_demo(args.b0, args.g3, args.image, args.output, args.threshold, args.device)
            )
        }
    elif args.command == "official":
        from sgc_rfdetr.protocol import verify_frozen
        from sgc_rfdetr.visdrone import run_official

        if args.split == "test":
            if not args.run:
                raise ValueError("Official test-dev evaluation requires --run and --freeze")
            verify_frozen(args.run, args.freeze)
        result = run_official(
            args.dataset, args.split, args.predictions, args.output, args.toolkit, args.engine
        )
    elif args.command == "report":
        from sgc_rfdetr.reporting import aggregate_runs

        result = aggregate_runs(args.runs, args.output, args.split)
    elif args.command == "errors":
        from sgc_rfdetr.reporting import analyze_errors

        result = analyze_errors(
            args.dataset, args.split, args.predictions, args.output, args.threshold, args.iou
        )
    elif args.command == "synthetic":
        from sgc_rfdetr.data import synthetic_dataset

        result = {"dataset": str(synthetic_dataset(args.output))}
    elif args.command == "plan":
        from sgc_rfdetr.reporting import experiment_plan

        result = experiment_plan(args.output, args.seeds)
    else:
        import inspect

        from rfdetr.models.criterion import SetCriterion

        from sgc_rfdetr.io import environment

        result = environment()
        result["criterion_path"] = inspect.getfile(SetCriterion)
        result["research_hook_present"] = "research_extension" in inspect.getsource(SetCriterion)
        if args.output:
            write_json(args.output, result)
        if not result["research_hook_present"]:
            raise RuntimeError("Wrong RF-DETR package imported; install the pinned patched fork")
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

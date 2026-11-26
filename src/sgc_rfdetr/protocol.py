"""Freeze selected runs before test-dev and verify provenance when evaluating."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from sgc_rfdetr.config import Experiment
from sgc_rfdetr.io import read_json, sha256, write_json

TRAINING_PROTOCOL_FIELDS = (
    "resolution",
    "epochs",
    "batch_size",
    "grad_accum_steps",
    "lr",
    "lr_encoder",
    "weight_decay",
    "clip_max_norm",
    "amp_dtype",
    "use_ema",
    "ema_decay",
    "ema_tau",
    "eval_interval",
    "max_dets",
    "num_select",
    "num_queries",
    "group_detr",
    "gradient_checkpointing",
    "pretrain_weights",
    "deterministic",
    "checkpoint_tie_tolerance",
)


def baseline_reference(run_dir: str | Path, target: Experiment) -> dict:
    """Validate and fingerprint the completed, seed-paired B0 used for checkpoint selection."""
    folder = Path(run_dir).resolve()
    source = read_json(folder / "config.json")
    summary = read_json(folder / "training_summary.json")
    metrics = read_json(folder / "best_metrics.json")
    if (
        source["name"] != "B0"
        or source["sgc"]["enabled"]
        or source["sgc"]["supervised_scale"]
        or metrics.get("pilot", False)
        or summary["status"] != "completed"
        or not summary["selection_succeeded"]
    ):
        raise ValueError("Baseline must be a completed, selected B0 research run")
    expected = target.as_dict()
    differences = [key for key in ("seed", *TRAINING_PROTOCOL_FIELDS) if source[key] != expected[key]]
    if differences:
        raise ValueError(f"Baseline protocol differs in: {', '.join(differences)}")
    manifest = read_json(Path(target.dataset_dir) / "meta" / "manifest.json")
    if manifest != read_json(folder / "data_manifest.json"):
        raise ValueError("Baseline dataset identity differs from this experiment")
    if target.baseline_map != metrics["metrics"]["AP"]:
        raise ValueError("Baseline AP reference differs from its selected checkpoint metrics")
    initialization = read_json(folder / "initialization.json")
    if not initialization["pretrained"]:
        raise ValueError("Baseline must start from the declared pretrained weights")
    return {
        "run_dir": str(folder),
        "seed": source["seed"],
        "AP": metrics["metrics"]["AP"],
        "checkpoint_sha256": sha256(folder / "best.pt"),
        "config_sha256": sha256(folder / "config.json"),
        "metrics_sha256": sha256(folder / "best_metrics.json"),
        "data_manifest_sha256": sha256(folder / "data_manifest.json"),
        "initial_parameters_sha256": initialization["model_state_sha256"],
        "criterion_source_sha256": initialization["criterion_source_sha256"],
    }


def freeze_runs(runs: list[str], output: str | Path) -> dict:
    """Record configurations, checkpoint hashes and data identity for final B0/G3 runs."""
    output = Path(output)
    if output.exists():
        raise FileExistsError(f"Freeze manifests are immutable: {output}")
    entries, configs = [], []
    for run in runs:
        folder = Path(run).resolve()
        config = read_json(folder / "config.json")
        summary = read_json(folder / "training_summary.json")
        if config["name"] not in {"B0", "G3"}:
            raise ValueError("The final test protocol only includes B0 and G3")
        if summary["status"] != "completed" or not summary["selection_succeeded"]:
            raise ValueError(f"Cannot freeze an incomplete/pilot/unselected run: {folder}")
        dataset = Path(config["dataset_dir"])
        configs.append(config)
        entries.append(
            {
                "run_dir": str(folder),
                "name": config["name"],
                "seed": config["seed"],
                "config_sha256": sha256(folder / "config.json"),
                "checkpoint_sha256": sha256(folder / "best.pt"),
                "data_manifest_sha256": sha256(dataset / "meta" / "manifest.json"),
                "test_coco_sha256": sha256(dataset / "test" / "_annotations.coco.json"),
                "test_original_sha256": sha256(dataset / "meta" / "original_test.json"),
            }
        )
    if not entries or len({entry["run_dir"] for entry in entries}) != len(entries):
        raise ValueError("Provide a nonempty list of distinct run directories")
    pairs = {(entry["name"], entry["seed"]) for entry in entries}
    if len(pairs) != len(entries):
        raise ValueError("Final comparisons require distinct experiment/seed pairs")
    for key in TRAINING_PROTOCOL_FIELDS:
        if any(config[key] != configs[0][key] for config in configs[1:]):
            raise ValueError(f"Final experiment protocols differ in {key}")
    if len({entry["data_manifest_sha256"] for entry in entries}) != 1:
        raise ValueError("Final experiments refer to different datasets")
    for _, seed in pairs:
        if not {("B0", seed), ("G3", seed)} <= pairs:
            raise ValueError(f"Final comparisons require both B0 and G3 for seed {seed}")
    payload = {
        "schema_version": 1,
        "policy": "test-dev after validation selection; no tuning from test",
        "runs": entries,
    }
    payload["freeze_id"] = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
    write_json(output, payload)
    return payload


def verify_frozen(run_dir: str | Path, manifest: str | Path | None) -> str:
    """Refuse test-dev when any selected weight/config/data identity has changed."""
    if manifest is None:
        raise ValueError("test-dev evaluation requires --freeze from 'sgc freeze'")
    folder = Path(run_dir).resolve()
    payload = read_json(manifest)
    expected_id = payload["freeze_id"]
    content = {key: value for key, value in payload.items() if key != "freeze_id"}
    if hashlib.sha256(json.dumps(content, sort_keys=True).encode()).hexdigest() != expected_id:
        raise ValueError("Freeze manifest was modified")
    matches = [entry for entry in payload["runs"] if entry["run_dir"] == str(folder)]
    if len(matches) != 1:
        raise ValueError("Run is absent from the frozen final protocol")
    config = read_json(folder / "config.json")
    dataset = Path(config["dataset_dir"])
    files = {
        "config_sha256": folder / "config.json",
        "checkpoint_sha256": folder / "best.pt",
        "data_manifest_sha256": dataset / "meta" / "manifest.json",
        "test_coco_sha256": dataset / "test" / "_annotations.coco.json",
        "test_original_sha256": dataset / "meta" / "original_test.json",
    }
    for key, path in files.items():
        if sha256(path) != matches[0][key]:
            raise ValueError(f"Frozen artifact changed: {path}")
    return expected_id

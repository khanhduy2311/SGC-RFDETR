"""Aggregate real run artifacts and analyze errors without inventing experiment results."""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from sgc_rfdetr.config import CLASSES
from sgc_rfdetr.evaluation import validate_predictions
from sgc_rfdetr.io import read_json, sha256, write_json
from sgc_rfdetr.protocol import TRAINING_PROTOCOL_FIELDS


def aggregate_runs(runs: list[str], output: str, split: str = "valid") -> dict:
    """Report seed-paired AP deltas and sample std; flag differing experiment protocols."""
    output_path = Path(output)
    output_path.mkdir(parents=True, exist_ok=True)
    rows, configs, data_hashes, initial_hashes = [], [], [], {}
    identity = set()
    for name in runs:
        folder = Path(name)
        config = read_json(folder / "config.json")
        summary = read_json(folder / "training_summary.json")
        if summary["status"] != "completed":
            raise ValueError(f"Exclude pilot/incomplete runs from research reports: {folder}")
        key = (config["name"], config["seed"])
        if key in identity:
            raise ValueError(f"Duplicate experiment/seed: {key}")
        identity.add(key)
        if split == "valid":
            metrics = read_json(folder / "best_metrics.json")["metrics"]
        else:
            result = read_json(folder / "evaluation" / "test" / "summary.json")
            if not result["freeze_id"]:
                raise ValueError("Test report lacks a frozen protocol")
            metrics = result["coco"]["metrics"]
        rows.append(
            {
                "name": config["name"],
                "seed": config["seed"],
                "run_dir": str(folder.resolve()),
                **metrics,
                "gpu_hours": summary["gpu_hours"],
                "peak_train_bytes": summary["peak_allocated_bytes"],
            }
        )
        configs.append(config)
        data_hashes.append(sha256(folder / "data_manifest.json"))
        initial_hashes[key] = read_json(folder / "initialization.json")["model_state_sha256"]
    if not rows:
        raise ValueError("No runs to aggregate")
    compared = TRAINING_PROTOCOL_FIELDS
    mismatches = {
        key: [config[key] for config in configs]
        for key in compared
        if len({json.dumps(config[key], sort_keys=True) for config in configs}) > 1
    }
    if len(set(data_hashes)) != 1:
        mismatches["dataset_identity"] = data_hashes
    unmatched_initializations = [
        {"name": name, "seed": seed}
        for (name, seed), digest in initial_hashes.items()
        if name != "B0" and ("B0", seed) in initial_hashes and digest != initial_hashes[("B0", seed)]
    ]
    if unmatched_initializations:
        mismatches["initial_parameters"] = unmatched_initializations
    groups = defaultdict(list)
    for row in rows:
        groups[row["name"]].append(row)
    aggregates = {}
    for name, group in groups.items():
        metrics = {}
        for key in ("AP", "AP50", "AP75", "AP_small", "AP_medium", "AP_large"):
            values = [row[key] for row in group if row[key] is not None]
            metrics[key] = {
                "mean": float(np.mean(values)) if values else None,
                "std": float(np.std(values, ddof=1)) if len(values) > 1 else None,
                "n": len(values),
            }
        aggregates[name] = metrics
    baseline = {row["seed"]: row for row in groups.get("B0", [])}
    paired = []
    for row in groups.get("G3", []):
        if row["seed"] in baseline:
            base = baseline[row["seed"]]
            paired.append(
                {
                    "seed": row["seed"],
                    "delta_AP": row["AP"] - base["AP"],
                    "delta_AP_small": row["AP_small"] - base["AP_small"]
                    if row["AP_small"] is not None and base["AP_small"] is not None
                    else None,
                }
            )
    result = {
        "split": split,
        "protocol": "COCO-positive-only",
        "unit": "AP points (0--100)",
        "rows": rows,
        "aggregate": aggregates,
        "paired_G3_minus_B0": paired,
        "protocol_mismatches": mismatches,
        "fair_comparison": not mismatches,
        "std_convention": "sample std (ddof=1); undefined for one seed",
    }
    write_json(output_path / "results.json", result)
    with (output_path / "runs.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with (output_path / "paired_deltas.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=["seed", "delta_AP", "delta_AP_small"])
        writer.writeheader()
        writer.writerows(paired)
    return result


def _iou_xywh(box: list, boxes: np.ndarray) -> np.ndarray:
    """Continuous-coordinate IoU for one prediction against an array of GT boxes."""
    box = np.asarray(box)
    overlap = np.maximum(
        0, np.minimum(box[:2] + box[2:], boxes[:, :2] + boxes[:, 2:]) - np.maximum(box[:2], boxes[:, :2])
    ).prod(-1)
    union = box[2] * box[3] + boxes[:, 2] * boxes[:, 3] - overlap
    return np.divide(overlap, union, out=np.zeros_like(overlap), where=union > 0)


def analyze_errors(
    dataset: str,
    split: str,
    predictions: str,
    output: str,
    threshold: float = 0.3,
    iou_threshold: float = 0.5,
) -> dict:
    """Class-aware greedy diagnostic matching at a declared display/recall threshold.

    This is an error-analysis aid, not another AP evaluator. Full AP must continue
    using all scores and the official COCO evaluator.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    coco = read_json(Path(dataset) / split / "_annotations.coco.json")
    records = read_json(predictions)
    if not 0 <= threshold <= 1 or not 0 < iou_threshold <= 1:
        raise ValueError("Require confidence in [0,1] and IoU threshold in (0,1]")
    validate_predictions(records, {image["id"] for image in coco["images"]})
    anns, by_image = defaultdict(list), defaultdict(list)
    for ann in coco["annotations"]:
        anns[ann["image_id"]].append(ann)
    for row in records:
        if row["score"] >= threshold:
            by_image[row["image_id"]].append(row)
    rows, image_rows = [], []
    for image in coco["images"]:
        gt = anns[image["id"]]
        boxes = np.asarray([ann["bbox"] for ann in gt], dtype=float).reshape(-1, 4)
        labels = np.asarray([ann["category_id"] for ann in gt])
        matched = np.zeros(len(gt), dtype=bool)
        matched_iou = np.zeros(len(gt))
        false_positive, confusion = 0, 0
        for row in sorted(by_image[image["id"]], key=lambda row: -row["score"]):
            ious = _iou_xywh(row["bbox"], boxes)
            candidates = np.where((ious >= iou_threshold) & (labels == row["category_id"]) & ~matched)[0]
            if candidates.size:
                index = candidates[np.argmax(ious[candidates])]
                matched[index], matched_iou[index] = True, ious[index]
            else:
                false_positive += 1
                confusion += int(np.any((ious >= iou_threshold) & (labels != row["category_id"])))
        for index, ann in enumerate(gt):
            area = ann["area"]
            rows.append(
                {
                    "image_id": image["id"],
                    "annotation_id": ann["id"],
                    "class": CLASSES[ann["category_id"] - 1],
                    "area": area,
                    "scale": "small" if area < 1024 else "medium" if area < 9216 else "large",
                    "occlusion": ann.get("occlusion", 0),
                    "density": "dense" if len(gt) >= 50 else "sparse",
                    "detected": bool(matched[index]),
                    "matched_iou": float(matched_iou[index]),
                }
            )
        image_rows.append(
            {
                "image_id": image["id"],
                "file_name": image["file_name"],
                "ground_truth": len(gt),
                "true_positive": int(matched.sum()),
                "misses": int((~matched).sum()),
                "false_positive": false_positive,
                "class_confusions": confusion,
            }
        )
    breakdown = {}
    for field in ("scale", "class", "occlusion", "density"):
        breakdown[field] = {}
        for value in sorted({row[field] for row in rows}):
            group = [row for row in rows if row[field] == value]
            recall = sum(row["detected"] for row in group) / len(group)
            breakdown[field][str(value)] = {"objects": len(group), "recall": recall, "miss_rate": 1 - recall}
    result = {
        "protocol": "COCO-positive-only diagnostic matching",
        "score_threshold": threshold,
        "iou_threshold": iou_threshold,
        "breakdown": breakdown,
        "images": image_rows,
    }
    folder = Path(output)
    folder.mkdir(parents=True, exist_ok=True)
    write_json(folder / "errors.json", result)
    write_json(folder / "objects.json", rows)
    if rows:
        with (folder / "objects.csv").open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    detected = [row["matched_iou"] for row in rows if row["detected"]]
    axes[0].hist(detected, bins=20, range=(0, 1))
    axes[0].set(xlabel="IoU of correctly matched detections", ylabel="Count")
    groups = breakdown["scale"]
    axes[1].bar(list(groups), [groups[name]["miss_rate"] for name in groups])
    axes[1].set(ylabel="Miss rate", ylim=(0, 1))
    fig.tight_layout()
    fig.savefig(folder / "errors.png", dpi=160)
    plt.close(fig)
    return result


def plot_coco_report(report: dict, output: str | Path) -> None:
    """Save exportable per-class PR/AP and original-scale AP figures from measured arrays."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    present = {name: values for name, values in report["per_class"].items() if values["AP"] is not None}
    for name, values in present.items():
        precision = [np.nan if v is None else v for v in values["precision_at_recall_IoU50"]]
        axes[0].plot(report["recall_grid"], precision, label=name)
    axes[0].set(xlabel="Recall", ylabel="Precision", title="PR at IoU=0.50", xlim=(0, 1), ylim=(0, 1))
    if present:
        axes[0].legend(fontsize=7)
    axes[1].barh(list(present), [values["AP"] for values in present.values()])
    axes[1].set(xlabel="AP@[.50:.95] (points)", xlim=(0, 100), title="Per-class AP")
    scales = {key: report["metrics"][f"AP_{key}"] for key in ("small", "medium", "large")}
    defined = {key: value for key, value in scales.items() if value is not None}
    axes[2].bar(list(defined), list(defined.values()))
    axes[2].set(ylabel="AP (points)", ylim=(0, 100), title="Original-pixel scale bins")
    fig.suptitle(f"{report['protocol']} | maxDets={report['max_dets']}")
    fig.tight_layout()
    fig.savefig(output / "coco_metrics.png", dpi=180)
    fig.savefig(output / "coco_metrics.pdf")
    plt.close(fig)


def experiment_plan(output: str, seeds: list[int] | None = None) -> dict:
    """Write the prioritized nine-run matrix and commands without starting long GPU jobs."""
    seeds = seeds or [42, 123, 2026]
    if len(seeds) != len(set(seeds)) or not seeds:
        raise ValueError("Provide distinct seeds")
    tasks = []
    for index, seed in enumerate(seeds):
        names = ("B0", "G0", "G1", "G2", "G3") if index == 0 else ("B0", "G3")
        for name in names:
            command = [
                "sgc",
                "train",
                "--config",
                f"configs/{name}.yaml",
                "--seed",
                str(seed),
                "--output",
                f"runs/{name}_seed{seed}",
            ]
            if name != "B0":
                command += ["--baseline-run", f"runs/B0_seed{seed}"]
            tasks.append(
                {
                    "name": name,
                    "seed": seed,
                    "command": command,
                    "requires": "review H1 after B0" if name != "B0" else "dataset QA and pilot",
                }
            )
    result = {
        "runs": tasks,
        "count": len(tasks),
        "budget_formula": "GPU hours = sum(epochs * measured_seconds_per_epoch) / 3600 + pilots/tuning",
        "test_policy": "Freeze paired B0/G3 after validation choices; then evaluate test-dev",
    }
    write_json(output, result)
    return result

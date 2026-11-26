"""H1 measurements with controlled multi-group execution and fixed image sampling."""

from __future__ import annotations

import contextlib
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from rfdetr.training.module_data import RFDETRDataModule
from scipy.stats import spearmanr
from torch import nn
from torch.utils.data import DataLoader, Subset

from sgc_rfdetr.geometry import aligned_iou, cxcywh_to_xyxy, pairwise_iou
from sgc_rfdetr.inference import move_batch, precision_context
from sgc_rfdetr.io import read_json, sha256, write_json
from sgc_rfdetr.loss import align_matches
from sgc_rfdetr.training import load_inference_model


@contextlib.contextmanager
def diagnostic_group_mode(model):
    """Enable group routing while freezing backbone, dropout and running statistics.

    All original training flags are restored even if extraction fails. This context
    is diagnostic-only and is never used for AP evaluation or optimizer updates.
    """
    states = [(module, module.training) for module in model.modules()]
    buffers = {name: buffer.detach().clone() for name, buffer in model.named_buffers()}
    try:
        model.train()
        model.backbone.eval()
        for module in model.modules():
            if isinstance(module, (nn.modules.batchnorm._BatchNorm, nn.Dropout, nn.Dropout2d, nn.Dropout3d)):
                module.eval()
            if "droppath" in type(module).__name__.lower():
                module.eval()
        with torch.no_grad():
            yield
        for name, buffer in model.named_buffers():
            if not torch.equal(buffer, buffers[name]):
                raise RuntimeError(f"Diagnostic execution changed a model buffer: {name}")
    finally:
        for module, state in states:
            module.training = state


def stratified_image_ids(coco: dict, limit: int, seed: int) -> list[int]:
    """Deterministic round-robin sampling over density and original-area composition."""
    by_image = defaultdict(list)
    for ann in coco["annotations"]:
        by_image[ann["image_id"]].append(ann)
    buckets = defaultdict(list)
    for image in coco["images"]:
        rows = by_image[image["id"]]
        density = int(np.digitize(len(rows), [10, 50, 150]))
        small_majority = sum(row["area"] < 1024 for row in rows) > len(rows) / 2
        buckets[(density, small_majority)].append(image["id"])
    rng = np.random.default_rng(seed)
    for values in buckets.values():
        rng.shuffle(values)
    result = []
    while len(result) < min(limit, len(coco["images"])):
        for key in sorted(buckets):
            if buckets[key] and len(result) < limit:
                result.append(buckets[key].pop())
    return result


def object_diagnostics(
    aligned, targets: list[dict], config, annotations: dict[int, list], predicted_labels: torch.Tensor
) -> list[dict]:
    """Measure dimensionless disagreement plus absolute L1 for every GT, including unmatched GT."""
    aligned = type(aligned)(
        **{name: getattr(aligned, name).detach().cpu() for name in aligned.__dataclass_fields__}
    )
    predicted_labels = predicted_labels.detach().cpu()
    rows = []
    for i in range(len(aligned.boxes)):
        image_index, gt_index = int(aligned.image_indices[i]), int(aligned.gt_indices[i])
        target = targets[image_index]
        image_id = int(target["image_id"].item())
        gt = aligned.gt_boxes[i]
        size = target["orig_size"].detach().cpu()
        original_area = float(gt[2] * gt[3] * size.prod())
        count = int(aligned.valid[i].sum())
        row = {
            "image_id": image_id,
            "gt_index": gt_index,
            "class_id": int(aligned.labels[i]) + 1,
            "area_original": original_area,
            "area_train": float(aligned.areas[i]),
            "scale_original": "small"
            if original_area < 1024
            else "medium"
            if original_area < 9216
            else "large",
            "scale_train": "small" if aligned.areas[i] < config.sgc.small_area else "other",
            "matched_groups": count,
            "total_groups": config.group_detr,
            "density": len(annotations[image_id]),
            "occlusion": annotations[image_id][gt_index].get("occlusion", 0),
            "truncation": annotations[image_id][gt_index].get("truncation", 0),
        }
        if count:
            boxes = aligned.boxes[i, aligned.valid[i]]
            iou = aligned_iou(cxcywh_to_xyxy(boxes), cxcywh_to_xyxy(gt))
            correct_class = predicted_labels[i, aligned.valid[i]] == aligned.labels[i]
            correct = correct_class & (iou >= 0.5) & (aligned.probabilities[i, aligned.valid[i]] >= 0.05)
            row.update(
                {
                    "mean_gt_iou": float(iou.mean()),
                    "localization_error": float((1 - iou).mean()),
                    "mean_gt_probability": float(aligned.probabilities[i, aligned.valid[i]].mean()),
                    "localized_fraction_IoU50": float((iou >= 0.5).float().mean()),
                    "correct_class_fraction": float(correct_class.float().mean()),
                    "correct_detection_fraction": float(correct.float().mean()),
                    "any_correct_detection": bool(correct.any()),
                }
            )
            rho = aligned.probabilities[i, aligned.valid[i]] * iou
            accepted = (rho >= config.sgc.quality_threshold) & (rho > 0)
            row["reliable_groups"] = int(accepted.sum())
            if accepted.sum() >= 2:
                weights = rho * accepted
                consensus = (boxes * weights[:, None]).sum(0) / weights.sum().clamp(min=1e-8)
                row["consensus_gt_iou"] = float(aligned_iou(cxcywh_to_xyxy(consensus), cxcywh_to_xyxy(gt)))
            if count >= 2:
                pairs = torch.triu_indices(count, count, offset=1)
                difference = (boxes[pairs[0]] - boxes[pairs[1]]).abs()
                pair_iou = pairwise_iou(cxcywh_to_xyxy(boxes), cxcywh_to_xyxy(boxes))[pairs[0], pairs[1]]
                normalization = gt[2:].repeat(2).clamp(min=1e-6)
                row.update(
                    {
                        "pairwise_l1": float(difference.sum(-1).mean()),
                        "relative_l1": float((difference / normalization).sum(-1).mean()),
                        "disagreement_iou": float((1 - pair_iou).mean()),
                    }
                )
        rows.append(row)
    return rows


def summarize_diagnostics(rows: list[dict]) -> dict:
    """Report coverage and conditional correlations; no causal or significance claim."""

    def summarize(group: list[dict]) -> dict:
        measured = [row for row in group if "disagreement_iou" in row]
        result = {
            "objects": len(group),
            "objects_with_two_matches": len(measured),
            "coverage": len(measured) / len(group) if group else None,
        }
        for key in ("pairwise_l1", "relative_l1", "disagreement_iou", "mean_gt_iou"):
            values = [row[key] for row in measured]
            result[key] = (
                {
                    "mean": float(np.mean(values)),
                    "median": float(np.median(values)),
                    "p90": float(np.percentile(values, 90)),
                }
                if values
                else None
            )
        correlation = None
        if len(measured) >= 3:
            disagreement = [row["disagreement_iou"] for row in measured]
            errors = [row["localization_error"] for row in measured]
            if np.ptp(disagreement) > 0 and np.ptp(errors) > 0:
                correlation = float(spearmanr(disagreement, errors).statistic)
        result["spearman_disagreement_vs_error"] = correlation
        return result

    report = {
        "overall": summarize(rows),
        "by_original_scale": {},
        "by_train_scale": {},
        "by_class": {},
        "by_occlusion": {},
        "by_density": {},
        "by_localization": {},
        "by_correctness": {},
    }
    for key, destination in (
        ("scale_original", "by_original_scale"),
        ("scale_train", "by_train_scale"),
        ("class_id", "by_class"),
        ("occlusion", "by_occlusion"),
    ):
        for value in sorted({row[key] for row in rows}):
            report[destination][str(value)] = summarize([row for row in rows if row[key] == value])
    for name, predicate in (
        ("sparse", lambda row: row["density"] < 50),
        ("dense", lambda row: row["density"] >= 50),
    ):
        report["by_density"][name] = summarize([row for row in rows if predicate(row)])
    for name, predicate in (
        ("mean_IoU_ge_0.5", lambda row: row.get("mean_gt_iou", -1) >= 0.5),
        ("mean_IoU_lt_0.5", lambda row: 0 <= row.get("mean_gt_iou", -1) < 0.5),
    ):
        report["by_localization"][name] = summarize([row for row in rows if predicate(row)])
    for value in (True, False):
        report["by_correctness"][str(value)] = summarize(
            [row for row in rows if row.get("any_correct_detection", False) == value]
        )
    return report


def diagnose(
    run_dir: str,
    output: str,
    split: str = "valid",
    max_images: int = 200,
    selection_file: str | None = None,
    device: str | None = None,
) -> dict:
    """Extract all-group matches from selected EMA/base weights without parameter updates."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if split not in {"train", "valid"} or max_images < 1:
        raise ValueError("H1 diagnostics use train/valid only and max_images must be positive")
    module, config = load_inference_model(run_dir, device)
    root = Path(config.dataset_dir)
    coco = read_json(root / split / "_annotations.coco.json")
    annotations = defaultdict(list)
    for ann in coco["annotations"]:
        annotations[ann["image_id"]].append(ann)
    selected = (
        read_json(selection_file)["image_ids"]
        if selection_file
        else stratified_image_ids(coco, max_images, config.seed)
    )
    if len(set(selected)) != len(selected) or not set(selected) <= {image["id"] for image in coco["images"]}:
        raise ValueError("Diagnostic selection contains duplicate/unknown image IDs")
    output_path = Path(output)
    output_path.mkdir(parents=True, exist_ok=True)
    write_json(
        output_path / "selection.json",
        {
            "image_ids": selected,
            "split": split,
            "seed": config.seed,
            "sampling": "stratified by density and small-object composition",
        },
    )
    dm = RFDETRDataModule(module.model_config, module.train_config)
    dm.setup("fit")
    dataset = dm._dataset_train if split == "train" else dm._dataset_val
    # Use the identical deterministic validation transform on either split.
    dataset._transforms = dm._dataset_val._transforms
    positions = {int(image_id): index for index, image_id in enumerate(dataset.ids)}
    loader = DataLoader(
        Subset(dataset, [positions[i] for i in selected]),
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=dm._collate_fn,
    )
    rows = []
    rng_devices = [module.device.index or 0] if module.device.type == "cuda" else []
    with (
        torch.random.fork_rng(devices=rng_devices),
        diagnostic_group_mode(module.model),
        precision_context(config, module.device),
    ):
        torch.manual_seed(config.seed)
        for batch_index, batch in enumerate(loader):
            samples, targets = move_batch(batch, module.device)
            outputs = module.model(samples)
            if outputs["pred_boxes"].shape[1] != config.num_queries * config.group_detr:
                raise RuntimeError("Diagnostic mode did not retain all query groups")
            if batch_index == 0:
                repeated = module.model(samples)
                torch.testing.assert_close(outputs["pred_boxes"], repeated["pred_boxes"], rtol=0, atol=0)
            matches = module.criterion.matcher(outputs, targets, group_detr=config.group_detr)
            aligned = align_matches(outputs, targets, matches, config.group_detr)
            labels = outputs["pred_logits"].argmax(-1)
            matched_labels = labels[aligned.image_indices[:, None], aligned.source_indices.clamp(min=0)]
            matched_labels = matched_labels.masked_fill(~aligned.valid, -1)
            packed = {
                name: getattr(aligned, name).detach().cpu().numpy() for name in aligned.__dataclass_fields__
            }
            batch_ids = np.array([int(target["image_id"].item()) for target in targets])
            packed["dataset_image_ids"] = batch_ids[packed["image_indices"]]
            packed["predicted_internal_classes"] = matched_labels.detach().cpu().numpy()
            np.savez_compressed(output_path / f"matched_batch_{batch_index:04d}.npz", **packed)
            rows.extend(object_diagnostics(aligned, targets, config, annotations, matched_labels))
    write_json(output_path / "objects.json", rows)
    columns = sorted({key for row in rows for key in row})
    with (output_path / "objects.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    report = summarize_diagnostics(rows)
    report.update(
        {
            "checkpoint_sha256": sha256(Path(run_dir) / "best.pt"),
            "split": split,
            "images": len(selected),
            "weight_source": "selected checkpoint",
            "note": "H1 evidence only; stratified sample and correlations do not establish causality",
        }
    )
    write_json(output_path / "summary.json", report)
    measured = [row for row in rows if "disagreement_iou" in row]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    if measured:
        axes[0].scatter(
            [row["area_original"] for row in measured],
            [row["disagreement_iou"] for row in measured],
            s=5,
            alpha=0.25,
        )
        axes[0].set_xscale("log")
        axes[1].scatter(
            [row["disagreement_iou"] for row in measured],
            [row["localization_error"] for row in measured],
            s=5,
            alpha=0.25,
        )
    axes[0].set(xlabel="Original GT area (pixels squared)", ylabel="Pairwise 1-IoU")
    axes[1].set(xlabel="Pairwise 1-IoU", ylabel="Mean 1-IoU to GT")
    fig.tight_layout()
    fig.savefig(output_path / "disagreement.png", dpi=160)
    plt.close(fig)
    return report

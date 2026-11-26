"""COCO-style metrics and prediction exports, always in original image coordinates."""

from __future__ import annotations

import contextlib
import io
from pathlib import Path
from typing import Any

import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

from sgc_rfdetr.config import CLASSES
from sgc_rfdetr.io import read_json, sha256, write_json


def predictions_to_coco(results: list[dict], targets: list[dict]) -> list[dict]:
    """Map internal labels 0..9 to COCO/VisDrone 1..10, without extra NMS/thresholding."""
    records = []
    for result, target in zip(results, targets):
        image_id = int(target["image_id"].item())
        boxes = result["boxes"].detach().float().cpu().tolist()
        scores = result["scores"].detach().float().cpu().tolist()
        labels = result["labels"].detach().cpu().tolist()
        for (x1, y1, x2, y2), score, label in zip(boxes, scores, labels):
            # The upstream classifier includes a spare background slot. It is not an 11th target class.
            if not 0 <= label < len(CLASSES):
                continue
            if not np.isfinite([x1, y1, x2, y2, score]).all():
                raise ValueError("Non-finite model prediction")
            if x2 <= x1 or y2 <= y1:
                continue
            records.append(
                {
                    "image_id": image_id,
                    "category_id": label + 1,
                    "bbox": [x1, y1, x2 - x1, y2 - y1],
                    "score": score,
                }
            )
    return records


def validate_predictions(records: list[dict], image_ids: set[int]) -> None:
    """Fail on a label-space mismatch or malformed prediction instead of hiding it."""
    for record in records:
        if record["image_id"] not in image_ids or record["category_id"] not in range(1, 11):
            raise ValueError("Prediction has an unknown image or category ID")
        box = record["bbox"]
        if len(box) != 4 or not np.isfinite([*box, record["score"]]).all():
            raise ValueError("Prediction contains invalid coordinates/score")
        if min(box[2:]) <= 0 or not 0 <= record["score"] <= 1:
            raise ValueError("Prediction width/height must be positive and score in [0,1]")


def _mean_valid(values: np.ndarray) -> float | None:
    """Summarize an official COCO array, treating -1 as undefined rather than zero."""
    valid = values[values >= 0]
    return float(valid.mean() * 100) if valid.size else None


def coco_metrics(
    annotation_file: str | Path,
    records: list[dict],
    max_dets: int = 100,
    image_ids: list[int] | None = None,
    output: str | Path | None = None,
) -> dict[str, Any]:
    """COCOeval at an explicit maxDets, including per-class AP and PR50 arrays.

    We summarize its arrays directly: COCOeval.summarize() hardcodes 100 for its
    first AP row and otherwise reports -1 when using a nonstandard maxDets.
    """
    annotation_file = Path(annotation_file)
    with contextlib.redirect_stdout(io.StringIO()):
        gt = COCO(str(annotation_file))
        ids = sorted(gt.getImgIds()) if image_ids is None else sorted(set(image_ids))
        if not ids or not set(ids) <= set(gt.getImgIds()):
            raise ValueError("Evaluation image IDs must be a nonempty subset of the GT split")
        validate_predictions(records, set(ids))
        if records:
            dt = gt.loadRes(records)
        else:
            dt = COCO()
            dt.dataset = {
                "images": gt.dataset["images"],
                "categories": gt.dataset["categories"],
                "annotations": [],
            }
            dt.createIndex()
        evaluator = COCOeval(gt, dt, "bbox")
        evaluator.params.imgIds = ids
        evaluator.params.catIds = list(range(1, 11))
        evaluator.params.maxDets = [1, min(10, max_dets), max_dets]
        evaluator.evaluate()
        evaluator.accumulate()
    precision = evaluator.eval["precision"]
    recall = evaluator.eval["recall"]
    metrics = {
        "AP": _mean_valid(precision[:, :, :, 0, -1]),
        "AP50": _mean_valid(precision[0, :, :, 0, -1]),
        "AP75": _mean_valid(precision[5, :, :, 0, -1]),
        "AP_small": _mean_valid(precision[:, :, :, 1, -1]),
        "AP_medium": _mean_valid(precision[:, :, :, 2, -1]),
        "AP_large": _mean_valid(precision[:, :, :, 3, -1]),
        "AR": _mean_valid(recall[:, :, 0, -1]),
        "AR_small": _mean_valid(recall[:, :, 1, -1]),
        "AR_medium": _mean_valid(recall[:, :, 2, -1]),
        "AR_large": _mean_valid(recall[:, :, 3, -1]),
    }
    per_class = {}
    for index, name in enumerate(CLASSES):
        pr = precision[0, :, index, 0, -1]
        per_class[name] = {
            "AP": _mean_valid(precision[:, :, index, 0, -1]),
            "AP50": _mean_valid(precision[0, :, index, 0, -1]),
            "AR": _mean_valid(recall[:, index, 0, -1]),
            "precision_at_recall_IoU50": [float(v) if v >= 0 else None for v in pr],
        }
    result = {
        "protocol": "COCO-positive-only",
        "unit": "AP points (0--100)",
        "max_dets": max_dets,
        "images": len(ids),
        "predictions": len(records),
        "area_coordinates": "original image pixels",
        "annotation_sha256": sha256(annotation_file),
        "metrics": metrics,
        "per_class": per_class,
        "recall_grid": evaluator.params.recThrs.tolist(),
    }
    if output:
        write_json(output, result)
    return result


def export_visdrone(dataset: str | Path, split: str, records: list[dict], output: str | Path) -> Path:
    """Export a TXT for EVERY image, including empty predictions, in official format."""
    dataset, output = Path(dataset), Path(output)
    coco = read_json(dataset / split / "_annotations.coco.json")
    images = {image["id"]: image for image in coco["images"]}
    validate_predictions(records, set(images))
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Prediction directory is not empty: {output}")
    output.mkdir(parents=True, exist_ok=True)
    grouped: dict[int, list] = {image_id: [] for image_id in images}
    for row in records:
        grouped[row["image_id"]].append(row)
    for image_id, image in images.items():
        rows = sorted(grouped[image_id], key=lambda row: -row["score"])
        lines = [
            ",".join(
                [
                    *(f"{v:.10g}" for v in row["bbox"]),
                    f"{row['score']:.10g}",
                    str(row["category_id"]),
                    "-1",
                    "-1",
                ]
            )
            for row in rows
        ]
        (output / f"{Path(image['file_name']).stem}.txt").write_text(
            "\n".join(lines) + ("\n" if lines else ""), encoding="utf-8"
        )
    return output

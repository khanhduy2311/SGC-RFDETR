"""Descriptive paired image bootstrap of small-object recall on validation predictions."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval


def image_counts(gt, prediction_file, image_ids):
    evaluator = COCOeval(gt, gt.loadRes(str(prediction_file)), "bbox")
    evaluator.params.iouThrs = np.array([0.5, 0.75])
    evaluator.params.areaRng = [[0, 32**2]]
    evaluator.params.areaRngLbl = ["small"]
    evaluator.params.maxDets = [100]
    evaluator.params.imgIds = image_ids
    evaluator.evaluate()
    counts = np.zeros((len(image_ids), 3), dtype=int)
    positions = {image_id: i for i, image_id in enumerate(image_ids)}
    for record in evaluator.evalImgs:
        if record is None:
            continue
        valid = ~np.asarray(record["gtIgnore"], dtype=bool)
        row = counts[positions[record["image_id"]]]
        row[0] += valid.sum()
        row[1:] += (record["gtMatches"][:, valid] > 0).sum(axis=1)
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    annotation_file = Path("data/visdrone_coco/valid/_annotations.coco.json")
    gt = COCO(str(annotation_file))
    ids = sorted(gt.getImgIds())
    before, after = [image_counts(gt, path, ids) for path in [args.baseline, args.candidate]]
    if not np.array_equal(before[:, 0], after[:, 0]) or not before[:, 0].sum():
        raise ValueError("Incompatible ground-truth counts")
    rng = np.random.default_rng(431)
    draws = rng.integers(len(ids), size=(2000, len(ids)))
    total = before[:, 0].sum()
    difference = after[:, 1:] - before[:, 1:]
    bootstrap = 100 * difference[draws].sum(axis=1) / before[:, 0][draws].sum(axis=1)[:, None]
    report = {
        "metric": "Small-object micro recall, COCO positive-only, maxDets=100 per image/category",
        "scope": "Descriptive validation intervals, resampling images within one seed",
        "images": len(ids), "small_gt": int(total), "resamples": len(draws), "rng_seed": 431,
        "sha256": {str(p): hashlib.sha256(p.read_bytes()).hexdigest()
                   for p in (annotation_file, args.baseline, args.candidate)}, "metrics": {}
    }
    for i, threshold in enumerate(("0.50", "0.75")):
        report["metrics"][threshold] = {
            "baseline": 100 * before[:, i+1].sum() / total,
            "candidate": 100 * after[:, i+1].sum() / total,
            "delta_points": 100 * difference[:, i].sum() / total,
            "paired_image_interval_95": np.percentile(bootstrap[:, i], [2.5, 97.5]).tolist()}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["metrics"]))


if __name__ == "__main__":
    main()

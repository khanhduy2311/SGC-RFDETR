"""Literal Python port of the pinned VisDrone DET MATLAB evaluation routines.

The toolkit's integral-image indexing, continuous VOC AP, global per-image caps,
ignored-GT recall denominator and repeated evalClass aggregation are preserved.
See docs/EVALUATION.md; this protocol must never be labelled COCO AP.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from typing import Any

import numpy as np

from sgc_rfdetr.config import CLASSES, VISDRONE_COMMIT
from sgc_rfdetr.evaluation import validate_predictions
from sgc_rfdetr.io import read_json, write_json


def overlaps(detections: np.ndarray, ground_truth: np.ndarray, ignore: np.ndarray) -> np.ndarray:
    """Port compOas: IoU for normal GT and intersection/detection-area for ignored GT."""
    a, b = detections, ground_truth
    left = np.maximum(a[:, None, :2], b[None, :, :2])
    right = np.minimum(a[:, None, :2] + a[:, None, 2:4], b[None, :, :2] + b[None, :, 2:4])
    intersection = np.maximum(0, right - left).prod(-1)
    area_a = a[:, 2] * a[:, 3]
    area_b = b[:, 2] * b[:, 3]
    denominator = np.where(ignore[None, :], area_a[:, None], area_a[:, None] + area_b[None, :] - intersection)
    return np.divide(intersection, denominator, out=np.zeros_like(intersection), where=denominator > 0)


def match_image(gt: np.ndarray, dt: np.ndarray, threshold: float) -> tuple[np.ndarray, np.ndarray]:
    """Port evalRes with normal GT preferred, one-to-one positives and reusable ignore GT."""
    gt = gt[np.argsort(gt[:, 4], kind="stable")].copy()
    dt = dt[np.argsort(-dt[:, 4], kind="stable")].copy()
    status_gt = -gt[:, 4].copy()
    status_dt = np.zeros(len(dt))
    oa = overlaps(dt[:, :4], gt[:, :4], status_gt == -1)
    for d in range(len(dt)):
        best_overlap, best_gt, best_match = threshold, -1, 0
        for g in range(len(gt)):
            match = status_gt[g]
            if match == 1:
                continue
            if best_match != 0 and match == -1:
                break
            if oa[d, g] < best_overlap:
                continue
            best_overlap, best_gt = oa[d, g], g
            best_match = 1 if match == 0 else -1
        if best_match == 1:
            status_gt[best_gt] = 1
        status_dt[d] = best_match
    return status_gt, np.column_stack((dt[:, 4], status_dt))


def drop_ignored_regions(
    gt: np.ndarray, dt: np.ndarray, height: int, width: int
) -> tuple[np.ndarray, np.ndarray]:
    """Port dropObjectsInIgr including MATLAB's 1-based inclusive rasterization.

    Deliberately do not replace the union mask by max IoA over individual regions:
    overlapping/adjacent ignored regions would produce different filtering.
    """
    foreground = gt[gt[:, 5] != 0]
    regions = np.maximum(1, gt[gt[:, 5] == 0, :4])
    if not len(regions):
        return foreground, dt
    mask = np.zeros((height, width), dtype=np.int32)
    for x, y, w, h in regions:
        if any(v != int(v) for v in (x, y, w, h)):
            raise ValueError("Official VisDrone ignored-region coordinates must be integers")
        x, y, w, h = map(int, (x, y, w, h))
        mask[y - 1 : min(height, y + h), x - 1 : min(width, x + w)] = 1
    integral = mask.cumsum(0, dtype=np.int64).cumsum(1, dtype=np.int64)

    def keep(rows: np.ndarray) -> np.ndarray:
        if not len(rows):
            return rows
        # MATLAB round is ties-away-from-zero; np.rint uses ties-to-even.
        value = rows[:, :4]
        positions = np.maximum(1, np.sign(value) * np.floor(np.abs(value) + 0.5)).astype(np.int64)
        x = np.clip(positions[:, 0], 1, width) - 1
        y = np.clip(positions[:, 1], 1, height) - 1
        w, h = positions[:, 2], positions[:, 3]
        x2, y2 = np.minimum(width - 1, x + w), np.minimum(height - 1, y + h)
        covered = integral[y, x] + integral[y2, x2] - integral[y, x2] - integral[y2, x]
        return rows[covered / (w * h) < 0.5]

    return keep(foreground), keep(dt)


def voc_ap(recall: np.ndarray, precision: np.ndarray) -> float:
    """Integrate the precision envelope at recall changes, exactly like VOCap.m."""
    recall = np.r_[0.0, recall, 1.0]
    precision = np.r_[0.0, precision, 0.0]
    precision = np.maximum.accumulate(precision[::-1])[::-1]
    indices = np.where(recall[1:] != recall[:-1])[0] + 1
    return float(np.sum((recall[indices] - recall[indices - 1]) * precision[indices]))


def visdrone_metrics(
    dataset: str | Path, split: str, records: list[dict], output: str | Path | None = None
) -> dict[str, Any]:
    """Score every image using the pinned MATLAB protocol, including empty detections."""
    metadata = read_json(Path(dataset) / "meta" / f"original_{split}.json")
    image_ids = {int(i) for i in metadata}
    validate_predictions(records, image_ids)
    by_image: dict[int, list] = {i: [] for i in image_ids}
    for row in records:
        by_image[row["image_id"]].append([*row["bbox"], row["score"], row["category_id"], -1, -1])
    prepared = []
    removed_gt = removed_dt = 0
    for image_id in sorted(image_ids):
        item = metadata[str(image_id)]
        gt = np.asarray(item["rows"], dtype=float).reshape(-1, 8)
        dt = np.asarray(by_image[image_id], dtype=float).reshape(-1, 8)
        dt = dt[np.argsort(-dt[:, 4], kind="stable")]
        clean_gt, clean_dt = drop_ignored_regions(gt, dt, item["height"], item["width"])
        removed_gt += len(gt) - len(clean_gt)
        removed_dt += len(dt) - len(clean_dt)
        clean_gt = clean_gt.copy()
        clean_gt[:, 4] = 1 - clean_gt[:, 4]
        prepared.append((clean_gt, clean_dt))
    ap = np.zeros((10, 10))
    ar = np.zeros((10, 10, 4))
    eval_classes = []
    for category in range(1, 11):
        # Preserve the official script's repeated entries: one per image containing this class.
        eval_classes.extend([category - 1 for gt, _ in prepared if np.any(gt[:, 5] == category)])
        for t, threshold in enumerate(np.linspace(0.5, 0.95, 10)):
            for m, max_dets in enumerate((1, 10, 100, 500)):
                matched, n_gt = [], 0
                for gt, dt in prepared:
                    current_gt = gt[gt[:, 5] == category, :5]
                    current_dt = dt[:max_dets]
                    current_dt = current_dt[current_dt[:, 5] == category, :5]
                    gt_status, dt_status = match_image(current_gt, current_dt, float(threshold))
                    n_gt += len(gt_status)  # Same denominator as calcAccuracy.m, even for ignored GT.
                    matched.append(dt_status)
                matches = np.concatenate(matched) if matched else np.empty((0, 2))
                matches = matches[np.argsort(-matches[:, 0], kind="stable")]
                tp = np.cumsum(matches[:, 1] == 1)
                fp = np.cumsum(matches[:, 1] == 0)
                recall = tp / max(1, n_gt)
                precision = tp / np.maximum(1, tp + fp)
                ar[category - 1, t, m] = float(recall.max()) * 100 if recall.size else 0.0
                if max_dets == 500:
                    ap[category - 1, t] = voc_ap(recall, precision) * 100
    indices = np.asarray(eval_classes, dtype=int)
    metrics = {
        "AP": float(ap[indices].mean()) if indices.size else None,
        "AP50": float(ap[indices, 0].mean()) if indices.size else None,
        "AP75": float(ap[indices, 5].mean()) if indices.size else None,
    }
    metrics.update(
        {
            f"AR_{cap}": float(ar[indices, :, index].mean()) if indices.size else None
            for index, cap in enumerate((1, 10, 100, 500))
        }
    )
    result = {
        "protocol": "VisDrone-DET-toolkit-compatible-Python",
        "toolkit_commit": VISDRONE_COMMIT,
        "unit": "AP points (0--100)",
        "metrics": metrics,
        "images": len(prepared),
        "removed_by_ignore_regions": {"annotations": removed_gt, "detections": removed_dt},
        "aggregation": "exact pinned calcAccuracy.m including repeated evalClass entries",
        "per_class": {
            name: {
                "AP": float(ap[k].mean()),
                "AP50": float(ap[k, 0]),
                "AP75": float(ap[k, 5]),
                "AR_500": float(ar[k, :, 3].mean()),
            }
            for k, name in enumerate(CLASSES)
        },
    }
    if output:
        write_json(output, result)
    return result


def run_official(
    dataset: str | Path,
    split: str,
    prediction_dir: str | Path,
    output: str | Path,
    toolkit: str | Path,
    engine: str = "octave",
) -> dict:
    """Execute the unmodified official MATLAB routines through a generated driver."""
    import tempfile

    dataset, toolkit = Path(dataset).resolve(), Path(toolkit).resolve()
    prediction_dir, output = Path(prediction_dir).resolve(), Path(output).resolve()
    executable = shutil.which(engine)
    if executable is None:
        raise RuntimeError(f"{engine} is not installed. The Python port is a separate command/protocol.")
    if not (toolkit / "utils" / "calcAccuracy.m").is_file():
        raise FileNotFoundError("Pinned VisDrone toolkit is missing; run scripts/vendor.py")
    metadata = read_json(dataset / "meta" / f"original_{split}.json")
    for item in metadata.values():
        if not (prediction_dir / f"{Path(item['file_name']).stem}.txt").is_file():
            raise FileNotFoundError(f"Missing result file for {item['file_name']}")
    output.parent.mkdir(parents=True, exist_ok=True)

    def quote(path: str | Path) -> str:
        return "'" + str(path).replace("'", "''") + "'"

    with tempfile.TemporaryDirectory(dir=output.parent) as temporary:
        temporary = Path(temporary)
        # mean2 is merely mean(A(:)); providing it avoids an otherwise unnecessary image-toolbox dependency.
        (temporary / "mean2.m").write_text("function y=mean2(x)\ny=mean(x(:));\nend\n")
        driver = temporary / "run_evaluation.m"
        names = sorted(Path(item["file_name"]).stem for item in metadata.values())
        names_literal = "{" + ";".join(quote(name) for name in names) + "}"
        driver.write_text(
            f"addpath({quote(toolkit / 'utils')}); addpath({quote(temporary)});\n"
            f"names={names_literal}; allgt=cell(length(names),1); alldet=allgt;\n"
            "for k=1:length(names)\n"
            f" gp=fullfile({quote(dataset / 'meta' / 'annotations' / split)},[names{{k}} '.txt']);\n"
            f" dp=fullfile({quote(prediction_dir)},[names{{k}} '.txt']);\n"
            " gi=dir(gp); di=dir(dp);\n"
            " if gi.bytes==0, gt=zeros(0,8); else, gt=dlmread(gp,','); end\n"
            " if di.bytes==0, dt=zeros(0,8); else, dt=dlmread(dp,','); end\n"
            f" files=dir(fullfile({quote(dataset / split)},[names{{k}} '.*']));\n"
            f" img=imread(fullfile({quote(dataset / split)},files(1).name));\n"
            " [~,ord]=sort(-dt(:,5)); dt=dt(ord,:);\n"
            " [gt,dt]=dropObjectsInIgr(gt,dt,size(img,1),size(img,2));\n"
            " gt(:,5)=1-gt(:,5); allgt{k}=gt; alldet{k}=dt;\nend\n"
            "[a,b,c,d,e,f,g]=calcAccuracy(length(names),allgt,alldet);\n"
            "r=struct('AP',a,'AP50',b,'AP75',c,'AR_1',d,'AR_10',e,'AR_100',f,'AR_500',g);\n"
            f"fid=fopen({quote(output)},'w'); fprintf(fid,'%s',jsonencode(r)); fclose(fid);\n",
            encoding="utf-8",
        )
        expression = f"run({quote(driver)});"
        command = (
            [executable, "--quiet", "--no-gui", "--eval", expression]
            if engine == "octave"
            else [executable, "-batch", expression]
        )
        completed = subprocess.run(command, check=True, text=True, capture_output=True)
        output.with_suffix(".log").write_text(completed.stdout + completed.stderr, encoding="utf-8")
    result = {
        "protocol": "VisDrone-official-MATLAB",
        "toolkit_commit": VISDRONE_COMMIT,
        "engine": engine,
        "metrics": read_json(output),
    }
    write_json(output, result)
    return result

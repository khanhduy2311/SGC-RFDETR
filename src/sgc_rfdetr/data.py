"""Lossless VisDrone metadata preservation and audited COCO conversion."""

from __future__ import annotations

import hashlib
import os
import shutil
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from sgc_rfdetr.config import CLASSES
from sgc_rfdetr.io import read_json, sha256, write_json

SPLITS = {
    "train": "VisDrone2019-DET-train",
    "valid": "VisDrone2019-DET-val",
    "test": "VisDrone2019-DET-test-dev",
}
EXPECTED_COUNTS = {"train": 6471, "valid": 548, "test": 1610}


def parse_annotation(path: Path) -> list[list[float]]:
    """Parse all eight original fields, preserving ignore/others and score=0 rows."""
    rows = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        fields = [x.strip() for x in line.rstrip().rstrip(",").split(",")]
        if len(fields) != 8:
            raise ValueError(f"{path}:{line_number}: expected eight fields, got {len(fields)}")
        row = [float(x) for x in fields]
        if not np.isfinite(row).all():
            raise ValueError(f"{path}:{line_number}: non-finite annotation")
        if row[5] != int(row[5]) or not 0 <= row[5] <= 11:
            raise ValueError(f"{path}:{line_number}: category must be an integer in 0..11")
        if row[4] not in (0, 1) or row[6] not in (0, 1, 2) or row[7] not in (0, 1, 2):
            raise ValueError(f"{path}:{line_number}: invalid score/truncation/occlusion")
        rows.append(row)
    return rows


def clip_xywh(box: list[float], width: int, height: int) -> list[float] | None:
    """Clip xywh to the image; reject zero/negative original or clipped extents."""
    x, y, w, h = box
    if w <= 0 or h <= 0:
        return None
    x1, y1 = max(0.0, x), max(0.0, y)
    x2, y2 = min(float(width), x + w), min(float(height), y + h)
    if x2 <= x1 or y2 <= y1:
        return None
    return [x1, y1, x2 - x1, y2 - y1]


def convert_dataset(
    raw_root: str | Path,
    output: str | Path,
    splits: list[str] | None = None,
    link_mode: str = "symlink",
    strict_counts: bool = True,
) -> dict[str, Any]:
    """Convert official splits into COCO while retaining all original annotation bytes.

    Output must be new/empty. Images are verified and hashed. Category IDs remain
    1..10 in JSON; the RF-DETR Roboflow loader maps them to internal 0..9.
    """
    raw_root, output = Path(raw_root).resolve(), Path(output).resolve()
    splits = splits or list(SPLITS)
    if len(set(splits)) != len(splits) or any(split not in SPLITS for split in splits):
        raise ValueError("splits must be unique values from train, valid, test")
    if link_mode not in {"symlink", "copy", "hardlink"}:
        raise ValueError("link_mode must be symlink, copy or hardlink")
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Refusing to overwrite a nonempty dataset: {output}")
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "CONVERSION_INCOMPLETE.json", {"raw_root": str(raw_root)})
    categories = [{"id": i + 1, "name": name, "supercategory": "object"} for i, name in enumerate(CLASSES)]
    manifest: dict[str, Any] = {
        "schema_version": 1,
        "official_counts_checked": strict_counts,
        "source": "VisDrone2019-DET",
        "raw_root": str(raw_root),
        "image_mode": link_mode,
        "splits": {},
        "training_ignore_policy": "omit_from_positive_annotations",
        "coco_protocol": "positive score=1 categories 1..10, clipped to original image; no VisDrone ignore",
    }
    all_ignored = {}
    image_id, annotation_id = 0, 0
    image_hashes: dict[str, str] = {}
    for split in splits:
        source = raw_root / SPLITS[split]
        images_dir, labels_dir = source / "images", source / "annotations"
        files = sorted(p for p in images_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
        if not files:
            raise ValueError(f"No images in {images_dir}")
        if strict_counts and len(files) != EXPECTED_COUNTS[split]:
            raise ValueError(f"{split}: expected {EXPECTED_COUNTS[split]} images, found {len(files)}")
        names = [p.stem for p in files]
        if len(names) != len(set(names)):
            raise ValueError(f"Duplicate image stems in {split}")
        annotations_available = {p.stem for p in labels_dir.glob("*.txt")}
        if annotations_available != set(names):
            raise ValueError(
                f"Image/annotation mismatch in {split}: "
                f"missing={sorted(set(names) - annotations_available)[:10]}, "
                f"extra={sorted(annotations_available - set(names))[:10]}"
            )
        destination = output / split
        destination.mkdir()
        original_dir = output / "meta" / "annotations" / split
        original_dir.mkdir(parents=True)
        coco = {
            "info": {"description": "VisDrone positives; COCO-style protocol"},
            "licenses": [],
            "images": [],
            "annotations": [],
            "categories": categories,
        }
        original = {}
        ignored = {}
        counters: Counter = Counter()
        image_manifest = []
        for image_path in files:
            image_id += 1
            with Image.open(image_path) as image:
                image.load()  # Detect truncated/corrupt images before a GPU run.
                width, height = image.size
            digest = sha256(image_path)
            if digest in image_hashes and image_hashes[digest] != split:
                raise ValueError(
                    f"Image content leakage between {image_hashes[digest]} and {split}: {image_path}"
                )
            image_hashes[digest] = split
            annotation_path = labels_dir / f"{image_path.stem}.txt"
            rows = parse_annotation(annotation_path)
            shutil.copy2(annotation_path, original_dir / annotation_path.name)
            original[str(image_id)] = {
                "file_name": image_path.name,
                "width": width,
                "height": height,
                "rows": rows,
                "annotation_sha256": sha256(annotation_path),
            }
            coco["images"].append(
                {"id": image_id, "file_name": image_path.name, "width": width, "height": height}
            )
            ignored[str(image_id)] = []
            for row_number, row in enumerate(rows):
                x, y, w, h, score, category, truncation, occlusion = row
                if category in (0, 11) or score == 0:
                    ignored[str(image_id)].append({"row": row, "source_row": row_number})
                    counters["ignored_annotations"] += 1
                    continue
                clipped = clip_xywh([x, y, w, h], width, height)
                if clipped is None:
                    counters["invalid_boxes_dropped"] += 1
                    continue
                if clipped != [x, y, w, h]:
                    counters["boxes_clipped"] += 1
                annotation_id += 1
                coco["annotations"].append(
                    {
                        "id": annotation_id,
                        "image_id": image_id,
                        "category_id": int(category),
                        "bbox": clipped,
                        "area": clipped[2] * clipped[3],
                        "iscrowd": 0,
                        "truncation": int(truncation),
                        "occlusion": int(occlusion),
                        "source_row": row_number,
                    }
                )
                counters["positive_annotations"] += 1
            target_image = destination / image_path.name
            if link_mode == "symlink":
                target_image.symlink_to(image_path)
            elif link_mode == "hardlink":
                os.link(image_path, target_image)
            else:
                shutil.copy2(image_path, target_image)
            image_manifest.append({"file_name": image_path.name, "image_id": image_id, "sha256": digest})
        annotation_file = destination / "_annotations.coco.json"
        write_json(annotation_file, coco)
        write_json(output / "meta" / f"original_{split}.json", original)
        write_json(output / "meta" / f"images_{split}.json", image_manifest)
        manifest["splits"][split] = {
            "images": len(files),
            "annotations": len(coco["annotations"]),
            **dict(counters),
            "image_list_sha256": hashlib.sha256("\n".join(p.name for p in files).encode()).hexdigest(),
            "coco_sha256": sha256(annotation_file),
            "images_manifest_sha256": sha256(output / "meta" / f"images_{split}.json"),
            "original_metadata_sha256": sha256(output / "meta" / f"original_{split}.json"),
        }
        all_ignored[split] = ignored
    write_json(output / "meta" / "ignored_regions.json", all_ignored)
    write_json(
        output / "meta" / "class_map.json",
        {
            "classes": [
                {"name": name, "visdrone_id": i + 1, "coco_id": i + 1, "internal_id": i}
                for i, name in enumerate(CLASSES)
            ],
            "ignored_categories": [0, 11],
            "ignored_score": 0,
        },
    )
    write_json(output / "meta" / "manifest.json", manifest)
    # These are public VisDrone annotations. Atomic JSON writes default to 0600;
    # grant read access so the authorized SSH accounts can use this shared dataset.
    for metadata_file in output.rglob("*.json"):
        metadata_file.chmod(0o644)
    (output / "CONVERSION_INCOMPLETE.json").unlink()
    return manifest


def validate_coco(dataset: str | Path, split: str, verify_images: bool = True) -> dict[str, Any]:
    """Validate IDs, class space, geometry and split checksums; fail on corrupt data."""
    dataset = Path(dataset)
    if (dataset / "CONVERSION_INCOMPLETE.json").exists():
        raise ValueError("Dataset conversion is incomplete; use a fresh output directory")
    path = dataset / split / "_annotations.coco.json"
    coco = read_json(path)
    expected_categories = {i + 1: name for i, name in enumerate(CLASSES)}
    actual = {category["id"]: category["name"] for category in coco["categories"]}
    if actual != expected_categories or len(coco["categories"]) != 10:
        raise ValueError("COCO categories must be exactly VisDrone classes 1..10")
    images = {image["id"]: image for image in coco["images"]}
    if len(images) != len(coco["images"]) or not images:
        raise ValueError("Duplicate image IDs or empty split")
    if len({a["id"] for a in coco["annotations"]}) != len(coco["annotations"]):
        raise ValueError("Duplicate annotation IDs")
    per_class: Counter = Counter()
    density = Counter({image_id: 0 for image_id in images})
    for annotation in coco["annotations"]:
        image = images.get(annotation["image_id"])
        if image is None or annotation["category_id"] not in actual:
            raise ValueError(f"Invalid annotation reference: {annotation['id']}")
        box = annotation["bbox"]
        if len(box) != 4 or not np.isfinite(box).all():
            raise ValueError("Non-finite or malformed bbox")
        clipped = clip_xywh(box, image["width"], image["height"])
        if clipped is None or not np.allclose(box, clipped, rtol=0, atol=1e-5):
            raise ValueError(f"Invalid bbox {box} in image {image['id']}")
        if not np.isclose(annotation["area"], box[2] * box[3]):
            raise ValueError("Annotation area is inconsistent with bbox")
        if annotation.get("iscrowd", 0):
            raise ValueError("COCO positive-only branch must not silently encode VisDrone ignore as iscrowd")
        per_class[annotation["category_id"]] += 1
        density[image["id"]] += 1
    if verify_images:
        image_hashes = {
            item["file_name"]: item["sha256"] for item in read_json(dataset / "meta" / f"images_{split}.json")
        }
        for image in images.values():
            with Image.open(dataset / split / image["file_name"]) as pixels:
                pixels.load()
                if pixels.size != (image["width"], image["height"]):
                    raise ValueError(f"Image size mismatch: {image['file_name']}")
            if sha256(dataset / split / image["file_name"]) != image_hashes[image["file_name"]]:
                raise ValueError(f"Image content changed: {image['file_name']}")
    manifest = read_json(dataset / "meta" / "manifest.json")
    if sha256(path) != manifest["splits"][split]["coco_sha256"]:
        raise ValueError("COCO annotations changed after conversion; regenerate the dataset manifest")
    return {
        "split": split,
        "images": len(images),
        "annotations": len(coco["annotations"]),
        "class_counts": {actual[c]: per_class[c] for c in actual},
        "empty_images": sum(value == 0 for value in density.values()),
        "max_objects_per_image": max(density.values()),
        "valid": True,
    }


def dataset_qa(
    dataset: str | Path,
    output: str | Path,
    split: str = "train",
    resolution: int = 512,
    samples: int = 40,
    seed: int = 42,
) -> dict[str, Any]:
    """Create EDA, original/transformed box overlays and ignore-region examples."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    dataset, output = Path(dataset), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    report = validate_coco(dataset, split)
    coco = read_json(dataset / split / "_annotations.coco.json")
    original = read_json(dataset / "meta" / f"original_{split}.json")
    images = {image["id"]: image for image in coco["images"]}
    annotations_by_image: dict[int, list] = {i: [] for i in images}
    original_areas, transformed_areas, widths, heights = [], [], [], []
    for ann in coco["annotations"]:
        image = images[ann["image_id"]]
        annotations_by_image[image["id"]].append(ann)
        w, h = ann["bbox"][2:]
        widths.append(w)
        heights.append(h)
        original_areas.append(w * h)
        transformed_areas.append(w * h * resolution**2 / (image["width"] * image["height"]))
    transformed = np.asarray(transformed_areas)
    original_array = np.asarray(original_areas)

    def scale_counts(values: np.ndarray) -> dict[str, int]:
        return {
            "small": int((values < 32**2).sum()),
            "medium": int(((values >= 32**2) & (values < 96**2)).sum()),
            "large": int((values >= 96**2).sum()),
        }

    report.update(
        {
            "resolution": resolution,
            "resize_policy": "square stretch, then optional horizontal flip",
            "original_scale_counts": scale_counts(original_array),
            "train_scale_counts": scale_counts(transformed),
            "train_area_quantiles": {
                str(q): float(np.quantile(transformed, q)) for q in (0.1, 0.25, 0.5, 0.75, 0.9)
            }
            if transformed.size
            else {},
            "images_with_ignore": sum(
                any(r[5] in (0, 11) or r[4] == 0 for r in item["rows"]) for item in original.values()
            ),
            "images_exceeding_300_gt": sum(len(rows) > 300 for rows in annotations_by_image.values()),
        }
    )
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    for axis, values, title in zip(
        axes.flat[:5],
        [widths, heights, original_areas, transformed_areas, [len(a) for a in annotations_by_image.values()]],
        [
            "Original width",
            "Original height",
            "Original bbox area",
            "Area after square resize",
            "Objects/image",
        ],
    ):
        axis.hist(values, bins=50)
        axis.set_title(title)
        axis.set_yscale("symlog")
    axes.flat[5].barh(list(report["class_counts"]), list(report["class_counts"].values()))
    axes.flat[5].set_title("Class distribution")
    fig.tight_layout()
    fig.savefig(output / f"eda_{split}.png", dpi=150)
    plt.close(fig)
    rng = np.random.default_rng(seed)
    selected = list(images)
    rng.shuffle(selected)
    # Prioritize up to 20 ignore images, then fill the remaining random sample.
    ignore_ids = [i for i in selected if any(r[5] in (0, 11) or r[4] == 0 for r in original[str(i)]["rows"])]
    prioritized = ignore_ids[: min(20, samples)]
    selected = (prioritized + [i for i in selected if i not in prioritized])[:samples]
    overlay_dir = output / "sanity"
    overlay_dir.mkdir(exist_ok=True)
    for image_id in selected:
        image_meta = images[image_id]
        with Image.open(dataset / split / image_meta["file_name"]) as source:
            image = source.convert("RGB")
        draw = ImageDraw.Draw(image)
        for row in original[str(image_id)]["rows"]:
            if row[5] in (0, 11) or row[4] == 0:
                x, y, w, h = row[:4]
                if w > 0 and h > 0:
                    draw.rectangle([x, y, x + w, y + h], outline="magenta", width=2)
        for ann in annotations_by_image[image_id]:
            x, y, w, h = ann["bbox"]
            draw.rectangle([x, y, x + w, y + h], outline="lime", width=2)
            draw.text((x, y), CLASSES[ann["category_id"] - 1], fill="yellow")
        image.save(overlay_dir / f"{image_id}_original.jpg")
        # Draw after transforming coordinates, rather than resizing an already annotated image.
        with Image.open(dataset / split / image_meta["file_name"]) as source:
            transformed_image = source.convert("RGB").resize(
                (resolution, resolution), Image.Resampling.BILINEAR
            )
        transformed_image = transformed_image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        draw = ImageDraw.Draw(transformed_image)
        sx, sy = resolution / image_meta["width"], resolution / image_meta["height"]
        for row in original[str(image_id)]["rows"]:
            if row[5] in (0, 11) or row[4] == 0:
                x, y, w, h = row[:4]
                if w > 0 and h > 0:
                    left, top = resolution - (x + w) * sx, y * sy
                    draw.rectangle([left, top, left + w * sx, top + h * sy], outline="magenta", width=2)
        for ann in annotations_by_image[image_id]:
            x, y, w, h = ann["bbox"]
            left, top = resolution - (x + w) * sx, y * sy
            draw.rectangle([left, top, left + w * sx, top + h * sy], outline="lime", width=1)
            draw.text((left, top), CLASSES[ann["category_id"] - 1], fill="yellow")
        transformed_image.save(overlay_dir / f"{image_id}_resize_flip.jpg")
    report["sanity_image_ids"] = selected
    write_json(output / f"qa_{split}.json", report)
    return report


def synthetic_dataset(root: str | Path) -> Path:
    """Create a tiny clearly synthetic fixture for pipeline tests, never research results."""
    root = Path(root)
    rng = np.random.default_rng(12345)
    raw = root / "synthetic_raw"
    for split, count in (("train", 4), ("valid", 2), ("test", 2)):
        folder = raw / SPLITS[split]
        (folder / "images").mkdir(parents=True, exist_ok=True)
        (folder / "annotations").mkdir(exist_ok=True)
        for i in range(count):
            name = f"synthetic_{split}_{i}"
            pixels = rng.integers(0, 50, (128, 160, 3), dtype=np.uint8)
            image = Image.fromarray(pixels)
            draw = ImageDraw.Draw(image)
            draw.rectangle([20, 25, 32, 39], fill="white")
            draw.rectangle([75, 60, 105, 85], fill="red")
            image.save(folder / "images" / f"{name}.jpg")
            (folder / "annotations" / f"{name}.txt").write_text(
                f"20,25,12,14,1,{i % 10 + 1},0,0\n75,60,30,25,1,4,0,1\n130,100,20,20,0,0,0,0\n",
                encoding="utf-8",
            )
    output = root / "synthetic_coco"
    convert_dataset(raw, output, strict_counts=False)
    return output

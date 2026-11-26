"""Data conversion and metric fixtures with analytic expected outcomes."""

import json

import numpy as np
import pytest
from PIL import Image

from sgc_rfdetr.data import convert_dataset, parse_annotation, synthetic_dataset, validate_coco
from sgc_rfdetr.evaluation import coco_metrics, export_visdrone
from sgc_rfdetr.io import read_json
from sgc_rfdetr.visdrone import drop_ignored_regions, match_image, visdrone_metrics, voc_ap


@pytest.fixture
def dataset(tmp_path):
    """Provide a unique synthetic dataset per test."""
    return synthetic_dataset(tmp_path)


def test_conversion_keeps_original_ignore(dataset):
    coco = read_json(dataset / "train" / "_annotations.coco.json")
    assert len(coco["images"]) == 4
    assert len(coco["annotations"]) == 8
    assert {cat["id"] for cat in coco["categories"]} == set(range(1, 11))
    original = read_json(dataset / "meta" / "original_train.json")
    assert all(len(item["rows"]) == 3 for item in original.values())
    assert all(item["rows"][-1][5] == 0 for item in original.values())
    assert validate_coco(dataset, "train")["valid"]


def test_conversion_excludes_score_zero_and_others(tmp_path):
    raw = tmp_path / "raw" / "VisDrone2019-DET-train"
    (raw / "images").mkdir(parents=True)
    (raw / "annotations").mkdir()
    Image.new("RGB", (100, 80), "white").save(raw / "images" / "one.jpg")
    (raw / "annotations" / "one.txt").write_text(
        "-5,0,10,10,1,1,0,0\n10,10,20,20,0,4,0,1\n10,10,20,20,1,11,0,0\n"
    )
    output = tmp_path / "coco"
    convert_dataset(tmp_path / "raw", output, ["train"], strict_counts=False)
    coco = read_json(output / "train" / "_annotations.coco.json")
    assert len(coco["annotations"]) == 1
    assert coco["annotations"][0]["bbox"] == [0.0, 0.0, 5.0, 10.0]


def perfect_predictions(dataset, split="valid"):
    """Create exact detections for every positive GT, independently of any model."""
    coco = read_json(dataset / split / "_annotations.coco.json")
    return [
        {"image_id": ann["image_id"], "category_id": ann["category_id"], "bbox": ann["bbox"], "score": 0.9}
        for ann in coco["annotations"]
    ]


@pytest.mark.parametrize("cap", [20, 100, 300])
def test_perfect_coco_at_custom_max_dets(dataset, cap):
    result = coco_metrics(dataset / "valid" / "_annotations.coco.json", perfect_predictions(dataset), cap)
    assert result["metrics"]["AP"] == pytest.approx(100)
    assert result["metrics"]["AP_small"] == pytest.approx(100)
    assert result["metrics"]["AP_large"] is None


def test_empty_predictions_score_zero(dataset):
    result = coco_metrics(dataset / "valid" / "_annotations.coco.json", [])
    assert result["metrics"]["AP"] == 0


def test_unknown_prediction_class_rejected(dataset):
    rows = perfect_predictions(dataset)
    rows[0]["category_id"] = 0
    with pytest.raises(ValueError, match="category"):
        coco_metrics(dataset / "valid" / "_annotations.coco.json", rows)


def test_visdrone_exact_predictions(dataset):
    result = visdrone_metrics(dataset, "valid", perfect_predictions(dataset))
    assert result["metrics"]["AP"] == pytest.approx(100)
    assert result["metrics"]["AR_500"] == pytest.approx(100)


def test_visdrone_preserves_official_repeated_evalclass(dataset):
    # Synthetic valid has class 1 in one image, class 2 in one and class 4 in both.
    # Only class 1 is detected: pinned aggregation is (100+0+0+0)/4, not macro 100/3.
    records = [row for row in perfect_predictions(dataset) if row["category_id"] == 1]
    result = visdrone_metrics(dataset, "valid", records)
    assert result["metrics"]["AP"] == pytest.approx(25.0)


def test_visdrone_empty_export_includes_every_image(dataset, tmp_path):
    folder = export_visdrone(dataset, "valid", [], tmp_path / "export")
    assert len(list(folder.glob("*.txt"))) == 2
    assert all(path.read_text() == "" for path in folder.glob("*.txt"))


def test_official_ignore_uses_union_mask():
    gt = np.array(
        [[1, 1, 5, 10, 0, 0, 0, 0], [6, 1, 5, 10, 0, 0, 0, 0], [30, 30, 5, 5, 1, 1, 0, 0]], dtype=float
    )
    dt = np.array([[1, 1, 10, 10, 0.9, 1, -1, -1], [30, 30, 5, 5, 0.8, 1, -1, -1]], dtype=float)
    new_gt, new_dt = drop_ignored_regions(gt, dt, 50, 50)
    assert len(new_gt) == 1
    assert new_dt[:, 0].tolist() == [30]


def test_duplicate_detections_count_as_false_positive():
    gt = np.array([[0, 0, 10, 10, 0]], dtype=float)
    dt = np.array([[0, 0, 10, 10, 0.9], [0, 0, 10, 10, 0.8]], dtype=float)
    status, matched = match_image(gt, dt, 0.5)
    assert status.tolist() == [1]
    assert matched[:, 1].tolist() == [1, 0]


def test_ignore_gt_is_reusable_and_normal_gt_preferred():
    gt = np.array([[0, 0, 10, 10, 0], [0, 0, 20, 20, 1]], dtype=float)
    dt = np.array([[0, 0, 10, 10, 0.9], [0, 0, 10, 10, 0.8], [0, 0, 10, 10, 0.7]], dtype=float)
    _, matched = match_image(gt, dt, 0.5)
    assert matched[:, 1].tolist() == [1, -1, -1]


def test_voc_ap_continuous_envelope():
    assert voc_ap(np.array([0.5, 0.5, 1.0]), np.array([1.0, 0.5, 2 / 3])) == pytest.approx(5 / 6)


def test_annotation_checksum_detects_changes(dataset):
    path = dataset / "valid" / "_annotations.coco.json"
    document = read_json(path)
    document["info"]["changed"] = True
    path.write_text(json.dumps(document))
    with pytest.raises(ValueError, match="changed"):
        validate_coco(dataset, "valid")


def test_malformed_annotation_fails(tmp_path):
    path = tmp_path / "bad.txt"
    path.write_text("1,2,3,4,1,12,0,0\n")
    with pytest.raises(ValueError, match="category"):
        parse_annotation(path)

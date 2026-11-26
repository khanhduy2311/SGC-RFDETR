"""Scientific and orchestration invariants of the exploratory follow-up."""
import sys
from pathlib import Path

import pytest
import torch

from sgc_rfdetr.config import SGCConfig
from sgc_rfdetr.refinement import RelativeConsensusLoss, merge_tiles, tile_windows
from test_loss import example

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from refinement_campaign import select_candidate


def loss_example():
    out, targets, indices = example()
    config = SGCConfig(enabled=True, reliability=True, quality_threshold=0,
                       lambda_max=0.2, warmup_epochs=0, ramp_epochs=0)
    return out, targets, indices, config


def test_relative_loss_detached_teacher_and_finite_gradient():
    out, targets, indices, config = loss_example()
    extension = RelativeConsensusLoss(config, 2)
    loss = extension(out, targets, indices, 4)["loss_sgc"]
    assert loss > 0
    loss.backward()
    assert torch.isfinite(out["pred_boxes"].grad).all()
    assert out["pred_boxes"].grad.abs().sum() > 0
    assert out["pred_logits"].grad is None
    assert not extension.last_consensus.requires_grad


def test_relative_loss_scale_invariance_above_pixel_floor():
    out, targets, indices, config = loss_example()
    expected = RelativeConsensusLoss(config, 2)(out, targets, indices, 4)["loss_sgc"]
    smaller = {**out, "pred_boxes": out["pred_boxes"] * 0.5}
    gt = [{**targets[0], "boxes": targets[0]["boxes"] * 0.5}]
    actual = RelativeConsensusLoss(config, 2)(smaller, gt, indices, 4)["loss_sgc"]
    torch.testing.assert_close(expected, actual)


@pytest.mark.parametrize("empty", [True, False])
def test_empty_or_all_gated_loss_is_differentiable_zero(empty):
    out, targets, indices, _ = loss_example()
    config = SGCConfig(enabled=True, reliability=True, quality_threshold=1,
                       warmup_epochs=0, ramp_epochs=0)
    if empty:
        targets[0]["boxes"] = torch.empty(0, 4)
        targets[0]["labels"] = torch.empty(0, dtype=torch.long)
        indices = [(torch.empty(0, dtype=torch.long), torch.empty(0, dtype=torch.long))]
    loss = RelativeConsensusLoss(config, 2)(out, targets, indices, 4)["loss_sgc"]
    assert loss == 0
    loss.backward()
    assert torch.isfinite(out["pred_boxes"].grad).all()


@pytest.mark.parametrize("width,height,tile", [(101, 65, 32), (13, 15, 512), (100, 100, 50)])
def test_tile_windows_cover_every_pixel_without_duplicate_crops(width, height, tile):
    windows = tile_windows(width, height, tile)
    assert len(set(windows)) == len(windows)
    coverage = torch.zeros(height, width, dtype=torch.bool)
    for x1, y1, x2, y2 in windows:
        assert 0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height
        coverage[y1:y2, x1:x2] = True
    assert coverage.all()


def test_nms_keeps_distinct_classes_and_original_image_coordinates():
    rows = [{"image_id": 0, "category_id": label, "score": score, "bbox": [10, 20, 30, 40]}
            for label, score in [(1, .9), (1, .8), (2, .7)]]
    result = merge_tiles(rows, 314, 200, 200)
    assert len(result) == 2
    assert {r["category_id"] for r in result} == {1, 2}
    assert all(r["image_id"] == 314 and r["bbox"] == [10, 20, 30, 40] for r in result)


def test_selection_requires_both_small_ap_gain_and_overall_ap_floor():
    baseline = {"AP": 20.0, "AP_small": 10.0}
    rows = [{"name": "harmful", "AP": 19.5, "AP_small": 12.0},
            {"name": "tiny", "AP": 20.1, "AP_small": 10.01},
            {"name": "eligible", "AP": 20.05, "AP_small": 10.2}]
    assert select_candidate(rows, baseline)["name"] == "eligible"
    assert select_candidate(rows[:2], baseline) is None

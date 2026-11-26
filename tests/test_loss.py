"""Research invariants: object alignment, gradients, masks and normalization."""

from dataclasses import replace

import pytest
import torch

from sgc_rfdetr.config import SGCConfig
from sgc_rfdetr.loss import SGCLoss, align_matches, lambda_at


def example():
    """Build two groups whose query order differs for the same two objects."""
    boxes = torch.tensor(
        [
            [
                [0.20, 0.20, 0.10, 0.10],
                [0.70, 0.70, 0.20, 0.20],
                [0.72, 0.70, 0.20, 0.20],
                [0.22, 0.20, 0.10, 0.10],
            ]
        ],
        requires_grad=True,
    )
    logits = torch.full((1, 4, 2), 4.0, requires_grad=True)
    targets = [
        {
            "boxes": torch.tensor([[0.21, 0.20, 0.10, 0.10], [0.71, 0.70, 0.20, 0.20]]),
            "labels": torch.tensor([0, 1]),
            "size": torch.tensor([512, 512]),
        }
    ]
    indices = [(torch.tensor([0, 1, 2, 3]), torch.tensor([0, 1, 1, 0]))]
    return {"pred_boxes": boxes, "pred_logits": logits}, targets, indices


def test_alignment_uses_gt_not_query():
    out, targets, indices = example()
    aligned = align_matches(out, targets, indices, 2)
    torch.testing.assert_close(aligned.boxes[0, :, 0], torch.tensor([0.20, 0.22]))
    torch.testing.assert_close(aligned.boxes[1, :, 0], torch.tensor([0.70, 0.72]))
    assert aligned.valid.all()


def test_consensus_gradient_is_detached():
    out, targets, indices = example()
    cfg = SGCConfig(enabled=True, lambda_max=1, warmup_epochs=0, ramp_epochs=0)
    extension = SGCLoss(cfg, groups=2)
    loss = extension(out, targets, indices, torch.tensor(4.0))["loss_sgc"]
    # Two objects x two groups; sum absolute errors over 4 coordinates, not mean over coordinates.
    torch.testing.assert_close(loss, torch.tensor(0.01))
    loss.backward()
    expected = torch.tensor([[[-0.25, 0, 0, 0], [-0.25, 0, 0, 0], [0.25, 0, 0, 0], [0.25, 0, 0, 0]]])
    torch.testing.assert_close(out["pred_boxes"].grad, expected)
    assert out["pred_logits"].grad is None
    assert not extension.last_consensus.requires_grad


def test_reliability_does_not_train_classification_logits():
    out, targets, indices = example()
    cfg = SGCConfig(
        enabled=True, reliability=True, quality_threshold=0, lambda_max=1, warmup_epochs=0, ramp_epochs=0
    )
    extension = SGCLoss(cfg, groups=2)
    extension(out, targets, indices, torch.tensor(4.0))["loss_sgc"].backward()
    assert out["pred_logits"].grad is None
    assert out["pred_boxes"].grad.abs().sum() > 0


@pytest.mark.parametrize("case", ["one_group", "one_donor", "all_gated", "empty"])
def test_degenerate_batches_return_differentiable_zero(case):
    out, targets, indices = example()
    groups = 2
    cfg = SGCConfig(enabled=True, reliability=True, lambda_max=1, warmup_epochs=0, ramp_epochs=0)
    if case == "one_group":
        groups = 1
        indices = [(torch.tensor([0, 1]), torch.tensor([0, 1]))]
    elif case == "one_donor":
        out["pred_logits"] = torch.tensor([[[8.0, 8.0], [8.0, 8.0], [-20.0, -20.0], [-20.0, -20.0]]])
    elif case == "all_gated":
        cfg = replace(cfg, quality_threshold=1)
    else:
        targets = [
            {
                "boxes": torch.empty(0, 4),
                "labels": torch.empty(0, dtype=torch.long),
                "size": torch.tensor([512, 512]),
            }
        ]
        indices = [(torch.empty(0, dtype=torch.long), torch.empty(0, dtype=torch.long))]
    loss = SGCLoss(cfg, groups)(out, targets, indices, torch.tensor(4.0))["loss_sgc"]
    assert loss.item() == 0
    loss.backward()
    assert torch.isfinite(out["pred_boxes"].grad).all()


def test_query_permutation_preserves_loss():
    out, targets, indices = example()
    cfg = SGCConfig(enabled=True, lambda_max=1, warmup_epochs=0, ramp_epochs=0)
    reference = SGCLoss(cfg, 2)(out, targets, indices, torch.tensor(4.0))["loss_sgc"]
    perm = torch.tensor([1, 0, 3, 2])
    changed = {k: v[:, perm] for k, v in out.items()}
    rematched = [(torch.arange(4), torch.tensor([1, 0, 0, 1]))]
    actual = SGCLoss(cfg, 2)(changed, targets, rematched, torch.tensor(4.0))["loss_sgc"]
    torch.testing.assert_close(actual, reference)


def test_duplicate_gt_in_same_group_is_rejected():
    out, targets, _ = example()
    with pytest.raises(ValueError, match="same ground truth"):
        align_matches(out, targets, [(torch.arange(4), torch.tensor([0, 0, 1, 0]))], 2)


def test_padding_targets_are_excluded():
    out, targets, indices = example()
    targets[0]["valid"] = torch.tensor([True, False])
    aligned = align_matches(out, targets, indices, 2)
    assert len(aligned.boxes) == 1
    assert aligned.valid.all()


@pytest.mark.parametrize("progress,expected", [(0, 0), (4.99, 0), (5, 0), (7.5, 0.05), (10, 0.1), (20, 0.1)])
def test_warmup_and_ramp(progress, expected):
    assert lambda_at(progress, SGCConfig(enabled=True)) == pytest.approx(expected)


def test_area_uses_transformed_size():
    out, targets, indices = example()
    targets[0]["size"] = torch.tensor([100, 200])
    aligned = align_matches(out, targets, indices, 2)
    torch.testing.assert_close(aligned.areas, torch.tensor([200.0, 800.0]))


def test_missing_group_is_masked():
    out, targets, indices = example()
    indices = [(indices[0][0][:-1], indices[0][1][:-1])]
    aligned = align_matches(out, targets, indices, 2)
    assert aligned.valid.tolist() == [[True, False], [True, True]]


def test_zero_lambda_does_not_change_base_losses():
    out, targets, indices = example()
    result = SGCLoss(SGCConfig(enabled=True, lambda_max=0), 2)(out, targets, indices, torch.tensor(4.0))
    assert result == {}  # No extra computation/RNG or key on the B0-equivalent path.


def test_g0_unit_weight_matches_supervision():
    out, targets, indices = example()
    cfg = SGCConfig(supervised_scale=True, small_weight=1)
    result = SGCLoss(cfg, 2)(out, targets, indices, torch.tensor(4.0))
    torch.testing.assert_close(result["loss_bbox"], torch.tensor(0.01))
    assert set(result) == {"loss_bbox", "loss_giou"}


def test_scale_changes_relative_object_gradient():
    out, targets, indices = example()
    targets[0]["size"] = torch.tensor([100, 100])
    cfg = SGCConfig(
        enabled=True, scale_weighting=True, small_area=200, lambda_max=1, warmup_epochs=0, ramp_epochs=0
    )
    loss = SGCLoss(cfg, 2)(out, targets, indices, torch.tensor(4.0))["loss_sgc"]
    loss.backward()
    torch.testing.assert_close(out["pred_boxes"].grad[0, 0, 0], torch.tensor(-1 / 3))
    torch.testing.assert_close(out["pred_boxes"].grad[0, 1, 0], torch.tensor(-1 / 6))


def test_invalid_infinite_pairs_are_masked_without_nan():
    out, targets, indices = example()
    with torch.no_grad():
        out["pred_boxes"][0, 0] = float("inf")
        out["pred_boxes"][0, 3] = float("nan")
    cfg = SGCConfig(enabled=True, lambda_max=1, warmup_epochs=0, ramp_epochs=0)
    loss = SGCLoss(cfg, 2)(out, targets, indices, torch.tensor(4.0))["loss_sgc"]
    assert torch.isfinite(loss)
    loss.backward()
    assert torch.isfinite(out["pred_boxes"].grad).all()

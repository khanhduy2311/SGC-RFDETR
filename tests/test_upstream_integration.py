"""Exercise the actual patched RF-DETR criterion, including both forward branches."""

import pytest
import torch

from sgc_rfdetr.config import SGCConfig
from sgc_rfdetr.loss import SGCLoss


@pytest.mark.integration
@pytest.mark.parametrize("batched", [True, False])
def test_real_criterion_reuses_matching_and_preserves_baseline(monkeypatch, batched):
    from rfdetr.config import RFDETRSmallConfig, TrainConfig
    from rfdetr.models.lwdetr import build_criterion_from_config

    model_cfg = RFDETRSmallConfig(num_classes=10, group_detr=2, num_queries=3, num_select=3)
    train_cfg = TrainConfig(dataset_dir=".", output_dir=".")
    criterion, _ = build_criterion_from_config(model_cfg, train_cfg)
    criterion.train()
    # The production gate enables batching only with CUDA compilation. Force the
    # branch on CPU to exercise its real eager tensor kernels without compiling.
    monkeypatch.setattr(criterion, "_can_batch_detection_losses", lambda *args: batched)
    batched_calls = []
    original_batched = criterion._get_batched_detection_losses

    def observed_batched(*args):
        batched_calls.append(1)
        return original_batched(*args)

    monkeypatch.setattr(criterion, "_get_batched_detection_losses", observed_batched)
    torch.manual_seed(42)
    boxes = torch.tensor(
        [
            [
                [0.2, 0.2, 0.1, 0.1],
                [0.7, 0.7, 0.2, 0.2],
                [0.5, 0.5, 0.1, 0.1],
                [0.21, 0.2, 0.1, 0.1],
                [0.69, 0.7, 0.2, 0.2],
                [0.4, 0.4, 0.1, 0.1],
            ]
        ],
        requires_grad=True,
    )
    outputs = {"pred_boxes": boxes, "pred_logits": torch.randn(1, 6, 11, requires_grad=True)}
    outputs["aux_outputs"] = [{"pred_boxes": boxes + 0.002, "pred_logits": outputs["pred_logits"] + 0.1}]
    outputs["enc_outputs"] = {
        "pred_boxes": boxes + 0.004,
        "pred_logits": outputs["pred_logits"] - 0.1,
    }
    targets = [
        {
            "boxes": torch.tensor([[0.2, 0.2, 0.1, 0.1], [0.7, 0.7, 0.2, 0.2]]),
            "labels": torch.tensor([0, 1]),
            "size": torch.tensor([512, 512]),
        }
    ]
    base = criterion(outputs, targets)
    base_grad = torch.autograd.grad(
        sum(v * criterion.weight_dict[k] for k, v in base.items() if k in criterion.weight_dict),
        boxes,
        retain_graph=True,
    )[0]
    criterion.research_extension = SGCLoss(SGCConfig(enabled=True, lambda_max=0), 2)
    inactive = criterion(outputs, targets)
    assert inactive.keys() == base.keys()
    for key in base:
        torch.testing.assert_close(inactive[key], base[key], rtol=0, atol=0)
    inactive_grad = torch.autograd.grad(
        sum(v * criterion.weight_dict[k] for k, v in inactive.items() if k in criterion.weight_dict),
        boxes,
        retain_graph=True,
    )[0]
    torch.testing.assert_close(inactive_grad, base_grad, rtol=0, atol=0)
    calls = []
    # A forward hook makes the pinned criterion use the per-layer matching path.
    handle = criterion.matcher.register_forward_hook(lambda *args: calls.append(1))
    criterion.research_extension = SGCLoss(SGCConfig(enabled=True, warmup_epochs=0, ramp_epochs=0), 2)
    active = criterion(outputs, targets)
    handle.remove()
    assert len(calls) == 3  # Final, auxiliary and encoder; SGC adds no matching pass.
    assert active["loss_sgc"] > 0
    assert "loss_bbox_0" in base and "loss_bbox_enc" in base
    for key in base:
        torch.testing.assert_close(active[key], base[key])
    assert len(batched_calls) == (3 if batched else 0)
    criterion.research_extension = SGCLoss(SGCConfig(supervised_scale=True, small_area=3000), 2)
    scaled = criterion(outputs, targets)
    for key in base:
        if key not in {"loss_bbox", "loss_giou"}:
            torch.testing.assert_close(scaled[key], base[key])
    criterion.eval()
    inference_outputs = {key: outputs[key][:, :3] for key in ("pred_boxes", "pred_logits")}
    assert "loss_sgc" not in criterion(inference_outputs, targets)

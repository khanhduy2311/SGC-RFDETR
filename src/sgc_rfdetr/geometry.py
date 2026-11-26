"""Box geometry with explicit coordinate conventions and float32 reductions."""

import torch
from torch import Tensor


def cxcywh_to_xyxy(boxes: Tensor) -> Tensor:
    """Convert normalized or pixel center-format boxes without changing units."""
    center, size = boxes[..., :2], boxes[..., 2:]
    return torch.cat((center - size / 2, center + size / 2), dim=-1)


def aligned_iou(a: Tensor, b: Tensor, eps: float = 1e-8, generalized: bool = False) -> Tensor:
    """Compute corresponding-box IoU/GIoU with broadcastable xyxy tensors."""
    a, b = a.float(), b.float()
    intersect = (
        (torch.minimum(a[..., 2:], b[..., 2:]) - torch.maximum(a[..., :2], b[..., :2])).clamp(min=0).prod(-1)
    )
    area_a = (a[..., 2:] - a[..., :2]).clamp(min=0).prod(-1)
    area_b = (b[..., 2:] - b[..., :2]).clamp(min=0).prod(-1)
    union = area_a + area_b - intersect
    iou = intersect / union.clamp(min=eps)
    if not generalized:
        return iou
    enclosing = (
        (torch.maximum(a[..., 2:], b[..., 2:]) - torch.minimum(a[..., :2], b[..., :2])).clamp(min=0).prod(-1)
    )
    return iou - (enclosing - union) / enclosing.clamp(min=eps)


def pairwise_iou(a: Tensor, b: Tensor) -> Tensor:
    """Pairwise IoU of two sets of xyxy boxes."""
    return aligned_iou(a[:, None, :], b[None, :, :])

"""GT-indexed cross-group consensus. Only final decoder predictions are used."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn

from sgc_rfdetr.config import SGCConfig
from sgc_rfdetr.geometry import aligned_iou, cxcywh_to_xyxy


@dataclass
class AlignedMatches:
    """Ragged image/object axis packed into M objects and padded across G groups."""

    boxes: Tensor  # [M, G, 4], normalized cxcywh, retains gradient
    probabilities: Tensor  # [M, G], sigmoid probability of the GT class
    valid: Tensor  # [M, G], matching exists and the box is usable
    gt_boxes: Tensor  # [M, 4], normalized cxcywh after augmentation
    areas: Tensor  # [M], pixels squared after augmentation
    labels: Tensor  # [M], internal contiguous class labels
    image_indices: Tensor  # [M], batch indices, not dataset image IDs
    gt_indices: Tensor  # [M], actual indices in each target dictionary
    source_indices: Tensor  # [M, G], global query index, -1 for a missing match


def align_matches(
    outputs: dict[str, Tensor],
    targets: list[dict[str, Tensor]],
    indices: list[tuple[Tensor, Tensor]],
    groups: int,
) -> AlignedMatches:
    """Use Hungarian source indices with group offsets; never assume query correspondence.

    Missing matches, padded targets and invalid numerical pairs are masked. Duplicate
    (image, GT, group) mappings indicate a programming error and are rejected.
    """
    boxes = outputs["pred_boxes"].float()
    logits = outputs["pred_logits"].float()
    batch, total_queries, _ = boxes.shape
    if groups < 1 or total_queries % groups:
        raise ValueError("Query count must be divisible by the number of groups")
    if len(targets) != batch or len(indices) != batch or logits.shape[:2] != boxes.shape[:2]:
        raise ValueError("Prediction, target and matching batch dimensions differ")
    queries_per_group = total_queries // groups
    device = boxes.device
    packed_boxes, packed_probs, packed_valid = [], [], []
    gt_boxes, areas, labels, image_ids, gt_ids, source_ids = [], [], [], [], [], []
    for image_index, (target, (source, destination)) in enumerate(zip(targets, indices)):
        source, destination = source.to(device).long(), destination.to(device).long()
        tb = target["boxes"].to(device).float()
        tl = target["labels"].to(device).long()
        if len(source) != len(destination):
            raise ValueError("Matcher source and target lengths differ")
        if source.numel() and (
            source.min() < 0
            or source.max() >= total_queries
            or destination.min() < 0
            or destination.max() >= len(tb)
        ):
            raise ValueError("Matcher index is out of bounds")
        target_valid = target.get("valid", torch.ones(len(tb), dtype=torch.bool, device=device)).to(device)
        target_valid = target_valid & torch.isfinite(tb).all(-1) & (tb[:, 2:] > 0).all(-1)
        selected = torch.where(target_valid)[0]
        count = len(selected)
        remap = torch.full((len(tb),), -1, device=device, dtype=torch.long)
        remap[selected] = torch.arange(count, device=device)
        keep = target_valid[destination]
        source, destination = source[keep], destination[keep]
        group = source // queries_per_group
        obj = remap[destination]
        keys = obj * groups + group
        if keys.unique().numel() != keys.numel():
            raise ValueError("Two predictions matched to the same ground truth in one group")
        if source.unique().numel() != source.numel():
            raise ValueError("A source query was matched more than once")
        label = tl[destination]
        if label.numel() and (label.min() < 0 or label.max() >= logits.shape[-1]):
            raise ValueError("Ground-truth class outside classifier label space")
        prediction = boxes[image_index, source]
        probability = logits[image_index, source, label].sigmoid()
        valid = torch.isfinite(prediction).all(-1) & (prediction[:, 2:] > 0).all(-1)
        valid &= torch.isfinite(probability)
        # Assignment into a new tensor keeps the selected source's autograd connection.
        b = boxes.new_zeros((count, groups, 4))
        p = boxes.new_zeros((count, groups))
        mask = torch.zeros((count, groups), device=device, dtype=torch.bool)
        source_grid = torch.full((count, groups), -1, device=device, dtype=torch.long)
        b[obj, group] = torch.where(valid[:, None], prediction, torch.zeros_like(prediction))
        p[obj, group] = torch.where(valid, probability, torch.zeros_like(probability))
        mask[obj, group] = valid
        source_grid[obj, group] = source
        if "size" not in target:
            raise ValueError("Targets must contain transformed [height,width] in 'size'")
        size = target["size"].to(device).float()
        if size.numel() != 2 or (size <= 0).any():
            raise ValueError("Invalid transformed target size")
        packed_boxes.append(b)
        packed_probs.append(p)
        packed_valid.append(mask)
        gt_boxes.append(tb[selected])
        areas.append(tb[selected, 2:].prod(-1) * size.prod())
        labels.append(tl[selected])
        image_ids.append(torch.full((count,), image_index, device=device, dtype=torch.long))
        gt_ids.append(selected)
        source_ids.append(source_grid)
    if batch == 0:
        raise ValueError("An empty image batch is not supported")
    return AlignedMatches(
        *(
            torch.cat(items)
            for items in (
                packed_boxes,
                packed_probs,
                packed_valid,
                gt_boxes,
                areas,
                labels,
                image_ids,
                gt_ids,
                source_ids,
            )
        )
    )


def lambda_at(epoch_progress: float, config: SGCConfig) -> float:
    """Continuous epoch schedule: zero through warm-up, then a linear ramp."""
    if not config.enabled or epoch_progress < config.warmup_epochs:
        return 0.0
    if config.ramp_epochs == 0:
        return config.lambda_max
    return config.lambda_max * min(
        1.0, max(0.0, (epoch_progress - config.warmup_epochs) / config.ramp_epochs)
    )


def quality_weights(aligned: AlignedMatches, config: SGCConfig) -> tuple[Tensor, Tensor]:
    """Return detached soft/gated quality and its corresponding-box IoU."""
    iou = aligned_iou(cxcywh_to_xyxy(aligned.boxes), cxcywh_to_xyxy(aligned.gt_boxes[:, None]))
    if config.reliability:
        rho = (aligned.probabilities.detach() * iou.detach()).clamp(0, 1)
        rho = rho * (rho >= config.quality_threshold)
    else:
        rho = torch.ones_like(iou)
    return (rho * aligned.valid).detach(), iou


class SGCLoss(nn.Module):
    """Training-only extension attached to the patched upstream criterion.

    The returned loss_sgc already contains lambda(t); its criterion weight is 1.
    G0 replaces only final-layer bbox/GIoU terms and never touches auxiliary losses.
    """

    def __init__(self, config: SGCConfig, groups: int) -> None:
        super().__init__()
        self.config = config
        self.groups = groups
        self.epoch_progress = 0.0
        self.last_metrics: dict[str, float] = {}
        self.last_consensus = torch.empty(0, 4)

    def forward(
        self,
        outputs: dict[str, Tensor],
        targets: list[dict[str, Tensor]],
        indices: list[tuple[Tensor, Tensor]],
        num_boxes: Tensor | float,
    ) -> dict[str, Tensor]:
        """Compute SGC or G0 using the upstream final-layer matching exactly once."""
        cfg = self.config
        coefficient = lambda_at(self.epoch_progress, cfg)
        self.last_metrics = {"lambda": coefficient}
        if not cfg.supervised_scale and coefficient == 0:
            return {}
        aligned = align_matches(outputs, targets, indices, self.groups)
        scale = torch.where(aligned.areas < cfg.small_area, cfg.small_weight, 1.0)
        # nan_to_num protects the zero path; invalid matched predictions are masked in align_matches.
        zero = torch.nan_to_num(outputs["pred_boxes"].float(), nan=0.0, posinf=0.0, neginf=0.0).sum() * 0.0
        if cfg.supervised_scale:
            if not aligned.valid.any():
                return {"loss_bbox": zero, "loss_giou": zero}
            weights = scale[:, None] * aligned.valid
            normalizer = torch.as_tensor(num_boxes, device=weights.device, dtype=torch.float32)
            normalizer = normalizer * weights.sum() / aligned.valid.sum().clamp(min=1)
            l1 = (aligned.boxes - aligned.gt_boxes[:, None]).abs().sum(-1)
            giou = aligned_iou(
                cxcywh_to_xyxy(aligned.boxes), cxcywh_to_xyxy(aligned.gt_boxes[:, None]), generalized=True
            )
            return {
                "loss_bbox": (l1 * weights).sum() / normalizer.clamp(min=cfg.eps),
                "loss_giou": ((1 - giou) * weights).sum() / normalizer.clamp(min=cfg.eps),
            }
        rho, iou = quality_weights(aligned, cfg)
        eligible = (rho > 0).sum(-1) >= cfg.min_groups
        rho = rho * eligible[:, None]
        consensus = (
            (aligned.boxes.detach() * rho[..., None]).sum(1) / rho.sum(1).clamp(min=cfg.eps)[:, None]
        ).detach()
        self.last_consensus = consensus
        if not cfg.scale_weighting:
            scale = torch.ones_like(scale)
        weights = scale[:, None] * rho
        residual = (aligned.boxes - consensus[:, None]).abs().sum(-1)
        denominator = weights.sum()
        raw_loss = (residual * weights).sum() / denominator.clamp(min=cfg.eps) + zero
        small = aligned.areas < cfg.small_area
        self.last_metrics.update(
            {
                "raw_loss": float(raw_loss.detach()),
                "weighted_loss": float(raw_loss.detach()) * coefficient,
                "objects": len(aligned.boxes),
                "matched_pairs": int(aligned.valid.sum()),
                "eligible_objects": int(eligible.sum()),
                "eligible_pairs": int((rho > 0).sum()),
                "small_objects": int(small.sum()),
                "eligible_small": int((small & eligible).sum()),
                "weight_denominator": float(denominator),
                "mean_matched_iou": float(iou[aligned.valid].mean().detach()) if aligned.valid.any() else 0.0,
            }
        )
        return {"loss_sgc": coefficient * raw_loss}

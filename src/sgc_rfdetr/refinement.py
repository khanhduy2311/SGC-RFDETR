"""Exploratory follow-up, version 1. Original SGC and frozen study stay unchanged."""

import torch
from torch.nn import functional as F

from sgc_rfdetr.geometry import aligned_iou, cxcywh_to_xyxy
from sgc_rfdetr.loss import SGCLoss, align_matches, lambda_at, quality_weights


class RelativeConsensusLoss(SGCLoss):
    """Detached consensus; object-relative SmoothL1 and GT-quality improvement gate.

    GT is used during training only. A teacher must have at least two reliable
    donors, and must beat the student's GT IoU by 0.02 before supervising it.
    Normalization uses GT dimensions, floored at one transformed input pixel.
    This is an exploratory hypothesis, not a claimed improvement.
    """

    def forward(self, outputs, targets, indices, num_boxes):
        cfg = self.config
        coefficient = lambda_at(self.epoch_progress, cfg)
        self.last_metrics = {"lambda": coefficient}
        if coefficient == 0:
            return {}
        a = align_matches(outputs, targets, indices, self.groups)
        rho, iou = quality_weights(a, cfg)
        eligible = (rho > 0).sum(-1) >= cfg.min_groups
        consensus = ((a.boxes.detach() * rho[..., None]).sum(1)
                     / rho.sum(1).clamp(min=cfg.eps)[:, None]).detach()
        self.last_consensus = consensus
        teacher_iou = aligned_iou(cxcywh_to_xyxy(consensus), cxcywh_to_xyxy(a.gt_boxes)).detach()
        gate = (a.valid & eligible[:, None] & (iou.detach() > 0.1)
                & (teacher_iou[:, None] > iou.detach() + 0.02))
        scale = torch.where(a.areas < cfg.small_area, cfg.small_weight, 1.0)
        if not cfg.scale_weighting:
            scale = torch.ones_like(scale)
        weights = gate * scale[:, None] * teacher_iou[:, None]
        sizes = torch.stack([t["size"].to(a.boxes.device) for t in targets]).float()
        wh_pixels = sizes[a.image_indices][:, [1, 0]]
        wh = torch.maximum(a.gt_boxes[:, 2:], 1.0 / wh_pixels)
        denominator = torch.cat([wh, wh], -1).detach()
        residual = (a.boxes - consensus[:, None]) / denominator[:, None]
        distance = F.smooth_l1_loss(residual, torch.zeros_like(residual), beta=0.1,
                                    reduction="none").sum(-1)
        zero = torch.nan_to_num(outputs["pred_boxes"].float(), nan=0, posinf=0, neginf=0).sum() * 0
        raw = (distance * weights).sum() / weights.sum().clamp(min=cfg.eps) + zero
        self.last_metrics.update(raw_loss=float(raw.detach()), weighted_loss=float(raw.detach()) * coefficient,
                                 objects=len(a.boxes), eligible_pairs=int(gate.sum()),
                                 eligible_objects=int(gate.any(-1).sum()),
                                 weight_denominator=float(weights.sum()),
                                 mean_teacher_iou=float(teacher_iou[eligible].mean()) if eligible.any() else 0.0)
        return {"loss_sgc": coefficient * raw}


def tile_windows(width, height, tile, overlap=0.2):
    """Deterministic complete coverage, with no duplicate edge crops."""
    if min(width, height, tile) <= 0 or not 0 <= overlap < 1:
        raise ValueError("Invalid image/tile dimensions or overlap")
    def positions(length):
        stop = max(0, length - tile)
        result = list(range(0, stop + 1, max(1, int(tile * (1 - overlap)))))
        if result[-1] != stop:
            result.append(stop)
        return result
    return [(x, y, min(width, x + tile), min(height, y + tile))
            for y in positions(height) for x in positions(width)]


def merge_tiles(records, image_id, width, height, iou_threshold=0.5, max_predictions=300):
    """CPU class-wise NMS; boxes already mapped into original image coordinates."""
    from torchvision.ops import batched_nms
    clean = []
    for record in records:
        x, y, w, h = record["bbox"]
        x1, y1 = max(0, x), max(0, y)
        x2, y2 = min(width, x + w), min(height, y + h)
        if x2 > x1 and y2 > y1:
            clean.append((record, [x1, y1, x2, y2]))
    if not clean:
        return []
    boxes = torch.tensor([b for _, b in clean], dtype=torch.float32)
    scores = torch.tensor([r["score"] for r, _ in clean])
    labels = torch.tensor([r["category_id"] for r, _ in clean])
    keep = batched_nms(boxes, scores, labels, iou_threshold)[:max_predictions]
    return [{"image_id": image_id, "category_id": clean[k][0]["category_id"],
             "score": clean[k][0]["score"],
             "bbox": [clean[k][1][0], clean[k][1][1],
                      clean[k][1][2] - clean[k][1][0], clean[k][1][3] - clean[k][1][1]]}
            for k in keep.tolist()]

# SPDX-License-Identifier: Apache-2.0

"""A class-agnostic instance head for DINOv3 patch grids."""

from pathlib import Path

import torch
import torch.nn.functional as F  # noqa: N812
from safetensors import safe_open
from safetensors.torch import load_model
from torch import Tensor, nn
from torchvision.ops import generalized_box_iou

from lerobot.utils.import_utils import require_package

FruitBatch = tuple[Tensor, list[dict[str, Tensor]]]
MASK_UPSAMPLE = 4


class FruitInstanceHead(nn.Module):
    """Learned object queries with foreground, box, and per-query mask predictions."""

    def __init__(
        self,
        in_channels: int,
        num_queries: int,
        *,
        dense_masks: bool = False,
        width: int = 128,
        layers: int = 2,
    ) -> None:
        super().__init__()
        if width <= 0 or width % 4 or layers < 1:
            raise ValueError("Head width must be a positive multiple of four and layers must be positive.")
        self.project = nn.Conv2d(in_channels, width, 1)
        self.position = nn.Linear(2, width)
        self.queries = nn.Embedding(num_queries, width)
        layer = nn.TransformerDecoderLayer(
            width, nhead=4, dim_feedforward=4 * width, dropout=0.0, batch_first=True, norm_first=True
        )
        self.decoder = nn.TransformerDecoder(layer, num_layers=layers, norm=nn.LayerNorm(width))
        self.objectness = nn.Linear(width, 1)
        nn.init.constant_(self.objectness.bias, -2)
        self.box = nn.Sequential(nn.Linear(width, width), nn.GELU(), nn.Linear(width, 4))
        self.mask_query = nn.Linear(width, 32)
        self.mask_features = nn.Sequential(
            nn.Conv2d(width, 64, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(64, 32, 1),
        )

        self.mask_detail = None
        if dense_masks:
            # Each patch can learn distinct features for its 4 x 4 mask pixels.
            with torch.random.fork_rng(devices=[]):
                detail = nn.Conv2d(width, 32 * MASK_UPSAMPLE**2, 1)
            nn.init.zeros_(detail.weight)
            nn.init.zeros_(detail.bias)
            self.mask_detail = nn.Sequential(detail, nn.PixelShuffle(MASK_UPSAMPLE))

    def forward(self, feature_map: Tensor) -> dict[str, Tensor]:
        features = self.project(feature_map)
        batch, _, height, width = features.shape
        y, x = torch.meshgrid(
            torch.linspace(0, 1, height, device=features.device, dtype=features.dtype),
            torch.linspace(0, 1, width, device=features.device, dtype=features.dtype),
            indexing="ij",
        )
        positions = self.position(torch.stack((x, y), dim=-1).flatten(0, 1))
        memory = features.flatten(2).transpose(1, 2) + positions
        queries = self.decoder(self.queries.weight.expand(batch, -1, -1), memory)
        corners = self.box(queries).sigmoid()
        first, second = corners.split(2, dim=-1)
        boxes = torch.cat((torch.minimum(first, second), torch.maximum(first, second)), dim=-1)
        pixels = F.interpolate(
            self.mask_features(features), scale_factor=MASK_UPSAMPLE, mode="bilinear", align_corners=False
        )
        if self.mask_detail is not None:
            pixels = pixels + self.mask_detail(features)
        masks = torch.einsum("bqc,bchw->bqhw", self.mask_query(queries), pixels)
        return {"logits": self.objectness(queries).squeeze(-1), "boxes": boxes, "masks": masks}


def fruit_instance_loss(
    predictions: dict[str, Tensor], targets: list[dict[str, Tensor]]
) -> tuple[Tensor, dict[str, float]]:
    """Match each polygon to one query, then train objectness, boxes and masks."""
    require_package("scipy", extra="scipy-dep")
    from scipy.optimize import linear_sum_assignment

    obj, boxes, masks = (predictions[key].float() for key in ("logits", "boxes", "masks"))
    if len(targets) != obj.shape[0]:
        raise ValueError("Fruit targets must contain one annotation dictionary per image.")
    foreground = torch.zeros_like(obj)
    box_loss = boxes.sum() * 0
    mask_loss = masks.sum() * 0
    matched_count = 0
    for image, target in enumerate(targets):
        target_boxes = target["boxes"].to(boxes)
        target_masks = target["masks"].to(masks).flatten(1)
        count = target_boxes.shape[0]
        if count == 0:
            continue
        if count > obj.shape[1]:
            raise ValueError(f"Cannot supervise {count} instances with {obj.shape[1]} queries.")
        mask_logits = masks[image].flatten(1)
        with torch.no_grad(), torch.autocast(device_type=obj.device.type, enabled=False):
            probability = mask_logits.sigmoid()
            # Pairwise Dice and BCE without materializing [queries, instances, pixels].
            intersection = probability @ target_masks.T
            dice = 1 - (2 * intersection + 1) / (probability.sum(1, keepdim=True) + target_masks.sum(1) + 1)
            bce = (
                F.softplus(mask_logits).mean(dim=1, keepdim=True)
                - (mask_logits @ target_masks.T) / mask_logits.shape[1]
            )
            box_cost = torch.cdist(boxes[image], target_boxes, p=1)
            giou = generalized_box_iou(boxes[image], target_boxes)
            cost = 5 * box_cost - 2 * giou + 2 * dice + bce - obj[image].sigmoid()[:, None]
            pred_ids, target_ids = linear_sum_assignment(cost.cpu().numpy())
            pred_ids = torch.as_tensor(pred_ids, device=obj.device)
            target_ids = torch.as_tensor(target_ids, device=obj.device)
        foreground[image, pred_ids] = 1
        box_loss = (
            box_loss
            + 5 * F.l1_loss(boxes[image, pred_ids], target_boxes[target_ids], reduction="sum")
            + 2 * (1 - generalized_box_iou(boxes[image, pred_ids], target_boxes[target_ids]).diagonal()).sum()
        )
        selected, truth = mask_logits[pred_ids], target_masks[target_ids]
        p = selected.sigmoid()
        dice_loss = 1 - (2 * (p * truth).sum(1) + 1) / (p.sum(1) + truth.sum(1) + 1)
        mask_loss = (
            mask_loss
            + 2 * dice_loss.sum()
            + F.binary_cross_entropy_with_logits(selected, truth, reduction="sum") / selected.shape[1]
        )
        matched_count += count

    # Keep the many unmatched slots from dominating the foreground term.
    obj_loss = F.binary_cross_entropy_with_logits(obj, foreground, reduction="none")
    positives = obj_loss[foreground.bool()].sum() / max(matched_count, 1)
    negatives = obj_loss[~foreground.bool()].sum() / max(obj.numel() - matched_count, 1)
    obj_loss = positives + negatives
    box_loss = box_loss / max(matched_count, 1)
    mask_loss = mask_loss / max(matched_count, 1)
    loss = obj_loss + box_loss + mask_loss
    return loss, {
        "fruit_loss": loss.detach().item(),
        "fruit_objectness": obj_loss.detach().item(),
        "fruit_box": box_loss.detach().item(),
        "fruit_mask": mask_loss.detach().item(),
    }


def load_fruit_backbone(backbone: nn.Module, checkpoint: Path, model_name: str) -> None:
    """Strictly import a backbone exported by fruit segmentation pretraining."""
    with safe_open(checkpoint, framework="pt", device="cpu") as weights:
        name = (weights.metadata() or {}).get("vision_backbone")
    if name != model_name:
        raise ValueError(f"{checkpoint} names backbone {name!r}, expected {model_name!r}.")
    load_model(backbone, checkpoint, strict=True)

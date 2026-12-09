"""Supervise horizontal and vertical extent of Hungarian-matched instance masks."""

import torch
import torch.nn.functional as F  # noqa: N812
from training.mask_classification_loss import MaskClassificationLoss


def projection_dice(logits, targets):
    probabilities = logits.float().sigmoid()
    losses = []
    for dim in (-1, -2):
        predicted = probabilities.amax(dim)
        truth = targets.amax(dim).float()[:, None]
        # Preserve thin instances when projecting native masks onto the logit grid.
        truth = F.adaptive_max_pool1d(truth, predicted.shape[-1]).squeeze(1)
        overlap = (truth * predicted).sum(-1)
        losses.append(1 - (2 * overlap + 1) / (truth.sum(-1) + predicted.sum(-1) + 1))
    return (losses[0] + losses[1]) / 2


class ProjectionLoss(MaskClassificationLoss):
    def loss_masks(self, masks_queries_logits, mask_labels, indices):
        losses = super().loss_masks(masks_queries_logits, mask_labels, indices)
        projections = [
            projection_dice(masks_queries_logits[i, pred], mask_labels[i][truth])
            for i, (pred, truth) in enumerate(indices)
            if len(pred)
        ]
        if projections:
            # Upstream multiplies mask-named terms by mask_coefficient.
            losses["loss_mask_projection"] = torch.cat(projections).mean() / self.mask_coefficient
        return losses

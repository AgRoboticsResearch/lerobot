#!/usr/bin/env python

# Copyright 2026 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Shared DINOv3 vision backbone wrapper for visuomotor policies."""

from contextlib import nullcontext

import torch
import torch.nn.functional as F  # noqa: N812
from torch import Tensor, nn

from lerobot.utils.import_utils import require_package


class DinoV3Backbone(nn.Module):
    """Wrap a timm DINOv3 ViT to expose spatial patch feature maps and CLS tokens.

    Args:
        model_name: timm model name (e.g. ``"vit_small_patch16_dinov3"``).
        pretrained: Whether to load pretrained weights from timm / Hugging Face Hub.
        image_size: Target ``(height, width)`` fed into the ViT; both dimensions must be
            positive and divisible by the ViT patch size.
        freeze: If True, freeze all backbone weights and keep the ViT in eval mode.
        crop_ratio: Random crop ratio in ``(0, 1]`` applied during training before resizing
            to ``image_size``. ``1.0`` disables random cropping.
    """

    def __init__(
        self,
        model_name: str,
        pretrained: bool,
        image_size: tuple[int, int],
        freeze: bool = False,
        crop_ratio: float = 1.0,
    ) -> None:
        super().__init__()
        require_package("timm", extra="dinov3")
        import timm

        if not (0.0 < crop_ratio <= 1.0):
            raise ValueError(f"crop_ratio must be in (0, 1], got {crop_ratio}.")

        self.model = timm.create_model(
            model_name,
            pretrained=pretrained,
            num_classes=0,
            global_pool="",
        )
        self.out_channels = int(self.model.num_features)
        patch_size = self.model.patch_embed.patch_size
        self.patch_size = int(patch_size[0] if isinstance(patch_size, (tuple, list)) else patch_size)
        self.num_prefix_tokens = int(self.model.num_prefix_tokens)

        if len(image_size) != 2:
            raise ValueError(f"image_size must be a (height, width) pair, got {image_size}.")
        height, width = int(image_size[0]), int(image_size[1])
        if height <= 0 or width <= 0:
            raise ValueError(f"image_size dimensions must be positive, got {(height, width)}.")
        if height % self.patch_size != 0 or width % self.patch_size != 0:
            raise ValueError(
                f"image_size {(height, width)} must be divisible by patch_size={self.patch_size}."
            )

        self.image_size = (height, width)
        self.grid_size = (height // self.patch_size, width // self.patch_size)
        self.freeze = freeze
        self.crop_ratio = float(crop_ratio)

        if self.freeze:
            self.model.requires_grad_(False)
            self.model.eval()

    def train(self, mode: bool = True):
        super().train(mode)
        if self.freeze:
            self.model.eval()
        return self

    def _prepare_images(self, img: Tensor) -> Tensor:
        _, _, height, width = img.shape
        if self.training and self.crop_ratio < 1.0:
            crop_h = max(1, min(height, round(height * self.crop_ratio)))
            crop_w = max(1, min(width, round(width * self.crop_ratio)))
            max_top = height - crop_h
            max_left = width - crop_w
            top = int(torch.randint(0, max_top + 1, (1,), device=img.device).item()) if max_top > 0 else 0
            left = int(torch.randint(0, max_left + 1, (1,), device=img.device).item()) if max_left > 0 else 0
            img = img[:, :, top : top + crop_h, left : left + crop_w]

        if img.shape[-2:] != self.image_size:
            img = F.interpolate(
                img,
                size=self.image_size,
                mode="bilinear",
                antialias=True,
                align_corners=False,
            )
        return img

    def forward(self, img: Tensor) -> dict[str, Tensor]:
        x = self._prepare_images(img)
        ctx = torch.no_grad() if self.freeze else nullcontext()
        with ctx:
            tokens = self.model.forward_features(x)

        patch_tokens = tokens[:, self.num_prefix_tokens :]
        h_patches, w_patches = self.grid_size
        expected_patches = h_patches * w_patches
        if patch_tokens.shape[1] != expected_patches:
            raise RuntimeError(
                f"Expected {expected_patches} patch tokens for image_size={self.image_size} "
                f"(patch_size={self.patch_size}), got {patch_tokens.shape[1]}."
            )

        feature_map = (
            patch_tokens.reshape(x.shape[0], h_patches, w_patches, self.out_channels)
            .permute(0, 3, 1, 2)
            .contiguous()
        )
        return {
            "feature_map": feature_map,
            "cls_token": tokens[:, 0],
        }

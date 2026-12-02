# Copyright 2026 The HuggingFace Inc. team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Single-task adaptation of the CoRP resampler and prefix DiT (arXiv:2610.08183)."""

from dataclasses import dataclass
from functools import partial

import torch
import torch.nn.functional as F  # noqa: N812
from torch import Tensor, nn

from lerobot.policies.act.modeling_act import ACTFlowTimeEmbedding, ACTSinusoidalPositionEmbedding2d
from lerobot.policies.dino_flow.modeling_dino_flow import DinoFlowBasePolicy
from lerobot.policies.dinov3_backbone import DinoV3Backbone
from lerobot.utils.constants import OBS_IMAGES, OBS_STATE

from .configuration_corp import CoRPConfig


class CoRPPolicy(DinoFlowBasePolicy):
    config_class = CoRPConfig
    name = "corp"

    def __init__(self, config: CoRPConfig, **kwargs):
        super().__init__(config, CoRPModel)


class ViewResampler(nn.Module):
    """Compress each camera independently using FiLM-modulated learned queries."""

    def __init__(self, config: CoRPConfig, patch_dim: int) -> None:
        super().__init__()
        width = config.dim_model
        num_views = len(config.image_features)
        self.patch_projection = nn.Linear(patch_dim, width)
        self.position = ACTSinusoidalPositionEmbedding2d(width // 2)
        self.queries = nn.Parameter(torch.randn(num_views, config.tokens_per_view, width) / width**0.5)
        self.view_embedding = nn.Parameter(torch.randn(num_views, 1, width) / width**0.5)
        self.film = nn.Sequential(
            nn.Linear(width, config.film_rank), nn.SiLU(), nn.Linear(config.film_rank, 2 * width)
        )
        self.attention = nn.MultiheadAttention(
            width, config.resampler_heads, config.dropout, batch_first=True
        )
        self.norm = nn.LayerNorm(width)

    def forward(self, feature_map: Tensor, view: int, task: Tensor) -> Tensor:
        patches = self.patch_projection(feature_map.flatten(2).transpose(1, 2))
        position = self.position(feature_map).flatten(2).transpose(1, 2).to(patches.dtype)
        patches = patches + position + self.view_embedding[view]
        scale, shift = self.film(task).unsqueeze(1).chunk(2, dim=-1)
        queries = self.queries[view] * (1 + scale) + shift
        tokens, _ = self.attention(queries, patches, patches, need_weights=False)
        return self.norm(tokens)


@dataclass(frozen=True)
class PrefixCache:
    key: Tensor
    value: Tensor
    modulation: Tensor


class PrefixDiTBlock(nn.Module):
    """Shared attention for the observation prefix and the noisy action chunk."""

    def __init__(self, config: CoRPConfig) -> None:
        super().__init__()
        width = config.dim_model
        self.num_heads = config.n_heads
        self.dropout = config.dropout
        self.attn_norm = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.out_proj = nn.Linear(width, width)
        self.mlp_norm = nn.LayerNorm(width)
        self.mlp = nn.Sequential(
            nn.Linear(width, config.dim_feedforward), nn.GELU(), nn.Linear(config.dim_feedforward, width)
        )
        self.adaln = nn.Sequential(
            nn.Linear(width, config.adaln_rank), nn.SiLU(), nn.Linear(config.adaln_rank, 4 * width)
        )

    def project_qkv(self, tokens: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        batch, length, width = tokens.shape
        projected = self.qkv(tokens).reshape(batch, length, 3, self.num_heads, width // self.num_heads)
        return projected.permute(2, 0, 3, 1, 4).unbind(dim=0)

    def attend(self, query: Tensor, key: Tensor, value: Tensor) -> Tensor:
        attended = F.scaled_dot_product_attention(
            query, key, value, dropout_p=self.dropout if self.training else 0.0
        )
        return self.out_proj(attended.transpose(1, 2).flatten(2))

    def encode_prefix(
        self, tokens: Tensor, task: Tensor, *, update_tokens: bool
    ) -> tuple[Tensor, PrefixCache]:
        query, key, value = self.project_qkv(self.attn_norm(tokens))
        if update_tokens:
            # Prefix queries attend only to the prefix and can be evaluated before sampling.
            tokens = tokens + self.attend(query, key, value)
            tokens = tokens + self.mlp(self.mlp_norm(tokens))
        return tokens, PrefixCache(key, value, self.adaln(task).unsqueeze(1))

    def forward(self, actions: Tensor, prefix: PrefixCache) -> Tensor:
        attn_scale, attn_shift, mlp_scale, mlp_shift = prefix.modulation.chunk(4, dim=-1)
        query, key, value = self.project_qkv(self.attn_norm(actions) * (1 + attn_scale) + attn_shift)
        actions = actions + self.attend(
            query, torch.cat((prefix.key, key), dim=2), torch.cat((prefix.value, value), dim=2)
        )
        return actions + self.mlp(self.mlp_norm(actions) * (1 + mlp_scale) + mlp_shift)


class CoRPModel(nn.Module):
    def __init__(self, config: CoRPConfig) -> None:
        super().__init__()
        width = config.dim_model
        self.backbone = DinoV3Backbone(
            model_name=config.vision_backbone,
            pretrained=config.vision_backbone_pretrained,
            image_size=tuple(config.image_size),
            freeze=config.freeze_vision_backbone,
            crop_ratio=config.image_crop_ratio,
        )
        self.resampler = ViewResampler(config, self.backbone.out_channels)
        self.task_token = nn.Parameter(torch.randn(1, width) / width**0.5)
        self.state_proj = None
        if config.robot_state_feature is not None:
            self.state_proj = nn.Linear(config.robot_state_feature.shape[0], width)

        action_dim = config.action_feature.shape[0]
        self.action_proj = nn.Linear(action_dim, width)
        self.action_position = nn.Parameter(torch.zeros(config.chunk_size, width))
        self.time_embed = nn.Sequential(
            ACTFlowTimeEmbedding(width, min_period=config.flow_min_period, max_period=config.flow_max_period),
            nn.Linear(width, 4 * width),
            nn.SiLU(),
            nn.Linear(4 * width, width),
        )
        self.blocks = nn.ModuleList(PrefixDiTBlock(config) for _ in range(config.n_dit_layers))
        self.out_norm = nn.LayerNorm(width)
        self.velocity = nn.Linear(width, action_dim)

    def encode_obs(self, batch: dict[str, Tensor]) -> tuple[Tensor, Tensor]:
        images = batch[OBS_IMAGES]
        task = self.task_token.expand(images[0].shape[0], -1)
        tokens = [
            self.resampler(self.backbone(image)["feature_map"], view, task)
            for view, image in enumerate(images)
        ]
        tokens.append(task.unsqueeze(1))
        if self.state_proj is not None:
            if OBS_STATE not in batch:
                raise ValueError(f"Expected state key {OBS_STATE!r} in batch.")
            tokens.append(self.state_proj(batch[OBS_STATE]).unsqueeze(1))
        return torch.cat(tokens, dim=1), task

    def prepare_denoiser(self, batch: dict[str, Tensor]):
        tokens, task = self.encode_obs(batch)
        prefix = []
        for index, block in enumerate(self.blocks):
            tokens, cache = block.encode_prefix(tokens, task, update_tokens=index < len(self.blocks) - 1)
            prefix.append(cache)
        return tokens, partial(self.denoise, prefix=prefix)

    def denoise(self, actions: Tensor, time: Tensor, prefix: list[PrefixCache]) -> Tensor:
        tokens = self.action_proj(actions) + self.action_position + self.time_embed(1.0 - time).unsqueeze(1)
        for block, cache in zip(self.blocks, prefix, strict=True):
            tokens = block(tokens, cache)
        return self.velocity(self.out_norm(tokens))

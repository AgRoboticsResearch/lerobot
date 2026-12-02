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

"""DINOv3-S + Flow-Matching DiT policy."""

from collections import deque
from functools import partial

import einops
import torch
import torch.nn.functional as F  # noqa: N812
from torch import Tensor, nn

from lerobot.policies.act.modeling_act import ACTFlowTimeEmbedding, ACTSinusoidalPositionEmbedding2d
from lerobot.policies.dinov3_backbone import DinoV3Backbone
from lerobot.policies.flow_matching import integrate_flow_matching, reduce_flow_matching_loss
from lerobot.policies.pretrained import PreTrainedPolicy
from lerobot.utils.constants import ACTION, OBS_IMAGES, OBS_STATE

from .configuration_dino_flow import DinoFlowBaseConfig, DinoFlowConfig


def _modulate(x: Tensor, shift: Tensor, scale: Tensor) -> Tensor:
    return x * (1.0 + scale) + shift


class DinoFlowBasePolicy(PreTrainedPolicy):
    """Shared flow-matching training and action queue for DINOv3 policies."""

    config_class = DinoFlowBaseConfig
    name = "dino_flow_base"

    def __init__(self, config: DinoFlowBaseConfig, model_class):
        super().__init__(config)
        config.validate_features()
        self.config = config
        self.model = model_class(config)
        self.reset()

    def get_optim_params(self) -> list[dict]:
        return [
            {
                "params": [
                    p
                    for n, p in self.named_parameters()
                    if not n.startswith("model.backbone") and p.requires_grad
                ]
            },
            {
                "params": [
                    p
                    for n, p in self.named_parameters()
                    if n.startswith("model.backbone") and p.requires_grad
                ],
                "lr": self.config.optimizer_lr_backbone,
            },
        ]

    def reset(self) -> None:
        self._action_queue: deque[Tensor] = deque([], maxlen=self.config.n_action_steps)

    @torch.no_grad()
    def select_action(self, batch: dict[str, Tensor]) -> Tensor:
        self.eval()
        if len(self._action_queue) == 0:
            actions = self.predict_action_chunk(batch)[:, : self.config.n_action_steps]
            self._action_queue.extend(actions.transpose(0, 1))
        return self._action_queue.popleft()

    @torch.no_grad()
    def predict_action_chunk(
        self,
        batch: dict[str, Tensor],
        noise: Tensor | None = None,
        num_steps: int | None = None,
    ) -> Tensor:
        self.eval()
        batch = dict(batch)
        batch[OBS_IMAGES] = [batch[key] for key in self.config.image_features]

        # Encode visual + proprioceptive observations once and reuse across all ODE steps.
        obs_tokens, denoise = self.model.prepare_denoiser(batch)
        batch_size = obs_tokens.shape[0]
        action_dim = self.config.action_feature.shape[0]
        expected_shape = (batch_size, self.config.chunk_size, action_dim)

        if noise is None:
            noise = torch.randn(expected_shape, device=obs_tokens.device, dtype=obs_tokens.dtype)
        elif tuple(noise.shape) != expected_shape:
            raise ValueError(f"Flow noise must have shape {expected_shape}, got {tuple(noise.shape)}.")

        steps = self.config.num_inference_steps if num_steps is None else num_steps
        return integrate_flow_matching(
            noise,
            steps,
            denoise,
            active_action_dim=action_dim,
            mask_padded_dims=False,
        )

    def forward(self, batch: dict[str, Tensor]) -> tuple[Tensor, dict]:
        batch = dict(batch)
        batch[OBS_IMAGES] = [batch[key] for key in self.config.image_features]

        actions = batch[ACTION]
        noise = torch.randn_like(actions)
        beta = torch.distributions.Beta(
            self.config.time_sampling_beta_alpha,
            self.config.time_sampling_beta_beta,
        )
        time = beta.sample((actions.shape[0],)).to(device=actions.device, dtype=actions.dtype)
        time = time * self.config.time_sampling_scale + self.config.time_sampling_offset
        time_expanded = time[:, None, None]
        noisy_actions = time_expanded * noise + (1.0 - time_expanded) * actions
        target_velocity = noise - actions

        _, denoise = self.model.prepare_denoiser(batch)
        predicted_velocity = denoise(noisy_actions, time)
        losses = F.mse_loss(predicted_velocity, target_velocity, reduction="none")
        loss, loss_per_dim = reduce_flow_matching_loss(losses, batch.get("action_is_pad"))
        return loss, {
            "flow_loss": loss.item(),
            "flow_loss_per_dim": loss_per_dim.detach().cpu().tolist(),
        }


class DinoFlowPolicy(DinoFlowBasePolicy):
    """DINOv3-S visuomotor policy with an AdaLN-Zero DiT flow-matching head."""

    config_class = DinoFlowConfig
    name = "dino_flow"

    def __init__(self, config: DinoFlowConfig, **kwargs):
        super().__init__(config, DinoFlowModel)


class DiTBlock(nn.Module):
    """AdaLN-Zero DiT block with action self-attention, observation cross-attention, and MLP."""

    def __init__(self, dim_model: int, n_heads: int, dim_feedforward: int, dropout: float) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim_model, elementwise_affine=False)
        self.norm2 = nn.LayerNorm(dim_model, elementwise_affine=False)
        self.norm3 = nn.LayerNorm(dim_model, elementwise_affine=False)

        self.self_attn = nn.MultiheadAttention(dim_model, n_heads, dropout=dropout, batch_first=True)
        self.cross_attn = nn.MultiheadAttention(dim_model, n_heads, dropout=dropout, batch_first=True)
        self.mlp = nn.Sequential(
            nn.Linear(dim_model, dim_feedforward),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, dim_model),
            nn.Dropout(dropout),
        )
        self.adaLN = nn.Sequential(
            nn.SiLU(),
            nn.Linear(dim_model, 9 * dim_model),
        )
        nn.init.zeros_(self.adaLN[1].weight)
        nn.init.zeros_(self.adaLN[1].bias)

    def forward(self, x: Tensor, memory: Tensor, cond: Tensor) -> Tensor:
        (
            shift1,
            scale1,
            gate1,
            shift2,
            scale2,
            gate2,
            shift3,
            scale3,
            gate3,
        ) = self.adaLN(cond).unsqueeze(1).chunk(9, dim=-1)

        h1 = _modulate(self.norm1(x), shift1, scale1)
        x = x + gate1 * self.self_attn(h1, h1, h1, need_weights=False)[0]

        h2 = _modulate(self.norm2(x), shift2, scale2)
        x = x + gate2 * self.cross_attn(h2, memory, memory, need_weights=False)[0]

        h3 = _modulate(self.norm3(x), shift3, scale3)
        x = x + gate3 * self.mlp(h3)
        return x


class DinoFlowModel(nn.Module):
    """Observation encoder (DINOv3-S + FiLM + Transformer) paired with a DiT flow denoiser."""

    def __init__(self, config: DinoFlowConfig) -> None:
        super().__init__()
        self.config = config
        dim_model = config.dim_model

        self.backbone = DinoV3Backbone(
            model_name=config.vision_backbone,
            pretrained=config.vision_backbone_pretrained,
            image_size=tuple(config.image_size),
            freeze=config.freeze_vision_backbone,
            crop_ratio=config.image_crop_ratio,
        )

        num_cams = len(config.image_features)
        self.cam_embed = nn.Embedding(num_cams, dim_model)
        self.img_proj = nn.Linear(self.backbone.out_channels, dim_model)
        self.img_pos_embed = ACTSinusoidalPositionEmbedding2d(dim_model // 2)
        if config.use_cls_token:
            self.cls_proj = nn.Linear(self.backbone.out_channels, dim_model)

        self.has_state = config.robot_state_feature is not None
        if self.has_state:
            state_dim = config.robot_state_feature.shape[0]
            self.state_proj = nn.Linear(state_dim, dim_model)
            self.state_type_embed = nn.Parameter(torch.zeros(1, 1, dim_model))
            nn.init.normal_(self.state_type_embed, std=0.02)
            if config.use_film:
                self.film_mlp = nn.Sequential(
                    nn.Linear(state_dim, dim_model),
                    nn.SiLU(),
                    nn.Linear(dim_model, 2 * dim_model),
                )
                nn.init.zeros_(self.film_mlp[2].weight)
                nn.init.zeros_(self.film_mlp[2].bias)

        if config.n_obs_encoder_layers > 0:
            encoder_layer = nn.TransformerEncoderLayer(
                d_model=dim_model,
                nhead=config.n_heads,
                dim_feedforward=config.dim_feedforward,
                dropout=config.dropout,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            self.obs_encoder = nn.TransformerEncoder(
                encoder_layer,
                num_layers=config.n_obs_encoder_layers,
                enable_nested_tensor=False,
            )
        else:
            self.obs_encoder = nn.Identity()
        self.obs_norm = nn.LayerNorm(dim_model)
        self.obs_cond_proj = nn.Linear(dim_model, dim_model)

        action_dim = config.action_feature.shape[0]
        self.action_in_proj = nn.Linear(action_dim, dim_model)
        self.action_pos_embed = nn.Embedding(config.chunk_size, dim_model)
        nn.init.normal_(self.action_pos_embed.weight, std=0.02)

        self.time_encoder = ACTFlowTimeEmbedding(
            dim_model,
            min_period=config.flow_min_period,
            max_period=config.flow_max_period,
        )
        self.time_mlp = nn.Sequential(
            nn.Linear(dim_model, dim_model),
            nn.SiLU(),
            nn.Linear(dim_model, dim_model),
        )

        self.dit_blocks = nn.ModuleList(
            [
                DiTBlock(dim_model, config.n_heads, config.dim_feedforward, config.dropout)
                for _ in range(config.n_dit_layers)
            ]
        )
        self.final_norm = nn.LayerNorm(dim_model, elementwise_affine=False)
        self.final_adaLN = nn.Sequential(
            nn.SiLU(),
            nn.Linear(dim_model, 2 * dim_model),
        )
        nn.init.zeros_(self.final_adaLN[1].weight)
        nn.init.zeros_(self.final_adaLN[1].bias)

        self.action_out_proj = nn.Linear(dim_model, action_dim)
        nn.init.zeros_(self.action_out_proj.weight)
        nn.init.zeros_(self.action_out_proj.bias)

    def encode_obs(self, batch: dict[str, Tensor]) -> tuple[Tensor, Tensor]:
        images = batch[OBS_IMAGES]
        batch_size = images[0].shape[0]
        state = batch.get(OBS_STATE) if self.has_state else None
        if self.has_state and state is None:
            raise ValueError(f"Expected state key {OBS_STATE!r} in batch.")

        gamma = beta = None
        if self.has_state and self.config.use_film:
            gamma, beta = self.film_mlp(state).chunk(2, dim=-1)
            gamma = gamma.unsqueeze(1)
            beta = beta.unsqueeze(1)

        tokens_list: list[Tensor] = []
        for cam_idx, img in enumerate(images):
            backbone_out = self.backbone(img)
            fmap = backbone_out["feature_map"]
            pos = self.img_pos_embed(fmap).to(dtype=fmap.dtype)
            pos = einops.rearrange(pos, "1 d h w -> 1 (h w) d")

            patch_tokens = einops.rearrange(fmap, "b c h w -> b (h w) c")
            tok = self.img_proj(patch_tokens)
            if gamma is not None and beta is not None:
                tok = tok * (1.0 + gamma) + beta
            cam_emb = self.cam_embed.weight[cam_idx].view(1, 1, -1)
            tokens_list.append(tok + pos + cam_emb)

            if self.config.use_cls_token:
                cls_tok = self.cls_proj(backbone_out["cls_token"]).unsqueeze(1) + cam_emb
                tokens_list.append(cls_tok)

        if self.has_state:
            state_tok = self.state_proj(state).unsqueeze(1) + self.state_type_embed
            tokens_list.append(state_tok)

        obs_tokens = torch.cat(tokens_list, dim=1)
        if obs_tokens.shape[0] != batch_size:
            raise RuntimeError("Batch size mismatch while assembling observation tokens.")

        memory = self.obs_norm(self.obs_encoder(obs_tokens))
        cond = self.obs_cond_proj(memory.mean(dim=1))
        return memory, cond

    def prepare_denoiser(self, batch: dict[str, Tensor]):
        memory, cond = self.encode_obs(batch)
        return memory, partial(self.denoise, memory=memory, cond=cond)

    def denoise(self, noisy_actions: Tensor, time: Tensor, memory: Tensor, cond: Tensor) -> Tensor:
        h = self.action_in_proj(noisy_actions) + self.action_pos_embed.weight.unsqueeze(0)
        c = self.time_mlp(self.time_encoder(time)) + cond

        for block in self.dit_blocks:
            h = block(h, memory, c)

        shift, scale = self.final_adaLN(c).unsqueeze(1).chunk(2, dim=-1)
        h = _modulate(self.final_norm(h), shift, scale)
        return self.action_out_proj(h)

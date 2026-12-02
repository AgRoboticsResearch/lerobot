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

from dataclasses import dataclass, field

from lerobot.configs import NormalizationMode, PreTrainedConfig
from lerobot.optim import AdamWConfig, CosineDecayWithWarmupSchedulerConfig


@dataclass
class DinoFlowBaseConfig(PreTrainedConfig):
    """Shared settings for DINOv3 flow-matching policies."""

    # Input / output structure.
    n_obs_steps: int = 1
    chunk_size: int = 30
    n_action_steps: int = 15

    # UMI-style relative end-effector training.
    use_umi_relative_ee: bool = False
    umi_rot6d_identity_norm: bool = False
    use_proprioception: bool = True
    umi_state_window: int = 2

    normalization_mapping: dict[str, NormalizationMode] = field(
        default_factory=lambda: {
            "VISUAL": NormalizationMode.MEAN_STD,
            "STATE": NormalizationMode.MIN_MAX,
            "ACTION": NormalizationMode.MIN_MAX,
        }
    )

    # Vision backbone (DINOv3 via timm).
    vision_backbone: str = "vit_small_patch16_dinov3"
    vision_backbone_pretrained: bool = True
    image_size: tuple[int, int] = (240, 320)
    image_crop_ratio: float = 1.0
    freeze_vision_backbone: bool = False

    # Observation encoder + Flow-Matching DiT architecture.
    dim_model: int = 512
    n_heads: int = 8
    dim_feedforward: int = 2048
    n_dit_layers: int = 6
    dropout: float = 0.1

    # Flow matching objective and ODE sampling.
    num_inference_steps: int = 10
    time_sampling_beta_alpha: float = 1.5
    time_sampling_beta_beta: float = 1.0
    time_sampling_scale: float = 0.999
    time_sampling_offset: float = 0.001
    flow_min_period: float = 4e-3
    flow_max_period: float = 4.0

    # Optimizer and scheduler presets.
    optimizer_lr: float = 1e-4
    optimizer_lr_backbone: float = 1e-5
    optimizer_betas: tuple[float, float] = (0.9, 0.95)
    optimizer_eps: float = 1e-8
    optimizer_weight_decay: float = 1e-4
    optimizer_grad_clip_norm: float = 10.0

    scheduler_warmup_steps: int = 1000
    scheduler_decay_steps: int = 100_000
    scheduler_decay_lr: float = 1e-6

    def __post_init__(self):
        super().__post_init__()

        if self.use_umi_relative_ee:
            if self.umi_state_window < 2:
                raise ValueError(
                    "`umi_state_window` must be >= 2 (the current pose is always included). "
                    f"Got {self.umi_state_window}."
                )
            self.normalization_mapping["STATE"] = NormalizationMode.MIN_MAX
            self.normalization_mapping["ACTION"] = NormalizationMode.MIN_MAX

        if not 0 < self.n_action_steps <= self.chunk_size:
            raise ValueError(
                f"Expected 0 < n_action_steps <= chunk_size, got {self.n_action_steps} and {self.chunk_size}."
            )
        if self.n_obs_steps != 1:
            raise ValueError(f"{type(self).__name__} requires n_obs_steps == 1, got {self.n_obs_steps}.")
        if self.dim_model <= 0 or self.n_heads <= 0 or self.dim_model % self.n_heads != 0:
            raise ValueError(
                f"dim_model ({self.dim_model}) and n_heads ({self.n_heads}) must be positive and "
                "dim_model must be divisible by n_heads."
            )
        if self.n_dit_layers <= 0:
            raise ValueError(f"Expected n_dit_layers > 0, got {self.n_dit_layers}.")
        if not (0.0 < self.image_crop_ratio <= 1.0):
            raise ValueError(f"image_crop_ratio must be in (0, 1], got {self.image_crop_ratio}.")
        if "dinov3" not in self.vision_backbone:
            raise ValueError(
                f"`vision_backbone` must be a DINOv3 model (containing 'dinov3'), got {self.vision_backbone!r}."
            )
        if self.num_inference_steps <= 0:
            raise ValueError(f"num_inference_steps must be positive, got {self.num_inference_steps}.")
        if self.time_sampling_beta_alpha <= 0 or self.time_sampling_beta_beta <= 0:
            raise ValueError("Flow time-sampling beta parameters must be positive.")
        if not 0 < self.time_sampling_scale <= 1:
            raise ValueError("`time_sampling_scale` must be in (0, 1].")
        if not 0 <= self.time_sampling_offset < 1:
            raise ValueError("`time_sampling_offset` must be in [0, 1).")
        if self.time_sampling_scale + self.time_sampling_offset > 1:
            raise ValueError("Flow time scale plus offset must not exceed 1.")
        if not 0 < self.flow_min_period < self.flow_max_period:
            raise ValueError("Flow periods must satisfy 0 < flow_min_period < flow_max_period.")

    def get_optimizer_preset(self) -> AdamWConfig:
        return AdamWConfig(
            lr=self.optimizer_lr,
            betas=self.optimizer_betas,
            eps=self.optimizer_eps,
            weight_decay=self.optimizer_weight_decay,
            grad_clip_norm=self.optimizer_grad_clip_norm,
        )

    def get_scheduler_preset(self) -> CosineDecayWithWarmupSchedulerConfig:
        return CosineDecayWithWarmupSchedulerConfig(
            num_warmup_steps=self.scheduler_warmup_steps,
            num_decay_steps=self.scheduler_decay_steps,
            peak_lr=self.optimizer_lr,
            decay_lr=self.scheduler_decay_lr,
        )

    def validate_features(self) -> None:
        if not self.image_features:
            raise ValueError("You must provide at least one image feature among the inputs.")

    @property
    def observation_delta_indices(self) -> None:
        return None

    @property
    def action_delta_indices(self) -> list[int]:
        if self.use_umi_relative_ee:
            return list(range(1 - self.umi_state_window, 0)) + list(range(self.chunk_size))
        return list(range(self.chunk_size))

    @property
    def reward_delta_indices(self) -> None:
        return None


@PreTrainedConfig.register_subclass("dino_flow")
@dataclass
class DinoFlowConfig(DinoFlowBaseConfig):
    """Configuration for DINOv3-S with a lightweight flow-matching DiT."""

    use_cls_token: bool = True
    n_obs_encoder_layers: int = 2
    use_film: bool = True

    def __post_init__(self):
        super().__post_init__()
        if self.n_obs_encoder_layers < 0:
            raise ValueError(f"Expected n_obs_encoder_layers >= 0, got {self.n_obs_encoder_layers}.")

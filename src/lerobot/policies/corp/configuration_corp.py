# Copyright 2026 The HuggingFace Inc. team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from dataclasses import dataclass

from lerobot.configs import PreTrainedConfig
from lerobot.policies.dino_flow.configuration_dino_flow import DinoFlowBaseConfig


@PreTrainedConfig.register_subclass("corp")
@dataclass
class CoRPConfig(DinoFlowBaseConfig):
    """Single-task CoRP with DINOv3 visual patches and a cached prefix DiT."""

    dim_model: int = 768
    n_heads: int = 12
    dim_feedforward: int = 3072
    n_dit_layers: int = 1
    dropout: float = 0.0

    tokens_per_view: int = 48
    resampler_heads: int = 8
    film_rank: int = 64
    adaln_rank: int = 64

    # CoRP samples clean-data time tau ~ Beta(1, 1.5); our shared flow uses t = 1 - tau.
    time_sampling_scale: float = 1.0
    time_sampling_offset: float = 0.0

    def __post_init__(self):
        super().__post_init__()
        if self.tokens_per_view <= 0 or self.film_rank <= 0 or self.adaln_rank <= 0:
            raise ValueError("tokens_per_view, film_rank, and adaln_rank must be positive.")
        if self.resampler_heads <= 0 or self.dim_model % self.resampler_heads:
            raise ValueError("dim_model must be divisible by a positive resampler_heads.")
        if self.dim_model % 4:
            raise ValueError("dim_model must be divisible by 4 for 2D positional encoding.")

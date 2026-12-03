#!/usr/bin/env python

# Copyright 2024 Tony Z. Zhao and The HuggingFace Inc. team. All rights reserved.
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
from lerobot.optim import AdamWConfig


@PreTrainedConfig.register_subclass("act")
@dataclass
class ACTConfig(PreTrainedConfig):
    """Configuration class for the Action Chunking Transformers policy.

    Defaults are configured for training on bimanual Aloha tasks like "insertion" or "transfer".

    The parameters you will most likely need to change are the ones which depend on the environment / sensors.
    Those are: `input_features` and `output_features`.

    Notes on the inputs and outputs:
        - Either:
            - At least one key starting with "observation.image is required as an input.
              AND/OR
            - The key "observation.environment_state" is required as input.
        - If there are multiple keys beginning with "observation.images." they are treated as multiple camera
          views. Right now we only support all images having the same shape.
        - May optionally work without an "observation.state" key for the proprioceptive robot state.
        - "action" is required as an output key.

    Args:
        n_obs_steps: Number of environment steps worth of observations to pass to the policy (takes the
            current step and additional steps going back).
        chunk_size: The size of the action prediction "chunks" in units of environment steps.
        n_action_steps: The number of action steps to run in the environment for one invocation of the policy.
            This should be no greater than the chunk size. For example, if the chunk size size 100, you may
            set this to 50. This would mean that the model predicts 100 steps worth of actions, runs 50 in the
            environment, and throws the other 50 out.
        input_features: A dictionary defining the PolicyFeature of the input data for the policy. The key represents
            the input data name, and the value is PolicyFeature, which consists of FeatureType and shape attributes.
        output_features: A dictionary defining the PolicyFeature of the output data for the policy. The key represents
            the output data name, and the value is PolicyFeature, which consists of FeatureType and shape attributes.
        normalization_mapping: A dictionary that maps from a str value of FeatureType (e.g., "STATE", "VISUAL") to
            a corresponding NormalizationMode (e.g., NormalizationMode.MIN_MAX)
        vision_backbone: Name of the torchvision resnet backbone to use for encoding images.
        pretrained_backbone_weights: Pretrained weights from torchvision to initialize the backbone.
            `None` means no pretrained weights.
        replace_final_stride_with_dilation: Whether to replace the ResNet's final 2x2 stride with a dilated
            convolution.
        pre_norm: Whether to use "pre-norm" in the transformer blocks.
        dim_model: The transformer blocks' main hidden dimension.
        n_heads: The number of heads to use in the transformer blocks' multi-head attention.
        dim_feedforward: The dimension to expand the transformer's hidden dimension to in the feed-forward
            layers.
        feedforward_activation: The activation to use in the transformer block's feed-forward layers.
        n_encoder_layers: The number of transformer layers to use for the transformer encoder.
        n_decoder_layers: The number of transformer layers to use for the transformer decoder.
        use_vae: Whether to use a variational objective during training. This introduces another transformer
            which is used as the VAE's encoder (not to be confused with the transformer encoder - see
            documentation in the policy class).
        latent_dim: The VAE's latent dimension.
        n_vae_encoder_layers: The number of transformer layers to use for the VAE's encoder.
        temporal_ensemble_coeff: Coefficient for the exponential weighting scheme to apply for temporal
            ensembling. Defaults to None which means temporal ensembling is not used. `n_action_steps` must be
            1 when using this feature, as inference needs to happen at every step to form an ensemble. For
            more information on how ensembling works, please see `ACTTemporalEnsembler`.
        dropout: Dropout to use in the transformer layers (see code for details).
        kl_weight: The weight to use for the KL-divergence component of the loss if the variational objective
            is enabled. Loss is then calculated as: `reconstruction_loss + kl_weight * kld_loss`.
    """

    # Input / output structure.
    n_obs_steps: int = 1
    chunk_size: int = 100
    n_action_steps: int = 100

    # UMI-style relative end-effector training. The raw dataset action is an
    # absolute 7D [xyz, axis-angle, gripper] pose; processors derive a 20D
    # two-pose state and 10D relative rot6d action.
    use_umi_relative_ee: bool = False
    # Leave the 6D-rotation action/state components unnormalized (identity stats)
    # instead of per-dim MIN_MAX scaling, matching canonical UMI. A/B test for
    # rotation jumpiness. See examples/umi_relative_ee/rotation_normalization.md.
    umi_rot6d_identity_norm: bool = True

    # Deprecated fields retained so existing processor-based ACT checkpoints
    # can be decoded without rewriting train_config.json.
    obs_state_horizon: int = 2
    obs_down_sample_steps: int = 1
    disable_temporal_wrapper: bool = True
    use_joint_obs: bool = False
    ee_target_frame: str = ""
    derive_state_from_action: bool = False
    use_relative_actions: bool = False
    pose_dim: int = 0
    use_rot6d: bool = False
    relative_exclude_joints: list[str] = field(default_factory=lambda: ["gripper"])

    normalization_mapping: dict[str, NormalizationMode] = field(
        default_factory=lambda: {
            "VISUAL": NormalizationMode.MEAN_STD,
            "STATE": NormalizationMode.MEAN_STD,
            "ACTION": NormalizationMode.MEAN_STD,
        }
    )

    # Architecture.
    # Vision backbone.
    vision_backbone: str = "resnet18"
    pretrained_backbone_weights: str | None = "ResNet18_Weights.IMAGENET1K_V1"
    replace_final_stride_with_dilation: int = False
    # Transformer layers.
    pre_norm: bool = False
    dim_model: int = 512
    n_heads: int = 8
    dim_feedforward: int = 3200
    feedforward_activation: str = "relu"
    n_encoder_layers: int = 4
    # Note: Although the original ACT implementation has 7 for `n_decoder_layers`, there is a bug in the code
    # that means only the first layer is used. Here we match the original implementation by setting this to 1.
    # See this issue https://github.com/tonyzhaozh/act/issues/25#issue-2258740521.
    n_decoder_layers: int = 1
    # VAE.
    use_vae: bool = True
    latent_dim: int = 32
    n_vae_encoder_layers: int = 4
    # Condition the CVAE encoder q(z | o_img, s, a) on ResNet visual tokens + 2D pos embeds.
    # Default False preserves backward compatibility with existing checkpoints.
    vae_encoder_use_vision: bool = False
    # When vae_encoder_use_vision=True, detach visual tokens entering the CVAE encoder so only
    # the policy decoder updates ResNet weights (CVAE still reads the latest visual features).
    vae_encoder_detach_vision: bool = True

    # Inference.
    # Note: the value used in ACT when temporal ensembling is enabled is 0.01.
    temporal_ensemble_coeff: float | None = None

    # Training and loss computation.
    dropout: float = 0.1
    kl_weight: float = 10.0

    # Training preset
    optimizer_lr: float = 1e-5
    optimizer_weight_decay: float = 1e-4
    optimizer_lr_backbone: float = 1e-5

    # 尾部保留真值帧数(0=不裁): UMI ee 口径下 ee 采样窗 [-1..chunk] 最大偏移 chunk,
    # 需 drop = chunk 才能保证最深锚点的 chunk 目标全为真实帧(action 列"末行复制
    # 自己"的钳位产物永不进训练);__post_init__ 里自动置为 chunk_size。
    drop_n_last_frames: int = 0

    def __post_init__(self):
        super().__post_init__()

        """Input validation (not exhaustive)."""
        legacy_umi = (
            self.derive_state_from_action
            and self.use_relative_actions
            and self.pose_dim == 6
            and self.use_rot6d
        )
        self.use_umi_relative_ee = self.use_umi_relative_ee or legacy_umi
        if self.use_umi_relative_ee:
            if not self.disable_temporal_wrapper:
                raise ValueError(
                    "Temporal RelativeEEDataset ACT checkpoints are historical only. "
                    "UMI processor mode requires disable_temporal_wrapper=true."
                )
            if self.use_joint_obs:
                raise ValueError("UMI processor mode derives state from absolute EE actions.")
            self.derive_state_from_action = True
            self.use_relative_actions = True
            self.pose_dim = 6
            self.use_rot6d = True
            self.normalization_mapping["STATE"] = NormalizationMode.MIN_MAX
            self.normalization_mapping["ACTION"] = NormalizationMode.MIN_MAX
            if self.drop_n_last_frames == 0:
                self.drop_n_last_frames = self.chunk_size

        if not self.vision_backbone.startswith("resnet"):
            raise ValueError(
                f"`vision_backbone` must be one of the ResNet variants. Got {self.vision_backbone}."
            )
        if self.temporal_ensemble_coeff is not None and self.n_action_steps > 1:
            raise NotImplementedError(
                "`n_action_steps` must be 1 when using temporal ensembling. This is "
                "because the policy needs to be queried every step to compute the ensembled action."
            )
        if self.n_action_steps > self.chunk_size:
            raise ValueError(
                f"The chunk size is the upper bound for the number of action steps per model invocation. Got "
                f"{self.n_action_steps} for `n_action_steps` and {self.chunk_size} for `chunk_size`."
            )
        if self.n_obs_steps != 1:
            raise ValueError(
                f"Multiple observation steps not handled yet. Got `nobs_steps={self.n_obs_steps}`"
            )

    def get_optimizer_preset(self) -> AdamWConfig:
        return AdamWConfig(
            lr=self.optimizer_lr,
            weight_decay=self.optimizer_weight_decay,
        )

    def get_scheduler_preset(self) -> None:
        return None

    def validate_features(self) -> None:
        if not self.image_features and not self.env_state_feature:
            raise ValueError("You must provide at least one image or the environment state among the inputs.")
        if self.vae_encoder_use_vision and not self.image_features:
            raise ValueError("`vae_encoder_use_vision=True` requires at least one image feature.")

    @property
    def observation_delta_indices(self) -> dict[str, list] | None:
        # UMI ee 口径: ee 窗 = [-1..chunk]——前 2 帧 (ee[t-1], ee[t]) 供 20D 状态,
        # 其余 = chunk 绝对目标 ee[t+1..t+chunk];图像只取当前帧 [0]
        # (n_obs_steps=1 的硬约束只管模型吃几帧图像,与 ee 取几帧无关)。
        # 非 UMI 训练保持上游行为(不取窗)。
        if not self.use_umi_relative_ee:
            return None
        image_key = next(iter(self.image_features)) if self.image_features else "observation.images.camera"
        return {
            image_key: [0],
            "observation.ee": list(range(-1, self.chunk_size + 1)),
        }

    @property
    def action_delta_indices(self) -> list | None:
        if not self.use_umi_relative_ee:
            return list(range(self.chunk_size))
        # UMI ee 口径: action 列是 ee 列的位移副本,不再读取;
        # chunk 目标改由 ee 窗提供,UmiEERelativeChunkStep 覆写批内 action。
        return None

    @property
    def reward_delta_indices(self) -> None:
        return None

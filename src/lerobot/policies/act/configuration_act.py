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
        vision_backbone: Name of the torchvision resnet backbone or timm DINOv3 ViT backbone
            (e.g. ``"vit_small_patch16_dinov3"``) to use for encoding images.
        pretrained_backbone_weights: Pretrained weights from torchvision to initialize a ResNet backbone.
            `None` means no pretrained weights.
        replace_final_stride_with_dilation: Whether to replace the ResNet's final 2x2 stride with a dilated
            convolution.
        dinov3_pretrained: Whether to load pretrained weights when using a DINOv3 backbone.
        dinov3_image_size: Target ``(height, width)`` fed into the DINOv3 backbone (must be divisible by
            patch size, e.g. 16).
        dinov3_crop_ratio: Random crop ratio in ``(0, 1]`` applied during training when using DINOv3.
        freeze_vision_backbone: Whether to freeze all vision backbone weights during training.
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
    # Number of consecutive camera frames (t-k+1 .. t) fetched per sample and
    # stacked on the channel axis before the vision backbone (see
    # `ACT._widen_backbone_conv1`). 1 (default) keeps the historical
    # single-frame behavior bit-identical. Unlike `n_obs_steps`, this does not
    # create extra observation tokens: the frames are channel-stacked into one
    # image, so the transformer input length is unchanged.
    consecutive_frames: int = 1

    # UMI-style relative end-effector training. The raw dataset action is an
    # absolute 7D [xyz, axis-angle, gripper] pose; processors derive a 20D
    # two-pose state and 10D relative rot6d action.
    use_umi_relative_ee: bool = False
    # Leave the 6D-rotation action/state components unnormalized (identity stats)
    # instead of per-dim MIN_MAX scaling, matching canonical UMI. A/B test for
    # rotation jumpiness. See examples/umi_relative_ee/rotation_normalization.md.
    umi_rot6d_identity_norm: bool = False
    # Whether the policy receives the UMI-derived proprioceptive observation
    # state (the 20D two-pose window). True (default) keeps the historical
    # behavior. False trains an image-only policy: no state feature is declared,
    # no state is derived from the action pair, and the transformer conditions
    # on image tokens only (actions still use the relative-EE anchor).
    use_proprioception: bool = True
    # Total poses W in the UMI-derived proprioceptive state window, oldest-first
    # with the current pose LAST: [rel(t-(W-1)|t) ... rel(t-1|t) || identity+gripper],
    # flattened to 10*W dims. 2 (default) keeps the historical two-pose 20D state
    # bit-identical. W > 2 also adds W-1 leading negative action deltas so the
    # dataset fetches the pose history (clamped at episode starts, standard
    # `*_is_pad` semantics). W > 2 is training/offline-eval only: the live
    # single-pose state buffer in `UmiRelativeStateStep` stays W=2.
    umi_state_window: int = 2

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
    dinov3_pretrained: bool = True
    dinov3_image_size: tuple[int, int] = (240, 320)
    dinov3_crop_ratio: float = 1.0
    freeze_vision_backbone: bool = False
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

    # Inference.
    # Note: the value used in ACT when temporal ensembling is enabled is 0.01.
    temporal_ensemble_coeff: float | None = None

    # Training and loss computation.
    dropout: float = 0.1
    kl_weight: float = 10.0

    # Action objective. ``l1`` is canonical ACT. ``flow_matching`` and
    # ``diffusion`` keep ACT's visual backbone and observation transformer
    # unchanged, but condition the decoder on a noisy action chunk and time.
    # This isolates the generative objective/sampler from the policy architecture.
    action_objective: str = "l1"
    flow_num_inference_steps: int = 10
    flow_time_sampling_beta_alpha: float = 1.0
    flow_time_sampling_beta_beta: float = 1.0
    flow_time_sampling_scale: float = 0.999
    flow_time_sampling_offset: float = 0.001
    flow_min_period: float = 4e-3
    flow_max_period: float = 4.0
    diffusion_num_train_timesteps: int = 100
    diffusion_num_inference_steps: int = 10
    diffusion_beta_schedule: str = "squaredcos_cap_v2"
    diffusion_clip_sample: bool = True
    diffusion_clip_sample_range: float = 1.0

    # Training preset
    optimizer_lr: float = 1e-5
    optimizer_weight_decay: float = 1e-4
    optimizer_lr_backbone: float = 1e-5

    # A zero query budget keeps the instance head disabled.
    fruit_seg_queries: int = 0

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
            if self.umi_state_window < 2:
                raise ValueError(
                    "`umi_state_window` must be >= 2 (the current pose is always "
                    f"included). Got {self.umi_state_window}."
                )
            self.derive_state_from_action = True
            self.use_relative_actions = True
            self.pose_dim = 6
            self.use_rot6d = True
            self.normalization_mapping["STATE"] = NormalizationMode.MIN_MAX
            self.normalization_mapping["ACTION"] = NormalizationMode.MIN_MAX

        if not (self.vision_backbone.startswith("resnet") or self.uses_dinov3_backbone):
            raise ValueError(
                "`vision_backbone` must be a ResNet variant (starting with 'resnet') or a DINOv3 "
                f"backbone (containing 'dinov3'). Got {self.vision_backbone}."
            )
        if self.uses_dinov3_backbone and self.consecutive_frames > 1:
            raise ValueError(
                "`consecutive_frames > 1` widens ResNet conv1 and is not supported with a DINOv3 backbone."
            )
        if self.fruit_seg_queries < 0:
            raise ValueError("fruit_seg_queries must be nonnegative.")
        if self.fruit_seg_queries and (not self.uses_dinov3_backbone or self.dinov3_crop_ratio != 1.0):
            raise ValueError("The fruit segmentation head requires DINOv3 with dinov3_crop_ratio=1.0.")
        if self.action_objective not in {"l1", "flow_matching", "diffusion"}:
            raise ValueError(
                "`action_objective` must be 'l1', 'flow_matching', or 'diffusion', "
                f"got {self.action_objective!r}."
            )
        if self.action_objective in {"flow_matching", "diffusion"} and self.use_vae:
            raise ValueError(f"ACT {self.action_objective} requires `use_vae=false`.")
        if self.flow_num_inference_steps <= 0:
            raise ValueError("`flow_num_inference_steps` must be positive.")
        if self.flow_time_sampling_beta_alpha <= 0 or self.flow_time_sampling_beta_beta <= 0:
            raise ValueError("Flow time-sampling beta parameters must be positive.")
        if not 0 < self.flow_time_sampling_scale <= 1:
            raise ValueError("`flow_time_sampling_scale` must be in (0, 1].")
        if not 0 <= self.flow_time_sampling_offset < 1:
            raise ValueError("`flow_time_sampling_offset` must be in [0, 1).")
        if self.flow_time_sampling_scale + self.flow_time_sampling_offset > 1:
            raise ValueError("Flow time scale plus offset must not exceed 1.")
        if not 0 < self.flow_min_period < self.flow_max_period:
            raise ValueError("Flow periods must satisfy 0 < min_period < max_period.")
        if self.diffusion_num_train_timesteps <= 0:
            raise ValueError("`diffusion_num_train_timesteps` must be positive.")
        if not 0 < self.diffusion_num_inference_steps <= self.diffusion_num_train_timesteps:
            raise ValueError(
                "`diffusion_num_inference_steps` must be positive and no greater than "
                "`diffusion_num_train_timesteps`."
            )
        if self.diffusion_clip_sample_range <= 0:
            raise ValueError("`diffusion_clip_sample_range` must be positive.")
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
        if self.consecutive_frames < 1:
            raise ValueError(f"`consecutive_frames` must be >= 1. Got {self.consecutive_frames}.")

    def get_optimizer_preset(self) -> AdamWConfig:
        return AdamWConfig(
            lr=self.optimizer_lr,
            weight_decay=self.optimizer_weight_decay,
        )

    def get_scheduler_preset(self) -> None:
        return None

    def validate_features(self) -> None:
        if self.fruit_seg_queries and not self.image_features:
            raise ValueError("The fruit segmentation head requires an image feature.")
        if not self.image_features and not self.env_state_feature:
            raise ValueError("You must provide at least one image or the environment state among the inputs.")

    @property
    def uses_dinov3_backbone(self) -> bool:
        return "dinov3" in self.vision_backbone

    @property
    def observation_delta_indices(self) -> list | None:
        if self.consecutive_frames > 1:
            # Oldest-first window ending at the current frame (same convention
            # as Diffusion Policy's `n_obs_steps`); the dataset clamps to the
            # episode start and marks clamped frames with `*_is_pad`.
            return list(range(1 - self.consecutive_frames, 1))
        return None

    @property
    def action_delta_indices(self) -> list:
        if self.use_umi_relative_ee:
            # W-1 leading negative deltas fetch the state-window pose history;
            # W=2 yields [-1] + range(chunk_size), the historical list exactly.
            return list(range(1 - self.umi_state_window, 0)) + list(range(self.chunk_size))
        return list(range(self.chunk_size))

    @property
    def reward_delta_indices(self) -> None:
        return None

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

import pytest
import torch

pytest.importorskip("timm")

from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.policies.act.configuration_act import ACTConfig
from lerobot.policies.act.modeling_act import ACTPolicy
from lerobot.policies.corp.configuration_corp import CoRPConfig
from lerobot.policies.dino_flow.configuration_dino_flow import DinoFlowConfig
from lerobot.policies.dino_flow.modeling_dino_flow import DinoFlowPolicy
from lerobot.policies.dinov3_backbone import DinoV3Backbone
from lerobot.policies.factory import get_policy_class, make_policy_config, make_pre_post_processors
from lerobot.processor import (
    UmiAbsoluteActionsStep,
    UmiDeriveStateFromActionStep,
    UmiRelativeStateStep,
)
from lerobot.utils.constants import ACTION, OBS_IMAGE, OBS_IMAGES, OBS_STATE

CAMERA_KEY = f"{OBS_IMAGE}.camera"


def _make_act_dino_config(**overrides) -> ACTConfig:
    kwargs = {
        "input_features": {
            CAMERA_KEY: PolicyFeature(type=FeatureType.VISUAL, shape=(3, 48, 64)),
            OBS_STATE: PolicyFeature(type=FeatureType.STATE, shape=(20,)),
        },
        "output_features": {ACTION: PolicyFeature(type=FeatureType.ACTION, shape=(10,))},
        "chunk_size": 4,
        "n_action_steps": 4,
        "dim_model": 32,
        "n_heads": 4,
        "dim_feedforward": 64,
        "n_encoder_layers": 1,
        "n_decoder_layers": 1,
        "latent_dim": 4,
        "n_vae_encoder_layers": 1,
        "vision_backbone": "vit_small_patch16_dinov3",
        "dinov3_pretrained": False,
        "dinov3_image_size": (32, 48),
        "pretrained_backbone_weights": None,
        "device": "cpu",
    }
    kwargs.update(overrides)
    return ACTConfig(**kwargs)


def _make_dino_flow_config(**overrides) -> DinoFlowConfig:
    include_state = overrides.get("use_proprioception", True)
    input_features = {
        CAMERA_KEY: PolicyFeature(type=FeatureType.VISUAL, shape=(3, 48, 64)),
    }
    if include_state:
        input_features[OBS_STATE] = PolicyFeature(type=FeatureType.STATE, shape=(20,))
    kwargs = {
        "input_features": input_features,
        "output_features": {ACTION: PolicyFeature(type=FeatureType.ACTION, shape=(10,))},
        "chunk_size": 4,
        "n_action_steps": 2,
        "dim_model": 32,
        "n_heads": 4,
        "dim_feedforward": 64,
        "n_obs_encoder_layers": 1,
        "n_dit_layers": 2,
        "vision_backbone": "vit_small_patch16_dinov3",
        "vision_backbone_pretrained": False,
        "image_size": (32, 48),
        "num_inference_steps": 3,
        "device": "cpu",
    }
    kwargs.update(overrides)
    return DinoFlowConfig(**kwargs)


def _make_batch(batch_size: int = 2, include_state: bool = True) -> dict[str, torch.Tensor]:
    batch = {
        CAMERA_KEY: torch.randn(batch_size, 3, 48, 64),
        ACTION: torch.randn(batch_size, 4, 10),
        "action_is_pad": torch.zeros(batch_size, 4, dtype=torch.bool),
    }
    if include_state:
        batch[OBS_STATE] = torch.randn(batch_size, 20)
    return batch


# --- DinoV3Backbone tests -----------------------------------------------------


def test_dinov3_backbone_output_shape():
    backbone = DinoV3Backbone(
        model_name="vit_small_patch16_dinov3",
        pretrained=False,
        image_size=(32, 48),
    )
    out = backbone(torch.randn(2, 3, 48, 64))
    assert out["feature_map"].shape == (2, 384, 2, 3)
    assert out["cls_token"].shape == (2, 384)


def test_dinov3_backbone_freeze_and_eval_mode():
    backbone = DinoV3Backbone(
        model_name="vit_small_patch16_dinov3",
        pretrained=False,
        image_size=(32, 48),
        freeze=True,
    )
    assert all(not p.requires_grad for p in backbone.model.parameters())
    backbone.train(True)
    assert not backbone.model.training


def test_dinov3_backbone_invalid_image_size_raises():
    with pytest.raises(ValueError, match="divisible"):
        DinoV3Backbone(
            model_name="vit_small_patch16_dinov3",
            pretrained=False,
            image_size=(30, 48),
        )


# --- Variant A: ACT + DINOv3 tests --------------------------------------------


def test_act_dinov3_vae_forward_backward_and_predict():
    policy = ACTPolicy(_make_act_dino_config(use_vae=True))
    policy.train()
    batch = _make_batch()
    loss, loss_dict = policy.forward(batch)
    assert torch.isfinite(loss)
    assert "l1_loss" in loss_dict and "kld_loss" in loss_dict
    loss.backward()
    backbone_grads = [p.grad for p in policy.model.backbone.parameters() if p.requires_grad]
    assert backbone_grads and all(g is not None for g in backbone_grads)

    chunk = policy.predict_action_chunk(batch)
    assert chunk.shape == (2, 4, 10)


def test_act_dinov3_flow_matching():
    policy = ACTPolicy(
        _make_act_dino_config(
            action_objective="flow_matching",
            use_vae=False,
            flow_num_inference_steps=2,
        )
    )
    batch = _make_batch()
    loss, loss_dict = policy.forward(batch)
    assert torch.isfinite(loss)
    assert "flow_loss" in loss_dict
    chunk = policy.predict_action_chunk(batch)
    assert chunk.shape == (2, 4, 10)


def test_act_dinov3_validation_errors():
    with pytest.raises(ValueError, match="consecutive_frames"):
        _make_act_dino_config(consecutive_frames=2)
    with pytest.raises(ValueError, match="ResNet"):
        _make_act_dino_config(vision_backbone="vgg16")


def test_act_dinov3_frozen_optim_params():
    policy = ACTPolicy(_make_act_dino_config(freeze_vision_backbone=True))
    groups = policy.get_optim_params()
    assert len(groups) == 2
    assert len(groups[1]["params"]) == 0


# --- Variant B: DinoFlow tests ------------------------------------------------


def test_dino_flow_umi_action_delta_indices():
    cfg = _make_dino_flow_config(use_umi_relative_ee=True, umi_state_window=2)
    assert cfg.action_delta_indices == [-1, 0, 1, 2, 3]


def test_dino_flow_forward_backward_and_zero_init_denoise():
    policy = DinoFlowPolicy(_make_dino_flow_config())
    policy.train()
    batch = _make_batch()

    # At initialization, zero-initialized output proj yields exactly zero velocity.
    with torch.no_grad():
        obs_batch = dict(batch)
        obs_batch["observation.images"] = [obs_batch[CAMERA_KEY]]
        memory, cond = policy.model.encode_obs(obs_batch)
        vel = policy.model.denoise(
            torch.randn(2, 4, 10),
            torch.tensor([0.5, 0.5]),
            memory,
            cond,
        )
        assert torch.all(vel == 0)

    loss, loss_dict = policy.forward(batch)
    assert torch.isfinite(loss)
    assert "flow_loss" in loss_dict
    loss.backward()
    assert any(p.grad is not None for p in policy.model.backbone.parameters())


def test_dino_flow_deterministic_noise_and_select_action_queue(monkeypatch):
    policy = DinoFlowPolicy(_make_dino_flow_config(n_action_steps=2))
    batch = _make_batch(batch_size=1)
    noise = torch.randn(1, 4, 10)
    c1 = policy.predict_action_chunk(batch, noise=noise)
    c2 = policy.predict_action_chunk(batch, noise=noise)
    torch.testing.assert_close(c1, c2)

    calls = 0
    orig_predict = policy.predict_action_chunk

    def counted_predict(*args, **kwargs):
        nonlocal calls
        calls += 1
        return orig_predict(*args, **kwargs)

    monkeypatch.setattr(policy, "predict_action_chunk", counted_predict)
    policy.reset()
    a0 = policy.select_action(batch)
    a1 = policy.select_action(batch)
    a2 = policy.select_action(batch)
    assert a0.shape == (1, 10)
    assert a1.shape == (1, 10)
    assert a2.shape == (1, 10)
    assert calls == 2


def test_dino_flow_without_proprioception():
    cfg = _make_dino_flow_config(use_proprioception=False)
    policy = DinoFlowPolicy(cfg)
    batch = _make_batch(include_state=False)
    loss, _ = policy.forward(batch)
    assert torch.isfinite(loss)
    chunk = policy.predict_action_chunk(batch)
    assert chunk.shape == (2, 4, 10)


def test_dino_flow_save_and_from_pretrained_round_trip(tmp_path):
    cfg = _make_dino_flow_config()
    policy = DinoFlowPolicy(cfg)
    policy.eval()
    save_dir = tmp_path / "dino_flow_ckpt"
    policy.save_pretrained(save_dir)

    loaded = DinoFlowPolicy.from_pretrained(save_dir)
    loaded.eval()
    batch = _make_batch(batch_size=1)
    noise = torch.randn(1, 4, 10)
    torch.testing.assert_close(
        policy.predict_action_chunk(batch, noise=noise),
        loaded.predict_action_chunk(batch, noise=noise),
    )


def test_dino_flow_factory_and_umi_processors():
    assert get_policy_class("dino_flow") is DinoFlowPolicy
    cfg = make_policy_config(
        "dino_flow",
        use_umi_relative_ee=True,
        umi_state_window=2,
        chunk_size=4,
        n_action_steps=2,
        vision_backbone_pretrained=False,
        image_size=(32, 48),
        input_features={
            CAMERA_KEY: PolicyFeature(type=FeatureType.VISUAL, shape=(3, 48, 64)),
            OBS_STATE: PolicyFeature(type=FeatureType.STATE, shape=(20,)),
        },
        output_features={ACTION: PolicyFeature(type=FeatureType.ACTION, shape=(10,))},
    )
    assert isinstance(cfg, DinoFlowConfig)

    pre, post = make_pre_post_processors(cfg)
    derive = next(s for s in pre.steps if isinstance(s, UmiDeriveStateFromActionStep))
    state_step = next(s for s in pre.steps if isinstance(s, UmiRelativeStateStep))
    abs_step = next(s for s in post.steps if isinstance(s, UmiAbsoluteActionsStep))
    assert derive.window == 2
    assert state_step.window == 2
    assert abs_step.single_action_reference_steps == 2


def test_act_fruit_supervision_and_combined_inference():
    pytest.importorskip("scipy")
    policy = ACTPolicy(_make_act_dino_config(use_vae=False, fruit_seg_queries=4))
    batch = _make_batch()
    fruit_images = batch[CAMERA_KEY].clone()
    mask = torch.zeros(1, 8, 12, dtype=torch.bool)
    mask[:, 2:6, 3:9] = True
    targets = [
        {"boxes": torch.tensor([[0.25, 0.25, 0.75, 0.75]]), "masks": mask},
        {"boxes": torch.empty(0, 4), "masks": mask[:0]},
    ]
    patch_maps = []

    def track_patch_grad(_module, _inputs, outputs):
        features = outputs["feature_map"]
        features.retain_grad()
        patch_maps.append(features)

    hook = policy.model.backbone.register_forward_hook(track_patch_grad)
    loss, metrics = policy(batch, fruit_batch=(fruit_images, targets), fruit_loss_weight=0.1)
    hook.remove()
    assert loss.item() == pytest.approx(metrics["action_loss"] + 0.1 * metrics["fruit_loss"])
    loss.backward()
    assert policy.fruit_head.mask_query.weight.grad.abs().sum() > 0
    assert patch_maps[1].grad.abs().sum() > 0
    assert policy.model.backbone.model.patch_embed.proj.weight.grad.abs().sum() > 0

    obs = {CAMERA_KEY: batch[CAMERA_KEY], OBS_STATE: batch[OBS_STATE]}
    expected = policy.predict_action_chunk(obs)
    calls = []
    hook = policy.model.backbone.register_forward_hook(lambda *args: calls.append(True))
    actions, detections = policy.predict_action_and_fruit(obs)
    hook.remove()
    assert len(calls) == 1
    torch.testing.assert_close(actions, expected)
    assert detections[CAMERA_KEY]["masks"].shape == (2, 4, 8, 12)


def test_corp_compresses_each_view_and_caches_prefix_during_sampling(monkeypatch):
    second_camera = f"{OBS_IMAGE}.wrist"
    visual_feature = PolicyFeature(type=FeatureType.VISUAL, shape=(3, 48, 64))
    cfg = make_policy_config(
        "corp",
        input_features={
            CAMERA_KEY: visual_feature,
            second_camera: visual_feature,
            OBS_STATE: PolicyFeature(type=FeatureType.STATE, shape=(20,)),
        },
        output_features={ACTION: PolicyFeature(type=FeatureType.ACTION, shape=(10,))},
        use_umi_relative_ee=True,
        chunk_size=4,
        n_action_steps=2,
        vision_backbone_pretrained=False,
        image_size=(32, 48),
        dim_model=32,
        n_heads=4,
        dim_feedforward=64,
        n_dit_layers=2,
        tokens_per_view=3,
        device="cpu",
    )
    assert isinstance(cfg, CoRPConfig)
    policy = get_policy_class("corp")(cfg)
    batch = _make_batch()
    batch[second_camera] = torch.randn_like(batch[CAMERA_KEY])
    batch["action_is_pad"][0, -1] = True
    images = [batch[CAMERA_KEY], batch[second_camera]]
    with torch.no_grad():
        tokens, _ = policy.model.encode_obs({**batch, OBS_IMAGES: images})
    assert tokens.shape == (2, 2 * 3 + 1 + 1, 32)

    loss, _ = policy(batch)
    assert torch.isfinite(loss)
    loss.backward()
    assert policy.model.resampler.queries.grad.abs().sum() > 0
    assert policy.model.backbone.model.patch_embed.proj.weight.grad.abs().sum() > 0

    prefix_calls = []
    for block in policy.model.blocks:
        encode_prefix = block.encode_prefix

        def count_prefix(*args, encode_prefix=encode_prefix, **kwargs):
            prefix_calls.append(True)
            return encode_prefix(*args, **kwargs)

        monkeypatch.setattr(block, "encode_prefix", count_prefix)

    noise = torch.randn_like(batch[ACTION])
    chunk = policy.predict_action_chunk(batch, noise=noise, num_steps=3)
    assert chunk.shape == noise.shape
    assert torch.isfinite(chunk).all()
    assert len(prefix_calls) == cfg.n_dit_layers
    torch.testing.assert_close(chunk, policy.predict_action_chunk(batch, noise=noise, num_steps=3))

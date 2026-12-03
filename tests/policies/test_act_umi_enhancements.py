"""Tests for UMI relative-EE stats alignment, ACT rot6d default, and CVAE visual conditioning."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.datasets.umi_relative_ee_stats import compute_umi_relative_ee_stats
from lerobot.policies.act.configuration_act import ACTConfig
from lerobot.policies.act.modeling_act import ACTPolicy
from lerobot.processor import UmiEERelativeChunkStep, UmiEEStateStep
from lerobot.processor.converters import create_transition
from lerobot.types import TransitionKey
from lerobot.utils.constants import ACTION, OBS_STATE


class _DictHFDataset(dict):
    """Minimal stand-in for a HuggingFace Dataset with ``.column_names``."""

    @property
    def column_names(self) -> list[str]:
        return list(self.keys())


def _make_synthetic_ee_dataset(ep_lengths: tuple[int, ...] = (12, 15)) -> _DictHFDataset:
    rng = np.random.default_rng(123)
    ee_list, action_list, ep_idx_list = [], [], []
    for ep_id, length in enumerate(ep_lengths):
        # Smooth monotonically moving trajectory so step 0 (identity) vs step chunk differ clearly.
        t = np.linspace(0.0, 1.0, length, dtype=np.float32)
        ee = np.zeros((length, 7), dtype=np.float32)
        ee[:, 0] = t * 0.25 + ep_id * 0.05
        ee[:, 1] = np.sin(t * 2.0) * 0.08
        ee[:, 2] = t * 0.12
        ee[:, 3:6] = rng.normal(0.0, 0.15, size=(length, 3)).astype(np.float32)
        ee[:, 6] = np.clip(1.0 - t, 0.0, 1.0)

        # Mirror sroi_to_lerobot.py: action[i] = ee[min(i + 1, length - 1)]
        action = np.concatenate([ee[1:], ee[-1:]], axis=0)
        ee_list.append(ee)
        action_list.append(action)
        ep_idx_list.append(np.full(length, ep_id, dtype=np.int64))

    return _DictHFDataset(
        {
            "observation.ee": np.concatenate(ee_list, axis=0),
            ACTION: np.concatenate(action_list, axis=0),
            "episode_index": np.concatenate(ep_idx_list, axis=0),
        }
    )


def test_ee_pair_stats_match_processor_outputs_bit_exact():
    chunk_size = 4
    hf = _make_synthetic_ee_dataset((12, 15))
    stats = compute_umi_relative_ee_stats(hf, chunk_size, identity_rot6d=False, use_ee_column=True)

    # Independently run the exact training processor steps on every valid anchor t = 0..T-chunk-1.
    state_step = UmiEEStateStep(flat_output=True)
    chunk_step = UmiEERelativeChunkStep(chunk_length=chunk_size)

    ee_all = hf["observation.ee"]
    ep_all = hf["episode_index"]
    proc_actions, proc_states = [], []
    for ep_id in np.unique(ep_all):
        idx = np.flatnonzero(ep_all == ep_id)
        T = len(idx)
        for local_t in range(T - chunk_size):
            prev_local = max(0, local_t - 1)
            window_idx = [idx[prev_local], *[idx[local_t + k] for k in range(chunk_size + 1)]]
            window = torch.from_numpy(ee_all[window_idx]).unsqueeze(0)  # (1, chunk+2, 7)
            tr = create_transition(observation={"observation.ee": window})
            tr = chunk_step(state_step(tr))
            proc_actions.append(tr[TransitionKey.ACTION].squeeze(0).numpy())
            proc_states.append(tr[TransitionKey.OBSERVATION][OBS_STATE].squeeze(0).numpy())

    all_actions = np.concatenate(proc_actions, axis=0)  # (N * chunk, 10)
    all_states = np.stack(proc_states, axis=0)  # (N, 20)

    np.testing.assert_allclose(stats[ACTION]["min"], all_actions.min(axis=0), atol=1e-5)
    np.testing.assert_allclose(stats[ACTION]["max"], all_actions.max(axis=0), atol=1e-5)
    np.testing.assert_allclose(stats[ACTION]["mean"], all_actions.mean(axis=0), atol=1e-5)
    np.testing.assert_allclose(stats[OBS_STATE]["min"], all_states.min(axis=0), atol=1e-5)
    np.testing.assert_allclose(stats[OBS_STATE]["max"], all_states.max(axis=0), atol=1e-5)

    # Contrast with legacy action_derived stats: legacy includes identity target (min dx <= 0)
    # and misses the farthest step_chunk displacement.
    legacy_stats = compute_umi_relative_ee_stats(hf, chunk_size, identity_rot6d=False, use_ee_column=False)
    assert stats[ACTION]["max"][0] > legacy_stats[ACTION]["max"][0]


def test_ee_pair_stats_identity_rot6d_protects_constant_state_dims():
    hf = _make_synthetic_ee_dataset((12,))
    stats = compute_umi_relative_ee_stats(hf, chunk_size=4, identity_rot6d=True, use_ee_column=True)
    for sl in (slice(3, 9),):
        np.testing.assert_array_equal(stats[ACTION]["min"][sl], np.full(6, -1.0))
        np.testing.assert_array_equal(stats[ACTION]["max"][sl], np.full(6, 1.0))
    for sl in (slice(3, 9), slice(13, 19)):
        np.testing.assert_array_equal(stats[OBS_STATE]["min"][sl], np.full(6, -1.0))
        np.testing.assert_array_equal(stats[OBS_STATE]["max"][sl], np.full(6, 1.0))


def test_act_config_defaults_and_validation():
    cfg = ACTConfig(
        chunk_size=10,
        n_action_steps=10,
        use_umi_relative_ee=True,
    )
    assert cfg.umi_rot6d_identity_norm is True
    assert cfg.vae_encoder_use_vision is False
    assert cfg.vae_encoder_detach_vision is True

    bad_cfg = ACTConfig(
        chunk_size=10,
        n_action_steps=10,
        vae_encoder_use_vision=True,
        input_features={
            "observation.environment_state": PolicyFeature(type=FeatureType.ENV, shape=(4,)),
        },
        output_features={ACTION: PolicyFeature(type=FeatureType.ACTION, shape=(10,))},
    )
    with pytest.raises(ValueError, match="vae_encoder_use_vision"):
        bad_cfg.validate_features()


def _build_tiny_act(
    *,
    vae_encoder_use_vision: bool,
    vae_encoder_detach_vision: bool = True,
    include_state: bool = True,
    device: str = "cpu",
) -> ACTPolicy:
    input_features = {
        "observation.images.camera": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 64, 64)),
    }
    if include_state:
        input_features[OBS_STATE] = PolicyFeature(type=FeatureType.STATE, shape=(20,))
    cfg = ACTConfig(
        chunk_size=8,
        n_action_steps=8,
        dim_model=64,
        n_heads=4,
        dim_feedforward=128,
        n_encoder_layers=2,
        n_decoder_layers=1,
        n_vae_encoder_layers=2,
        latent_dim=16,
        pretrained_backbone_weights=None,
        vae_encoder_use_vision=vae_encoder_use_vision,
        vae_encoder_detach_vision=vae_encoder_detach_vision,
        device=device,
        input_features=input_features,
        output_features={ACTION: PolicyFeature(type=FeatureType.ACTION, shape=(10,))},
    )
    return ACTPolicy(cfg).to(device)


def test_cvae_vision_adds_no_extra_params_and_conditions_posterior():
    torch.manual_seed(0)
    policy_no_vis = _build_tiny_act(vae_encoder_use_vision=False)
    policy_vis = _build_tiny_act(vae_encoder_use_vision=True)

    # Identical state_dict keys -> seamless checkpoint compatibility.
    assert set(policy_no_vis.state_dict().keys()) == set(policy_vis.state_dict().keys())
    policy_vis.load_state_dict(policy_no_vis.state_dict(), strict=True)

    policy_no_vis.eval()
    policy_vis.eval()

    state = torch.randn(2, 20)
    actions = torch.randn(2, 8, 10)
    pad = torch.zeros(2, 8, dtype=torch.bool)
    img_a = torch.randn(2, 3, 64, 64)
    img_b = torch.randn(2, 3, 64, 64)

    batch_a = {
        "observation.images": [img_a],
        OBS_STATE: state,
        ACTION: actions,
        "action_is_pad": pad,
    }
    batch_b = {
        "observation.images": [img_b],
        OBS_STATE: state,
        ACTION: actions,
        "action_is_pad": pad,
    }

    with torch.no_grad():
        _, (mu_no_a, lv_no_a) = policy_no_vis.model(batch_a)
        _, (mu_no_b, lv_no_b) = policy_no_vis.model(batch_b)
        _, (mu_vis_a, lv_vis_a) = policy_vis.model(batch_a)
        _, (mu_vis_b, lv_vis_b) = policy_vis.model(batch_b)

    # Without vision, posterior ignores image changes completely.
    torch.testing.assert_close(mu_no_a, mu_no_b)
    torch.testing.assert_close(lv_no_a, lv_no_b)

    # With vision, different images produce different posterior distributions for the same (state, action).
    assert not torch.allclose(mu_vis_a, mu_vis_b)


def test_cvae_vision_detach_controls_backbone_gradients_and_tracks_updates():
    torch.manual_seed(1)
    batch = {
        "observation.images": [torch.randn(2, 3, 64, 64)],
        OBS_STATE: torch.randn(2, 20),
        ACTION: torch.randn(2, 8, 10),
        "action_is_pad": torch.zeros(2, 8, dtype=torch.bool),
    }

    # 1) detach=True: pure KLD backward must NOT populate gradients on backbone or img proj.
    policy_det = _build_tiny_act(vae_encoder_use_vision=True, vae_encoder_detach_vision=True)
    policy_det.train()
    _, (mu, log_sigma_x2) = policy_det.model(batch)
    kld = (-0.5 * (1 + log_sigma_x2 - mu.pow(2) - log_sigma_x2.exp())).sum(-1).mean()
    kld.backward()

    assert all(p.grad is None for p in policy_det.model.backbone.parameters())
    assert all(p.grad is None for p in policy_det.model.encoder_img_feat_input_proj.parameters())
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in policy_det.model.vae_encoder.parameters())

    # 2) detach=False: pure KLD backward DOES flow gradients into backbone & img proj.
    policy_grad = _build_tiny_act(vae_encoder_use_vision=True, vae_encoder_detach_vision=False)
    policy_grad.train()
    _, (mu2, log_sigma_x2_2) = policy_grad.model(batch)
    kld2 = (-0.5 * (1 + log_sigma_x2_2 - mu2.pow(2) - log_sigma_x2_2.exp())).sum(-1).mean()
    kld2.backward()

    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in policy_grad.model.backbone.parameters())
    assert any(
        p.grad is not None and p.grad.abs().sum() > 0
        for p in policy_grad.model.encoder_img_feat_input_proj.parameters()
    )

    # 3) Full training step with detach=True updates backbone via decoder loss,
    #    and next step's CVAE posterior immediately reflects the updated backbone features.
    policy_det.zero_grad()
    policy_det.eval()
    with torch.no_grad():
        _, (mu_before, _) = policy_det.model(batch)

    policy_det.train()
    opt = torch.optim.AdamW(policy_det.parameters(), lr=1e-2)
    full_batch = {
        "observation.images.camera": batch["observation.images"][0],
        OBS_STATE: batch[OBS_STATE],
        ACTION: batch[ACTION],
        "action_is_pad": batch["action_is_pad"],
    }
    loss, _ = policy_det.forward(full_batch)
    loss.backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in policy_det.model.backbone.parameters())
    opt.step()

    policy_det.eval()
    with torch.no_grad():
        _, (mu_after, _) = policy_det.model(batch)
    assert not torch.allclose(mu_before, mu_after)


def test_cvae_vision_inference_and_state_free_mode():
    policy = _build_tiny_act(vae_encoder_use_vision=True, include_state=False)
    train_batch = {
        "observation.images.camera": torch.randn(2, 3, 64, 64),
        ACTION: torch.randn(2, 8, 10),
        "action_is_pad": torch.zeros(2, 8, dtype=torch.bool),
    }
    loss, loss_dict = policy.forward(train_batch)
    assert torch.isfinite(loss)
    assert "kld_loss" in loss_dict

    infer_batch = {"observation.images.camera": torch.randn(2, 3, 64, 64)}
    pred = policy.predict_action_chunk(infer_batch)
    assert pred.shape == (2, 8, 10)

"""Offline tests for source weighting, temporal alignment and supervision boundaries."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from lerobot.configs.default import DatasetConfig, DatasetSourceConfig
from lerobot.datasets.reach_anypoint_dataset import _temporal_targets, make_action_window
from lerobot.datasets.reach_anypoint_mixture import (
    ReachAnyPointMixture,
    _matched_plans,
    _training_stats,
    check_mixture_validation,
    make_mixture,
)
from lerobot.policies.act.modeling_act import ACTPolicy
from lerobot.scripts.lerobot_train import _make_offline_dataloader

CAMERA = "observation.images.camera"


class _Source:
    def __init__(self, size, episode, session=None):
        self.size = size
        self.num_episodes = size
        self.meta = SimpleNamespace(fps=30, features={CAMERA: {"shape": [480, 640, 4]}}, camera_keys=[CAMERA])
        self.manifest = {"samples": [{"source_episode_id": episode, "source_session": session}]}

    def __len__(self):
        return self.size

    def __getitem__(self, index):
        return {"index": index}


def _mixture():
    config = DatasetConfig(
        repo_id="mix",
        sources=[
            DatasetSourceConfig("scene", "scene", 1),
            DatasetSourceConfig("picking", "picking", 3, source_session="session"),
        ],
    )
    children = [_Source(9, "scene/episode_001"), _Source(1, "episode_002")]
    ds = ReachAnyPointMixture(children, config, training=False, seed=42)
    return ds, config


@pytest.mark.parametrize("weight", [0, -1, float("nan"), float("inf")])
def test_invalid_weight(weight):
    with pytest.raises(ValueError, match="weight"):
        DatasetSourceConfig("bad", "bad", weight)


def test_source_sampler_and_validation():
    ds, config = _mixture()
    assert ds.meta.stats == {}
    assert ds.meta.total_frames == len(ds) == 10
    assert ds[-1]["dataset_index"] == 1 and ds[-1]["index"] == 0
    assert ds[8]["dataset_index"] == 0 and ds[8]["index"] == 8
    kwargs = {"num_workers": 0, "batch_size": 10, "device": torch.device("cpu")}
    train = _make_offline_dataloader(ds, config, None, shuffle=True, **kwargs)
    val = _make_offline_dataloader(ds, config, None, shuffle=False, **kwargs)
    assert len(train.sampler) == len(ds)
    assert train.sampler.weights[:9].sum().item() == pytest.approx(0.25)
    assert train.sampler.weights[-1].item() == pytest.approx(0.75)
    assert list(train.sampler) == list(ds.training_sampler())
    assert next(iter(val))["dataset_index"].tolist() == [0] * 9 + [1]


def test_split_checks_original_episode_with_session():
    ds, _ = _mixture()
    check_mixture_validation(ds, _Source(1, "episode_001", "session"))
    with pytest.raises(ValueError, match="share a source episode"):
        check_mixture_validation(ds, _Source(1, "episode_002", "session"))


def test_match_before_loading_preserves_original_row_ids(tmp_path, monkeypatch):
    # The plan source comes first. The demonstration source defines the split regardless of order.
    plans = [
        {"episode_index": idx, "source_episode_id": name}
        for idx, name in enumerate(["episode_007", "episode_003", "episode_007", "episode_009"])
    ]
    demos = [{"episode_index": 0, "source_episode_id": "episode_007", "source_session": "lab"}]
    for name, fmt, rows in [
        ("plans", "reach_anypoint_lerobot_motion_chunks", plans),
        ("demo", "reach_anypoint_sroi_demonstrations", demos),
    ]:
        root = tmp_path / name / "annotations/reach_anypoint"
        root.mkdir(parents=True)
        manifest = {
            "format": fmt,
            "fps": 30,
            "samples": rows,
            "position_units": "meters",
            "rotation": "axis_angle_radians",
            "gripper_convention": "0_closed_1_open",
            "action_frame": "left_flu",
            "time_policy": "continuous_observed_actions",
        }
        (root / "manifest.json").write_text(json.dumps(manifest))

    def load(cfg, override, *, manifest, window_fps):
        assert override is None and window_fps == 30
        if cfg.dataset.repo_id == "plans":
            assert cfg.dataset.episodes == [0, 2]
            assert manifest["samples"] == [plans[0], plans[2]]
        else:
            assert cfg.dataset.episodes is None
        part = _Source(len(manifest["samples"]), "unused")
        part.image_key = CAMERA
        part.manifest = manifest
        part.episodes = cfg.dataset.episodes
        return part

    monkeypatch.setattr("lerobot.datasets.reach_anypoint_mixture.make_reach_anypoint_dataset", load)
    monkeypatch.setattr("lerobot.datasets.reach_anypoint_mixture._training_stats", lambda *args: {})
    config = DatasetConfig(
        repo_id="mix",
        sources=[
            DatasetSourceConfig(
                "plans", str(tmp_path / "plans"), source_session="lab", match_demo_episodes=True
            ),
            DatasetSourceConfig("demo", str(tmp_path / "demo")),
        ],
    )
    policy = SimpleNamespace(type="act", use_umi_relative_ee=True, concat_target_mask=True)
    ds = make_mixture(
        SimpleNamespace(dataset=config, trainable_config=policy, sample_weighting=None, seed=42), None
    )
    assert len(ds) == len(ds.training_sampler()) == 3
    check_mixture_validation(ds, _Source(1, "episode_003", "lab"))
    with pytest.raises(ValueError, match="share a source episode"):
        check_mixture_validation(ds, _Source(1, "episode_007", "lab"))


def test_matching_requires_correct_session_and_demo_split():
    manifest = {
        "format": "reach_anypoint_lerobot_motion_chunks",
        "samples": [{"source_episode_id": "episode_001"}],
    }
    demo_keys = {("lab", "episode_001")}
    with pytest.raises(ValueError, match="source_session"):
        _matched_plans(manifest, None, demo_keys)
    with pytest.raises(ValueError, match="No planning recordings"):
        _matched_plans(manifest, "other", demo_keys)
    with pytest.raises(ValueError, match="demonstrations"):
        _matched_plans(manifest, "lab", set())
    manifest["samples"][0]["source_episode_id"] = "other/episode_001"
    with pytest.raises(ValueError, match="conflicts"):
        _matched_plans(manifest, "lab", demo_keys)


def test_train_stats_extrema_and_weighted_variance():
    parts = [_Source(9, "a"), _Source(1, "b")]
    for index, part in enumerate(parts):
        values = {name: np.array([index * 4.0]) for name in ("min", "max", "mean")}
        values.update(std=np.zeros(1), count=np.array([len(part)]))
        part.meta.stats = {CAMERA: {}, "action": values, "observation.state": values}
    stats = _training_stats(parts, [0.25, 0.75])
    for key in ("action", "observation.state"):
        np.testing.assert_allclose(stats[key]["mean"], [3.0])
        np.testing.assert_allclose(stats[key]["std"], [np.sqrt(3)])
        np.testing.assert_allclose(stats[key]["min"], [0])
        np.testing.assert_allclose(stats[key]["max"], [4])


def test_temporal_targets_use_time_and_shortest_rotation():
    pytest.importorskip("scipy")
    times = np.array([0.0, 0.2, 0.3])
    poses = np.zeros((3, 7))
    poses[:, 0] = [0, 0.1, 0.11]
    poses[:, 5] = [0, np.pi / 2, np.pi / 2]
    poses[:, 6] = 0.95
    targets = _temporal_targets(poses, times, fps=10, chunk_size=5)
    np.testing.assert_allclose(targets[:, 0], [0, 0.05, 0.1, 0.11])
    np.testing.assert_allclose(targets[:, 5], [0, np.pi / 4, np.pi / 2, np.pi / 2])
    raw, pad = make_action_window(targets, poses[0], 5)
    assert pad.tolist() == [False] * 5 + [True]
    np.testing.assert_allclose(raw[-1], poses[-1])
    np.testing.assert_allclose(_temporal_targets(poses, times, 10, 2), targets[:2])


def test_act_masks_only_unsupervised_gripper_and_padding():
    prediction = torch.ones(2, 2, 10, requires_grad=True)
    policy = SimpleNamespace(
        config=SimpleNamespace(image_features={}, use_vae=False),
        model=lambda batch: (prediction, (None, None)),
    )
    batch = {
        "action": torch.zeros_like(prediction),
        "action_is_pad": torch.tensor([[False, True], [False, False]]),
        "gripper_is_supervised": torch.tensor([True, False]),
    }
    loss, _ = ACTPolicy.forward(policy, batch)
    loss.backward()
    assert loss.item() == pytest.approx(1.0)
    assert prediction.grad[0, 0, -1] > 0
    assert not prediction.grad[0, 1].any()
    assert not prediction.grad[1, :, -1].any()
    assert (prediction.grad[1, :, :-1] > 0).all()

"""Local, source-weighted ACT datasets with independent SROI and planning readers."""

from __future__ import annotations

import json
import logging
from bisect import bisect_right
from copy import copy
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import ConcatDataset, WeightedRandomSampler

from lerobot.configs.default import DatasetConfig
from lerobot.configs.train import TrainPipelineConfig
from lerobot.utils.constants import ACTION, OBS_STATE

from .compute_stats import aggregate_feature_stats
from .reach_anypoint_dataset import DemonstrationDataset, ReachAnyPointDataset, make_reach_anypoint_dataset

_DEMO = "reach_anypoint_sroi_demonstrations"
_CAMERA = "observation.images.camera"


def _recording_key(record, session):
    prefix, _, episode = record["source_episode_id"].rpartition("/")
    recorded = record.get("source_session") or prefix
    if recorded and session and session != recorded:
        raise ValueError(f"Configured source_session {session} conflicts with {recorded}")
    return recorded or session or "", episode


def _matched_plans(manifest, session, demo_keys):
    """Keep original LeRobot episode indices for the video and label lookups."""
    if manifest["format"] != "reach_anypoint_lerobot_motion_chunks" or not demo_keys:
        raise ValueError(
            "match_demo_episodes requires a planning source and demonstrations in the same split"
        )
    selected = []
    for record in manifest["samples"]:
        key = _recording_key(record, session)
        if not key[0]:
            raise ValueError("Set source_session to match bare planning episode IDs with demonstrations")
        if key in demo_keys:
            selected.append(record)
    if not selected:
        raise ValueError("No planning recordings match the demonstration split")
    return {**manifest, "samples": selected}


def _training_stats(datasets, probabilities):
    """Combine train-only extrema and moments. UMI ACT normalizes action/state by min/max."""
    stats = {_CAMERA: datasets[0].meta.stats[_CAMERA]}
    for key in (ACTION, OBS_STATE):
        parts = [dataset.meta.stats[key] for dataset in datasets]
        # Mixture quantiles cannot be recovered from individual datasets' quantiles.
        weighted = [
            {k: part[k] for k in ("min", "max", "mean", "std")} | {"count": np.array([p])}
            for part, p in zip(parts, probabilities, strict=True)
        ]
        stats[key] = aggregate_feature_stats(weighted)
        stats[key]["count"] = sum(part["count"] for part in parts)
    return stats


@dataclass
class _MixtureMetadata:
    """Policy-facing metadata. On-disk paths and row tables belong to individual sources."""

    repo_id: str
    fps: int
    features: dict
    camera_keys: list[str]
    total_frames: int
    total_episodes: int
    stats: dict
    has_language_columns: bool = False


class ReachAnyPointMixture(ConcatDataset):
    """Keep local frame/episode indices. dataset_index disambiguates their source."""

    def __init__(self, datasets, config: DatasetConfig, *, training: bool, seed: int | None):
        super().__init__(datasets)
        self.sources = config.sources
        self.seed = seed
        self.num_frames = len(self)
        self.num_episodes = sum(d.num_episodes for d in datasets)
        self.has_demos = any(isinstance(d, DemonstrationDataset) for d in datasets)
        weights = np.array([source.weight for source in self.sources], dtype=np.float64)
        self.probabilities = weights / weights.sum()
        first = datasets[0].meta
        self.meta = _MixtureMetadata(
            config.repo_id,
            first.fps,
            first.features,
            first.camera_keys,
            self.num_frames,
            self.num_episodes,
            _training_stats(datasets, self.probabilities) if training else {},
        )
        for source, dataset, p in zip(self.sources, datasets, self.probabilities, strict=True):
            logging.info(
                "Source %s: %d observations, %s",
                source.repo_id,
                len(dataset),
                f"sampling probability {p:.4f}" if training else "sequential validation",
            )

    def __getitem__(self, index):
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError(index)
        source = bisect_right(self.cumulative_sizes, index)
        sample = dict(super().__getitem__(index))
        sample["dataset_index"] = torch.tensor(source)
        if isinstance(self.datasets[source], DemonstrationDataset):
            sample["gripper_is_supervised"] = torch.tensor(True)
        return sample

    def training_sampler(self) -> WeightedRandomSampler:
        """Draw one epoch's worth of indices, uniform within each source."""
        generator = torch.Generator().manual_seed(self.seed) if self.seed is not None else None
        sizes = np.diff([0, *self.cumulative_sizes])
        return WeightedRandomSampler(
            np.repeat(self.probabilities / sizes, sizes),
            num_samples=len(self),
            replacement=True,
            generator=generator,
        )


def make_mixture(cfg: TrainPipelineConfig, dataset_config: DatasetConfig | None) -> ReachAnyPointMixture:
    config = dataset_config or cfg.dataset
    policy = cfg.trainable_config
    if policy.type != "act" or not policy.use_umi_relative_ee or not policy.concat_target_mask:
        raise ValueError("dataset.sources requires ACT with use_umi_relative_ee and concat_target_mask")
    if config.image_transforms.enable or not config.use_imagenet_stats:
        raise ValueError("Use shared ImageNet RGB statistics and disable unsynchronized image transforms")
    if getattr(policy, "drop_n_last_frames", 0) or cfg.sample_weighting is not None:
        raise ValueError("Frame dropping and per-index sample weighting cannot use source-local indices")
    roots = [Path(s.root).resolve() for s in config.sources]
    if len(set(roots)) != len(roots):
        raise ValueError("Duplicate dataset roots in dataset.sources")
    manifests = [
        json.loads((root / "annotations/reach_anypoint/manifest.json").read_text()) for root in roots
    ]
    fps = manifests[0]["fps"]
    has_demos = any(m["format"] == _DEMO for m in manifests)
    if not has_demos and len({m["time_policy"] for m in manifests}) != 1:
        raise ValueError("Planning-only sources must share a time policy")
    demo_keys = {
        _recording_key(record, source.source_session)
        for source, manifest in zip(config.sources, manifests, strict=True)
        if manifest["format"] == _DEMO
        for record in manifest["samples"]
    }
    datasets = []
    for source, manifest in zip(config.sources, manifests, strict=True):
        if (
            manifest["fps"] != fps
            or manifest.get("position_units") != "meters"
            or manifest.get("rotation") != "axis_angle_radians"
            or manifest.get("gripper_convention") != "0_closed_1_open"
        ):
            raise ValueError(f"Incompatible FPS or units in {source.repo_id}")
        if manifest["format"] == _DEMO and (
            manifest["action_frame"] != "left_flu" or manifest["time_policy"] != "continuous_observed_actions"
        ):
            raise ValueError(f"Unsupported demonstration frame or clock in {source.repo_id}")
        episodes = None
        if source.match_demo_episodes:
            before = len(manifest["samples"])
            manifest = _matched_plans(manifest, source.source_session, demo_keys)
            episodes = [record["episode_index"] for record in manifest["samples"]]
            logging.info(
                "%s: selected %d/%d planning rows from demonstration recordings",
                source.repo_id,
                len(episodes),
                before,
            )
        child = replace(config, repo_id=source.repo_id, root=source.root, sources=None, episodes=episodes)
        child_cfg = copy(cfg)
        child_cfg.dataset = child
        dataset = make_reach_anypoint_dataset(
            child_cfg,
            child if dataset_config is not None else None,
            manifest=manifest,
            window_fps=fps if has_demos else None,
        )
        if (
            not len(dataset)
            or dataset.image_key != _CAMERA
            or (
                datasets
                and dataset.meta.features[_CAMERA]["shape"] != datasets[0].meta.features[_CAMERA]["shape"]
            )
        ):
            raise ValueError(f"Empty or incompatible RGB+mask source: {source.repo_id}")
        datasets.append(dataset)
    return ReachAnyPointMixture(datasets, config, training=dataset_config is None, seed=cfg.seed)


def _source_episodes(dataset):
    if isinstance(dataset, ReachAnyPointMixture):
        parts = zip(dataset.datasets, (s.source_session for s in dataset.sources), strict=True)
    else:
        parts = [(dataset, None)]
    keys = set()
    for part, session in parts:
        selected = set(part.episodes) if getattr(part, "episodes", None) is not None else None
        for record in part.manifest["samples"]:
            if selected is None or record["episode_index"] in selected:
                keys.add(_recording_key(record, session))
    return keys


def check_mixture_validation(train, validation) -> None:
    """Reject shared recordings, including those exported under different local indices."""
    if not (
        isinstance(train, ReachAnyPointMixture)
        or isinstance(validation, ReachAnyPointMixture)
        or (isinstance(train, DemonstrationDataset) and isinstance(validation, DemonstrationDataset))
    ):
        return
    if not all(isinstance(d, ReachAnyPointMixture) or hasattr(d, "manifest") for d in (train, validation)):
        raise ValueError("Mixture validation requires annotated Reach AnyPoint datasets")
    if train.meta.fps != validation.meta.fps or (
        tuple(train.meta.features[_CAMERA]["shape"]) != tuple(validation.meta.features[_CAMERA]["shape"])
    ):
        raise ValueError("Incompatible training and validation cameras or FPS")
    train_keys = _source_episodes(train)
    for session, episode in _source_episodes(validation):
        if (
            (session, episode) in train_keys
            or ("", episode) in train_keys
            or (not session and any(e == episode for _, e in train_keys))
        ):
            raise ValueError(f"Training and validation share a source episode: {session}/{episode}")
    temporal = isinstance(train, DemonstrationDataset) or getattr(train, "has_demos", False)
    if temporal:
        # Validation uses the training clock even if its split only contains plans.
        parts = validation.datasets if isinstance(validation, ReachAnyPointMixture) else [validation]
        for part in parts:
            if isinstance(part, ReachAnyPointDataset):
                part.window_fps = train.meta.fps
    elif isinstance(validation, DemonstrationDataset) or getattr(validation, "has_demos", False):
        raise ValueError("Training and validation must use the same action clock")

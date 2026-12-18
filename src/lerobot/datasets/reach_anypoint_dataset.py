"""Load annotated SROI demonstrations and Reach AnyPoint planning chunks for shared UMI training entrypoints."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

# Statistics of the target-mask channel appended after RGB. The mask is 0/1 once the shared uint8
# scaling has been applied, so mean 0 / std 1 leaves it unscaled; range and quantile entries map it
# onto {-1, 1} like the colour channels. This is a fixed convention, not a measurement.
TARGET_MASK_CHANNEL_STATS = {
    "min": 0.0, "max": 1.0, "mean": 0.0, "std": 1.0,
    "q01": 0.0, "q10": 0.0, "q50": 0.0, "q90": 1.0, "q99": 1.0,
}


def with_target_mask_channel(stats):
    """Append the target-mask channel to one camera's per-channel statistics."""
    extended = {}
    for key, value in stats.items():
        if key == "count":
            extended[key] = value
            continue
        if key not in TARGET_MASK_CHANNEL_STATS:
            raise ValueError(f"unsupported camera statistic for the target-mask channel: {key}")
        value = torch.as_tensor(value, dtype=torch.float32)
        extended[key] = torch.cat([value, torch.full_like(value[:1], TARGET_MASK_CHANNEL_STATS[key])])
    return extended


def train_with_reach_anypoint(cfg):
    """Use the example dataset factory for this training call, then restore it.

    The standard trainer imports its factory into its own module. Override that
    reference for both training and validation without changing library files.
    Datasets without a Reach AnyPoint manifest use the original factory.
    """
    import lerobot.scripts.lerobot_train as train_module

    original_make_dataset = train_module.make_dataset

    def make_example_dataset(cfg, dataset_config=None):
        config = dataset_config if dataset_config is not None else cfg.dataset
        if config.root is not None:
            manifest = Path(config.root) / "annotations" / "reach_anypoint" / "manifest.json"
            if manifest.is_file():
                return make_reach_anypoint_dataset(cfg, dataset_config)
        return original_make_dataset(cfg, dataset_config=dataset_config)

    train_module.make_dataset = make_example_dataset
    try:
        return train_module.train(cfg)
    finally:
        train_module.make_dataset = original_make_dataset


def make_action_window(actions, previous_state, chunk_size: int, *, full_trajectory: bool = False):
    """Build [previous, current, ...] for existing UMI derive-state processors."""
    actions = np.asarray(actions, dtype=np.float32)
    previous_state = np.asarray(previous_state, dtype=np.float32)
    if chunk_size < 1 or actions.ndim != 2 or actions.shape[1] != 7 or not len(actions):
        raise ValueError("expected a positive chunk_size and nonempty [N,7] actions")
    if previous_state.shape != (7,) or not np.isfinite(previous_state).all():
        raise ValueError("previous_state must be finite [7] in observation camera_link")
    if not np.isfinite(actions).all():
        raise ValueError("actions must be finite")
    count = min(len(actions), chunk_size)
    if full_trajectory and chunk_size < 2:
        raise ValueError("full trajectory windows need at least two target slots")
    if full_trajectory and len(actions) > chunk_size:
        # The label is uniformly timed. Keep the nearest original pose at each
        # normalized timestamp, including both endpoints.
        indices = np.rint(np.linspace(0, len(actions) - 1, count)).astype(np.intp)
        targets = actions[indices]
    else:
        targets = np.concatenate([actions[:count], np.repeat(actions[-1:], chunk_size - count, axis=0)])
    window = np.concatenate([previous_state[None], targets])
    padding = np.r_[False, np.arange(chunk_size) >= count]
    return window, padding


class _AnnotatedDataset(Dataset):
    """Common lossless mask sidecar on the current observation grid."""

    def __init__(self, base_dataset, manifest, concat_target_mask):
        self.base_dataset = base_dataset
        self.manifest = manifest
        self.concat_target_mask = concat_target_mask
        self.annotation_dir = Path(base_dataset.root) / "annotations" / "reach_anypoint"
        self.meta = base_dataset.meta
        self.episodes = base_dataset.episodes
        self.image_key = self.mask_key = None
        conditioning = self.manifest.get("conditioning", {}).get("target_mask")
        if concat_target_mask:
            if self.manifest["schema_version"] != 2 or not conditioning:
                raise ValueError("target-mask conditioning needs a Reach AnyPoint dataset exported with target masks")
            supported = {"dtype": "uint8", "encoding": "0_255", "grid": "observation_image",
                         "concatenation": "after_rgb_as_fourth_channel"}
            if any(conditioning.get(key) != value for key, value in supported.items()):
                raise ValueError(f"unsupported target-mask conditioning: {conditioning}")
            self.mask_key = conditioning["key"]
            self.image_key = conditioning["image_key"]

    def __getattr__(self, name):
        if name == "base_dataset":
            raise AttributeError(name)
        return getattr(self.base_dataset, name)

    def __len__(self):
        return len(self.base_dataset)

    def _label_path(self, key):
        record = self.records[key]
        label_path = (self.annotation_dir / record["label_path"]).resolve()
        if not label_path.is_relative_to(self.annotation_dir.resolve()):
            raise ValueError("label path escapes annotation directory")
        return label_path

    def _target_mask(self, key):
        label_path = self._label_path(key)
        with np.load(label_path, allow_pickle=False) as label:
            mask = label[self.mask_key]
            if isinstance(key, tuple) and (int(label["episode_index"]), int(label["frame_index"])) != key:
                raise ValueError(f"wrong SROI observation in {label_path}")
        if mask.dtype != np.uint8 or mask.ndim != 2 or not np.isin(mask, (0, 255)).all():
            raise ValueError(f"target mask must be a 2D uint8 0/255 image: {label_path}")
        if not mask.any():
            raise ValueError(f"empty target mask: {label_path}")
        return torch.from_numpy(mask)

    @staticmethod
    def _concat_target_mask(image, mask):
        """Append the mask after RGB as the fourth channel of a uint8 camera image."""
        if image.dtype != torch.uint8 or image.ndim != 3 or image.shape[0] != 3 or image.shape[1:] != mask.shape:
            raise ValueError(
                f"expected a uint8 RGB image matching the {tuple(mask.shape)} target mask, "
                f"got {tuple(image.shape)} {image.dtype}"
            )
        return torch.cat([image, mask[None]], dim=0)

    def enable_mask_metadata(self):
        image = self.meta.info.features[self.image_key]
        image["shape"] = [*image["shape"][:2], 4]
        self.meta.stats[self.image_key] = with_target_mask_channel(self.meta.stats[self.image_key])


class DemonstrationDataset(_AnnotatedDataset):
    """Keep native LeRobot temporal windows. Attach only the current frame's target."""

    def __init__(self, base_dataset, manifest):
        super().__init__(base_dataset, manifest, True)
        if self.image_key != "observation.images.camera" or self.mask_key != "target_mask":
            raise ValueError("unexpected SROI mask or camera key")
        alignment = json.loads((Path(base_dataset.root) / "meta/sroi_alignment.json").read_text())
        if (manifest["fps"] != base_dataset.fps or alignment["fps"] != base_dataset.fps
                or alignment["action_offset_frames"] != 0 or alignment["frame"] != manifest["action_frame"]):
            raise ValueError("SROI clock or action frame mismatch")
        lengths = base_dataset.meta.episodes["length"]
        self.records = {}
        for record in manifest["samples"]:
            episode, frame = record["episode_index"], record["frame_index"]
            if not (0 <= episode < len(lengths) and 0 <= frame < lengths[episode]):
                raise ValueError("SROI annotation index out of bounds")
            source = alignment["episodes"][episode]
            if (source["episode_index"] != episode or source["episode"] != record["source_episode_id"]
                    or source["session"] != record["source_session"] or record["source_frame_index"] != frame
                    or not np.isclose(source["timestamps_s"][frame], record["source_timestamp_s"], rtol=0, atol=1e-6)):
                raise ValueError("SROI annotation does not match the source observation")
            if (episode, frame) in self.records:
                raise ValueError("duplicate SROI frame annotation")
            self.records[episode, frame] = record
        if len(self.records) != sum(lengths):
            raise ValueError("missing SROI frame annotations")
        self.enable_mask_metadata()

    def __getitem__(self, index):
        sample = dict(self.base_dataset[index])
        key = int(sample["episode_index"]), int(sample["frame_index"])
        mask = self._target_mask(key)
        sample[self.image_key] = self._concat_target_mask(sample[self.image_key], mask)
        return sample


def _temporal_targets(actions, times, fps, chunk_size):
    """Sample a camera_link path at control ticks, without extrapolating past arrival."""
    from scipy.spatial.transform import Rotation, Slerp

    if not np.isfinite(actions).all() or actions.shape != (len(times), 7):
        raise ValueError("invalid planning actions")
    ticks = np.arange(chunk_size, dtype=np.float64) / fps
    ticks = np.minimum(ticks[ticks <= times[-1] + 1e-7], times[-1])
    xyz = np.column_stack([np.interp(ticks, times, v) for v in actions[:, :3].T])
    rotations = Slerp(times, Rotation.from_rotvec(actions[:, 3:6]))(ticks).as_rotvec()
    opening = np.interp(ticks, times, actions[:, 6])
    return np.column_stack((xyz, rotations, opening)).astype(np.float32)


class ReachAnyPointDataset(_AnnotatedDataset):
    """Wrap a standard one-observation-per-episode LeRobot dataset.

    Raw action is [H+1,7]: previous plus H targets starting at current pose.
    UmiDeriveStateFromActionStep produces the truthful previous/current state
    and strips the prefix, leaving exactly H actions. No temporal queries cross
    independently generated paths.

    With concat_target_mask, each observation's binary target mask from its label
    is appended after RGB as a fourth image channel.
    """

    def __init__(self, base_dataset, chunk_size: int, concat_target_mask: bool = False, *,
                 full_trajectory: bool = False, manifest=None, window_fps: int | None = None):
        if manifest is None:
            path = Path(base_dataset.root) / "annotations/reach_anypoint/manifest.json"
            manifest = json.loads(path.read_text())
        super().__init__(base_dataset, manifest, concat_target_mask)
        self.chunk_size = chunk_size
        self.full_trajectory = full_trajectory
        self.window_fps = window_fps
        if self.manifest.get("format") != "reach_anypoint_lerobot_motion_chunks":
            raise ValueError("unsupported Reach AnyPoint annotation format")
        if self.manifest.get("schema_version") not in (1, 2):
            raise ValueError("unsupported Reach AnyPoint annotation version")
        if self.manifest.get("action_frame") != "observation_camera_link":
            raise ValueError("expected observation_camera_link action frame")
        if self.manifest.get("fps") != base_dataset.fps:
            raise ValueError("annotation FPS differs from LeRobot FPS")
        self.waypoint_count = self.manifest.get("waypoint_count")
        if self.manifest.get("time_policy") == "camera_link_waypoints_current_at_zero":
            if type(self.waypoint_count) is not int or self.waypoint_count != chunk_size or chunk_size < 2:
                raise ValueError("certified waypoint_count must equal the policy chunk size")
        elif self.waypoint_count is not None:
            raise ValueError("waypoint_count requires the camera_link waypoint time policy")
        self.records = {record["episode_index"]: record for record in self.manifest["samples"]}

    def _window(self, episode_index):
        label_path = self._label_path(episode_index)
        with np.load(label_path, allow_pickle=False) as label:
            actions = label["action_camera_ref_7d"]
            times = label["trajectory_time_s"]
            if self.waypoint_count is None:
                valid_times = (times.shape == (len(actions),)
                               and np.allclose(times, np.arange(len(actions)) / self.manifest["fps"]))
            else:
                valid_times = (times.shape == (self.waypoint_count,) and len(actions) == self.waypoint_count
                               and np.isfinite(times).all() and times[0] == 0 and np.all(np.diff(times) > 0))
            if not valid_times:
                raise ValueError(f"invalid execution timestamps: {label_path}")
            if not np.allclose(actions[0, :6], 0, atol=1e-6):
                raise ValueError("first target must be current camera-link identity")
            if self.window_fps is not None and self.waypoint_count is not None:
                actions = _temporal_targets(actions, times, self.window_fps, self.chunk_size)
            return make_action_window(
                actions, label["previous_state_camera_ref_7d"], self.chunk_size,
                full_trajectory=self.full_trajectory,
            )

    def __getitem__(self, index):
        sample = dict(self.base_dataset[index])
        window, padding = self._window(int(sample["episode_index"]))
        sample["action"] = torch.from_numpy(window)
        sample["action_is_pad"] = torch.from_numpy(padding)
        if self.window_fps is not None:
            sample["gripper_is_supervised"] = torch.tensor(False)
        sample.pop("observation.state", None)  # existing processor derives it from prefix
        if self.concat_target_mask:
            mask = self._target_mask(int(sample["episode_index"]))
            sample[self.image_key] = self._concat_target_mask(sample[self.image_key], mask)
        return sample

    def compute_umi_stats(self, identity_rot6d=False):
        """Descriptive alias used by offline dataset validation."""
        return self.compute_relative_stats(identity_rot6d=identity_rot6d)

    def compute_relative_stats(self, identity_rot6d=False):
        """Compute stats from exactly the unpadded targets returned by this wrapper."""
        from lerobot.datasets.compute_stats import RunningQuantileStats
        from lerobot.datasets.umi_relative_ee_stats import (
            _absolute_aa_to_relative_rot6d,
            _force_identity_rot6d_stats,
        )

        if len(self) < 2:
            raise ValueError("training statistics require at least two planning observations")

        action_stats, state_stats = RunningQuantileStats(), RunningQuantileStats()
        for index in range(len(self)):
            row = self.base_dataset.get_raw_item(index)
            window, padding = self._window(int(row["episode_index"]))
            current = window[1]
            targets = window[1:][~padding[1:]]
            relative = _absolute_aa_to_relative_rot6d(np.broadcast_to(current, targets.shape), targets)
            action_stats.update(relative)
            state = _absolute_aa_to_relative_rot6d(np.broadcast_to(current, (2, 7)), window[:2])
            state_stats.update(state.reshape(1, 20))
        stats = {"action": action_stats.get_statistics(), "observation.state": state_stats.get_statistics()}
        if identity_rot6d:
            _force_identity_rot6d_stats(stats)
        return stats


def make_reach_anypoint_dataset(cfg, dataset_config=None, *, manifest=None, window_fps=None):
    """Example factory compatible with the standard trainer's dataset hook."""
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.transforms import ImageTransforms

    config = dataset_config or cfg.dataset
    policy = cfg.trainable_config
    if config.streaming or not isinstance(config.repo_id, str):
        raise ValueError("ReachAnyPoint requires a local non-streaming single dataset")
    if not getattr(policy, "use_umi_relative_ee", False) or policy.type not in {
        "act", "smolvla", "pi05", "multi_task_dit"
    }:
        raise ValueError("enable use_umi_relative_ee with an existing supported UMI policy")
    if not config.root:
        raise ValueError("dataset.root is required for planning annotations")
    chunk_size = getattr(policy, "chunk_size", None) or getattr(policy, "horizon", None)
    if not chunk_size or chunk_size < 1:
        raise ValueError("positive policy chunk_size/horizon is required")
    concat_target_mask = bool(getattr(policy, "concat_target_mask", False))
    if concat_target_mask and policy.type != "act":
        raise ValueError("target-mask conditioning is implemented for policy.type=act only")
    if manifest is None:
        manifest = json.loads((Path(config.root) / "annotations/reach_anypoint/manifest.json").read_text())
    if manifest.get("format") == "reach_anypoint_sroi_demonstrations":
        from .factory import _make_standard_dataset

        if getattr(policy, "reach_anypoint_full_trajectory", False):
            raise ValueError("continuous SROI actions require temporal queries")
        if concat_target_mask and config.image_transforms.enable:
            raise ValueError("disable unsynchronized RGB transforms for masked SROI demonstrations")
        base = _make_standard_dataset(cfg, dataset_config)
        return DemonstrationDataset(base, manifest) if concat_target_mask else base
    if getattr(policy, "drop_n_last_frames", 0):
        raise ValueError("set policy.drop_n_last_frames=0 for one-observation episodes")
    transforms = ImageTransforms(config.image_transforms) if config.image_transforms.enable else None
    base = LeRobotDataset(
        config.repo_id,
        root=config.root,
        episodes=config.episodes,
        delta_timestamps=None,
        image_transforms=transforms,
        revision=config.revision,
        video_backend=config.video_backend,
        return_uint8=True,
        tolerance_s=cfg.tolerance_s,
    )
    if tuple(base.meta.features["action"]["shape"]) != (7,):
        raise ValueError("on-disk action must be raw 7D")
    # One base row per observation is essential for sampler/index correspondence.
    lengths = np.asarray(base.meta.episodes["length"])
    if not np.all(lengths == 1):
        raise ValueError("ReachAnyPoint base episodes must each contain one observation")
    dataset = ReachAnyPointDataset(
        base, chunk_size, concat_target_mask=concat_target_mask, manifest=manifest,
        window_fps=window_fps,
        full_trajectory=getattr(policy, "reach_anypoint_full_trajectory", False),
    )
    if dataset_config is None:
        dataset.meta.stats.update(
            dataset.compute_relative_stats(
                identity_rot6d=bool(getattr(policy, "umi_rot6d_identity_norm", False))
            )
        )
    dataset.meta.info.features["action"] = {
        "dtype": "float32",
        "shape": [10],
        "names": ["dx", "dy", "dz", *[f"rot6d_{i}" for i in range(6)], "gripper"],
    }
    dataset.meta.info.features["observation.state"] = {
        "dtype": "float32",
        "shape": [20],
        "names": [f"umi_relative_state_{i}" for i in range(20)],
    }
    if config.use_imagenet_stats:
        from lerobot.utils.constants import IMAGENET_STATS

        for key in dataset.meta.camera_keys:
            dataset.meta.stats.setdefault(key, {}).update(
                {k: torch.tensor(v, dtype=torch.float32) for k, v in IMAGENET_STATS.items()}
            )
    if concat_target_mask:
        # Model-facing metadata only: the base files keep their RGB video and three-channel statistics.
        dataset.enable_mask_metadata()
    return dataset

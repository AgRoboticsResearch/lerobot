"""Statistics for UMI-style, processor-derived EE actions and state."""

from __future__ import annotations

import logging

import numpy as np

from lerobot.datasets.compute_stats import RunningQuantileStats
from lerobot.utils.constants import ACTION

EE_KEY = "observation.ee"

logger = logging.getLogger(__name__)


def _axis_angle_to_matrix(axis_angle: np.ndarray) -> np.ndarray:
    theta = np.linalg.norm(axis_angle, axis=-1, keepdims=True).clip(min=1e-7)
    axis = axis_angle / theta
    kx, ky, kz = axis[..., 0], axis[..., 1], axis[..., 2]
    zeros = np.zeros_like(kx)
    skew = np.stack(
        [zeros, -kz, ky, kz, zeros, -kx, -ky, kx, zeros], axis=-1
    ).reshape(*axis_angle.shape[:-1], 3, 3)
    identity = np.eye(3, dtype=axis_angle.dtype)
    return identity + np.sin(theta)[..., None] * skew + (1 - np.cos(theta)[..., None]) * (
        skew @ skew
    )


def _absolute_aa_to_relative_rot6d(reference: np.ndarray, target: np.ndarray) -> np.ndarray:
    reference_rotation = _axis_angle_to_matrix(reference[..., 3:6])
    target_rotation = _axis_angle_to_matrix(target[..., 3:6])
    reference_rotation_t = np.swapaxes(reference_rotation, -2, -1)
    relative_rotation = reference_rotation_t @ target_rotation
    relative_translation = (
        reference_rotation_t @ (target[..., :3] - reference[..., :3])[..., None]
    )[..., 0]
    rot6d = relative_rotation[..., :2, :].copy().reshape(*relative_rotation.shape[:-2], 6)
    return np.concatenate([relative_translation, rot6d, target[..., 6:7]], axis=-1)


def _valid_query_starts(episode_indices: np.ndarray, query_length: int) -> np.ndarray:
    """Return starts for contiguous ``[t-1, t, ..., t+chunk-1]`` queries."""
    starts: list[np.ndarray] = []
    for episode in np.unique(episode_indices):
        indices = np.flatnonzero(episode_indices == episode)
        if len(indices) < query_length:
            continue
        candidates = indices[: len(indices) - query_length + 1]
        ends = indices[query_length - 1 :]
        starts.append(candidates[ends - candidates == query_length - 1])
    return np.concatenate(starts) if starts else np.empty(0, dtype=np.int64)


# rot6d lives at action dims [3:9] within [pos(3), rot6d(6), gripper(1)]. The derived
# 20D state stacks two such poses, so rot6d repeats at [3:9] and [13:19].
_ROT6D_ACTION_SLICES: tuple[slice, ...] = (slice(3, 9),)
_ROT6D_STATE_SLICES: tuple[slice, ...] = (slice(3, 9), slice(13, 19))

# Statistics that make every NormalizationMode a no-op on a dimension: MIN_MAX needs
# min=-1/max=1; QUANTILES/QUANTILE10 need q01=q10=-1, q90=q99=1; MEAN_STD needs
# mean=0/std=1. (q50 and count are unused by the normalizer.)
_IDENTITY_ROT6D_STATS: dict[str, float] = {
    "mean": 0.0,
    "std": 1.0,
    "min": -1.0,
    "max": 1.0,
    "q01": -1.0,
    "q10": -1.0,
    "q90": 1.0,
    "q99": 1.0,
}


def _force_identity_rot6d_stats(stats: dict[str, dict[str, np.ndarray]]) -> None:
    """Overwrite rot6d statistics in place so normalization leaves rotation unchanged.

    rot6d entries are rotation-matrix rows already bounded in [-1, 1]. Scaling them
    with per-dimension min/max or quantiles distorts their coupled geometry and, for
    near-identity relative rotations, over-weights the near-constant diagonal
    components. Forcing identity makes the normalizer a no-op on rotation, matching
    canonical UMI. See ``examples/umi_relative_ee/rotation_normalization.md``.
    """
    for key, slices in (
        (ACTION, _ROT6D_ACTION_SLICES),
        ("observation.state", _ROT6D_STATE_SLICES),
    ):
        feature_stats = stats.get(key)
        if not feature_stats:
            continue
        for stat_name, value in _IDENTITY_ROT6D_STATS.items():
            array = feature_stats.get(stat_name)
            if array is None:
                continue
            for sl in slices:
                array[sl] = value


def _valid_ee_anchors(episode_indices: np.ndarray, chunk_size: int) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(anchors, prev_indices)`` matching the ``ee_pair`` dataloader contract.

    With ``drop_n_last_frames = chunk_size``, valid anchors in an episode of length ``T``
    are local frames ``t = 0 .. T - chunk_size - 1`` so targets ``ee[t+1 .. t+chunk_size]``
    are always real frames. At ``t = 0``, the dataloader copy-pads ``t - 1`` to frame ``0``
    (zero initial velocity).
    """
    anchors_list: list[np.ndarray] = []
    prev_list: list[np.ndarray] = []
    for episode in np.unique(episode_indices):
        indices = np.flatnonzero(episode_indices == episode)
        if len(indices) < chunk_size + 1:
            continue
        anchors = indices[: len(indices) - chunk_size]
        ends = indices[chunk_size:]
        contiguous = ends - anchors == chunk_size
        anchors = anchors[contiguous]
        if len(anchors) == 0:
            continue
        prev = np.empty_like(anchors)
        prev[0] = anchors[0]
        prev[1:] = anchors[:-1]
        anchors_list.append(anchors)
        prev_list.append(prev)
    if not anchors_list:
        empty = np.empty(0, dtype=np.int64)
        return empty, empty
    return np.concatenate(anchors_list), np.concatenate(prev_list)


def compute_umi_relative_ee_stats(
    hf_dataset,
    chunk_size: int,
    identity_rot6d: bool = False,
    use_ee_column: bool = False,
) -> dict[str, dict[str, np.ndarray]]:
    """Compute stats for the exact tensors produced by the UMI processors.

    When ``use_ee_column=True`` (the ``ee_pair`` chain used by ACT and Diffusion),
    reads ``observation.ee`` directly so base = ``ee[t]``, targets = ``ee[t+1..t+chunk]``
    (no identity target at index 0), and state = ``[ee[max(t-1, ep_start)], ee[t]]``.

    When ``use_ee_column=False`` (legacy ``action_derived`` chain used by SmolVLA /
    pi0.5 / MultiTaskDiT), reads ``action`` where the second queried action is both
    the chunk base and the identity target at index 0.
    """
    episode_indices = np.asarray(hf_dataset["episode_index"])
    action_stats = RunningQuantileStats()
    state_stats = RunningQuantileStats()
    offsets = np.arange(1, chunk_size + 1)

    if use_ee_column:
        if EE_KEY not in hf_dataset.column_names:
            raise ValueError(
                f"UMI ee_pair stats require '{EE_KEY}' column in dataset, "
                f"available columns: {hf_dataset.column_names}"
            )
        ee = np.asarray(hf_dataset[EE_KEY], dtype=np.float32)
        if ee.ndim != 2 or ee.shape[1] != 7:
            raise ValueError(
                f"UMI relative EE requires '{EE_KEY}' shape [frames, 7] with "
                f"[xyz, axis-angle, gripper], got {ee.shape}"
            )
        anchors, prev_indices = _valid_ee_anchors(episode_indices, chunk_size)
        if len(anchors) == 0:
            raise ValueError(
                f"No episode contains the required {chunk_size + 1} contiguous frames "
                f"for chunk_size={chunk_size}"
            )

        logger.info("Computing UMI relative-EE stats (ee_pair) from %d valid chunks", len(anchors))
        for batch_start in range(0, len(anchors), 20_000):
            batch_anchors = anchors[batch_start : batch_start + 20_000]
            batch_prev = prev_indices[batch_start : batch_start + 20_000]
            base = ee[batch_anchors]
            targets = ee[batch_anchors[:, None] + offsets[None, :]]
            expanded_base = np.broadcast_to(base[:, None, :], targets.shape)
            relative_actions = _absolute_aa_to_relative_rot6d(expanded_base, targets)
            action_stats.update(relative_actions)

            state_pair = np.stack([ee[batch_prev], base], axis=1)
            state_base = np.broadcast_to(base[:, None, :], state_pair.shape)
            relative_state = _absolute_aa_to_relative_rot6d(state_base, state_pair).reshape(-1, 20)
            state_stats.update(relative_state)
    else:
        actions = np.asarray(hf_dataset[ACTION], dtype=np.float32)
        if actions.ndim != 2 or actions.shape[1] != 7:
            raise ValueError(
                "UMI relative EE requires action shape [frames, 7] with "
                f"[xyz, axis-angle, gripper], got {actions.shape}"
            )
        starts = _valid_query_starts(episode_indices, chunk_size + 1)
        if len(starts) == 0:
            raise ValueError(
                f"No episode contains the required {chunk_size + 1} contiguous frames "
                f"for chunk_size={chunk_size}"
            )

        logger.info("Computing UMI relative-EE stats (action_derived) from %d valid chunks", len(starts))
        # Keep temporary [num_chunks, chunk_size, 7] arrays bounded on large datasets.
        for batch_start in range(0, len(starts), 20_000):
            batch = starts[batch_start : batch_start + 20_000]
            base = actions[batch + 1]
            targets = actions[batch[:, None] + offsets[None, :]]
            expanded_base = np.broadcast_to(base[:, None, :], targets.shape)
            relative_actions = _absolute_aa_to_relative_rot6d(expanded_base, targets)
            action_stats.update(relative_actions)

            state_pair = np.stack([actions[batch], base], axis=1)
            state_base = np.broadcast_to(base[:, None, :], state_pair.shape)
            relative_state = _absolute_aa_to_relative_rot6d(state_base, state_pair).reshape(-1, 20)
            state_stats.update(relative_state)

    stats = {
        ACTION: action_stats.get_statistics(),
        "observation.state": state_stats.get_statistics(),
    }
    if identity_rot6d:
        _force_identity_rot6d_stats(stats)
        logger.info(
            "UMI relative-EE: rot6d action/state stats forced to identity "
            "(rotation left unnormalized)"
        )
    return stats

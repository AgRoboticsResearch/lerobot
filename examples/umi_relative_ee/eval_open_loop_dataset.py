#!/usr/bin/env python
"""Policy-neutral open-loop evaluation for UMI relative-EE checkpoints.

This evaluator works with ACT, Diffusion Policy, SmolVLA, and π0.5. It feeds recorded observations
to the policy, decodes each predicted chunk through the checkpoint's saved
postprocessor, and compares the resulting absolute 7D poses with ground truth.

By default every episode is evaluated at 10 evenly spaced, non-padded query
frames. Use ``--episode_indices`` to select a subset explicitly.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch

from lerobot.configs.policies import PreTrainedConfig
from lerobot.datasets.dataset_metadata import LeRobotDatasetMetadata
from lerobot.datasets.factory import resolve_delta_timestamps
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.factory import get_policy_class, make_pre_post_processors
from lerobot.processor.umi_relative_ee_processor import axis_angle_to_matrix
from lerobot.utils.collate import lerobot_collate_fn

logger = logging.getLogger(__name__)

ACTION = "action"
CAMERA_KEY = "observation.images.camera"
DEFAULT_TASK = "pick the strawberry"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pretrained_path", required=True)
    parser.add_argument("--dataset_root", required=True)
    parser.add_argument("--repo_id", default=None)
    parser.add_argument(
        "--episode_indices",
        type=int,
        nargs="+",
        default=None,
        help="Episodes to evaluate. Omit to evaluate every episode in the dataset.",
    )
    parser.add_argument(
        "--samples_per_episode",
        type=int,
        default=10,
        help="Evenly spaced valid query frames per episode (default: 10).",
    )
    parser.add_argument("--task", default=DEFAULT_TASK)
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--video_backend",
        default="pyav",
        choices=("pyav", "torchcodec"),
        help="Decoder backend. PyAV is pinned by default to match the 1459 baseline.",
    )
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--num_steps", type=int, default=None)
    parser.add_argument(
        "--query_min_action_offset",
        type=int,
        default=None,
        help="Override the minimum action delta index used to choose valid query frames.",
    )
    parser.add_argument(
        "--query_max_action_offset",
        type=int,
        default=None,
        help="Override the maximum action delta index used to choose valid query frames.",
    )
    parser.add_argument(
        "--legacy_full_action_noise",
        action="store_true",
        help="Deprecated for SmolVLA/π0.5; disables padded masking only for legacy π0 evaluation.",
    )
    parser.add_argument(
        "--output_dir",
        default=None,
        help="Defaults to outputs/research_report/eval_<datetime> so standalone runs don't clobber.",
    )
    parser.add_argument(
        "--eval_horizon",
        type=int,
        default=None,
        help="Truncate predicted and GT chunks to the first N steps before scoring "
        "(e.g. 10 to compare a 30-step policy against a 10-step-horizon model "
        "on equal footing). None = score the full chunk.",
    )
    parser.add_argument(
        "--stability_eval",
        action="store_true",
        help=(
            "Cross-query prediction-stability mode: for each pair anchor t and each "
            "re-query interval k (frames), query the policy at t and t+k with the same "
            "inference seed and measure the disagreement of the two decoded chunks on "
            "their overlapping future timestamps — the async-replan consistency that "
            "the canonical sparse single queries cannot see. Writes "
            "<...>_stability_metrics.json instead of the canonical metrics file."
        ),
    )
    parser.add_argument(
        "--stability_intervals",
        default="1,5,10",
        help="Comma-separated re-query intervals in frames for --stability_eval.",
    )
    parser.add_argument(
        "--cross_frame_mse_eval",
        action="store_true",
        help=(
            "Direct adjacent-frame prediction-change mode: query independently at t and t+1, "
            "compare the decoded chunks index-for-index over --eval_horizon (or the full chunk), "
            "and report normalized-action, XYZ, rotation-vector, and gripper MSE. The two calls "
            "use different deterministic seeds, so stochastic sampler variation is included."
        ),
    )
    parser.add_argument(
        "--cross_frame_mse_horizons",
        default=None,
        help=(
            "Comma-separated horizons computed from the same t/t+1 prediction pair in "
            "--cross_frame_mse_eval (for example 10,30). Overrides --eval_horizon."
        ),
    )
    return parser.parse_args()


def choose_query_indices(
    episode_records: list[dict[str, Any]],
    episode_indices: list[int],
    min_action_offset: int,
    max_action_offset: int,
    samples_per_episode: int,
) -> list[tuple[int, int, int]]:
    """Return ``(dataset_index, episode_index, frame_index)`` query locations.

    Every requested action offset relative to local frame ``t`` must remain in
    the episode. Explicit bounds let a multi-policy evaluation use the common
    intersection even when policies request different action horizons.
    """
    if samples_per_episode <= 0:
        raise ValueError("samples_per_episode must be positive")
    if min_action_offset > max_action_offset:
        raise ValueError("min_action_offset must not exceed max_action_offset")

    selected: list[tuple[int, int, int]] = []
    for episode_index in episode_indices:
        record = episode_records[episode_index]
        first_frame = max(0, -min_action_offset)
        last_frame = int(record["length"]) - 1 - max_action_offset
        if last_frame < first_frame:
            logger.warning(
                "Skipping episode %d: length=%d is too short for action offsets [%d, %d]",
                episode_index,
                record["length"],
                min_action_offset,
                max_action_offset,
            )
            continue
        count = min(samples_per_episode, last_frame - first_frame + 1)
        local_frames = np.linspace(first_frame, last_frame, num=count, dtype=np.int64)
        for frame_index in np.unique(local_frames):
            selected.append(
                (
                    int(record["dataset_from_index"]) + int(frame_index),
                    episode_index,
                    int(frame_index),
                )
            )
    return selected


def predict_chunk_at_frame(
    dataset,
    dataset_index: int,
    frame_index: int,
    seed: int,
    policy,
    preprocessor,
    postprocessor,
    device: torch.device,
    task: str,
) -> tuple[torch.Tensor, torch.Tensor, float]:
    """Fetch, preprocess, and decode one query frame's predicted chunk.

    Execution core of the stability evaluation (the canonical loop keeps its
    own inline copy so its behavior stays byte-identical): full processor and
    policy reset per query — independent queries, no cross-chunk state —
    seeded before inference, decoded to absolute [xyz, rotvec, gripper] poses.
    """
    batch = lerobot_collate_fn([dataset[dataset_index]])
    if CAMERA_KEY in batch and batch[CAMERA_KEY].dtype == torch.uint8:
        batch[CAMERA_KEY] = batch[CAMERA_KEY].to(torch.float32) / 255.0
    if not batch.get("task"):
        batch["task"] = [task]
    ground_truth = batch[ACTION][0, 1:].to(torch.float32).cpu()
    padding = batch.get("action_is_pad")
    if padding is not None and bool(padding.any()):
        raise RuntimeError(f"Internal sampling error: frame {frame_index} is padded")
    preprocessor.reset()
    postprocessor.reset()
    if hasattr(policy, "reset"):
        policy.reset()
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    with torch.no_grad():
        processed = preprocessor(batch)
        processed.pop(ACTION, None)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        start = time.perf_counter()
        predicted_model = policy.predict_action_chunk(processed)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        seconds = time.perf_counter() - start
        predicted = postprocessor(predicted_model).squeeze(0).to(torch.float32).cpu()
    return predicted, ground_truth, seconds


def run_stability_eval(
    args,
    metadata,
    dataset,
    policy,
    preprocessor,
    postprocessor,
    device: torch.device,
    model_path: str,
    policy_config,
    episode_indices: list[int],
    query_min_action_offset: int,
    query_max_action_offset: int,
    dataset_root,
    repo_id: str,
) -> None:
    """Cross-query prediction-stability evaluation (§: replan consistency).

    For each anchor t and re-query interval k the policy is queried at t and
    t+k (same seed, so stochastic heads share their sampler realization) and
    the two decoded chunks are compared on their overlapping future
    timestamps: predicted[i] is the pose for t+1+i, so chunk_a[k:] aligns
    with chunk_b[:len-k].
    """
    intervals = [int(k) for k in args.stability_intervals.split(",") if k.strip()]
    if not intervals or any(k < 1 for k in intervals):
        raise ValueError(f"stability intervals must be positive ints, got {args.stability_intervals!r}")
    # Both members of a pair must keep the full action window in-episode.
    anchors = choose_query_indices(
        metadata.episodes,
        episode_indices,
        query_min_action_offset,
        query_max_action_offset + max(intervals),
        args.samples_per_episode,
    )
    if not anchors:
        raise ValueError("No valid stability anchors were found")
    logger.info(
        "Stability eval: %d anchors × intervals %s on %d episodes",
        len(anchors),
        intervals,
        len({ep for _, ep, _ in anchors}),
    )

    samples: list[dict[str, float]] = []
    inference_seconds: list[float] = []
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    pair_index = 0
    for anchor_i, (dataset_index, episode_index, anchor_frame) in enumerate(anchors):
        for interval in intervals:
            pair_index += 1
            seed = args.seed + pair_index  # same realization for both members
            chunk_a, _, sec_a = predict_chunk_at_frame(
                dataset,
                dataset_index,
                anchor_frame,
                seed,
                policy,
                preprocessor,
                postprocessor,
                device,
                args.task,
            )
            chunk_b, _, sec_b = predict_chunk_at_frame(
                dataset,
                dataset_index + interval,
                anchor_frame + interval,
                seed,
                policy,
                preprocessor,
                postprocessor,
                device,
                args.task,
            )
            inference_seconds += [sec_a, sec_b]
            steps = min(len(chunk_a) - interval, len(chunk_b))
            if steps <= 0:
                continue
            aligned_a = chunk_a[interval : interval + steps]
            aligned_b = chunk_b[:steps]
            xyz_disagreement = torch.linalg.vector_norm(aligned_a[:, :3] - aligned_b[:, :3], dim=-1)
            rot_disagreement = rotation_error_deg(aligned_a, aligned_b)
            gripper_disagreement = (aligned_a[:, 6] - aligned_b[:, 6]).abs()
            samples.append(
                {
                    "episode_index": episode_index,
                    "anchor_frame": anchor_frame,
                    "interval": interval,
                    "overlap_steps": int(steps),
                    "xyz_overlap_mean_mm": float(xyz_disagreement.mean() * 1000.0),
                    "xyz_overlap_end_mm": float(xyz_disagreement[-1] * 1000.0),
                    "rotation_overlap_mean_deg": float(rot_disagreement.mean()),
                    "rotation_overlap_end_deg": float(rot_disagreement[-1]),
                    "gripper_overlap_mean": float(gripper_disagreement.mean()),
                }
            )
        if (anchor_i + 1) % 10 == 0 or anchor_i + 1 == len(anchors):
            logger.info("Completed stability anchors %d/%d", anchor_i + 1, len(anchors))

    metrics = (
        "xyz_overlap_mean_mm",
        "xyz_overlap_end_mm",
        "rotation_overlap_mean_deg",
        "rotation_overlap_end_deg",
        "gripper_overlap_mean",
    )
    summary: dict[str, dict] = {}
    for interval in sorted({s["interval"] for s in samples}):
        rows = [s for s in samples if s["interval"] == interval]
        by_episode: dict[int, list[dict]] = {}
        for row in rows:
            by_episode.setdefault(row["episode_index"], []).append(row)
        summary[str(interval)] = {
            "pairs": len(rows),
            "episodes": len(by_episode),
            **{m: float(np.mean([row[m] for row in rows])) for m in metrics},
        }

    report = {
        "mode": "stability",
        "policy_type": policy_config.type,
        "checkpoint": model_path,
        "dataset_root": str(dataset_root),
        "dataset_total_episodes": metadata.total_episodes,
        "requested_episode_indices": episode_indices,
        "anchors_per_episode": args.samples_per_episode,
        "stability_intervals": intervals,
        "query_action_offset_bounds": {
            "min": query_min_action_offset,
            "max": query_max_action_offset,
        },
        "seed": args.seed,
        "video_backend": args.video_backend,
        "control_fps": float(metadata.fps),
        "metric_definitions": {
            "xyz_overlap_mean_mm": "mean XYZ distance between the two queries' decoded predictions at matched overlapping future timestamps, mm",
            "xyz_overlap_end_mm": "XYZ disagreement at the last overlapping timestamp, mm",
            "rotation_overlap_mean_deg": "mean SO(3) geodesic disagreement over the overlap, deg",
            "rotation_overlap_end_deg": "rotation disagreement at the last overlapping timestamp, deg",
            "gripper_overlap_mean": "mean |gripper difference| over the overlap",
            "seeding": "both members of a pair share one inference seed, so stochastic heads share their sampler realization — disagreement isolates the conditioning (observation) change",
        },
        "inference_latency_seconds": summarize_inference_latency(inference_seconds),
        "cuda_peak_memory_bytes": (
            torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None
        ),
        "summary": summary,
        "samples": samples,
    }
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_name = f"{Path(model_path).parents[2].name}_{Path(model_path).parent.name}"
    report_path = output_dir / f"{checkpoint_name}_stability_metrics.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    logger.info("Saved %s", report_path)
    print(json.dumps(report["summary"], indent=2))


def run_cross_frame_mse_eval(
    args,
    metadata,
    dataset,
    policy,
    preprocessor,
    postprocessor,
    device: torch.device,
    model_path: str,
    policy_config,
    episode_indices: list[int],
    query_min_action_offset: int,
    query_max_action_offset: int,
    dataset_root,
) -> None:
    """Direct same-index MSE between chunks independently predicted at t and t+1.

    This intentionally performs no future-timestamp alignment and no anchor
    compensation. It measures the total change in the decoded prediction,
    including the changed current-pose anchor and stochastic sampler variation.
    """
    if args.cross_frame_mse_horizons:
        horizons = sorted({int(value) for value in args.cross_frame_mse_horizons.split(",")})
        if not horizons or horizons[0] <= 0:
            raise ValueError("--cross_frame_mse_horizons must contain positive integers")
    elif args.eval_horizon is not None:
        horizons = [args.eval_horizon]
    else:
        horizons = [None]
    maximum_horizon = None if horizons == [None] else max(horizons)
    anchors = choose_query_indices(
        metadata.episodes,
        episode_indices,
        query_min_action_offset,
        query_max_action_offset + 1,
        args.samples_per_episode,
    )
    if not anchors:
        raise ValueError("No valid adjacent-frame MSE anchors were found")
    logger.info(
        "Cross-frame MSE eval: %d adjacent t/t+1 pairs on %d episodes, horizons=%s",
        len(anchors),
        len({episode for _, episode, _ in anchors}),
        horizons,
    )

    samples: list[dict[str, float]] = []
    deltas: list[torch.Tensor] = []
    rotation_geodesics: list[torch.Tensor] = []
    ground_truths: list[torch.Tensor] = []
    inference_seconds: list[float] = []
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    for pair_index, (dataset_index, episode_index, anchor_frame) in enumerate(anchors):
        seed_a = args.seed + 2 * pair_index
        seed_b = seed_a + 1
        chunk_a, ground_truth, sec_a = predict_chunk_at_frame(
            dataset,
            dataset_index,
            anchor_frame,
            seed_a,
            policy,
            preprocessor,
            postprocessor,
            device,
            args.task,
        )
        chunk_b, _, sec_b = predict_chunk_at_frame(
            dataset,
            dataset_index + 1,
            anchor_frame + 1,
            seed_b,
            policy,
            preprocessor,
            postprocessor,
            device,
            args.task,
        )
        inference_seconds += [sec_a, sec_b]
        steps = min(len(chunk_a), len(chunk_b), len(ground_truth))
        if maximum_horizon is not None and steps < maximum_horizon:
            raise ValueError(
                f"Checkpoint {model_path} provides only {steps} comparable steps; "
                f"requested horizon {maximum_horizon}"
            )
        if maximum_horizon is not None:
            steps = maximum_horizon
        if steps <= 0:
            continue
        delta = chunk_a[:steps] - chunk_b[:steps]
        samples.append(
            {
                "episode_index": episode_index,
                "anchor_frame": anchor_frame,
                "chunk_steps": int(steps),
                "seed_t": seed_a,
                "seed_t_plus_1": seed_b,
            }
        )
        deltas.append(delta)
        rotation_geodesics.append(rotation_error_deg(chunk_a[:steps], chunk_b[:steps]))
        ground_truths.append(ground_truth[:steps])
        if (pair_index + 1) % 50 == 0 or pair_index + 1 == len(anchors):
            logger.info("Completed adjacent-frame pairs %d/%d", pair_index + 1, len(anchors))

    metrics = (
        "action_cross_frame_mse_normalized",
        "xyz_cross_frame_mse_mm2_per_dim",
        "rotvec_cross_frame_mse_deg2_per_dim",
        "rotation_geodesic_cross_frame_mse_deg2",
        "gripper_cross_frame_mse",
    )
    horizon_results = {}
    for horizon in horizons:
        horizon_key = "full" if horizon is None else str(horizon)
        horizon_steps = min(len(deltas[0]), horizon) if horizon is not None else len(deltas[0])
        scales = gt_quantile_scales([ground_truth[:horizon_steps] for ground_truth in ground_truths])
        horizon_samples = []
        for sample, delta, geodesic in zip(samples, deltas, rotation_geodesics, strict=True):
            delta = delta[:horizon_steps]
            normalized_delta = delta.to(torch.float32) / scales.to(torch.float32)
            xyz_delta_mm = delta[:, :3] * 1000.0
            rotvec_delta_deg = torch.rad2deg(delta[:, 3:6])
            horizon_samples.append(
                {
                    **sample,
                    "chunk_steps": horizon_steps,
                    "action_cross_frame_mse_normalized": float((normalized_delta**2).mean()),
                    "xyz_cross_frame_mse_mm2_per_dim": float((xyz_delta_mm**2).mean()),
                    "rotvec_cross_frame_mse_deg2_per_dim": float((rotvec_delta_deg**2).mean()),
                    "rotation_geodesic_cross_frame_mse_deg2": float((geodesic[:horizon_steps] ** 2).mean()),
                    "gripper_cross_frame_mse": float((delta[:, 6] ** 2).mean()),
                }
            )
        episode_rows: dict[int, list[dict[str, float]]] = defaultdict(list)
        for sample in horizon_samples:
            episode_rows[int(sample["episode_index"])].append(sample)
        episode_means = {
            episode: {metric: float(np.mean([sample[metric] for sample in rows])) for metric in metrics}
            for episode, rows in episode_rows.items()
        }
        episode_balanced = {
            metric: float(np.mean([row[metric] for row in episode_means.values()])) for metric in metrics
        }
        horizon_results[horizon_key] = {
            "normalization": {
                "definition": "per-dim decoded action difference / ((q99-q01)/2 of pooled anchor GT chunks)",
                "per_dim_half_ranges": [float(scale) for scale in scales],
            },
            "summary": {
                "num_episodes": len(episode_rows),
                "num_pairs": len(horizon_samples),
                "episode_balanced": episode_balanced,
                "episode_balanced_95ci": bootstrap_episode_confidence_intervals(episode_means, metrics),
                "per_episode": episode_means,
            },
            "samples": horizon_samples,
        }

    report = {
        "mode": "cross_frame_mse",
        "policy_type": policy_config.type,
        "checkpoint": model_path,
        "dataset_root": str(dataset_root),
        "dataset_total_episodes": metadata.total_episodes,
        "requested_episode_indices": episode_indices,
        "pairs_per_episode": args.samples_per_episode,
        "frame_interval": 1,
        "eval_horizons": horizons,
        "query_action_offset_bounds": {
            "min": query_min_action_offset,
            "max": query_max_action_offset,
        },
        "seed": args.seed,
        "pair_seed_strategy": "independent deterministic seeds: seed+2*i at t, seed+2*i+1 at t+1",
        "video_backend": args.video_backend,
        "control_fps": float(metadata.fps),
        "metric_definitions": {
            "comparison": "decoded chunks predicted at t and t+1 compared directly index-for-index; no timestamp alignment or anchor compensation",
            "action_cross_frame_mse_normalized": "mean squared difference over steps x 7 decoded action dimensions after division by pooled-GT q01-q99 half-ranges",
            "xyz_cross_frame_mse_mm2_per_dim": "mean squared XYZ component difference over steps x 3, mm^2",
            "rotvec_cross_frame_mse_deg2_per_dim": "mean squared raw rotation-vector component difference over steps x 3, deg^2",
            "rotation_geodesic_cross_frame_mse_deg2": "mean squared SO(3) geodesic disagreement over steps, deg^2",
            "gripper_cross_frame_mse": "mean squared gripper difference over steps",
        },
        "inference_latency_seconds": summarize_inference_latency(inference_seconds),
        "cuda_peak_memory_bytes": (
            torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None
        ),
        "confidence_interval_method": {
            "unit": "episode",
            "resamples": 10_000,
            "confidence": 0.95,
            "seed": 0,
        },
        "horizons": horizon_results,
    }
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_name = f"{Path(model_path).parents[2].name}_{Path(model_path).parent.name}"
    report_path = output_dir / f"{checkpoint_name}_cross_frame_mse_metrics.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    logger.info("Saved %s", report_path)
    print(
        json.dumps(
            {horizon: result["summary"]["episode_balanced"] for horizon, result in horizon_results.items()},
            indent=2,
        )
    )


def load_policy_and_processors(
    model_path: str,
    device: torch.device,
    legacy_full_action_noise: bool = False,
):
    policy_config = PreTrainedConfig.from_pretrained(model_path)
    if not getattr(policy_config, "use_umi_relative_ee", False):
        raise ValueError(f"{model_path} is not a UMI relative-EE checkpoint")

    if policy_config.type in {"smolvla", "pi05"}:
        policy_config.mask_padded_action_dims_at_inference = False
    elif policy_config.type == "pi0":
        policy_config.mask_padded_action_dims_at_inference = not legacy_full_action_noise

    if (Path(model_path) / "adapter_config.json").exists():
        from peft import PeftConfig, PeftModel

        peft_config = PeftConfig.from_pretrained(model_path)
        base_name = peft_config.base_model_name_or_path
        if not base_name:
            raise ValueError("LoRA adapter_config.json has no base_model_name_or_path")
        policy_class = get_policy_class(policy_config.type)
        policy = policy_class.from_pretrained(base_name, config=policy_config)
        policy = PeftModel.from_pretrained(policy, model_path, config=peft_config)
    else:
        policy_class = get_policy_class(policy_config.type)
        policy = policy_class.from_pretrained(model_path, local_files_only=True)

    core_policy = policy.get_base_model() if hasattr(policy, "get_base_model") else policy
    if policy_config.type in {"smolvla", "pi05"}:
        core_policy.config.mask_padded_action_dims_at_inference = False
    elif policy_config.type == "pi0":
        core_policy.config.mask_padded_action_dims_at_inference = not legacy_full_action_noise

    policy.to(device).eval()
    policy_config.device = str(device)
    preprocessor, postprocessor = make_pre_post_processors(
        policy_cfg=policy_config,
        pretrained_path=model_path,
        preprocessor_overrides={"device_processor": {"device": str(device)}},
    )
    return policy, preprocessor, postprocessor, policy_config


def rotation_error_deg(predicted: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    predicted_rotation = axis_angle_to_matrix(predicted[..., 3:6])
    target_rotation = axis_angle_to_matrix(target[..., 3:6])
    relative = predicted_rotation.transpose(-2, -1) @ target_rotation
    cosine = ((relative.diagonal(dim1=-2, dim2=-1).sum(-1) - 1) / 2).clamp(-1, 1)
    return torch.rad2deg(torch.acos(cosine))


def _so3_angle_deg(matrix: torch.Tensor) -> torch.Tensor:
    """Geodesic angle (degrees) of a (..., 3, 3) rotation-matrix batch."""
    cosine = ((matrix.diagonal(dim1=-2, dim2=-1).sum(-1) - 1) / 2).clamp(-1.0, 1.0)
    return torch.rad2deg(torch.acos(cosine))


def within_chunk_second_difference(poses: torch.Tensor) -> dict[str, float]:
    """Within-chunk curvature proxy of a single predicted or GT chunk.

    This is the "jitter" metric: how much the per-step motion *changes* across the
    chunk. It is the **discrete second difference** ``x[t+2] - 2*x[t+1] + x[t]``
    (for rotation: the relative rotation between consecutive inter-step relative
    rotations) — i.e. an *acceleration/curvature* proxy, **not** a physical jerk
    (which is a third derivative), and it is **not** divided by ``dt**2``, so its
    units are deg/step² and m/step² rather than physical deg/s² and m/s².
    Historical JSON keys (``rot_jerk_deg`` / ``xyz_jerk_m``) are kept for compiler
    compatibility; the report labels this metric as the "second difference".
    Physical-unit velocity/acceleration/jerk live in ``within_chunk_dynamics``.

    Computed on one prediction in isolation (no cross-frame/open-loop
    accumulation). ~0 means a smooth, near-constant-velocity trajectory; large
    values mean the predicted action oscillates within the chunk — the wiggle
    seen in the video, which the endpoint accuracy metrics (``rotation_end_deg``
    etc.) cannot see.

    ``poses`` is ``[steps, 7]`` absolute ``[xyz, axis-angle, gripper]``.
    Returns rotation second difference (deg) and xyz second difference (m).
    """
    steps = poses.shape[0]
    if steps < 3:
        return {"rot_jerk_deg": 0.0, "xyz_jerk_m": 0.0}
    rot = axis_angle_to_matrix(poses[:, 3:6])  # [steps, 3, 3]
    step_rot = rot[:-1].transpose(-2, -1) @ rot[1:]  # inter-step rotation
    rot_jerk = _so3_angle_deg(step_rot[:-1].transpose(-2, -1) @ step_rot[1:]).mean()
    step_xyz = poses[1:, :3] - poses[:-1, :3]  # inter-step position delta
    xyz_jerk = (step_xyz[1:] - step_xyz[:-1]).norm(dim=-1).mean()
    return {"rot_jerk_deg": float(rot_jerk), "xyz_jerk_m": float(xyz_jerk)}


def within_chunk_dynamics(poses: torch.Tensor, dt: float) -> dict[str, float]:
    """Physical-unit velocity / acceleration / jerk of one predicted or GT chunk.

    Finite differences on the ``[steps, 7]`` absolute poses at control period
    ``dt`` (seconds): velocity = first difference / dt, acceleration = second
    difference / dt², jerk = **third** difference / dt³. Rotation uses the
    magnitude of the inter-step SO(3) rotation as angular speed, then finite
    differences of that scalar — so ``rot_jerk_deg_s3`` is the physical angular
    jerk magnitude in deg/s³, and ``xyz_jerk_m_s3`` the translational jerk
    magnitude in m/s³. Means are over the chunk.

    Returns zeros when the chunk is too short for the given derivative order.
    """
    steps = poses.shape[0]
    out = {
        "rot_vel_deg_s": 0.0,
        "rot_accel_deg_s2": 0.0,
        "rot_jerk_deg_s3": 0.0,
        "xyz_vel_m_s": 0.0,
        "xyz_accel_m_s2": 0.0,
        "xyz_jerk_m_s3": 0.0,
    }
    if dt <= 0:
        raise ValueError(f"dt must be positive, got {dt}")
    if steps >= 2:
        rot = axis_angle_to_matrix(poses[:, 3:6])  # [steps, 3, 3]
        step_rot = rot[:-1].transpose(-2, -1) @ rot[1:]
        omega = _so3_angle_deg(step_rot) / dt  # angular speed per step, deg/s
        step_xyz = (poses[1:, :3] - poses[:-1, :3]) / dt  # m/s vectors
        out["rot_vel_deg_s"] = float(omega.mean())
        out["xyz_vel_m_s"] = float(step_xyz.norm(dim=-1).mean())
        if steps >= 3:
            alpha = (omega[1:] - omega[:-1]) / dt  # deg/s², signed scalars
            accel = (step_xyz[1:] - step_xyz[:-1]) / dt  # m/s² vectors
            out["rot_accel_deg_s2"] = float(alpha.abs().mean())
            out["xyz_accel_m_s2"] = float(accel.norm(dim=-1).mean())
            if steps >= 4:
                jerk_rot = (alpha[1:] - alpha[:-1]) / dt  # deg/s³, signed scalars
                jerk_xyz = (accel[1:] - accel[:-1]) / dt  # m/s³ vectors
                out["rot_jerk_deg_s3"] = float(jerk_rot.abs().mean())
                out["xyz_jerk_m_s3"] = float(jerk_xyz.norm(dim=-1).mean())
    return out


def per_component_l1_mse(predicted: torch.Tensor, ground_truth: torch.Tensor) -> dict[str, float]:
    """Component-wise L1/MSE over steps x dims — the action-space sense the
    training objectives (ACT L1, flow velocity-MSE) optimize.

    Distinct from the per-step norm-based chunk means: the xyz per-dim MSE is
    the norm-based chunk MSE divided by 3. Gripper is single-dim, so its L1/MSE
    are already ``gripper_chunk_mean``/``gripper_chunk_mse``. The rotvec metrics
    act on the raw axis-angle components in deg with no geodesic wraparound
    correction — exactly what a component-wise loss would see (safe here: the
    relative-EE rotations are near-identity, far from the +-pi wrap).

    ``predicted``/``ground_truth`` are ``[steps, 7]`` absolute
    ``[xyz, axis-angle, gripper]`` chunks.
    """
    xyz_delta = predicted[:, :3] - ground_truth[:, :3]
    rotvec_delta_deg = torch.rad2deg(predicted[:, 3:6] - ground_truth[:, 3:6])
    return {
        "xyz_l1_per_dim_m": float(xyz_delta.abs().mean()),
        "xyz_mse_per_dim_m2": float((xyz_delta**2).mean()),
        "rotvec_l1_per_dim_deg": float(rotvec_delta_deg.abs().mean()),
        "rotvec_mse_per_dim_deg2": float((rotvec_delta_deg**2).mean()),
    }


def gt_quantile_scales(ground_truths: list[torch.Tensor]) -> torch.Tensor:
    """Per-dim (q99 - q01)/2 half-ranges of the pooled ground-truth chunks.

    These define the protocol-fixed "normalized action units" for
    ``accuracy_at_tau``: dividing a per-dim error by this scale maps q01 to -1
    and q99 to +1, the same convention as π0.5's quantile normalization. The
    scales come from this evaluation's own GT queries (a fixed, published set),
    NOT from any model's training normalization, so accuracy@tau stays
    comparable across models whose training normalizations differ (ACT MIN_MAX
    vs π0.5/openpi quantile).
    """
    pooled = torch.cat(list(ground_truths), dim=0).to(torch.float32)
    q01 = torch.quantile(pooled, 0.01, dim=0)
    q99 = torch.quantile(pooled, 0.99, dim=0)
    return ((q99 - q01) / 2).clamp_min(1e-9)


def accuracy_at_tau(
    predicted: torch.Tensor,
    ground_truth: torch.Tensor,
    scales: torch.Tensor,
    taus: tuple[float, ...] = (0.5, 0.1),
) -> dict[str, float]:
    """π0.5-style thresholded accuracy: the fraction of action dimensions
    (over steps x dims) whose error falls within tau of the ground truth in
    normalized action units, reported at tau = 0.5 (motion-intent level) and
    tau = 0.1 (movement-precision level).

    ``scales`` is the per-dim half-range from ``gt_quantile_scales``; the
    comparison is inclusive (error <= tau). Component views follow the
    ``per_component_l1_mse`` split; gripper contributes only to the overall
    ``action_`` accuracy. Raw axis-angle components, no geodesic wraparound
    correction — the component-wise sense, as in the L1/MSE metrics.
    """
    normalized_error = (predicted - ground_truth).abs().to(torch.float32) / scales.to(torch.float32)
    groups = {"action": slice(None), "xyz": slice(0, 3), "rotvec": slice(3, 6)}
    metrics: dict[str, float] = {}
    for group, columns in groups.items():
        for tau in taus:
            key = f"{group}_acc_at_{str(tau).replace('.', 'p')}"
            metrics[key] = float((normalized_error[:, columns] <= tau).to(torch.float32).mean())
    return metrics


def bootstrap_episode_confidence_intervals(
    episode_means: dict[int, dict[str, float]],
    metric_names: tuple[str, ...],
    *,
    confidence: float = 0.95,
    num_resamples: int = 10_000,
    seed: int = 0,
) -> dict[str, dict[str, float]]:
    """Bootstrap episode-balanced means, treating episodes as independent units."""
    if not 0 < confidence < 1:
        raise ValueError("confidence must be between 0 and 1")
    if num_resamples <= 0:
        raise ValueError("num_resamples must be positive")

    values = np.asarray(
        [[row[name] for name in metric_names] for row in episode_means.values()], dtype=np.float64
    )
    if len(values) == 0:
        raise ValueError("No episode means were provided")
    rng = np.random.default_rng(seed)
    resampled_indices = rng.integers(0, len(values), size=(num_resamples, len(values)))
    resampled_means = values[resampled_indices].mean(axis=1)
    tail = (1 - confidence) / 2
    lower, upper = np.quantile(resampled_means, [tail, 1 - tail], axis=0)
    return {
        name: {"low": float(lower[index]), "high": float(upper[index])}
        for index, name in enumerate(metric_names)
    }


def summarize(samples: list[dict[str, float]]) -> dict[str, Any]:
    if not samples:
        raise ValueError("No samples were evaluated")

    metric_names = (
        "rotation_chunk_mean_deg",
        "rotation_chunk_rmse_deg",
        "rotation_chunk_mse_deg2",
        "rotation_end_deg",
        "xyz_chunk_mean_m",
        "xyz_chunk_rmse_m",
        "xyz_chunk_mse_m2",
        "xyz_end_m",
        "gripper_chunk_mean",
        "gripper_chunk_rmse",
        "gripper_chunk_mse",
        "gripper_end",
        "xyz_l1_per_dim_m",
        "xyz_mse_per_dim_m2",
        "rotvec_l1_per_dim_deg",
        "rotvec_mse_per_dim_deg2",
        "action_acc_at_0p5",
        "action_acc_at_0p1",
        "xyz_acc_at_0p5",
        "xyz_acc_at_0p1",
        "rotvec_acc_at_0p5",
        "rotvec_acc_at_0p1",
        "rot_jerk_deg",
        "xyz_jerk_m",
        "gt_rot_jerk_deg",
        "gt_xyz_jerk_m",
        "rot_vel_deg_s",
        "rot_accel_deg_s2",
        "rot_jerk_deg_s3",
        "xyz_vel_m_s",
        "xyz_accel_m_s2",
        "xyz_jerk_m_s3",
        "gt_rot_vel_deg_s",
        "gt_rot_accel_deg_s2",
        "gt_rot_jerk_deg_s3",
        "gt_xyz_vel_m_s",
        "gt_xyz_accel_m_s2",
        "gt_xyz_jerk_m_s3",
    )
    episode_samples: dict[int, list[dict[str, float]]] = defaultdict(list)
    for sample in samples:
        episode_samples[int(sample["episode_index"])].append(sample)

    frame_weighted = {name: float(np.mean([sample[name] for sample in samples])) for name in metric_names}
    episode_means = {
        episode: {name: float(np.mean([sample[name] for sample in rows])) for name in metric_names}
        for episode, rows in episode_samples.items()
    }
    episode_balanced = {
        name: float(np.mean([row[name] for row in episode_means.values()])) for name in metric_names
    }
    confidence_intervals = bootstrap_episode_confidence_intervals(episode_means, metric_names)
    return {
        "num_episodes": len(episode_samples),
        "num_samples": len(samples),
        "primary_metric": "episode_balanced.rot_jerk_deg",
        "episode_balanced": episode_balanced,
        "episode_balanced_95ci": confidence_intervals,
        "confidence_interval_method": {
            "unit": "episode",
            "resamples": 10_000,
            "confidence": 0.95,
            "seed": 0,
        },
        "sample_weighted": frame_weighted,
        "per_episode": episode_means,
    }


def summarize_inference_latency(seconds: list[float]) -> dict[str, float | int]:
    """Summarize synchronized policy-only latency, excluding one cold call."""
    if not seconds:
        raise ValueError("No inference timings were provided")
    warm = np.asarray(seconds[1:] if len(seconds) > 1 else seconds, dtype=np.float64)
    return {
        "num_warm_samples": len(warm),
        "cold_seconds": seconds[0],
        "mean_seconds": float(warm.mean()),
        "median_seconds": float(np.median(warm)),
        "p95_seconds": float(np.quantile(warm, 0.95)),
    }


def inference_step_field(policy_config: PreTrainedConfig) -> str:
    """Resolve the effective sampler-step field for a loaded policy config."""
    if policy_config.type == "act":
        objective = getattr(policy_config, "action_objective", "l1")
        if objective == "flow_matching":
            return "flow_num_inference_steps"
        if objective == "diffusion":
            return "diffusion_num_inference_steps"
    if policy_config.type in {
        "diffusion",
        "dino_flow",
        "corp",
        "umi_official_dp",
        "umi_official_transformer_dp",
        "lingbot_va",
        "pi0",
        "pi05",
    }:
        return "num_inference_steps"
    return "num_steps"


def main() -> None:
    args = parse_args()
    if args.stability_eval and args.cross_frame_mse_eval:
        raise ValueError("--stability_eval and --cross_frame_mse_eval are mutually exclusive")
    if args.output_dir is None:
        import datetime as _dt

        args.output_dir = f"outputs/research_report/eval_{_dt.datetime.now().strftime('%Y%m%d-%H%M%S')}"
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("--device=cuda was requested but CUDA is unavailable")

    device = torch.device(args.device)
    model_path = str(Path(args.pretrained_path).resolve())
    dataset_root = Path(args.dataset_root).resolve()
    repo_id = args.repo_id or f"local/{dataset_root.name}"
    policy, preprocessor, postprocessor, policy_config = load_policy_and_processors(
        model_path, device, args.legacy_full_action_noise
    )
    if args.num_steps is not None:
        step_field = inference_step_field(policy_config)
        setattr(policy_config, step_field, args.num_steps)
        core_policy = policy.get_base_model() if hasattr(policy, "get_base_model") else policy
        setattr(core_policy.config, step_field, args.num_steps)
        if policy_config.type == "diffusion":
            core_policy.diffusion.num_inference_steps = args.num_steps
        elif policy_config.type in {"umi_official_dp", "umi_official_transformer_dp"}:
            core_policy.diffusion.num_inference_steps = args.num_steps
            core_policy.ema_diffusion.num_inference_steps = args.num_steps

    metadata = LeRobotDatasetMetadata(repo_id, root=dataset_root)
    episode_indices = (
        list(range(metadata.total_episodes)) if args.episode_indices is None else args.episode_indices
    )
    invalid = [episode for episode in episode_indices if episode < 0 or episode >= metadata.total_episodes]
    if invalid:
        raise ValueError(f"Episode indices out of range for {metadata.total_episodes} episodes: {invalid}")
    if metadata.episodes is None:
        raise RuntimeError("Dataset metadata does not contain episode records")
    action_delta_indices = policy_config.action_delta_indices
    if action_delta_indices is None or not action_delta_indices:
        raise ValueError("UMI relative-EE evaluation requires action delta indices")
    # Leading negative deltas fetch the proprio state-window history (W-1 poses
    # for ACT `umi_state_window=W`); the scored chunk starts after them.
    n_action_history = sum(1 for delta in action_delta_indices if delta < 0)
    if n_action_history < 1:
        raise ValueError("UMI relative-EE evaluation expects leading negative action deltas")
    window_from_config = getattr(policy_config, "umi_state_window", None)
    if window_from_config is not None and window_from_config != n_action_history + 1:
        raise ValueError(
            f"action_delta_indices ({n_action_history} negative deltas) desync from "
            f"umi_state_window={window_from_config}"
        )
    query_min_action_offset = (
        min(action_delta_indices) if args.query_min_action_offset is None else args.query_min_action_offset
    )
    query_max_action_offset = (
        max(action_delta_indices) if args.query_max_action_offset is None else args.query_max_action_offset
    )
    query_indices = choose_query_indices(
        metadata.episodes,
        episode_indices,
        query_min_action_offset,
        query_max_action_offset,
        args.samples_per_episode,
    )
    if not query_indices:
        raise ValueError("No valid query frames were found")

    dataset = LeRobotDataset(
        repo_id,
        root=dataset_root,
        delta_timestamps=resolve_delta_timestamps(policy_config, metadata),
        return_uint8=True,
        video_backend=args.video_backend,
    )
    if args.cross_frame_mse_eval:
        return run_cross_frame_mse_eval(
            args,
            metadata,
            dataset,
            policy,
            preprocessor,
            postprocessor,
            device,
            model_path,
            policy_config,
            episode_indices,
            query_min_action_offset,
            query_max_action_offset,
            dataset_root,
        )
    if args.stability_eval:
        return run_stability_eval(
            args,
            metadata,
            dataset,
            policy,
            preprocessor,
            postprocessor,
            device,
            model_path,
            policy_config,
            episode_indices,
            query_min_action_offset,
            query_max_action_offset,
            dataset_root,
            repo_id,
        )
    logger.info(
        "Evaluating %s on %d/%d episodes and %d query frames with action-offset bounds [%d, %d]",
        policy_config.type,
        len({episode for _, episode, _ in query_indices}),
        metadata.total_episodes,
        len(query_indices),
        query_min_action_offset,
        query_max_action_offset,
    )
    if policy_config.type in {"smolvla", "pi0", "pi05"}:
        logger.info(
            "Flow action dimensions: active=%d, model=%d, padded masking=%s",
            policy_config.action_feature.shape[0],
            policy_config.max_action_dim,
            policy_config.mask_padded_action_dims_at_inference,
        )

    samples: list[dict[str, float]] = []
    scored_chunks: list[tuple[torch.Tensor, torch.Tensor]] = []
    inference_seconds: list[float] = []
    clamped_history_queries = 0
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    for sample_index, (dataset_index, episode_index, frame_index) in enumerate(query_indices):
        batch = lerobot_collate_fn([dataset[dataset_index]])
        if CAMERA_KEY in batch and batch[CAMERA_KEY].dtype == torch.uint8:
            batch[CAMERA_KEY] = batch[CAMERA_KEY].to(torch.float32) / 255.0
        if not batch.get("task"):
            batch["task"] = [args.task]
        # History pads (clamped episode-start frames duplicated into the state
        # window) are protocol-accepted; only padded SCORED actions are errors.
        padding = batch.get("action_is_pad")
        if padding is not None and bool(padding[..., n_action_history:].any()):
            raise RuntimeError(
                f"Internal sampling error: episode {episode_index} frame {frame_index} "
                "has padded scored actions"
            )
        if padding is not None and bool(padding[..., :n_action_history].any()):
            clamped_history_queries += 1

        preprocessor.reset()
        postprocessor.reset()
        if hasattr(policy, "reset"):
            policy.reset()
        torch.manual_seed(args.seed + sample_index)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(args.seed + sample_index)

        ground_truth = batch[ACTION][0, n_action_history:].to(torch.float32)
        with torch.no_grad():
            processed = preprocessor(batch)
            processed.pop(ACTION, None)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            inference_start = time.perf_counter()
            predicted_model = policy.predict_action_chunk(processed)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            inference_seconds.append(time.perf_counter() - inference_start)
            predicted = postprocessor(predicted_model).squeeze(0).to(torch.float32).cpu()

        steps = min(len(predicted), len(ground_truth))
        predicted = predicted[:steps]
        ground_truth = ground_truth[:steps].cpu()
        if args.eval_horizon is not None:
            # Equal-footing comparison against a shorter-horizon model: score only
            # the first N steps of the (decoded) chunk.
            predicted = predicted[: args.eval_horizon]
            ground_truth = ground_truth[: args.eval_horizon]
        rotation_error = rotation_error_deg(predicted, ground_truth)
        xyz_error = torch.linalg.vector_norm(predicted[:, :3] - ground_truth[:, :3], dim=-1)
        gripper_error = (predicted[:, 6] - ground_truth[:, 6]).abs()
        # Trajectory MSE/RMSE over the chunk (mean / root-mean-square of the
        # squared per-step error). RMSE is in natural units (deg, m); MSE is the
        # raw squared quantity. Kept per-modality — combining deg, m, and gripper
        # into one MSE would be meaningless.
        rotation_mse = float((rotation_error**2).mean())
        xyz_mse = float((xyz_error**2).mean())
        gripper_mse = float((gripper_error**2).mean())
        per_dim = per_component_l1_mse(predicted, ground_truth)
        pred_jerk = within_chunk_second_difference(predicted)
        gt_jerk = within_chunk_second_difference(ground_truth)
        dt = 1.0 / float(metadata.fps)
        pred_dyn = within_chunk_dynamics(predicted, dt)
        gt_dyn = within_chunk_dynamics(ground_truth, dt)
        samples.append(
            {
                "episode_index": episode_index,
                "frame_index": frame_index,
                "rotation_chunk_mean_deg": float(rotation_error.mean()),
                "rotation_chunk_rmse_deg": float(rotation_mse**0.5),
                "rotation_chunk_mse_deg2": rotation_mse,
                "rotation_end_deg": float(rotation_error[-1]),
                "xyz_chunk_mean_m": float(xyz_error.mean()),
                "xyz_chunk_rmse_m": float(xyz_mse**0.5),
                "xyz_chunk_mse_m2": xyz_mse,
                "xyz_end_m": float(xyz_error[-1]),
                "gripper_chunk_mean": float(gripper_error.mean()),
                "gripper_chunk_rmse": float(gripper_mse**0.5),
                "gripper_chunk_mse": gripper_mse,
                "gripper_end": float(gripper_error[-1]),
                **per_dim,
                "rot_jerk_deg": pred_jerk["rot_jerk_deg"],
                "xyz_jerk_m": pred_jerk["xyz_jerk_m"],
                "gt_rot_jerk_deg": gt_jerk["rot_jerk_deg"],
                "gt_xyz_jerk_m": gt_jerk["xyz_jerk_m"],
                **pred_dyn,
                **{f"gt_{k}": v for k, v in gt_dyn.items()},
            }
        )
        scored_chunks.append((predicted, ground_truth))
        if (sample_index + 1) % 50 == 0 or sample_index + 1 == len(query_indices):
            logger.info("Completed %d/%d query frames", sample_index + 1, len(query_indices))

    # accuracy@tau needs a global normalization: per-dim (q99-q01)/2 half-ranges
    # pooled over this evaluation's GT chunks (protocol-fixed, model-independent).
    if clamped_history_queries:
        logger.info(
            "%d/%d queries clamp part of the %d-frame state history at the episode start",
            clamped_history_queries,
            len(query_indices),
            n_action_history,
        )
    tau_scales = gt_quantile_scales([ground_truth for _, ground_truth in scored_chunks])
    for sample, (predicted, ground_truth) in zip(samples, scored_chunks, strict=True):
        sample.update(accuracy_at_tau(predicted, ground_truth, tau_scales))

    report = {
        "policy_type": policy_config.type,
        "checkpoint": model_path,
        "dataset_root": str(dataset_root),
        "dataset_total_episodes": metadata.total_episodes,
        "requested_episode_indices": episode_indices,
        "samples_per_episode": args.samples_per_episode,
        "query_action_offset_bounds": {
            "min": query_min_action_offset,
            "max": query_max_action_offset,
        },
        "eval_horizon": args.eval_horizon,
        "seed": args.seed,
        "video_backend": args.video_backend,
        "control_fps": float(metadata.fps),
        "metric_definitions": {
            "rot_jerk_deg": "unnormalized within-chunk SECOND difference (curvature/acceleration proxy), deg/step^2; NOT physical jerk",
            "xyz_jerk_m": "unnormalized within-chunk SECOND difference (curvature/acceleration proxy), m/step^2; NOT physical jerk",
            "rot_vel_deg_s": "mean inter-step rotation angle / dt, deg/s",
            "rot_accel_deg_s2": "mean |second difference of angular speed| / dt^2, deg/s^2",
            "rot_jerk_deg_s3": "mean |THIRD difference of angular speed| / dt^3, deg/s^3 (physical jerk)",
            "xyz_vel_m_s": "mean |first position difference| / dt, m/s",
            "xyz_accel_m_s2": "mean |second position difference| / dt^2, m/s^2",
            "xyz_jerk_m_s3": "mean |third position difference| / dt^3, m/s^3 (physical jerk)",
        },
        "inference_latency_seconds": summarize_inference_latency(inference_seconds),
        "cuda_peak_memory_bytes": (
            torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None
        ),
        "action_dimension_inference": {
            "active_action_dim": policy_config.action_feature.shape[0],
            "model_action_dim": getattr(
                policy_config, "max_action_dim", policy_config.action_feature.shape[0]
            ),
            "mask_padded_action_dims": getattr(policy_config, "mask_padded_action_dims_at_inference", None),
            "legacy_full_action_noise": args.legacy_full_action_noise,
        },
        "accuracy_at_tau_normalization": {
            "definition": "per-dim error / ((q99-q01)/2 of pooled GT chunks); inclusive <= tau",
            "per_dim_half_ranges": [float(scale) for scale in tau_scales],
        },
        "action_history_frames": n_action_history,
        "queries_with_clamped_state_history": clamped_history_queries,
        "summary": summarize(samples),
        "samples": samples,
    }
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_name = f"{Path(model_path).parents[2].name}_{Path(model_path).parent.name}"
    report_path = output_dir / f"{checkpoint_name}_open_loop_metrics.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    logger.info("Saved %s", report_path)
    print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    main()

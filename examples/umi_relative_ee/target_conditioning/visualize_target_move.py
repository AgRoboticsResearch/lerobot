#!/usr/bin/env python
r"""Moved-circle probe for a target-conditioned ACT policy.

Takes one validation episode, re-renders its target_ref with the marker circle
moved to different pixel locations (same base frame, same marker style as the
converter's target_ref.py), and runs the policy on each variant at a chosen
query frame. If the policy has learned to use target_ref, the predicted action
chunk should follow the circle.

For every variant it renders a row: [marked target_ref] [camera frame with the
projected predicted gripper-tip trajectories (N VAE samples) + GT future path].
Endpoints in mm are printed and saved to JSON.

Usage:
    PYTHONPATH=src uv run --with matplotlib --with opencv-python-headless \
        --with imageio --with scipy \
        python examples/umi_relative_ee/target_conditioning/visualize_target_move.py \
        --pretrained_path .../checkpoints/1000000/pretrained_model \
        --dataset_root .../sroiv2_strawberry_picking_lab_validation_target_ref \
        --episode 0 --frame 20 \
        --moves 0,0 -150,0 150,0 0,-120 0,120 \
        --samples 5 \
        --output_dir /mnt/data1/projects/target_condition_sb_picking/viz/target_move
"""

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Reuse the sibling visualization script's policy-loading / projection helpers.
_VIZ_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_VIZ_DIR))
import visualize_predictions as vp  # noqa: E402

# The marker must be pixel-identical in style to the dataset converter.
_SROI_REPO = Path("/mnt/data0/code/sroi/sroi_rosbag_utilities")
if str(_SROI_REPO) not in sys.path:
    sys.path.insert(0, str(_SROI_REPO))
import target_ref as tr  # noqa: E402

from lerobot.datasets.factory import resolve_delta_timestamps  # noqa: E402
from lerobot.datasets.lerobot_dataset import LeRobotDataset  # noqa: E402
from lerobot.datasets.dataset_metadata import LeRobotDatasetMetadata  # noqa: E402
from lerobot.utils.collate import lerobot_collate_fn  # noqa: E402

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s", force=True)

CAMERA_KEY = "observation.images.camera"
TARGET_KEY = "observation.images.target_ref"


def episode_label_uv(dataset_root: Path, episode_index: int) -> tuple[float, float, str]:
    """Map dataset episode_index -> original (u, v) label via meta/target_ref/*.json
    (converter emits one json per kept episode, in sorted episode order)."""
    jsons = sorted((dataset_root / "meta" / "target_ref").glob("*.json"))
    if not jsons:
        raise FileNotFoundError(f"no meta/target_ref/*.json under {dataset_root}")
    if episode_index >= len(jsons):
        raise IndexError(f"episode {episode_index} out of range ({len(jsons)} labels)")
    label = json.loads(jsons[episode_index].read_text())
    return float(label["u"]), float(label["v"]), label["episode"]


def get_query_batch(dataset: LeRobotDataset, frame: int) -> dict:
    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0, collate_fn=lerobot_collate_fn)
    for batch in loader:
        if batch is None:
            continue
        if int(batch["frame_index"][0].item()) != frame:
            continue
        is_pad = batch.get("action_is_pad")
        if is_pad is not None and bool(is_pad[0].any()):
            raise ValueError(f"frame {frame} has a padded action window; pick a frame away from episode edges")
        return batch
    raise ValueError(f"frame {frame} not found in episode")


def run_variants(policy, preprocessor, policy_config, batch, base_img, points, samples, seed, stats, norm_mode, device):
    """Predict chunks for each marker position. Returns {point: [pred_rel, ...]}."""
    results = {}
    for point in points:
        marked = base_img if point is None else tr.draw_target_marker(base_img, point[0], point[1])
        t = torch.from_numpy(np.ascontiguousarray(marked).astype(np.float32) / 255.0).permute(2, 0, 1)
        ref = batch[TARGET_KEY]
        while t.ndim < ref.ndim:  # match [B, (T,) C, H, W]
            t = t.unsqueeze(0)
        preds = []
        for s in range(samples):
            torch.manual_seed(seed + s)
            if device.type == "cuda":
                torch.cuda.manual_seed_all(seed + s)
            variant = dict(batch)
            variant[TARGET_KEY] = t.to(ref.dtype)
            preprocessor.reset()
            with torch.no_grad():
                processed = preprocessor(variant)
                if policy_config.type == "act":
                    processed.pop("action", None)
                pred = policy.predict_action_chunk(processed)
            preds.append(vp.unnormalize_actions(pred, stats, norm_mode)[0].cpu().numpy())
        results[point] = preds
    return results


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--pretrained_path", required=True)
    parser.add_argument("--dataset_root", required=True)
    parser.add_argument("--episode", type=int, required=True, help="dataset episode index")
    parser.add_argument("--frame", type=int, default=20, help="query frame (default 20)")
    parser.add_argument(
        "--moves",
        type=str,
        nargs="+",
        default=["0,0", "-150,0", "150,0", "0,-120", "0,120"],
        help="du,dv pixel shifts from the original label; 'none' = no marker (default: 5-point cross)",
    )
    parser.add_argument(
        "--points",
        type=str,
        nargs="+",
        default=None,
        help="absolute u,v marker positions; overrides --moves",
    )
    parser.add_argument("--samples", type=int, default=5, help="VAE samples per variant")
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--task", default="pick the strawberry")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output_dir", default="outputs/debug/target_move")
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    dataset_root = Path(args.dataset_root)
    repo_id = dataset_root.name
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Loading policy from %s", args.pretrained_path)
    policy, preprocessor, policy_config = vp.load_policy_and_processors(args.pretrained_path, device)
    action_stats = vp.extract_action_stats(preprocessor)
    norm_mode = policy_config.normalization_mapping["ACTION"]

    u0, v0, ep_name = episode_label_uv(dataset_root, args.episode)
    logger.info("episode %d (%s): original label u=%.1f v=%.1f", args.episode, ep_name, u0, v0)
    def parse_point(spec: str, base: tuple[float, float] | None = None):
        if spec.lower() == "none":
            return None
        a, b = (float(x) for x in spec.split(","))
        return (a, b) if base is None else (base[0] + a, base[1] + b)

    if args.points:
        points = [parse_point(p) for p in args.points]
    else:
        points = [parse_point(m, (u0, v0)) for m in args.moves]

    meta = LeRobotDatasetMetadata(repo_id, root=dataset_root)
    delta_ts = resolve_delta_timestamps(policy_config, meta)
    dataset = LeRobotDataset(repo_id, root=dataset_root, delta_timestamps=delta_ts,
                             return_uint8=True, episodes=[args.episode])
    batch = get_query_batch(dataset, args.frame)
    for img_key in (k for k in batch if k.startswith("observation.images.")):
        if batch[img_key].dtype == torch.uint8:
            batch[img_key] = batch[img_key].to(torch.float32) / 255.0
    if not batch.get("task"):
        batch["task"] = [args.task]

    base_img = vp.image_to_rgb_uint8(batch[CAMERA_KEY][0])  # HWC uint8, unmarked query frame
    cam_img = base_img.copy()

    logger.info("Running %d variants x %d samples at frame %d", len(points), args.samples, args.frame)
    results = run_variants(policy, preprocessor, policy_config, batch, base_img, points,
                           args.samples, args.seed, action_stats, norm_mode, device)

    # Projection setup for trajectory overlay
    tip_kin = vp.load_tip_kin(vp.DEFAULT_EXTRINSICS)
    cam_info = vp.find_camera_info(dataset_root)
    K = vp.load_K(cam_info) if cam_info else None

    # GT future path from the query frame for reference (dataset action = camera poses)
    gt_abs = batch["action"][0].cpu().numpy()
    gt_ref = gt_abs[1]  # chunk-start = action[t]
    gt_chunk = gt_abs[1:]
    gt_poses = np.stack([np.eye(4)] + [np.linalg.inv(vp.aa_pose_to_matrix(gt_ref)) @ vp.aa_pose_to_matrix(a) for a in gt_chunk])

    # ---- figure: one row per variant ----
    n = len(points)
    fig, axes = plt.subplots(n, 2, figsize=(13, 3.6 * n), squeeze=False)
    endpoints = {}
    for row, point in enumerate(points):
        pkey = "none" if point is None else f"{point[0]:.0f},{point[1]:.0f}"
        marked = base_img if point is None else tr.draw_target_marker(base_img, point[0], point[1])
        axes[row, 0].imshow(marked)
        axes[row, 0].set_title(
            "target_ref: NO marker" if point is None else f"target_ref: circle at ({point[0]:.0f}, {point[1]:.0f})",
            fontsize=9,
        )
        axes[row, 0].axis("off")

        img = cam_img.copy()
        preds = results[point]
        ends = []
        for pred_rel in preds:
            pred_poses = np.stack([np.eye(4)] + [vp.rel_to_matrix(a) for a in pred_rel])
            if K is not None:
                px, py = vp.project_future(pred_poses, 0, K, tip_kin)
                img = vp.draw_traj_on_image(img, np.column_stack([px, py]), "pred")
            ends.append(vp.rel_to_matrix(pred_rel[-1])[:3, 3])
        if K is not None:
            gpx, gpy = vp.project_future(gt_poses, 0, K, tip_kin)
            img = vp.draw_traj_on_image(img, np.column_stack([gpx, gpy]), "gt")
        ends = np.asarray(ends)
        endpoints[pkey] = {
            "endpoint_mean_mm": (1000 * ends.mean(axis=0)).round(1).tolist(),
            "endpoint_std_mm": (1000 * ends.std(axis=0)).round(1).tolist(),
            "grip_end_mean": float(np.mean([p[-1, vp.rel_gripper_index()] for p in preds])),
        }
        axes[row, 1].imshow(img)
        axes[row, 1].set_title(
            f"pred chunks (n={len(preds)}, green→red) vs GT (cyan)\n"
            f"endpoint mean (mm)={endpoints[pkey]['endpoint_mean_mm']} "
            f"grip={endpoints[pkey]['grip_end_mean']:.2f}",
            fontsize=9,
        )
        axes[row, 1].axis("off")

    fig.suptitle(
        f"target-move probe · ep {args.episode} ({ep_name}) · frame {args.frame} · {Path(args.pretrained_path).parent.name}",
        fontsize=12,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    png_path = out_dir / f"target_move_ep{args.episode}_frame{args.frame}.png"
    fig.savefig(png_path, dpi=110)
    json_path = out_dir / f"target_move_ep{args.episode}_frame{args.frame}.json"
    json_path.write_text(json.dumps({
        "episode": args.episode, "episode_name": ep_name, "frame": args.frame,
        "original_uv": [u0, v0], "points": {k: v for k, v in endpoints.items()},
    }, indent=2))
    logger.info("Saved %s and %s", png_path, json_path)
    for k, v in endpoints.items():
        logger.info("point (%s): endpoint mean %s mm, grip %.2f", k, v["endpoint_mean_mm"], v["grip_end_mean"])


if __name__ == "__main__":
    main()

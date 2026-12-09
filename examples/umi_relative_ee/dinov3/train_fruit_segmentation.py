#!/usr/bin/env python

# SPDX-License-Identifier: Apache-2.0

"""Pretrain a transferable DINOv3 encoder on v3 polygons or score a fruit checkpoint."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_model, save_model
from torch import nn
from torch.utils.data import DataLoader
from torchvision.ops import box_iou

from lerobot.configs.train import DEFAULT_FRUIT_SUBSETS
from lerobot.datasets.fruit_segmentation import FruitSegmentationDataset, collate_fruit_segmentation
from lerobot.policies.act.modeling_act import ACTPolicy
from lerobot.policies.dinov3_backbone import DinoV3Backbone
from lerobot.policies.fruit_segmentation import (
    MASK_UPSAMPLE,
    FruitInstanceHead,
    fruit_instance_loss,
)
from lerobot.utils.random_utils import set_seed
from lerobot.utils.utils import cycle

V3_ROOT = Path("/mnt/data1/strawberry_detection/data/extra_fruit_posttrain_v3")


class FruitDetector(nn.Module):
    def __init__(
        self,
        model_name,
        image_size,
        num_queries,
        *,
        pretrained,
        freeze=False,
        dense_masks=False,
        depth_taps=False,
        head_width=128,
        decoder_layers=2,
    ):
        super().__init__()
        self.backbone = DinoV3Backbone(model_name, pretrained, image_size, freeze=freeze)
        # The historical sampler uses the global CPU RNG after model initialization.
        # Reserve the original initialization draws so wider arms see identical batches.
        kwargs = {"dense_masks": dense_masks, "layers": decoder_layers}
        self.head = FruitInstanceHead(self.backbone.out_channels, num_queries, **kwargs)
        if head_width != 128:
            with torch.random.fork_rng(devices=[]):
                self.head = FruitInstanceHead(
                    self.backbone.out_channels, num_queries, width=head_width, **kwargs
                )
        self.head.tap_weights = nn.Parameter(torch.zeros(3)) if depth_taps else None

    def forward(self, images):
        if self.head.tap_weights is None:
            return self.head(self.backbone(images)["feature_map"])
        # All four maps share a patch grid. Start at the final layer alone.
        images = self.backbone._prepare_images(images)
        maps = self.backbone.model.forward_intermediates(
            images, indices=[2, 5, 8, 11], norm=True, intermediates_only=True
        )
        features = maps[-1]
        for weight, earlier in zip(self.head.tap_weights, maps[:-1], strict=True):
            features = features + weight * earlier
        return self.head(features)


def make_loader(args, backbone, num_queries, *, split, shuffle, device):
    return DataLoader(
        FruitSegmentationDataset(
            args.root,
            split,
            args.subsets,
            backbone.image_size,
            tuple(side * MASK_UPSAMPLE for side in backbone.grid_size),
            num_queries,
            args.limit,
        ),
        batch_size=args.batch_size,
        shuffle=shuffle,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        collate_fn=collate_fruit_segmentation,
    )


def pretrain(args, device):
    if min(args.steps, args.save_freq, args.queries) <= 0:
        raise ValueError("steps, save-freq and queries must be positive.")
    model = FruitDetector(
        args.backbone,
        tuple(args.image_size),
        args.queries,
        pretrained=not args.random_init,
        freeze=args.freeze,
        dense_masks=args.dense_masks,
        depth_taps=args.depth_taps,
        head_width=args.head_width,
        decoder_layers=args.decoder_layers,
    ).to(device)
    loader = make_loader(args, model.backbone, args.queries, split="train", shuffle=True, device=device)
    batches = cycle(loader)
    optimizer = torch.optim.AdamW(
        [
            {"params": model.head.parameters(), "lr": args.lr_head},
            {"params": [p for p in model.backbone.parameters() if p.requires_grad], "lr": args.lr_backbone},
        ],
        weight_decay=1e-4,
    )
    args.output_dir.mkdir(parents=True, exist_ok=False)
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items() if k != "run"}
    (args.output_dir / "run_config.json").write_text(json.dumps(config, indent=2) + "\n")
    model.train()
    print(f"Training on {len(loader.dataset)} images from {args.subsets}", flush=True)
    with (args.output_dir / "train_metrics.jsonl").open("w") as log:
        for step in range(1, args.steps + 1):
            images, targets = next(batches)
            optimizer.zero_grad(set_to_none=True)
            loss, metrics = fruit_instance_loss(model(images.to(device)), targets)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Nonfinite loss at step {step}: {metrics}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            log.write(json.dumps({"step": step, **metrics}) + "\n")
            if step == 1 or step % 100 == 0 or step == args.steps:
                print(f"step={step} {metrics}", flush=True)
            if step % args.save_freq == 0 or step == args.steps:
                checkpoint = args.output_dir / f"step-{step:06d}"
                checkpoint.mkdir()
                save_model(model, checkpoint / "detector.safetensors")
                save_model(
                    model.backbone,
                    checkpoint / "backbone.safetensors",
                    metadata={"vision_backbone": args.backbone},
                )
                print(f"Saved {checkpoint}", flush=True)


def rank_matches(ious: torch.Tensor, scores: torch.Tensor) -> list[tuple[float, bool]]:
    """Assign predictions in score order, allowing each truth at most one match."""
    ious = ious.detach().cpu().numpy()
    scores = scores.detach().cpu().numpy()
    available = np.ones(ious.shape[1], dtype=bool)
    matches = []
    for idx in np.argsort(-scores, kind="stable"):
        matched = False
        if available.any():
            best = int(np.argmax(np.where(available, ious[idx], -1)))
            if ious[idx, best] >= 0.5:
                available[best] = False
                matched = True
        matches.append((float(scores[idx]), matched))
    return matches


def average_precision_50(matches: list[tuple[float, bool]], instances: int) -> float | None:
    if instances == 0:
        return None
    ranked = sorted(matches, key=lambda item: item[0], reverse=True)
    true_positives = np.cumsum([matched for _, matched in ranked])
    recalls = true_positives / instances
    precisions = true_positives / np.arange(1, len(ranked) + 1)
    return float(np.mean([precisions[recalls >= recall].max(initial=0) for recall in np.linspace(0, 1, 101)]))


@torch.inference_mode()
def evaluate(args, device):
    standalone = args.checkpoint / "detector.safetensors"
    if standalone.is_file():
        config = json.loads((args.checkpoint.parent / "run_config.json").read_text())
        queries = config["queries"]
        model = FruitDetector(
            config["backbone"],
            tuple(config["image_size"]),
            queries,
            pretrained=False,
            dense_masks=config.get("dense_masks", False),
            depth_taps=config.get("depth_taps", False),
            head_width=config.get("head_width", 128),
            decoder_layers=config.get("decoder_layers", 2),
        )
        load_model(model, standalone, strict=True)
        backbone = model.backbone
        predict = model
    else:
        model = ACTPolicy.from_pretrained(args.checkpoint, strict=True)
        if model.fruit_head is None:
            raise ValueError("The ACT checkpoint has no fruit segmentation head.")
        queries = model.config.fruit_seg_queries
        backbone = model.model.backbone

        def predict(images):
            return model.fruit_head(backbone(images)["feature_map"])

    model.to(device).eval()
    loader = make_loader(args, backbone, queries, split=args.split, shuffle=False, device=device)
    records = {"bbox_ap50": [], "mask_grid_ap50": []}
    instances = 0
    for images, targets in loader:
        result = predict(images.to(device))
        for index, target in enumerate(targets):
            scores = result["logits"][index].float().sigmoid()
            boxes = target["boxes"].to(device)
            truth = target["masks"].to(device).flatten(1).float()
            predicted = (result["masks"][index].flatten(1) > 0).float()
            intersection = predicted @ truth.T
            union = predicted.sum(1, keepdim=True) + truth.sum(1) - intersection
            records["mask_grid_ap50"].extend(rank_matches(intersection / union.clamp_min(1), scores))
            records["bbox_ap50"].extend(rank_matches(box_iou(result["boxes"][index].float(), boxes), scores))
            instances += boxes.shape[0]
    report = {
        "checkpoint": str(args.checkpoint),
        "split": args.split,
        "subsets": args.subsets,
        "images": len(loader.dataset),
        "instances": instances,
        "mask_grid_size": list(loader.dataset.mask_size),
        **{metric: average_precision_50(matches, instances) for metric, matches in records.items()},
    }
    output = json.dumps(report, indent=2) + "\n"
    print(output, end="")
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    shared = argparse.ArgumentParser(add_help=False)
    shared.add_argument("--root", type=Path, default=V3_ROOT)
    shared.add_argument("--subsets", nargs="+", default=list(DEFAULT_FRUIT_SUBSETS))
    shared.add_argument("--batch-size", type=int, default=4)
    shared.add_argument("--num-workers", type=int, default=4)
    shared.add_argument("--device", default="cuda")
    shared.add_argument("--limit", type=int)
    shared.add_argument("--seed", type=int, default=1000)

    train = commands.add_parser("train", parents=[shared])
    train.add_argument("--output-dir", type=Path, required=True)
    train.add_argument("--backbone", default="vit_small_patch16_dinov3")
    train.add_argument("--image-size", type=int, nargs=2, default=(240, 320))
    train.add_argument("--queries", type=int, default=160)
    train.add_argument("--steps", type=int, default=10000)
    train.add_argument("--save-freq", type=int, default=2000)
    train.add_argument("--lr-head", type=float, default=1e-4)
    train.add_argument("--lr-backbone", type=float, default=1e-5)
    train.add_argument("--random-init", action="store_true")
    train.add_argument("--dense-masks", action="store_true")
    train.add_argument("--head-width", type=int, default=128)
    train.add_argument("--decoder-layers", type=int, default=2)
    train.add_argument("--depth-taps", action="store_true")
    train.add_argument("--freeze", action="store_true")
    train.set_defaults(run=pretrain)

    val = commands.add_parser("eval", parents=[shared])
    val.add_argument("--checkpoint", type=Path, required=True)
    val.add_argument("--split", choices=("val", "test"), default="val")
    val.add_argument("--report", type=Path)
    val.set_defaults(run=evaluate)

    args = parser.parse_args()
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable. Use a GPU-enabled shell or pass --device cpu.")
    set_seed(args.seed)
    args.run(args, device)


if __name__ == "__main__":
    main()

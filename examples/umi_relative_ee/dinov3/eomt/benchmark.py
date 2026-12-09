"""Time both complete inference paths through native RLE on the same decoded validation images."""

import json
import time
from pathlib import Path

import numpy as np
import torch
from experiment import DATA, RF, common, inference_model
from final_eval import detect
from PIL import Image, ImageOps


def benchmark(config, gt_path):
    rows = json.loads(Path(gt_path).read_text())["images"][:37]
    images = []
    for row in rows:
        with Image.open(DATA / row["file_name"]) as im:
            images.append(np.asarray(ImageOps.exif_transpose(im).convert("RGB"))[:, :, ::-1])
    metrics = {}
    for name in ("DINOv3", "RF-DETR"):
        if name == "DINOv3":
            model = inference_model(config["checkpoint"], config["size"])
        else:
            rf = common.load_rfdetr(
                str(RF / "checkpoint_best_ema.pth"), str(RF / "training_config.json"), 672, "cuda"
            )
        times = []
        for i, image in enumerate(images):
            torch.cuda.synchronize()
            start = time.perf_counter()
            if name == "DINOv3":
                detect(
                    model,
                    image,
                    i,
                    config["size"],
                    config["score"],
                    config["tiled"],
                    config.get("fragment_fraction", 0),
                )
            else:
                canvas, crop = common.make_canvas(image, 672)
                masks, score = rf(canvas)
                common.encode_masks(i, masks, score, crop, image.shape[:2], 0, 100)
            torch.cuda.synchronize()
            if i >= 5:
                times.append(1000 * (time.perf_counter() - start))
        metrics[name] = {
            "median_ms": float(np.median(times)),
            "p95_ms": float(np.percentile(times, 95)),
            "images": len(times),
        }
        if name == "DINOv3":
            del model
    return metrics

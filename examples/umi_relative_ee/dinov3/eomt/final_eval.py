"""Select full-frame or tiled inference on validation, then compare locked detectors on test."""

import argparse
import json
import subprocess
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
import torch
from experiment import DATA, LIB, MATCHED, RF, common, dump, inference_model, predict_image
from PIL import Image, ImageOps
from pycocotools import mask as rle


def suppress(rows, threshold=0.65):
    if not rows:
        return []
    ranked = sorted(rows, key=lambda x: -x["score"])
    masks = [x["segmentation"] for x in ranked]
    overlaps = rle.iou(masks, masks, [False] * len(masks))
    keep = []
    for i in range(len(ranked)):
        if not keep or not (overlaps[i, keep] > threshold).any():
            keep.append(i)
            if len(keep) == 100:
                break
    return [ranked[i] for i in keep]


def detect(model, image, ident, size, mode, tiled=False, fragment_fraction=0):
    from components import remove_fragments

    global_rows = predict_image(model, image, ident, size, [mode])[mode]
    if not tiled:
        return remove_fragments(global_rows, fragment_fraction)
    h, w = image.shape[:2]
    th, tw = (3 * h + 4) // 5, (3 * w + 4) // 5
    rows = list(global_rows)
    for y in sorted({0, h - th}):
        for x in sorted({0, w - tw}):
            tile = image[y : y + th, x : x + tw]
            for row in predict_image(model, tile, ident, size, [mode])[mode]:
                bx, by, bw, bh = row["bbox"]
                # Exclude truncations at an interior crop boundary.
                if (
                    (x and bx < 1)
                    or (y and by < 1)
                    or (x + tw < w and bx + bw >= tw - 1)
                    or (y + th < h and by + bh >= th - 1)
                ):
                    continue
                full = np.zeros((h, w), dtype=np.uint8, order="F")
                full[y : y + th, x : x + tw] = rle.decode(row["segmentation"])
                mask = rle.encode(full)
                mask["counts"] = mask["counts"].decode("ascii")
                rows.append({**row, "segmentation": mask, "bbox": [bx + x, by + y, bw, bh]})
    return suppress(remove_fragments(rows, fragment_fraction))


def measure(config, gt_file):
    model = inference_model(config["checkpoint"], config["size"])
    gt = json.loads(gt_file.read_bytes())
    preds, ids, times = [], [], []
    for row in gt["images"]:
        with Image.open(DATA / row["file_name"]) as im:
            bgr = np.asarray(ImageOps.exif_transpose(im).convert("RGB"))[:, :, ::-1]
        assert bgr.shape[:2] == (row["height"], row["width"])
        start = time.monotonic()
        preds.extend(
            detect(
                model,
                bgr,
                row["id"],
                config["size"],
                config["score"],
                config["tiled"],
                config.get("fragment_fraction", 0),
            )
        )
        torch.cuda.synchronize()
        times.append(time.monotonic() - start)
        ids.append(row["id"])
    metrics = common.evaluate(gt_file, preds, ids)
    metrics["median_inference_and_rle_ms"] = 1000 * float(np.median(times[5:]))
    return metrics


def test_manifest(path):
    from build_coco_posttrain_v2 import convert_one

    jobs = []
    for line in (DATA / "export_manifest.jsonl").open():
        row = json.loads(line)
        if row["collection"] == "main" and row["split"] == "test":
            assert (DATA / row["label"]).is_file()
            jobs.append((str(DATA), row["image"], row["label"], row["width"], row["height"]))
    assert len(jobs) == 8360
    images, anns = [], []
    with Pool(6) as pool:
        for i, (name, w, h, items) in enumerate(pool.imap(convert_one, jobs, chunksize=16), 1):
            images.append({"id": i, "file_name": name, "width": w, "height": h})
            for a in items:
                anns.append({**a, "id": len(anns) + 1, "image_id": i})
    dump(
        path,
        {
            "info": {"split": "v3 main test"},
            "licenses": [],
            "categories": [{"id": 0, "name": "fruit"}],
            "images": images,
            "annotations": anns,
        },
    )


def run(root):
    cv2.setNumThreads(1)
    cfg = json.loads((root / "selected.json").read_text())
    mode = cfg["score"]
    tiled_file = root / "tiled_pilot.json"
    if not tiled_file.exists():
        dump(tiled_file, measure({**cfg, "tiled": True}, root / "pilot_gt.json"))
    base_val = json.loads((root / "finetuned_val.json").read_text())[mode]
    ref_val = json.loads((root / "rf_archive_val.json").read_text())
    ref_pilot = json.loads((root / "rf_archive_pilot.json").read_text())

    def margin(metrics, rf):
        return min(metrics[k]["AP"] - rf[k]["AP"] for k in ("bbox", "segm"))

    pilot = json.loads((root / (Path(cfg["checkpoint"]).stem + "_pilot.json")).read_text())[mode]
    best_pilot_margin = margin(pilot, ref_pilot)
    selected_val = base_val
    cfg.update(tiled=False, fragment_fraction=0)
    tiled_scores = json.loads(tiled_file.read_text())
    if margin(tiled_scores, ref_pilot) > best_pilot_margin:
        dest = root / "tiled_val.json"
        if not dest.exists():
            dump(dest, measure({**cfg, "tiled": True}, MATCHED))
        tiled_val = json.loads(dest.read_text())
        if margin(tiled_val, ref_val) > margin(selected_val, ref_val):
            selected_val = tiled_val
            best_pilot_margin = margin(tiled_scores, ref_pilot)
            cfg["tiled"] = True
    # Test the component threshold selected using the archived model on validation.
    from components import main as score_components

    score_components(root)
    candidates = {
        fraction: json.loads((root / f"components_{fraction}.json").read_text()) for fraction in [0.05, 1.0]
    }
    fraction = max(candidates, key=lambda f: margin(candidates[f], ref_pilot))
    if margin(candidates[fraction], ref_pilot) > margin(
        json.loads((root / "eomt_archive_pilot.json").read_text()), ref_pilot
    ):
        variant = {**cfg, "fragment_fraction": fraction}
        dest = root / "cleaned_pilot.json"
        if not dest.exists():
            dump(dest, measure(variant, root / "pilot_gt.json"))
        if margin(json.loads(dest.read_text()), ref_pilot) > best_pilot_margin:
            dest = root / "cleaned_val.json"
            if not dest.exists():
                dump(dest, measure(variant, MATCHED))
            cleaned = json.loads(dest.read_text())
            if margin(cleaned, ref_val) > margin(selected_val, ref_val):
                cfg = variant
                selected_val = cleaned
    # Compare a further full-v3 pass with and without explicit extent supervision.
    if margin(selected_val, ref_val) < -0.03:
        initial = cfg.copy()
        pilot_options = []
        for arm in ("continuation", "projection"):
            work = root / arm
            weights = work / "epochs/epoch-00.ckpt"
            if not weights.exists():
                command = [
                    str(root / "training_env/bin/python")
                    if (root / "training_env/bin/python").exists()
                    else sys.executable,
                    str(Path(__file__).with_name("train_eomt.py")),
                    str(work),
                    "--source",
                    initial["checkpoint"],
                    "--epochs",
                    "1",
                ]
                if arm == "projection":
                    command.append("--projection")
                print("Starting matched extent experiment", arm, flush=True)
                subprocess.run(command, check=True)
            arm_config = {**initial, "checkpoint": str(weights)}
            dest = work / "pilot.json"
            if not dest.exists():
                dump(dest, measure(arm_config, root / "pilot_gt.json"))
            pilot_options.append((margin(json.loads(dest.read_text()), ref_pilot), arm, arm_config))
        _, arm, arm_config = max(pilot_options, key=lambda item: item[0])
        dest = root / arm / "validation.json"
        if not dest.exists():
            dump(dest, measure(arm_config, MATCHED))
        arm_val = json.loads(dest.read_text())
        if margin(arm_val, ref_val) > margin(selected_val, ref_val):
            selected_val = arm_val
            cfg = arm_config
    from experiment import network
    from safetensors.torch import save_model

    weights = root / "detector.safetensors"
    if not weights.exists():
        trained = network(cfg["checkpoint"], cfg["size"])
        save_model(trained, str(weights.with_suffix(".tmp")))
        weights.with_suffix(".tmp").replace(weights)
        del trained
    cfg["checkpoint"] = str(weights)
    dump(root / "detector.json", cfg)
    ref_val = json.loads((root / "rf_archive_val.json").read_text())
    dump(root / "locked_val.json", selected_val)
    timing = root / "latency.json"
    if not timing.exists():
        from benchmark import benchmark

        dump(timing, benchmark(cfg, root / "pilot_gt.json"))
    gt = root / "test_gt.json"
    if not gt.exists():
        test_manifest(gt)
    if not (root / "dino_test.json").exists():
        dump(root / "dino_test.json", measure(cfg, gt))
    rf_path = root / "rf_test"
    if not (rf_path / "metrics.json").exists():
        subprocess.run(
            [
                str(root / "training_env/bin/python")
                if (root / "training_env/bin/python").exists()
                else sys.executable,
                str(LIB / "inst_seg/eval_common_coco.py"),
                "--gt",
                str(gt),
                "--out",
                str(rf_path),
                "--kind",
                "rfdetr",
                "--checkpoint",
                str(RF / "checkpoint_best_ema.pth"),
                "--train-config",
                str(RF / "training_config.json"),
                "--image-root",
                str(DATA),
                "--imgsz",
                "672",
            ],
            check=True,
        )
    ref_test = json.loads((rf_path / "metrics.json").read_text())["metrics"]
    candidate_test = json.loads((root / "dino_test.json").read_text())
    lines = [
        "# DINOv3-B + EoMT versus RF-DETR-Seg XL",
        "",
        "Both detectors used their respective frozen configurations on the 8,360 main v3 test images.",
        "",
        "| Split | Detector | Box mAP | Mask mAP | Mask AP50 | Mask AP75 |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for split, name, res in [
        ("val", "DINOv3", selected_val),
        ("val", "RF-DETR", ref_val),
        ("test", "DINOv3", candidate_test),
        ("test", "RF-DETR", ref_test),
    ]:
        vals = [res["bbox"]["AP"], res["segm"]["AP"], res["segm"]["AP50"], res["segm"]["AP75"]]
        lines.append(f"| {split} | {name} | " + " | ".join(f"{v:.2%}" for v in vals) + " |")
    passed = all(candidate_test[k]["AP"] >= ref_test[k]["AP"] - 0.03 for k in ("segm", "bbox"))
    lines += ["", f"Within three percentage points of RF-DETR or better on both test metrics: {passed}."]
    (root / "RESULTS.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    run(parser.parse_args().output)

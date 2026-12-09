"""Run the DINOv3-B fruit detector against the strawberry project's native COCO protocol."""

import argparse
import json
import os
import random
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F  # noqa: N812
from PIL import Image, ImageOps

PROJECT = Path(os.environ.get("STRAWBERRY_PROJECT", "/home/zfei/code/sroi/strawberry_detection"))
LIB = PROJECT / "dino_detector"
sys.path.insert(0, str(LIB / "inst_seg"))
sys.path.insert(0, str(LIB / "third_party/eomt"))
import eval_common_coco as common  # noqa: E402
from models.eomt import EoMT  # noqa: E402
from models.vit import ViT  # noqa: E402

DATA = Path("/mnt/data1/strawberry_detection/data/extra_fruit_posttrain_v3")
TRAINED = Path("/mnt/data1/strawberry_detection/model_training")
SOURCE = (
    TRAINED
    / "eomt_posttrain_v2/runs/posttrain_v2_instance_eomt_base_640_dinov3_bs6/version_4/checkpoints/epoch=36-step=925518.ckpt"
)
BACKBONE = os.environ.get("DINO_V3_BASE", "/mnt/data0/models/dinov3-vitb16-hf")
MATCHED = Path("/mnt/data1/temp/dinov3_s_full_v3_query_decoder_capacity/deep_wide/eval/matched_gt.json")
RF = TRAINED / "rfdetr_seg_posttrain_v2/xlarge_sa1b"


def dump(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2))
    tmp.replace(path)


def network(checkpoint, size):
    model = EoMT(
        encoder=ViT(img_size=(size, size), backbone_name=BACKBONE), num_classes=1, num_q=200, num_blocks=3
    )
    if Path(checkpoint).suffix == ".safetensors":
        from safetensors.torch import load_model

        load_model(model, str(checkpoint), strict=True)
        return model
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)["state_dict"]
    model.load_state_dict(
        {k.removeprefix("network."): v for k, v in state.items() if k.startswith("network.")}, strict=True
    )
    return model


def prepare(root):
    gt = json.loads(MATCHED.read_text())
    assert len(gt["images"]) == 7442 and len(gt["annotations"]) == 130704
    # Keep the validation sample fixed across score, size and checkpoint comparisons.
    ids = set(random.Random(1000).sample(sorted(i["id"] for i in gt["images"]), 384))
    dump(
        root / "pilot_gt.json",
        {
            **gt,
            "images": [i for i in gt["images"] if i["id"] in ids],
            "annotations": [a for a in gt["annotations"] if a["image_id"] in ids],
        },
    )
    for name, source in [
        ("rf", RF / "common_eval/epoch17/predictions.json"),
        ("eomt", next(SOURCE.parent.parent.glob("common_eval/epoch36*/predictions.json"))),
    ]:
        export = json.loads(source.read_bytes())
        assert export["gt_sha256"] == "d401c6390c6811e470d55f22663d8e3b55b2365f42d621063a8e7d959dfce18c"
        assert export["protocol"]["max_det"] == 100 and export["protocol"]["imgsz"] == 672
        expected_sha = common.sha256(SOURCE if name == "eomt" else RF / "checkpoint_best_ema.pth")
        assert export["checkpoint_sha256"] == expected_sha
        for split, ref in [("pilot", root / "pilot_gt.json"), ("val", MATCHED)]:
            keep = {i["id"] for i in json.loads(ref.read_bytes())["images"]}
            assert keep <= set(export["evaluated_ids"])
            preds = [p for p in export["predictions"] if p["image_id"] in keep]
            metrics = common.evaluate(ref, preds, sorted(keep))
            dump(root / f"{name}_archive_{split}.json", metrics)


@torch.inference_mode()
def predict_image(model, bgr, image_id, size, quality_modes):
    h, w = bgr.shape[:2]
    preds = {k: [] for k in quality_modes}
    canvas, crop = common.make_canvas(bgr, size)
    x = torch.from_numpy(canvas[:, :, ::-1].transpose(2, 0, 1).copy()).cuda().float()[None] / 255
    masks, classes = model(x)
    logits = masks[-1][0]
    score = classes[-1][0].softmax(-1)[:, 0]
    # Mask quality weighting used by EoMT's upstream instance decoder.
    pos = logits > 0
    quality = (logits.sigmoid() * pos).sum((1, 2)) / pos.sum((1, 2)).clamp_min(1)
    for mode in quality_modes:
        scores = score if mode == "class" else score * quality
        ix = torch.argsort(scores, descending=True, stable=True)[:100]
        ix = ix[scores[ix] >= 0.0001]
        for chunk in ix.split(16):
            if not len(chunk):
                continue
            masks = (
                F.interpolate(logits[chunk, None], (size, size), mode="bilinear", align_corners=False)[:, 0]
                > 0
            )
            preds[mode].extend(
                common.encode_masks(
                    image_id, masks.cpu().numpy(), scores[chunk].cpu().numpy(), crop, (h, w), 0, 100
                )
            )
    return preds


def inference_model(checkpoint, size):
    model = network(checkpoint, size).cuda().eval()
    if torch.all(model.attn_mask_probs == 0):
        model.masked_attn_enabled = False
    return model


@torch.inference_mode()
def evaluate(checkpoint, gt, size, quality_modes):
    model = inference_model(checkpoint, size)
    reference = json.loads(gt.read_bytes())
    preds = {k: [] for k in quality_modes}
    ids = []
    for row in reference["images"]:
        with Image.open(DATA / row["file_name"]) as im:
            bgr = np.asarray(ImageOps.exif_transpose(im).convert("RGB"))[:, :, ::-1]
        h, w = bgr.shape[:2]
        assert (h, w) == (row["height"], row["width"])
        result = predict_image(model, bgr, row["id"], size, quality_modes)
        for mode in quality_modes:
            preds[mode].extend(result[mode])
        ids.append(row["id"])
    return {mode: common.evaluate(gt, rows, ids) for mode, rows in preds.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["prepare", "sweep", "fit", "select"])
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    root = args.output
    root.mkdir(exist_ok=True, parents=True)
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    if args.phase == "prepare":
        prepare(root)
    elif args.phase == "fit":
        python = root / "training_env/bin/python"
        subprocess.run(
            [
                str(python) if python.exists() else sys.executable,
                str(Path(__file__).with_name("train_eomt.py")),
                str(root),
            ],
            check=True,
        )
    elif args.phase == "sweep":
        for size in [672, 896, 1024]:
            path = root / f"source_{size}.json"
            if not path.exists():
                dump(path, evaluate(SOURCE, root / "pilot_gt.json", size, ["class", "quality"]))
    else:
        source = [
            (v["segm"]["AP"], size, mode)
            for size in [672, 896, 1024]
            for mode, v in json.loads((root / f"source_{size}.json").read_text()).items()
        ]
        _, size, mode = max(source)
        selected = []
        for path in sorted((root / "epochs").glob("*.ckpt")):
            dest = root / f"{path.stem}_pilot.json"
            if not dest.exists():
                dump(dest, evaluate(path, root / "pilot_gt.json", size, [mode]))
            ap = json.loads(dest.read_text())[mode]["segm"]["AP"]
            selected.append((ap, path))
        assert len(selected) == 3
        ap, path = max(selected)
        dump(root / "selected.json", {"checkpoint": str(path), "pilot_ap": ap, "size": size, "score": mode})
        for name, ckpt in [("source", SOURCE), ("finetuned", path)]:
            dest = root / f"{name}_val.json"
            if not dest.exists():
                dump(dest, evaluate(ckpt, MATCHED, size, [mode]))


if __name__ == "__main__":
    main()

"""Export original-frame fruit masks (COCO RLE), boxes (xywh) and confidence for one image."""

import argparse
import json
from pathlib import Path

import numpy as np
from experiment import inference_model
from final_eval import detect
from PIL import Image, ImageOps

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("image", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    cfg = json.loads(args.config.read_bytes())
    weights = args.config.with_name("detector.safetensors")
    model = inference_model(weights, cfg["size"])
    with Image.open(args.image) as im:
        bgr = np.asarray(ImageOps.exif_transpose(im).convert("RGB"))[:, :, ::-1]
    rows = detect(model, bgr, 1, cfg["size"], cfg["score"], cfg["tiled"], cfg.get("fragment_fraction", 0))
    args.output.write_text(json.dumps(rows))

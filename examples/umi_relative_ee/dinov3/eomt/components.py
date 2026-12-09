"""Evaluate removing small disconnected foreground fragments from each predicted instance."""

import json
import sys
from pathlib import Path

import cv2
import numpy as np
from experiment import SOURCE, common, dump
from pycocotools import mask as rle


def remove_fragments(rows, fraction):
    if fraction == 0:
        return rows
    cleaned = []
    for row in rows:
        mask = rle.decode(row["segmentation"])
        x, y, w, h = map(int, row["bbox"])
        n, labels, stats, _ = cv2.connectedComponentsWithStats(mask[y : y + h, x : x + w], connectivity=8)
        if n > 2:
            areas = stats[1:, cv2.CC_STAT_AREA]
            keep = np.r_[False, areas >= fraction * areas.max()]
            if not keep[1:].all():
                mask[y : y + h, x : x + w] = keep[labels]
                encoded = rle.encode(np.asfortranarray(mask))
                box = rle.toBbox(encoded).tolist()
                encoded["counts"] = encoded["counts"].decode("ascii")
                row = {**row, "segmentation": encoded, "bbox": box}
        cleaned.append(row)
    return cleaned


def main(root):
    cv2.setNumThreads(1)
    gt = root / "pilot_gt.json"
    ids = [i["id"] for i in json.loads(gt.read_bytes())["images"]]
    keep = set(ids)
    cache = next(SOURCE.parent.parent.glob("common_eval/epoch36*/predictions.json"))
    export = json.loads(cache.read_bytes())
    assert keep <= set(export["evaluated_ids"])
    rows = [r for r in export["predictions"] if r["image_id"] in keep]
    for frac in [0.05, 1.0]:
        dest = root / f"components_{frac}.json"
        if not dest.exists():
            dump(dest, common.evaluate(gt, remove_fragments(rows, frac), ids))


if __name__ == "__main__":
    main(Path(sys.argv[1]))

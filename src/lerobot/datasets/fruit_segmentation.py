# SPDX-License-Identifier: Apache-2.0

"""Read class-agnostic polygons from the main strawberry_detection v3 export."""

import json
import math
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw
from torch import Tensor
from torch.utils.data import Dataset

from lerobot.utils.constants import IMAGENET_STATS


class FruitSegmentationDataset(Dataset):
    """Resize images and their normalized YOLO polygons into a shared coordinate frame."""

    def __init__(
        self,
        root: Path,
        split: str,
        subsets: list[str],
        image_size: tuple[int, int],
        mask_size: tuple[int, int],
        num_queries: int,
        limit: int | None = None,
    ) -> None:
        if split not in {"train", "val", "test"} or not subsets:
            raise ValueError("Specify a main split and at least one dataset name.")
        if limit is not None and limit <= 0:
            raise ValueError("limit must be positive.")
        self.root = root
        if not (root / "ood").is_dir():
            raise ValueError(f"Expected the main v3 export root with an ood/ subdirectory: {root}")
        self.image_size = image_size
        self.mask_size = mask_size
        self.num_queries = num_queries
        self.mean = torch.tensor(IMAGENET_STATS["mean"])
        self.std = torch.tensor(IMAGENET_STATS["std"])
        self.records = []
        counts = dict.fromkeys(subsets, 0)
        with (root / "export_manifest.jsonl").open() as manifest:
            for line in manifest:
                row = json.loads(line)
                if row["collection"] != "main" or row["split"] != split or row["dataset"] not in counts:
                    continue
                name = row["dataset"]
                image, label = Path(row["image"]), Path(row["label"])
                if (
                    image.parent != Path("images", split, name)
                    or label != Path("labels", split, name, image.with_suffix(".txt").name)
                    or len(image.parts) != 4
                ):
                    raise ValueError(f"Unexpected image/label paths in the v3 manifest: {image}, {label}")
                counts[name] += 1
                if limit is None or len(self.records) < limit:
                    count = int(row["polygon_instances"])
                    if not 0 <= count <= num_queries:
                        raise ValueError(
                            f"{image} has {count} instances for {num_queries} queries. Increase the query budget."
                        )
                    self.records.append((image, label, count))
        missing = [name for name, count in counts.items() if count == 0]
        if missing:
            raise ValueError(f"No main {split} samples found for {missing} in {root}.")

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> tuple[Tensor, dict[str, Tensor]]:
        image, label, count = self.records[index]
        with Image.open(self.root / image) as source:
            rgb = source.convert("RGB").resize(self.image_size[::-1], Image.Resampling.BILINEAR)
            pixels = torch.from_numpy(np.array(rgb)).permute(2, 0, 1).float().div_(255)
        polygons = (self.root / label).read_text().splitlines()
        if len(polygons) != count:
            raise ValueError(
                f"{label} has {len(polygons)} annotations, expected {count} from the v3 manifest."
            )

        height, width = self.mask_size
        masks = np.zeros((count, height, width), dtype=np.bool_)
        boxes = torch.empty((count, 4), dtype=torch.float32)
        for idx, line in enumerate(polygons):
            fields = line.split()
            if len(fields) < 7 or len(fields) % 2 == 0 or fields[0] != "0":
                raise ValueError(f"Expected a class-0 polygon in {label}, line {idx + 1}.")
            coords = [float(value) for value in fields[1:]]
            if not all(math.isfinite(value) and 0 <= value <= 1 for value in coords):
                raise ValueError(f"Invalid normalized coordinates in {label}, line {idx + 1}.")
            x, y = coords[::2], coords[1::2]
            xmin, ymin, xmax, ymax = min(x), min(y), max(x), max(y)
            if xmin == xmax or ymin == ymax:
                raise ValueError(f"Degenerate polygon in {label}, line {idx + 1}.")
            boxes[idx] = torch.tensor((xmin, ymin, xmax, ymax))
            canvas = Image.new("1", (width, height))
            ImageDraw.Draw(canvas).polygon(
                [
                    (min(width - 1, px * width), min(height - 1, py * height))
                    for px, py in zip(x, y, strict=True)
                ],
                fill=1,
            )
            masks[idx] = np.asarray(canvas)
        return (pixels - self.mean) / self.std, {"boxes": boxes, "masks": torch.from_numpy(masks)}


def collate_fruit_segmentation(
    samples: list[tuple[Tensor, dict[str, Tensor]]],
) -> tuple[Tensor, list[dict[str, Tensor]]]:
    images, targets = zip(*samples, strict=True)
    return torch.stack(images), list(targets)

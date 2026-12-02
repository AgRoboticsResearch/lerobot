# SPDX-License-Identifier: Apache-2.0

import json

import pytest
import torch
from PIL import Image

from lerobot.datasets.fruit_segmentation import FruitSegmentationDataset


def test_v3_loader_preserves_separate_instances_and_uses_only_main(tmp_path):
    (tmp_path / "ood").mkdir()
    image = "images/train/berries/frame.png"
    label = "labels/train/berries/frame.txt"
    for path in (image, label):
        (tmp_path / path).parent.mkdir(parents=True)
    Image.new("RGB", (30, 20)).save(tmp_path / image)
    (tmp_path / label).write_text("0 .1 .2 .3 .2 .3 .4 .1 .4\n0 .5 .6 .8 .6 .8 .9 .5 .9\n")
    record = {"dataset": "berries", "split": "train", "image": image, "label": label, "polygon_instances": 2}
    rows = [{"collection": "ood", **record}, {"collection": "main", **record}]
    (tmp_path / "export_manifest.jsonl").write_text("\n".join(json.dumps(row) for row in rows))

    data = FruitSegmentationDataset(tmp_path, "train", ["berries"], (32, 48), (8, 12), num_queries=2)
    assert len(data) == 1
    pixels, target = data[0]
    assert pixels.shape == (3, 32, 48)
    assert target["masks"].shape == (2, 8, 12)
    assert not (target["masks"][0] & target["masks"][1]).any()
    torch.testing.assert_close(target["boxes"], torch.tensor([[0.1, 0.2, 0.3, 0.4], [0.5, 0.6, 0.8, 0.9]]))

    with pytest.raises(ValueError, match="Increase the query budget"):
        FruitSegmentationDataset(tmp_path, "train", ["berries"], (32, 48), (8, 12), num_queries=1)

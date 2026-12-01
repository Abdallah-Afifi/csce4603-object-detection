"""COCO bonus data: scripts/make_coco5_subset.py and src.dataset.COCO5Dataset on a fake COCO folder."""
import json

import numpy as np
import pytest
import torch

from scripts import make_coco5_subset as M
from src import dataset as D
from src.model import build_model
from src.train_utils import EncodedDataset, detection_collate
from tests.fake_voc import make_fake_coco, make_fake_voc


@pytest.fixture()
def subset(tmp_path):
    ann = make_fake_coco(tmp_path / "coco")
    out = tmp_path / "coco5"
    M.main(["--annotations", str(ann), "--out", str(out), "--workers", "2"])
    return out


def test_subset_keeps_only_good_images_with_our_classes(subset):
    data = json.loads((subset / "annotations" / "instances_train2017.json").read_text())
    ids = sorted(im["id"] for im in data["images"])
    assert ids == [1, 2, 3, 5]          # 4 is dog-only; 6 failed the size check
    assert {c["name"] for c in data["categories"]} == set(D.COCO_TO_OURS)
    assert all((subset / "train2017" / im["file_name"]).exists() for im in data["images"])
    assert "person" in (subset / "subset_counts.md").read_text()


def test_subset_options(tmp_path):
    ann = make_fake_coco(tmp_path / "coco")
    data = json.loads(ann.read_text())
    imgs, _, skipped = M.choose_images(data, None, True, 0)
    assert 3 not in {im["id"] for im in imgs} and skipped["person_only"] == 1
    imgs, _, skipped = M.choose_images(data, 2, False, 0)
    assert len(imgs) == 2 and skipped["not_sampled"] == 3


def test_coco5_dataset_follows_the_interface(subset):
    ds = D.COCO5Dataset(subset, split="train2017", augment=False)
    assert len(ds) == 4 and ds.info["crowd_boxes_dropped"] == 1
    by_id = {r["id"]: r for r in ds.records}
    assert by_id["coco_1"]["labels"].tolist() == [D.CLASS_TO_ID["person"], D.CLASS_TO_ID["motorbike"]]
    assert by_id["coco_1"]["boxes"][1].tolist() == [100, 80, 220, 170]    # xywh -> xyxy
    assert by_id["coco_2"]["labels"].tolist() == [D.CLASS_TO_ID["car"]]   # crowd person gone
    for augment in (False, True):
        ds = D.COCO5Dataset(subset, split="train2017", augment=augment)
        for i in range(len(ds)):
            image, target = ds[i]
            assert image.dtype == torch.float32 and tuple(image.shape) == (3, 384, 384)
            assert target["boxes"].shape[1] == 4 and target["labels"].dtype == torch.int64
            assert (target["boxes"][:, 2] > target["boxes"][:, 0]).all()
            assert "difficult" not in target                               # same as VOC train
            sat = _inside_saturation(image, target["boxes"])
            assert all(s > 0.9 for s in sat), (target["image_id"], sat)


def _inside_saturation(image, boxes, margin=3):
    import cv2
    bgr = D.denormalize(image)
    out = []
    for x1, y1, x2, y2 in boxes.round().int().tolist():
        patch = bgr[y1 + margin:y2 - margin, x1 + margin:x2 - margin]
        if patch.size:
            out.append(float((cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)[..., 1] > 60).mean()))
    return out


def test_coco5_options(subset):
    assert len(D.COCO5Dataset(subset, drop_person_only=True)) == 3
    small = D.COCO5Dataset(subset, max_images=2, seed=0)
    assert len(small) == 2 and [r["id"] for r in small.records] == \
        [r["id"] for r in D.COCO5Dataset(subset, max_images=2, seed=0).records]


def test_train_script_concatenates_voc_and_coco(subset, tmp_path):
    """configs/centernet_voc5_coco.yaml path: build_datasets adds COCO to VOC train only."""
    from scripts.train import build_datasets
    from src.config import apply_overrides, load_config
    voc = make_fake_voc(tmp_path / "VOCdevkit")
    cfg = apply_overrides(load_config("configs/centernet_voc5_coco.yaml"), [f"data.voc_root={voc}"])
    assert cfg["data"]["extra_train"][0]["class"] == "COCO5Dataset"
    cfg["data"]["extra_train"] = [{"class": "COCO5Dataset", "kwargs": {"root": str(subset), "split": "train2017"}}]
    train, val = build_datasets(cfg)
    voc_only, _ = build_datasets({**cfg, "data": {**cfg["data"], "extra_train": None}})
    assert len(train) == len(voc_only) + 4
    model = build_model({"classes": D.CLASSES, "model": {
        "head": "centernet", "backbone_widths": [8, 16, 32, 64], "backbone_depths": [1, 1, 1, 1],
        "neck_channels": 16, "head_channels": 16}})
    data = EncodedDataset(train, model.target_encoder())
    images, _, targets = detection_collate([data[i] for i in (0, len(train) - 1)])
    assert targets[-1]["image_id"].startswith("coco_") and images.shape[0] == 2

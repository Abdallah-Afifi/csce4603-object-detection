"""COCO5Dataset and the selection in scripts/prepare_coco.py, on a tiny generated COCO."""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch
from torch.utils.data import ConcatDataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from src.dataset import CLASSES, COCO5Dataset, COCO_TO_ID  # noqa: E402
import prepare_coco  # noqa: E402


def _coco_dict():
    images = [{"id": i, "file_name": f"{i:012d}.jpg", "width": 200, "height": 100} for i in range(1, 7)]
    ann = lambda i, img, cat, box, crowd=0: {"id": i, "image_id": img, "category_id": cat, "bbox": box,
                                             "iscrowd": crowd}
    annotations = [
        ann(1, 1, 3, [10, 10, 50, 30]),          # car -> rare-class image
        ann(2, 1, 1, [100, 20, 20, 60]),         # person in the same image
        ann(3, 2, 1, [5, 5, 30, 60]),            # person only
        ann(4, 3, 1, [5, 5, 30, 60]),            # person only
        ann(5, 4, 1, [0, 0, 100, 100], crowd=1), # crowd -> image skipped
        ann(6, 4, 6, [10, 10, 80, 50]),
        ann(7, 5, 18, [10, 10, 50, 50]),         # dog: not our class -> image not selected
        ann(8, 6, 4, [10, 10, 1, 40]),           # 1-px-wide motorcycle -> dropped, image empty
    ]
    return {"images": images, "annotations": annotations}


def test_select_rules():
    records, stats = prepare_coco.select(_coco_dict(), person_only=1, seed=0, min_side=2.0)
    files = [r["file"] for r in records]
    assert files[0] == "000000000001.jpg"                     # rare-class image always kept
    assert len(files) == 2                                     # + 1 of the 2 person-only images
    assert "000000000004.jpg" not in files and "000000000005.jpg" not in files and "000000000006.jpg" not in files
    car_rec = records[0]
    assert car_rec["boxes"][0] == [10, 10, 60, 40]            # xywh -> xyxy
    assert car_rec["labels"] == [CLASSES.index("car"), CLASSES.index("person")]
    assert stats["skipped_crowd"] == 1 and stats["person_only_images"] == 2
    # the person-only sample is reproducible
    assert [r["file"] for r in prepare_coco.select(_coco_dict(), 1, 0, 2.0)[0]] == files


def test_coco_ids_match_our_classes():
    assert {CLASSES[v] for v in COCO_TO_ID.values()} == set(CLASSES)
    assert CLASSES[COCO_TO_ID[4]] == "motorbike" and CLASSES[COCO_TO_ID[6]] == "bus"


def test_check_image_rejects_wrong_size_and_garbage():
    ok, data = cv2.imencode(".jpg", np.zeros((100, 200, 3), np.uint8))
    assert prepare_coco.check_image(data.tobytes(), 200, 100)
    assert not prepare_coco.check_image(data.tobytes(), 100, 200)
    assert not prepare_coco.check_image(b"not a jpeg", 200, 100)


@pytest.fixture
def fake_coco(tmp_path):
    root = tmp_path / "coco"
    (root / "train2017").mkdir(parents=True)
    img = np.full((100, 200, 3), 90, np.uint8)
    cv2.imwrite(str(root / "train2017" / "a.jpg"), img)
    cv2.imwrite(str(root / "train2017" / "b.jpg"), img[:, :100])
    index = [{"file": "a.jpg", "width": 200, "height": 100, "boxes": [[20, 10, 120, 60]], "labels": [1]},
             {"file": "b.jpg", "width": 100, "height": 100, "boxes": [[0, 0, 50, 50], [60, 60, 90, 90]],
              "labels": [0, 4]}]
    (root / "coco5_train2017.json").write_text(json.dumps(index))
    return root


def test_coco_dataset_output_format(fake_coco):
    ds = COCO5Dataset(fake_coco, input_size=96)
    assert len(ds) == 2
    image, target = ds[0]
    assert image.shape == (3, 96, 96) and image.dtype == torch.float32
    # 200x100 -> scale 0.48, padded 24 px top: box [20,10,120,60] -> [9.6, 28.8, 57.6, 52.8]
    assert torch.allclose(target["boxes"], torch.tensor([[9.6, 28.8, 57.6, 52.8]]), atol=1e-4)
    assert target["labels"].tolist() == [1] and "difficult" not in target
    assert target["image_id"] == "coco_a"


def test_coco_dataset_augment_keeps_boxes_valid(fake_coco):
    ds = COCO5Dataset(fake_coco, input_size=96, augment=True)
    torch.manual_seed(0)
    for _ in range(20):
        for i in range(len(ds)):
            _, t = ds[i]
            b = t["boxes"]
            assert ((b >= 0) & (b <= 96)).all() and (b[:, 2] > b[:, 0]).all() and (b[:, 3] > b[:, 1]).all()


def test_coco_dataset_rejects_size_mismatch(fake_coco):
    index = json.loads((fake_coco / "coco5_train2017.json").read_text())
    index[0]["width"] = 300
    (fake_coco / "coco5_train2017.json").write_text(json.dumps(index))
    with pytest.raises(ValueError, match="annotation says"):
        COCO5Dataset(fake_coco, input_size=96)[0]


def test_coco_concat_with_another_dataset(fake_coco):
    ds = ConcatDataset([COCO5Dataset(fake_coco, input_size=96), COCO5Dataset(fake_coco, input_size=96)])
    assert len(ds) == 4 and ds[3][1]["labels"].tolist() == [0, 4]


def test_missing_index_explains_what_to_run(tmp_path):
    with pytest.raises(FileNotFoundError, match="prepare_coco.py"):
        COCO5Dataset(tmp_path)

"""Writes a tiny PASCAL VOC-format folder for testing src/dataset.py without downloading VOC.

It reproduces the edge cases of the real data:
  * VOC2007 ids ("000005") and VOC2012 ids ("2008_000003")
  * a VOC2012 image that re-uses a VOC2007 trainval image ("2007_000005") -> must be deduplicated
  * a VOC2012 image that is also in VOC2007 test ("2007_000033") -> must stay out of train/val
  * images with only other classes (dog) and images whose only objects are difficult
Each object is a filled rectangle in its class colour on a grey background, so a test can check
that boxes still sit on their rectangle after augmentation.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

CLASS_BGR = {"person": (0, 0, 255), "car": (0, 255, 0), "bicycle": (255, 0, 0),
             "motorbike": (0, 255, 255), "bus": (255, 0, 255), "dog": (255, 255, 0)}
BACKGROUND = 128


def _write_image(base: Path, file_id: str, objects, size):
    w, h = size
    img = np.full((h, w, 3), BACKGROUND, np.uint8)
    xml = [f"<annotation><filename>{file_id}.jpg</filename>",
           f"<size><width>{w}</width><height>{h}</height><depth>3</depth></size>"]
    for name, (x1, y1, x2, y2), difficult in objects:
        img[y1 - 1:y2, x1 - 1:x2] = CLASS_BGR[name]  # VOC coords are 1-based, inclusive
        xml.append(f"<object><name>{name}</name><pose>Unspecified</pose><truncated>0</truncated>"
                   f"<difficult>{int(difficult)}</difficult><bndbox><xmin>{x1}</xmin><ymin>{y1}</ymin>"
                   f"<xmax>{x2}</xmax><ymax>{y2}</ymax></bndbox></object>")
    xml.append("</annotation>")
    cv2.imwrite(str(base / "JPEGImages" / f"{file_id}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 100])
    (base / "Annotations" / f"{file_id}.xml").write_text("".join(xml))


def _random_objects(rng, size, n_max=3):
    w, h = size
    names = ["person", "person", "car", "bicycle", "motorbike", "bus"]
    objs = []
    for _ in range(rng.integers(1, n_max + 1)):
        bw, bh = int(rng.integers(30, w // 2)), int(rng.integers(30, h // 2))
        x1, y1 = int(rng.integers(1, w - bw)), int(rng.integers(1, h - bh))
        objs.append((names[rng.integers(len(names))], (x1, y1, x1 + bw, y1 + bh), False))
    return objs


def make_fake_voc(root: Path) -> Path:
    """Creates root/VOC2007 and root/VOC2012; returns root."""
    rng = np.random.default_rng(0)
    sizes = [(500, 375), (375, 500), (333, 250)]
    plan = {
        (2007, "trainval"): [f"{i:06d}" for i in range(1, 31)],
        (2007, "test"): [f"{i:06d}" for i in range(31, 41)],
        (2012, "trainval"): [f"2008_{i:06d}" for i in range(1, 21)] + ["2007_000005", "2007_000033"],
    }
    special = {
        "000002": [("dog", (10, 10, 100, 100), False)],                      # none of the 5 classes
        "000003": [("car", (10, 10, 120, 90), True)],                        # only a difficult object
        "000004": [("person", (20, 20, 80, 200), False), ("bus", (100, 50, 300, 200), True)],
    }
    for year in (2007, 2012):
        base = root / f"VOC{year}"
        for sub in ("Annotations", "JPEGImages", "ImageSets/Main"):
            (base / sub).mkdir(parents=True, exist_ok=True)
    for (year, image_set), ids in plan.items():
        base = root / f"VOC{year}"
        (base / "ImageSets" / "Main" / f"{image_set}.txt").write_text("\n".join(ids) + "\n")
        for k, file_id in enumerate(ids):
            size = sizes[k % len(sizes)]
            objects = special.get(file_id) or _random_objects(rng, size)
            _write_image(base, file_id, objects, size)
    return root


def make_fake_coco(root: Path) -> Path:
    """Writes root/source/*.jpg and root/instances_train2017.json in COCO format.

    coco_url points at the local files (file://), so make_coco5_subset.py can "download" them.
    Edge cases: motorcycle (-> motorbike), a crowd box, a person-only image, a dog-only image and
    an image whose real size disagrees with its annotation.
    """
    src = root / "source"
    src.mkdir(parents=True, exist_ok=True)
    cats = [{"id": 1, "name": "person"}, {"id": 2, "name": "bicycle"}, {"id": 3, "name": "car"},
            {"id": 4, "name": "motorcycle"}, {"id": 6, "name": "bus"}, {"id": 18, "name": "dog"}]
    plan = {  # image id -> list of (category id, [x, y, w, h], iscrowd)
        1: [(1, [10, 20, 60, 120], 0), (4, [100, 80, 120, 90], 0)],
        2: [(3, [50, 50, 150, 80], 0), (1, [0, 0, 200, 150], 1)],   # crowd box dropped
        3: [(1, [30, 30, 50, 100], 0)],                               # person only
        4: [(18, [40, 40, 100, 100], 0)],                             # dog only
        5: [(6, [20, 30, 200, 120], 0), (2, [250, 100, 60, 50], 0)],
        6: [(3, [10, 10, 50, 40], 0)],                                # wrong size in annotation
    }
    colour = {1: (0, 0, 255), 2: (255, 0, 0), 3: (0, 255, 0), 4: (0, 255, 255), 6: (255, 0, 255),
              18: (255, 255, 0)}
    images, anns = [], []
    for image_id, objs in plan.items():
        w, h = 400, 300
        img = np.full((h, w, 3), BACKGROUND, np.uint8)
        for cat, (x, y, bw, bh), crowd in objs:
            if not crowd:
                img[y:y + bh, x:x + bw] = colour[cat]
            anns.append({"id": len(anns) + 1, "image_id": image_id, "category_id": cat,
                         "bbox": [x, y, bw, bh], "iscrowd": crowd, "area": bw * bh})
        name = f"{image_id:012d}.jpg"
        cv2.imwrite(str(src / name), img, [cv2.IMWRITE_JPEG_QUALITY, 100])
        aw, ah = (w, h) if image_id != 6 else (h, w)
        images.append({"id": image_id, "file_name": name, "width": aw, "height": ah,
                       "coco_url": (src / name).resolve().as_uri()})
    path = root / "instances_train2017.json"
    import json
    path.write_text(json.dumps({"images": images, "annotations": anns, "categories": cats}))
    return path

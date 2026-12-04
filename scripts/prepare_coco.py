"""Download the COCO images that contain our 5 classes and write the index COCO5Dataset reads.

    python scripts/prepare_coco.py --split train2017                     # select, download, verify, index
    python scripts/prepare_coco.py --split train2017 --stats             # only print what would be selected

Needs data/coco/annotations_trainval2017.zip (or annotations/instances_<split>.json):
    curl -L -C - -o data/coco/annotations_trainval2017.zip \\
         http://images.cocodataset.org/annotations/annotations_trainval2017.zip

Selection (COCO is extra *training* data; validation and test stay on PASCAL VOC):
  - non-crowd boxes of person, bicycle, car, motorcycle (= our motorbike) and bus;
  - every image with at least one car, bicycle, motorbike or bus;
  - a seeded random sample of person-only images, capped by --person-only (person already
    dominates VOC, so we do not take all ~45k of them);
  - images with a crowd region of our classes are skipped: the region has no per-object boxes,
    so every person in it would be taught as background.
Only the selected images are downloaded (about 160 kB each, in parallel), instead of the 19 GB
train2017.zip. Each image is decoded and its size checked against the annotation before it is
saved, so a truncated download never reaches training. Re-running resumes: images already on
disk are kept. The index data/coco/coco5_<split>.json lists only images that passed the check.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.request
import zipfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from src.dataset import CLASSES, COCO_TO_ID  # noqa: E402

URL = "http://images.cocodataset.org/{split}/{file}"
RARE = {COCO_TO_ID[c] for c in (2, 3, 4, 6)}   # our ids of bicycle, car, motorbike, bus


def load_annotations(root: Path, split: str) -> dict:
    path = root / "annotations" / f"instances_{split}.json"
    if not path.exists():
        zpath = root / "annotations_trainval2017.zip"
        if not zpath.exists():
            raise SystemExit(f"Neither {path} nor {zpath} exists; see the instructions at the top of this file.")
        with zipfile.ZipFile(zpath) as z:
            z.extract(f"annotations/instances_{split}.json", root)
    return json.loads(path.read_text())


def select(coco: dict, person_only: int, seed: int, min_side: float):
    """Returns (records, stats). Each record: {file, width, height, boxes, labels}."""
    images = {im["id"]: im for im in coco["images"]}
    boxes, crowd = {}, set()
    for a in coco["annotations"]:
        cid = a["category_id"]
        if cid not in COCO_TO_ID:
            continue
        if a.get("iscrowd"):
            crowd.add(a["image_id"])
            continue
        x, y, w, h = a["bbox"]
        if w < min_side or h < min_side:            # sub-pixel / 1-px boxes carry no signal
            continue
        boxes.setdefault(a["image_id"], []).append(([x, y, x + w, y + h], COCO_TO_ID[cid]))

    stats = Counter(images_with_our_classes=len(boxes.keys() | crowd), skipped_crowd=len(crowd))
    rare, person = [], []
    for image_id, objs in boxes.items():
        if image_id in crowd:
            continue
        (rare if any(lab in RARE for _, lab in objs) else person).append(image_id)
    rng = np.random.default_rng(seed)
    person = sorted(person)
    sampled = sorted(rng.choice(person, size=min(person_only, len(person)), replace=False).tolist()) if person else []
    stats.update(rare_class_images=len(rare), person_only_images=len(person), person_only_kept=len(sampled))

    records = []
    for image_id in sorted(rare) + sampled:
        im, objs = images[image_id], boxes[image_id]
        records.append({"file": im["file_name"], "width": im["width"], "height": im["height"],
                        "boxes": [[round(v, 2) for v in b] for b, _ in objs], "labels": [lab for _, lab in objs]})
        for _, lab in objs:
            stats[f"objects_{CLASSES[lab]}"] += 1
    stats["selected_images"] = len(records)
    return records, stats


def check_image(data: bytes, width: int, height: int) -> bool:
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    return img is not None and img.shape[1] == width and img.shape[0] == height


def fetch(rec: dict, out_dir: Path, split: str, retries: int = 6, timeout: float = 40.0) -> str:
    """'ok', 'exists' or 'failed: <reason>'."""
    path = out_dir / rec["file"]
    if path.exists():
        return "exists"
    last = ""
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(URL.format(split=split, file=rec["file"]), timeout=timeout) as resp:
                data = resp.read()
            if not check_image(data, rec["width"], rec["height"]):
                last = "corrupt or size mismatch"
                continue
            tmp = path.with_suffix(".part")
            tmp.write_bytes(data)
            tmp.replace(path)
            return "ok"
        except Exception as e:  # network errors: back off and retry
            last = f"{type(e).__name__}: {e}"
            time.sleep(min(30, 2 ** attempt))
    return f"failed: {last}"


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", type=Path, default=ROOT / "data/coco")
    p.add_argument("--split", default="train2017")
    p.add_argument("--person-only", type=int, default=12000, help="max person-only images to keep")
    p.add_argument("--min-side", type=float, default=2.0, help="drop boxes thinner than this (original px)")
    p.add_argument("--workers", type=int, default=32)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--stats", action="store_true", help="print the selection and stop")
    p.add_argument("--verify-existing", action="store_true",
                   help="re-check images already on disk (slow); otherwise they are trusted")
    args = p.parse_args(argv)

    records, stats = select(load_annotations(args.root, args.split), args.person_only, args.seed, args.min_side)
    for k, v in sorted(stats.items()):
        print(f"  {k}: {v}")
    if args.stats:
        return

    out_dir = args.root / args.split
    out_dir.mkdir(parents=True, exist_ok=True)
    for part in out_dir.glob("*.part"):
        part.unlink()
    if args.verify_existing:
        for rec in records:
            path = out_dir / rec["file"]
            if path.exists() and not check_image(path.read_bytes(), rec["width"], rec["height"]):
                print(f"  re-downloading {rec['file']} (failed the check)")
                path.unlink()

    todo = [r for r in records if not (out_dir / r["file"]).exists()]
    print(f"{len(records) - len(todo)} images already on disk, downloading {len(todo)}")
    t0, done, failed = time.time(), 0, []
    with ThreadPoolExecutor(args.workers) as pool:
        futures = {pool.submit(fetch, r, out_dir, args.split): r for r in todo}
        for fut in as_completed(futures):
            status = fut.result()
            done += 1
            if status.startswith("failed"):
                failed.append((futures[fut]["file"], status))
            if done % 500 == 0 or done == len(todo):
                rate = done / max(time.time() - t0, 1e-9)
                print(f"  {done}/{len(todo)} ({rate:.1f} img/s, eta {(len(todo) - done) / max(rate, 1e-9) / 60:.0f} min, "
                      f"{len(failed)} failed)", flush=True)

    ok = [r for r in records if (out_dir / r["file"]).exists()]
    index = args.root / f"coco5_{args.split}.json"
    index.write_text(json.dumps(ok))
    print(f"wrote {index}: {len(ok)} of {len(records)} selected images")
    for name, why in failed[:20]:
        print(f"  failed {name}: {why}")
    if failed:
        print(f"{len(failed)} images failed; re-run the same command to retry them")


if __name__ == "__main__":
    main()

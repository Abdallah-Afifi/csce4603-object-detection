"""Build a COCO subset with only our 5 classes, downloading just the images it needs. Owner: Mariam Abdelaal

The full COCO train2017 image archive is 18 GB. This script reads the annotation file
(annotations_trainval2017.zip, 241 MB, from cocodataset.org) and downloads only the images that
contain person, car, bicycle, motorcycle or bus, up to --max-images:

    python scripts/make_coco5_subset.py --annotations data/coco/annotations/instances_train2017.json \
        --out data/coco5 --max-images 15000 --drop-person-only
    python scripts/make_coco5_subset.py --annotations ... --dry-run        # counts only, no download

Writes:
    <out>/annotations/instances_<split>.json   only the chosen images and our 5 categories
    <out>/<split>/<file_name>                   the images (re-running skips files already there)
    <out>/subset_counts.md                      images and objects per class, for the report

Then train with configs/centernet_voc5_coco.yaml (data.extra_train points at <out>).

Every downloaded image is opened once to check that its size matches the annotation; an image that
fails to download or does not match is left out of the written annotation file, so training never
hits a bad file.
"""
from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from src.dataset import CLASSES, COCO_TO_OURS  # noqa: E402


def choose_images(data: dict, max_images: int | None, drop_person_only: bool, seed: int):
    """Returns (chosen image entries, kept annotations, Counter of what was skipped)."""
    ours = {c["id"] for c in data["categories"] if c["name"] in COCO_TO_OURS}
    person = next(c["id"] for c in data["categories"] if c["name"] == "person")
    anns: dict[int, list] = {}
    for a in data["annotations"]:
        if a["category_id"] in ours:
            anns.setdefault(a["image_id"], []).append(a)
    skipped = Counter()
    candidates = []
    for im in sorted(data["images"], key=lambda im: im["id"]):
        objs = [a for a in anns.get(im["id"], []) if not a.get("iscrowd", 0)]
        if not objs:
            skipped["no_5_class_objects"] += 1
            continue
        if drop_person_only and all(a["category_id"] == person for a in objs):
            skipped["person_only"] += 1
            continue
        candidates.append(im)
    if max_images is not None and max_images < len(candidates):
        pick = np.sort(np.random.default_rng(seed).choice(len(candidates), max_images, replace=False))
        skipped["not_sampled"] = len(candidates) - max_images
        candidates = [candidates[i] for i in pick]
    keep = {im["id"] for im in candidates}
    return candidates, [a for i in sorted(keep) for a in anns[i]], skipped


def fetch(im: dict, dest: Path, timeout: float = 30.0) -> tuple[int, str | None]:
    """Downloads one image if missing and checks its size. Returns (image id, error or None)."""
    path = dest / im["file_name"]
    try:
        if not path.exists() or path.stat().st_size == 0:
            tmp = path.with_suffix(path.suffix + ".part")
            with urllib.request.urlopen(im["coco_url"], timeout=timeout) as r, open(tmp, "wb") as f:
                f.write(r.read())
            tmp.replace(path)
        img = cv2.imread(str(path), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
        if img is None:
            return im["id"], "unreadable"
        if (img.shape[1], img.shape[0]) != (im["width"], im["height"]):
            return im["id"], f"size {img.shape[1]}x{img.shape[0]} != annotation {im['width']}x{im['height']}"
        return im["id"], None
    except Exception as e:  # network errors: report and leave the image out
        return im["id"], f"{type(e).__name__}: {e}"


def counts_table(images: list, anns: list, categories: list) -> str:
    name = {c["id"]: COCO_TO_OURS[c["name"]] for c in categories if c["name"] in COCO_TO_OURS}
    objects, per_image = Counter(), {}
    for a in anns:
        if not a.get("iscrowd", 0):
            objects[name[a["category_id"]]] += 1
            per_image.setdefault(a["image_id"], set()).add(name[a["category_id"]])
    with_class = Counter(c for s in per_image.values() for c in s)
    total = sum(objects.values())
    lines = ["| Class | images | objects | share of objects |", "|---|---:|---:|---:|"]
    for c in CLASSES:
        lines.append(f"| {c} | {with_class[c]} | {objects[c]} | {100 * objects[c] / max(1, total):.1f}% |")
    lines.append(f"| **all** | {len(images)} | {total} | 100% |")
    return "\n".join(lines) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--annotations", required=True, type=Path, help="COCO instances_<split>.json")
    ap.add_argument("--out", type=Path, default=ROOT / "data/coco5")
    ap.add_argument("--split", default="train2017")
    ap.add_argument("--max-images", type=int, default=15000)
    ap.add_argument("--drop-person-only", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--dry-run", action="store_true", help="print counts, download nothing")
    args = ap.parse_args(argv)

    data = json.loads(args.annotations.read_text())
    images, anns, skipped = choose_images(data, args.max_images, args.drop_person_only, args.seed)
    print(f"{len(images)} images chosen; skipped: {dict(skipped)}")
    print(counts_table(images, anns, data["categories"]))
    if args.dry_run:
        return

    dest = args.out / args.split
    dest.mkdir(parents=True, exist_ok=True)
    failed = {}
    with ThreadPoolExecutor(args.workers) as pool:
        futures = [pool.submit(fetch, im, dest) for im in images]
        for k, fut in enumerate(as_completed(futures), 1):
            image_id, err = fut.result()
            if err:
                failed[image_id] = err
            if k % 500 == 0 or k == len(futures):
                print(f"  {k}/{len(futures)} done, {len(failed)} failed", flush=True)

    images = [im for im in images if im["id"] not in failed]
    anns = [a for a in anns if a["image_id"] not in failed]
    cats = [c for c in data["categories"] if c["name"] in COCO_TO_OURS]
    (args.out / "annotations").mkdir(parents=True, exist_ok=True)
    out_json = args.out / "annotations" / f"instances_{args.split}.json"
    out_json.write_text(json.dumps({"images": images, "annotations": anns, "categories": cats}))
    table = counts_table(images, anns, cats)
    note = (f"COCO {args.split} subset: {len(images)} images with our classes "
            f"(max {args.max_images}, seed {args.seed}, person-only images "
            f"{'dropped' if args.drop_person_only else 'kept'}); {len(failed)} left out (download or size check).\n\n")
    (args.out / "subset_counts.md").write_text(note + table)
    for image_id, err in list(failed.items())[:10]:
        print(f"  left out {image_id}: {err}")
    print(f"saved {out_json} ({len(images)} images) and {args.out / 'subset_counts.md'}")


if __name__ == "__main__":
    main()

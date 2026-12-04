"""Check our hand labels on the campus frames (data/own_frames) before scoring the model on them. Owner: Mariam Abdelaal

    python scripts/check_campus_labels.py                          # data/own_frames
    python scripts/check_campus_labels.py --root data/own_frames --preview 12

Errors (exit code 1; fix them, because evaluation would score the model against wrong labels):
  * a frame in JPEGImages/ with no XML in Annotations/, or an XML with no frame
  * a class name that is not one of ours (a typo such as "motorcycle" or "cars" would make the
    loader silently ignore that object, and every detection of it would count as a false positive)
  * the size in the XML differs from the image (wrong file, or the tool saw it rotated)
  * a box with no area or outside the image
Warnings: frames with no objects (fine for background frames, but check they are meant to be empty).

Writes <root>/label_counts.md (frames and objects per class, for the README and report) and
docs/figures/own_frames_preview.png (random frames with their labels drawn, to eyeball).
"""
from __future__ import annotations

import argparse
import sys
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from src.dataset import CLASSES  # noqa: E402

TYPOS = {"motorcycle": "motorbike", "motorbikes": "motorbike", "bike": "bicycle", "cycle": "bicycle",
         "people": "person", "pedestrian": "person", "man": "person", "woman": "person", "cars": "car",
         "vehicle": "car", "buses": "bus", "minibus": "bus", "microbus": "car", "van": "car"}


def check(root: Path):
    """Returns (errors, warnings, per-frame objects {id: [(name, box, difficult)]}, Counter)."""
    errors, warnings, frames = [], [], {}
    images = {p.stem: p for p in sorted((root / "JPEGImages").glob("*"))
              if p.suffix.lower() in (".jpg", ".jpeg", ".png")}
    if not images:
        return [f"no frames in {root / 'JPEGImages'} (run scripts/extract_frames.py first)"], [], {}, Counter()
    for xml in sorted((root / "Annotations").glob("*.xml")):
        if xml.stem not in images:
            errors.append(f"{xml.stem}: XML has no frame in JPEGImages/")
    for fid, img_path in images.items():
        xml_path = root / "Annotations" / f"{fid}.xml"
        if not xml_path.exists():
            errors.append(f"{fid}: not labelled yet (no {xml_path.name})")
            continue
        try:
            ann = ET.parse(xml_path).getroot()
        except ET.ParseError as e:
            errors.append(f"{fid}: broken XML ({e})")
            continue
        img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        h, w = img.shape[:2]
        try:
            aw, ah = int(ann.findtext("size/width")), int(ann.findtext("size/height"))
            if (aw, ah) != (w, h):
                errors.append(f"{fid}: XML size {aw}x{ah} but image is {w}x{h}")
        except (TypeError, ValueError):
            errors.append(f"{fid}: XML has no <size> (the loader needs width and height)")
        objs = []
        for obj in ann.iter("object"):
            name = obj.findtext("name", "").strip().lower()
            if name not in CLASSES:
                hint = f" (did you mean '{TYPOS[name]}'?)" if name in TYPOS else ""
                errors.append(f"{fid}: class '{name}' is not one of {CLASSES}{hint}")
                continue
            try:
                box = [float(obj.findtext(f"bndbox/{k}")) for k in ("xmin", "ymin", "xmax", "ymax")]
            except (TypeError, ValueError):
                errors.append(f"{fid}: '{name}' has no complete <bndbox>")
                continue
            x1, y1, x2, y2 = box
            if x2 <= x1 or y2 <= y1:
                errors.append(f"{fid}: '{name}' box {box} has no area")
            elif x1 < 0 or y1 < 0 or x2 > w + 1 or y2 > h + 1:
                errors.append(f"{fid}: '{name}' box {box} is outside the {w}x{h} image")
            objs.append((name, box, obj.findtext("difficult", "0").strip() == "1"))
        if not objs:
            warnings.append(f"{fid}: no objects (background frame?)")
        frames[fid] = objs
    counts = Counter()
    for objs in frames.values():
        for name, _, diff in objs:
            counts[(name, "objects")] += 1
            counts[(name, "difficult")] += int(diff)
        for name in {o[0] for o in objs}:
            counts[(name, "frames")] += 1
    return errors, warnings, frames, counts


def counts_table(frames, counts) -> str:
    lines = ["| Class | frames | objects | of which difficult |", "|---|---:|---:|---:|"]
    for c in CLASSES:
        lines.append(f"| {c} | {counts[(c, 'frames')]} | {counts[(c, 'objects')]} | {counts[(c, 'difficult')]} |")
    total = sum(counts[(c, "objects")] for c in CLASSES)
    empty = sum(1 for o in frames.values() if not o)
    lines.append(f"| **all** | {len(frames)} ({empty} with no objects) | {total} | "
                 f"{sum(counts[(c, 'difficult')] for c in CLASSES)} |")
    return "\n".join(lines) + "\n"


def preview(root: Path, frames: dict, out: Path, n: int, seed: int = 0):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.patches as patches
    import matplotlib.pyplot as plt
    colours = ["#e6194b", "#3cb44b", "#4363d8", "#f58231", "#911eb4"]
    ids = sorted(frames)
    if not ids:
        return
    pick = [ids[i] for i in sorted(np.random.default_rng(seed).choice(len(ids), min(n, len(ids)), replace=False))]
    cols = min(4, len(pick))
    rows = int(np.ceil(len(pick) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 3.2 * rows), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax, fid in zip(axes.flat, pick):
        img_path = next(p for p in (root / "JPEGImages").glob(f"{fid}.*"))
        ax.imshow(cv2.imread(str(img_path))[..., ::-1])
        for name, (x1, y1, x2, y2), diff in frames[fid]:
            c = colours[CLASSES.index(name)]
            ax.add_patch(patches.Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, lw=1.5, edgecolor=c,
                                           linestyle="--" if diff else "-"))
            ax.text(x1, y1, name, fontsize=6, color="white", va="bottom", bbox=dict(facecolor=c, pad=1, lw=0))
        ax.set_title(fid, fontsize=8)
    fig.suptitle("Campus frames with our labels (dashed = difficult)", fontsize=10)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=130)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=ROOT / "data/own_frames")
    ap.add_argument("--preview", type=int, default=8, help="frames in the preview figure (0 = none)")
    ap.add_argument("--preview-out", type=Path, default=ROOT / "docs/figures/own_frames_preview.png")
    args = ap.parse_args(argv)

    errors, warnings, frames, counts = check(args.root)
    for w in warnings:
        print("warning:", w)
    for e in errors:
        print("ERROR:", e)
    table = counts_table(frames, counts)
    print(table)
    if frames:
        (args.root / "label_counts.md").write_text(table)
        if args.preview:
            preview(args.root, frames, args.preview_out, args.preview)
            print(f"saved {args.preview_out}")
    print(f"{len(frames)} labelled frames, {len(errors)} errors, {len(warnings)} warnings")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())

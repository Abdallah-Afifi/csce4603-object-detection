"""Package our campus test set (frames + labels + README) as the dataset zip. Owner: Mariam Abdelaal

    python scripts/make_dataset_zip.py                       # -> dist/campus_dataset.zip
    python scripts/make_dataset_zip.py --include-videos      # also the source videos (large)

Refuses to build while scripts/check_campus_labels.py reports errors, so the submitted labels are
the ones the evaluation used. The zip unpacks to campus_dataset/ with the VOC-format folder, the
README (docs/campus_dataset.md), label_counts.md and frames_manifest.csv.
"""
from __future__ import annotations

import argparse
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.check_campus_labels import check, counts_table  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=ROOT / "data/VOCdevkit/VOC2026")
    ap.add_argument("--readme", type=Path, default=ROOT / "docs/campus_dataset.md")
    ap.add_argument("--out", type=Path, default=ROOT / "dist/campus_dataset.zip")
    ap.add_argument("--videos", type=Path, default=ROOT / "videos")
    ap.add_argument("--include-videos", action="store_true")
    args = ap.parse_args(argv)

    errors, _, frames, counts = check(args.root)
    if errors:
        for e in errors[:20]:
            print("ERROR:", e)
        raise SystemExit(f"{len(errors)} label errors: fix them (scripts/check_campus_labels.py) before zipping")
    ids = (args.root / "ImageSets" / "Main" / "test.txt").read_text().split()
    files = [args.root / "ImageSets" / "Main" / "test.txt"]
    files += [args.root / "JPEGImages" / f"{i}.jpg" for i in ids]
    files += [args.root / "Annotations" / f"{i}.xml" for i in ids]
    manifest = args.root / "frames_manifest.csv"

    args.out.parent.mkdir(parents=True, exist_ok=True)
    top = Path("campus_dataset")
    with zipfile.ZipFile(args.out, "w", zipfile.ZIP_DEFLATED) as z:
        for f in files:
            z.write(f, top / "VOC2026" / f.relative_to(args.root))
        if manifest.exists():
            z.write(manifest, top / "frames_manifest.csv")
        z.writestr(str(top / "label_counts.md"), counts_table(frames, counts))
        z.write(args.readme, top / "README.md")
        if args.include_videos:
            for v in sorted(p for p in args.videos.iterdir() if p.suffix.lower() in (".mp4", ".mov", ".avi")):
                z.write(v, top / "videos" / v.name)
    size = args.out.stat().st_size / 1e6
    print(f"saved {args.out} ({len(ids)} frames, {size:.1f} MB)")


if __name__ == "__main__":
    main()

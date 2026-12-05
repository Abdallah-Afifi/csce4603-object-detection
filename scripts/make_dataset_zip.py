"""Package our own test set (videos + labelled frames + README) as the dataset zip. Owner: Mariam Abdelaal

    python scripts/make_dataset_zip.py                       # -> dist/own_dataset.zip, videos included
    python scripts/make_dataset_zip.py --no-videos           # frames and labels only

Refuses to build while scripts/check_campus_labels.py reports errors, so the submitted labels are
the ones the evaluation used. The zip unpacks to own_dataset/ with videos/, own_frames/
(JPEGImages + Annotations), the README (docs/own_frames_README.md), label_counts.md and, if present,
frames_manifest.csv and the executed final notebook with its campus-frame figures
(final_demo_with_campus_figures.ipynb; the public copy in notebooks/ leaves those figures out).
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
    ap.add_argument("--root", type=Path, default=ROOT / "data/own_frames")
    ap.add_argument("--readme", type=Path, default=ROOT / "docs/own_frames_README.md")
    ap.add_argument("--out", type=Path, default=ROOT / "dist/own_dataset.zip")
    ap.add_argument("--videos", type=Path, default=ROOT / "videos")
    ap.add_argument("--no-videos", action="store_true")
    ap.add_argument("--notebook", type=Path, default=ROOT / "data/own_frames_review/final_demo_executed_full.ipynb",
                    help="executed notebook with campus figures (private); skipped if missing")
    args = ap.parse_args(argv)

    errors, _, frames, counts = check(args.root)
    if errors:
        for e in errors[:20]:
            print("ERROR:", e)
        raise SystemExit(f"{len(errors)} label errors: fix them (scripts/check_campus_labels.py) before zipping")
    files = [p for p in sorted((args.root / "JPEGImages").glob("*")) if p.stem in frames]
    files += [args.root / "Annotations" / f"{fid}.xml" for fid in frames]
    manifest = args.root / "frames_manifest.csv"
    videos = [] if args.no_videos or not args.videos.is_dir() else \
        sorted(p for p in args.videos.iterdir() if p.suffix.lower() in (".mp4", ".mov", ".avi"))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    top = Path("own_dataset")
    with zipfile.ZipFile(args.out, "w", zipfile.ZIP_DEFLATED) as z:
        for f in files:
            z.write(f, top / "own_frames" / f.relative_to(args.root))
        if manifest.exists():
            z.write(manifest, top / "frames_manifest.csv")
        z.writestr(str(top / "label_counts.md"), counts_table(frames, counts))
        z.write(args.readme, top / "README.md")
        if args.notebook.exists():
            z.write(args.notebook, top / "final_demo_with_campus_figures.ipynb")
        for v in videos:
            z.write(v, top / "videos" / v.name, compress_type=zipfile.ZIP_STORED)
    ids = list(frames)
    size = args.out.stat().st_size / 1e6
    print(f"saved {args.out} ({len(ids)} frames, {len(videos)} videos, {size:.1f} MB)")


if __name__ == "__main__":
    main()

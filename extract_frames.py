"""Pick sharp, spread-out frames from our campus videos for hand labelling. Owner: Mariam Abdelaal

    python scripts/extract_frames.py videos/*.mp4                       # ~150 frames in total
    python scripts/extract_frames.py videos/*.mp4 --total 150 --out data/VOCdevkit/VOC2026

The frames go into a VOC-format folder, so the existing code can score them as a test set:

    data/VOCdevkit/VOC2026/
        JPEGImages/campus1_000123.jpg     frame 123 of the first video
        Annotations/                       filled in by hand (Pascal VOC XML; see docs/campus_dataset.md)
        ImageSets/Main/test.txt            the frame ids
        frames_manifest.csv                frame id -> video file, frame number, time, sharpness

    python scripts/evaluate.py runs/A_centernet --test-set 2026 test --out docs/results/campus

These frames are a test set only. No config lists 2026 in data.train_sets, so they are never
trained on.

How frames are chosen: each video gets an equal share of --total. The share is spread evenly over
the video's length, so the frames are seconds apart and not near-copies. For each slot the
sharpest of a few nearby frames is kept (variance of the Laplacian), which avoids motion blur.
Frames are resized so the longer side is at most --max-side (labelling stays quick and the model
sees 384 px anyway). OpenCV applies the phone's rotation flag when reading, so portrait videos
come out upright; check the first frames before labelling.
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402
import numpy as np  # noqa: E402


def sharpness(bgr: np.ndarray) -> float:
    """Variance of the Laplacian on a 640-px greyscale copy: low means blurred."""
    h, w = bgr.shape[:2]
    s = 640 / max(h, w)
    small = cv2.resize(bgr, (round(w * s), round(h * s))) if s < 1 else bgr
    return float(cv2.Laplacian(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var())


def read_frame(cap, index: int):
    cap.set(cv2.CAP_PROP_POS_FRAMES, index)
    ok, frame = cap.read()
    return frame if ok else None


def pick_frames(video: Path, count: int, radius: int = 6):
    """Yields (frame index, frame, sharpness) for ``count`` evenly spread, locally sharpest frames.

    Around each evenly spaced position, up to 5 frames within +-``radius`` are compared (kept well
    inside the gap between positions, so neighbouring picks never come from the same moment)."""
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise SystemExit(f"cannot open {video}")
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if n <= 0:
        raise SystemExit(f"{video}: frame count unknown")
    centres = np.linspace(0, n - 1, count + 2)[1:-1].round().astype(int)  # skip first/last frame
    spacing = max(1, int(n / (count + 1)))
    r = min(radius, spacing // 3)
    step = max(1, r // 2)
    for c in centres:
        best = None
        for idx in range(max(0, c - r), min(n, c + r + 1), step):
            frame = read_frame(cap, idx)
            if frame is None:
                continue
            s = sharpness(frame)
            if best is None or s > best[2]:
                best = (idx, frame, s)
        if best is not None:
            yield best
    cap.release()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("videos", nargs="+", type=Path)
    ap.add_argument("--total", type=int, default=150, help="frames over all videos")
    ap.add_argument("--out", type=Path, default=ROOT / "data/VOCdevkit/VOC2026")
    ap.add_argument("--max-side", type=int, default=1280)
    ap.add_argument("--min-sharpness", type=float, default=30.0,
                    help="frames below this after the local search are skipped and reported")
    args = ap.parse_args(argv)

    videos = sorted(args.videos)
    per_video = int(np.ceil(args.total / len(videos)))
    for sub in ("JPEGImages", "Annotations", "ImageSets/Main"):
        (args.out / sub).mkdir(parents=True, exist_ok=True)
    rows, skipped = [], 0
    for k, video in enumerate(videos, 1):
        fps = cv2.VideoCapture(str(video)).get(cv2.CAP_PROP_FPS) or 30.0
        for idx, frame, s in pick_frames(video, per_video):
            if s < args.min_sharpness:
                skipped += 1
                continue
            h, w = frame.shape[:2]
            scale = min(1.0, args.max_side / max(h, w))
            if scale < 1:
                frame = cv2.resize(frame, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
            frame_id = f"campus{k}_{idx:06d}"
            cv2.imwrite(str(args.out / "JPEGImages" / f"{frame_id}.jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
            rows.append({"frame_id": frame_id, "video": video.name, "frame": idx,
                         "time_s": round(idx / fps, 2), "sharpness": round(s, 1),
                         "width": frame.shape[1], "height": frame.shape[0]})
        print(f"{video.name}: {sum(r['video'] == video.name for r in rows)} frames as campus{k}_*")

    ids_path = args.out / "ImageSets" / "Main" / "test.txt"
    old = set(ids_path.read_text().split()) if ids_path.exists() else set()
    ids_path.write_text("\n".join(sorted(old | {r["frame_id"] for r in rows})) + "\n")
    manifest = args.out / "frames_manifest.csv"
    previous = []
    if manifest.exists():
        new_ids = {r["frame_id"] for r in rows}
        with open(manifest) as f:
            previous = [r for r in csv.DictReader(f) if r["frame_id"] not in new_ids]
    with open(manifest, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else ["frame_id"])
        w.writeheader()
        w.writerows(previous + rows)
    print(f"{len(rows)} frames written to {args.out / 'JPEGImages'}"
          + (f"; {skipped} skipped as blurred" if skipped else ""))
    print("Next: label them (Pascal VOC XML into Annotations/), then run scripts/check_campus_labels.py")


if __name__ == "__main__":
    main()

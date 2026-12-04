"""Pull evenly spaced frames out of our videos for labelling (no ffmpeg needed). Owner: Mariam Abdelaal

    python scripts/extract_frames.py videos/*.mp4 --every 2 --out data/own_frames/JPEGImages

Writes <video stem>_<frame number>.jpg, one frame every --every seconds. Frames come from OpenCV
already upright, so they have no EXIF rotation problem. Label them in Pascal VOC format (docs/data.md).
"""
import argparse
from pathlib import Path

import cv2


def extract(video: Path, out: Path, every: float, max_frames: int | None = None) -> int:
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise SystemExit(f"cannot open {video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step = max(1, round(fps * every))
    n = i = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if i % step == 0:
            cv2.imwrite(str(out / f"{video.stem}_{i:06d}.jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
            n += 1
            if max_frames and n >= max_frames:
                break
        i += 1
    cap.release()
    return n


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("videos", nargs="+", type=Path)
    p.add_argument("--every", type=float, default=2.0, help="seconds between saved frames")
    p.add_argument("--max-per-video", type=int, default=None)
    p.add_argument("--out", type=Path, default=Path("data/own_frames/JPEGImages"))
    args = p.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    for v in args.videos:
        print(f"{v}: {extract(v, args.out, args.every, args.max_per_video)} frames")


if __name__ == "__main__":
    main()

"""Own-frames tools: VOC XML format, label checker, dataset zip, and FramesDataset reading the result."""
import zipfile

import cv2
import numpy as np
import pytest

from scripts import check_campus_labels as C
from scripts import make_dataset_zip as Z
from src.dataset import CLASS_TO_ID, FramesDataset

W, H = 320, 240


def to_xml(fid, w, h, objects, note):
    """objects: [(name, x1, y1, x2, y2, difficult)] in continuous pixels -> VOC XML (1-based), as
    labelling tools export it."""
    parts = [f"<annotation><folder>own_frames</folder><filename>{fid}.jpg</filename>",
             f"<source><annotation>{note}</annotation></source>",
             f"<size><width>{w}</width><height>{h}</height><depth>3</depth></size>"]
    for name, x1, y1, x2, y2, diff in objects:
        parts.append(f"<object><name>{name}</name><difficult>{int(diff)}</difficult><bndbox>"
                     f"<xmin>{int(x1) + 1}</xmin><ymin>{int(y1) + 1}</ymin><xmax>{int(x2)}</xmax>"
                     f"<ymax>{int(y2)}</ymax></bndbox></object>")
    return "\n".join(parts + ["</annotation>\n"])


def car_box(i):
    x = 10 + 20 * i
    return x, 80, x + 60, 120


def make_frames(root, n=6, typo=None, size=(W, H)):
    for sub in ("JPEGImages", "Annotations"):
        (root / sub).mkdir(parents=True, exist_ok=True)
    for i in range(n):
        img = np.full((H, W, 3), 128, np.uint8)
        x1, y1, x2, y2 = car_box(i)
        img[y1:y2, x1:x2] = (0, 255, 0)
        fid = f"campus1_{i:06d}"
        cv2.imwrite(str(root / "JPEGImages" / f"{fid}.jpg"), img)
        objs = [(typo or "car", x1, y1, x2, y2, i % 2 == 1)]
        (root / "Annotations" / f"{fid}.xml").write_text(to_xml(fid, *size, objs, "test"))


def test_checker_passes_clean_labels_and_counts(tmp_path):
    root = tmp_path / "own_frames"
    make_frames(root)
    assert C.main(["--root", str(root), "--preview-out", str(tmp_path / "p.png")]) == 0
    assert "| car | 6 | 6 | 3 |" in (root / "label_counts.md").read_text()
    assert (tmp_path / "p.png").exists()


def test_checker_catches_typos_sizes_missing_and_orphans(tmp_path):
    root = tmp_path / "own_frames"
    make_frames(root, typo="motorcycle")
    errors, *_ = C.check(root)
    assert errors and "did you mean 'motorbike'" in errors[0]
    make_frames(root, size=(H, W))                                  # rotated size in the XML
    assert any("XML size" in e for e in C.check(root)[0])
    make_frames(root)
    (root / "Annotations" / "campus1_000000.xml").unlink()          # unlabelled frame
    (root / "Annotations" / "ghost.xml").write_text(to_xml("ghost", W, H, [], "x"))  # XML without frame
    errors = C.check(root)[0]
    assert any("not labelled" in e for e in errors) and any("no frame" in e for e in errors)


def test_zip_refuses_errors_and_packs_frames_videos_readme(tmp_path):
    root = tmp_path / "own_frames"
    make_frames(root, typo="cars")
    with pytest.raises(SystemExit):
        Z.main(["--root", str(root), "--out", str(tmp_path / "x.zip")])
    make_frames(root)
    videos = tmp_path / "videos"
    videos.mkdir()
    (videos / "IMG_1.mov").write_bytes(b"fake video")
    readme = tmp_path / "README.md"
    readme.write_text("ours")
    Z.main(["--root", str(root), "--readme", str(readme), "--videos", str(videos), "--out", str(tmp_path / "d.zip")])
    names = zipfile.ZipFile(tmp_path / "d.zip").namelist()
    assert "own_dataset/README.md" in names and "own_dataset/videos/IMG_1.mov" in names
    assert sum(n.startswith("own_dataset/own_frames/JPEGImages/") for n in names) == 6
    assert sum(n.endswith(".xml") for n in names) == 6


def test_voc_xml_reads_in_frames_dataset(tmp_path):
    """A labelling tool's VOC XML is what evaluate.py --frames reads (1-based coords, difficult)."""
    root = tmp_path / "own_frames"
    make_frames(root)
    ds = FramesDataset(root)
    assert len(ds) == 6
    image, target = ds[1]
    assert target["labels"].tolist() == [CLASS_TO_ID["car"]] and target["difficult"].tolist() == [True]
    x1, y1, x2, y2 = car_box(1)
    raw = ds.records[1]["boxes"][0].tolist()
    assert raw == [x1, y1, x2, y2]

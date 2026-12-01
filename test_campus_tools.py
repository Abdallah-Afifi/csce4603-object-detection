"""Campus test-set tools on generated videos: extract_frames -> labels -> check -> zip -> loader."""
import zipfile

import cv2
import numpy as np
import pytest

from scripts import check_campus_labels as C
from scripts import extract_frames as E
from scripts import make_dataset_zip as Z
from src import dataset as D

W, H, N = 320, 240, 60


def car_box(i):
    """A red 'car' block moving left to right; frame i -> xyxy in pixels."""
    x = 10 + 3 * i
    return x, 80, x + 60, 120


def render(i):
    img = np.full((H, W, 3), 128, np.uint8)
    cv2.putText(img, f"{i}", (5, 230), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)  # texture
    x1, y1, x2, y2 = car_box(i)
    img[y1:y2, x1:x2] = (0, 255, 0)
    return img


@pytest.fixture()
def videos(tmp_path):
    paths = []
    for k in range(2):
        p = tmp_path / f"walk{k}.avi"
        vw = cv2.VideoWriter(str(p), cv2.VideoWriter_fourcc(*"MJPG"), 30, (W, H))
        if not vw.isOpened():
            pytest.skip("OpenCV build cannot write MJPG video")
        for i in range(N):
            vw.write(render(i))
        vw.release()
        paths.append(p)
    return paths


def write_xml(root, fid, objects, size=(W, H)):
    objs = "".join(
        f"<object><name>{n}</name><difficult>{int(d)}</difficult><bndbox><xmin>{b[0] + 1}</xmin>"
        f"<ymin>{b[1] + 1}</ymin><xmax>{b[2]}</xmax><ymax>{b[3]}</ymax></bndbox></object>"
        for n, b, d in objects)
    (root / "Annotations" / f"{fid}.xml").write_text(
        f"<annotation><filename>{fid}.jpg</filename><size><width>{size[0]}</width>"
        f"<height>{size[1]}</height><depth>3</depth></size>{objs}</annotation>")


def label_all(root, typo=None):
    """What a labeller would do: one box per frame on the moving block (VOC 1-based coords)."""
    for fid in (root / "ImageSets/Main/test.txt").read_text().split():
        idx = int(fid.split("_")[1])
        write_xml(root, fid, [(typo or "car", car_box(idx), idx % 2 == 1)])


def test_extract_label_check_zip_and_load(videos, tmp_path):
    root = tmp_path / "VOCdevkit" / "VOC2026"
    E.main([*map(str, videos), "--total", "10", "--out", str(root), "--min-sharpness", "0"])
    ids = (root / "ImageSets/Main/test.txt").read_text().split()
    assert len(ids) == 10 and {i.split("_")[0] for i in ids} == {"campus1", "campus2"}
    frames = sorted(int(i.split("_")[1]) for i in ids if i.startswith("campus1"))
    assert min(np.diff(frames)) >= 5                       # spread out, not neighbouring frames
    assert (root / "frames_manifest.csv").read_text().count("walk0.avi") == 5

    # unlabelled frames are errors
    errors, *_ = C.check(root)
    assert len(errors) == 10 and "not labelled" in errors[0]

    label_all(root, typo="motorcycle")
    errors, *_ = C.check(root)
    assert errors and "did you mean 'motorbike'" in errors[0]
    with pytest.raises(SystemExit):
        Z.main(["--root", str(root), "--out", str(tmp_path / "x.zip")])  # refuses with errors

    label_all(root)
    assert C.main(["--root", str(root), "--preview-out", str(tmp_path / "p.png")]) == 0
    assert (tmp_path / "p.png").exists() and "| car | 10 | 10 |" in (root / "label_counts.md").read_text()

    readme = tmp_path / "README.md"
    readme.write_text("campus")
    Z.main(["--root", str(root), "--readme", str(readme), "--out", str(tmp_path / "campus.zip")])
    names = zipfile.ZipFile(tmp_path / "campus.zip").namelist()
    assert "campus_dataset/README.md" in names and "campus_dataset/VOC2026/ImageSets/Main/test.txt" in names
    assert sum(n.endswith(".jpg") for n in names) == 10 and sum(n.endswith(".xml") for n in names) == 10

    # the frames load as a VOC test split (what scripts/evaluate.py --test-set 2026 test uses)
    ds = D.VOC5Dataset(tmp_path / "VOCdevkit", sets=[(2026, "test")], split="test")
    assert len(ds) == 10
    for i in range(len(ds)):
        image, target = ds[i]
        assert target["labels"].tolist() == [D.CLASS_TO_ID["car"]]
        assert target["difficult"].dtype == D.torch.bool
        x1, y1, x2, y2 = target["boxes"][0].tolist()
        patch = D.denormalize(image)[int(y1) + 2:int(y2) - 2, int(x1) + 2:int(x2) - 2]
        assert (cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)[..., 1] > 60).mean() > 0.9  # box on the block


def test_check_catches_size_and_box_errors(videos, tmp_path):
    root = tmp_path / "VOC2026"
    E.main([str(videos[0]), "--total", "3", "--out", str(root), "--min-sharpness", "0"])
    a, b, c = (root / "ImageSets/Main/test.txt").read_text().split()
    write_xml(root, a, [("car", (10, 10, 50, 50), False)], size=(H, W))      # rotated size
    write_xml(root, b, [("car", (10, 10, 400, 50), False)])                  # outside the image
    write_xml(root, c, [])                                                   # empty: warning only
    errors, warnings, *_ = C.check(root)
    assert any("XML size" in e for e in errors) and any("outside" in e for e in errors)
    assert len(errors) == 2 and len(warnings) == 1


def test_sharpness_prefers_sharp_frames():
    sharp = render(10)
    assert E.sharpness(sharp) > E.sharpness(cv2.GaussianBlur(sharp, (15, 15), 5))

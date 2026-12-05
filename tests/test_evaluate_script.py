"""scripts/evaluate.py end to end on the fake VOC folder (no real data needed)."""
import json

import torch

from scripts.evaluate import main
from src.config import apply_overrides, load_config
from src.model import build_model
from tests.fake_voc import make_fake_voc


def test_evaluate_script_writes_metrics_figures_and_summary(tmp_path):
    root = make_fake_voc(tmp_path / "VOCdevkit")
    cfg = apply_overrides(load_config("configs/smoke_synthetic.yaml"),
                          [f"data.voc_root={root}", "data.type=voc", "input_size=128"])
    cfg["data"]["train_sets"], cfg["data"]["test_set"] = [[2007, "trainval"], [2012, "trainval"]], [2007, "test"]
    run = tmp_path / "runs" / "tiny"
    run.mkdir(parents=True)
    torch.save({"model": build_model(cfg).state_dict(), "config": cfg, "epoch": 3}, run / "best.pt")

    out = tmp_path / "eval"
    main([str(run), str(run / "best.pt"), "--out", str(out), "--workers", "0", "--device", "cpu"])
    metrics = json.loads((out / "tiny" / "metrics.json").read_text())
    assert metrics["test_images"] == 10 and metrics["epoch"] == 3
    assert 0 <= metrics["mAP"] <= 1 and 0 <= metrics["precision"] <= 1 and 0 <= metrics["error_rate"] <= 1
    assert len(metrics["confusion_matrix"]) == 6 and metrics["threshold_from"] == "best F1 on val"
    assert (out / "tiny" / "confusion_matrix.png").exists() and (out / "tiny" / "pr_curve.png").exists()
    summary = (out / "summary.md").read_text()
    assert summary.count("| tiny |") == 2 and "AP person" in summary


def _make_frames(root):
    """Two labelled 'campus' frames: one with a car (image found via <filename>), one with nothing
    of ours (only a dog), whose image is a .png found by the XML's stem."""
    from tests.fake_voc import _write_image
    (root / "Annotations").mkdir(parents=True)
    (root / "JPEGImages").mkdir()
    _write_image(root, "clip1_0001", [("car", (20, 30, 120, 90), False)], (160, 120))
    _write_image(root, "clip1_0002", [("dog", (10, 10, 50, 50), False)], (160, 120))
    import cv2
    jpg = root / "JPEGImages" / "clip1_0002.jpg"
    cv2.imwrite(str(jpg.with_suffix(".png")), cv2.imread(str(jpg)))
    jpg.unlink()
    xml = root / "Annotations" / "clip1_0002.xml"
    xml.write_text(xml.read_text().replace("<filename>clip1_0002.jpg</filename>", ""))
    return root


def test_frames_dataset_reads_our_own_labels(tmp_path):
    from src.dataset import CLASSES, FramesDataset
    ds = FramesDataset(_make_frames(tmp_path / "frames"), input_size=128)
    assert len(ds) == 2
    _, t0 = ds[0]
    assert t0["labels"].tolist() == [CLASSES.index("car")] and "difficult" in t0
    _, t1 = ds[1]
    assert len(t1["labels"]) == 0                      # dog-only frame kept: false positives count


def test_evaluate_script_on_own_frames(tmp_path):
    root = make_fake_voc(tmp_path / "VOCdevkit")
    cfg = apply_overrides(load_config("configs/smoke_synthetic.yaml"),
                          [f"data.voc_root={root}", "data.type=voc", "input_size=128"])
    cfg["data"]["train_sets"], cfg["data"]["test_set"] = [[2007, "trainval"], [2012, "trainval"]], [2007, "test"]
    run = tmp_path / "runs" / "tiny"
    run.mkdir(parents=True)
    torch.save({"model": build_model(cfg).state_dict(), "config": cfg, "epoch": 3}, run / "best.pt")
    frames = _make_frames(tmp_path / "frames")
    out = tmp_path / "eval"
    main([str(run), "--frames", str(frames), "--out", str(out), "--workers", "0", "--device", "cpu"])
    metrics = json.loads((out / "tiny" / "metrics.json").read_text())
    assert metrics["test_images"] == 2 and metrics["test_set"] == str(frames)
    assert str(frames) in (out / "summary.md").read_text()


def test_evaluate_script_input_size_only_changes_the_test_images(tmp_path):
    root = make_fake_voc(tmp_path / "VOCdevkit")
    cfg = apply_overrides(load_config("configs/smoke_synthetic.yaml"),
                          [f"data.voc_root={root}", "data.type=voc", "input_size=128"])
    cfg["data"]["train_sets"], cfg["data"]["test_set"] = [[2007, "trainval"], [2012, "trainval"]], [2007, "test"]
    run = tmp_path / "runs" / "tiny"
    run.mkdir(parents=True)
    torch.save({"model": build_model(cfg).state_dict(), "config": cfg, "epoch": 3}, run / "best.pt")
    out = tmp_path / "eval"
    main([str(run), "--frames", str(_make_frames(tmp_path / "frames")), "--input-size", "256", "--out", str(out),
          "--workers", "0", "--device", "cpu"])
    metrics = json.loads((out / "tiny_256px" / "metrics.json").read_text())
    assert metrics["test_input_size"] == 256
    assert "letterboxed to 256 px" in (out / "summary.md").read_text()

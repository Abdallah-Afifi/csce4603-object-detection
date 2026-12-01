# Tasks

Tick items off in pull requests. **Checkpoint: Wed 25 Nov** ("show the first half of the pipeline working in the lab").

## Checkpoint (25 Nov)

What we show: the data loads correctly, the model builds, training runs, and the loss goes down.

### Abdallah: model and training
- [x] Backbone + upsampling neck + CenterNet heads (`src/model.py`)
- [x] Grid-head baseline (own code, idea from YOLO v1) for the comparison
- [x] Target encoding, focal + L1 losses (`src/targets.py`, `src/losses.py`)
- [x] Training script: AMP, EMA, warm-up + cosine, resume, history.csv, loss curve (`scripts/train.py`)
- [x] Tests: encode→decode round trip, overfit check, train + resume (`tests/`)
- [x] Kaggle training notebook (`notebooks/train_kaggle.ipynb`, optional; the main runs train on the laptop)
- [x] Add Mariam and Youssef as collaborators
- [x] When `VOC5Dataset` lands: `overfit_check.py` on real images, then a first training run (checkpoint run on VOC 2007, on the laptop)
- [x] Checkpoint material: `model_summary.py` output, overfit figure, loss curve so far

### Mariam: data
- [x] VOC 2007 trainval + test and VOC 2012 trainval downloaded (on the laptop, `data/VOCdevkit`); a Kaggle copy only if we use Kaggle
- [x] `VOC5Dataset` following the interface in `src/dataset.py`; tested on a generated VOC-format folder; run `pytest tests/test_dataset_contract.py` once real VOC is downloaded
- [x] Augmentation (flip, crop, colour jitter), with boxes kept correct
- [x] `scripts/show_samples.py` figure of augmented samples with boxes (checkpoint figure)
- [x] Object counts per class script (`scripts/dataset_stats.py`); run it on real VOC for the report table

### Youssef: prediction and evaluation
- [x] `scripts/predict.py` on one image using `load_model` + `model.decode` (see `docs/training.md`)
- [x] `voc_map` in `src/evaluate.py` (once it exists, training uses it to pick `best.pt`)
- [x] Agree with Mariam on one shared resize function (letterbox, `src.dataset.preprocess`) that both the dataset and predict.py import

## After the checkpoint (26 Nov – 6 Dec)

- [ ] Runs A, B, C trained; `scripts/plot_runs.py` figure + table (Abdallah)
- [ ] Bonus: COCO 5-class subset (Mariam) + longer run A (Abdallah)
  - [x] Code (Mariam): `COCO5Dataset`, `scripts/make_coco5_subset.py`, `configs/centernet_voc5_coco.yaml`, tests
  - [ ] Build the subset on the laptop (`docs/data.md` section 8), then train `A_coco` (Abdallah)
- [ ] Film 3–5 campus videos; label ~150 frames, never used for training (Mariam)
  - [x] Tools (Mariam): `extract_frames.py` → `VOC2026` folder, labelling rules in `docs/campus_dataset.md`, `check_campus_labels.py`
  - [ ] Film, extract frames, label, check (0 errors)
- [x] predict.py on video / webcam with box overlay + FPS, `--show` window (done in review; Youssef owns it)
- [x] `scripts/evaluate.py`: VOC 2007 test mAP (all-point + 11-point), per-class AP, P/R/F1 + error rate at the val best-F1 threshold, P–R curve, confusion matrix, FPS (done in review; Youssef owns it)
- [ ] Run `evaluate.py` on our own labelled video frames once they exist (Youssef)
- [ ] At least 3 failure cases with explanations (all)
- [ ] Report, max 8 pages, with each member writing their own section; AI-tool use stated (all)
  - [x] Data section draft (Mariam): `docs/report/data_section.md`; campus and COCO numbers to fill in
- [ ] Dataset zip + README (Mariam); 3-minute demo video on new input (Youssef)
  - [x] Zip builder `scripts/make_dataset_zip.py` and README `docs/campus_dataset.md` (Mariam)
  - [ ] Fill in the _[fill in]_ fields of the README after filming, then build the zip
- [ ] Final notebook running end to end with labelled figures (all)

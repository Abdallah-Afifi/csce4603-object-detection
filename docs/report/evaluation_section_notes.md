# Prediction and evaluation: notes for Youssef's report section

Section 4 of the report, about 0.75 page, written in your own words. The full draft report is a shared doc (ask Abdallah for the link). It already has the results tables (sections 5 and 6) and the failure cases (section 7), so this section only needs to explain *how* we predict and measure.

## What to cover

- **Prediction (`scripts/predict.py`).** It runs on an image, a video file or a webcam.
  - Each frame goes through the same `preprocess()` as training (letterbox plus normalisation), then the model, then the decoder (3×3 peaks + NMS 0.6).
  - Boxes are mapped back to the frame and drawn with class, confidence and the running FPS.
  - `--show` opens a live window.
  - `--input-size` sets the letterbox size: 384 by default; 1280 for HD video, which is what makes the campus results work (report section 6).
- **Metrics (`scripts/evaluate.py`, `src/evaluate.py`).**
  - VOC mAP@0.5, all-point and the official VOC 2007 11-point.
  - Per-class AP.
  - Precision, recall and F1 at one operating threshold.
  - Difficult objects are ignored, as in VOC.
- **Operating threshold.** The score threshold with the best F1 on the VOC validation split (E 0.44, A 0.35), never tuned on a test set.
- **Error rate** = (FP + FN) / (TP + FP + FN).
- **Confusion matrix** for detections (predicted class against true class, plus "missed" and "false positive"), and precision–recall curves.
- **Speed.** FPS at batch 1, network plus decoding, after a warm-up, on the laptop GPU.
- **Own frames.** `--frames data/own_frames` scores any folder of VOC-format labels, with the threshold still from VOC validation.
- **Demo video.** Say which video, the weights (release `weights-E`), the threshold (0.44), the input size, and the FPS it ran at.

## Numbers you can cite (all in the repo)

| What | Where |
|---|---|
| Runs A–E on VOC 2007 test: mAP, P/R, error rate, FPS | `docs/results/final/summary.md` (+ `metrics.json`, `pr_curve.png`, `confusion_matrix.png` per run) |
| Campus frames at 384 px: E 0.298, A 0.108 mAP | `docs/results/own_frames/` |
| Campus frames at 1280 px: E 0.744 mAP, P 0.935, R 0.789 | `docs/results/own_frames_1280/` |

The campus numbers were re-run on the laptop GPU (Apple M5 Pro, MPS) on 5 Dec. FPS at batch 1, model plus decoding: **E 90 and A 99 at 384 px; E 25 at 1280 px**, so the 1280 px setting still runs in real time for the demo. To reproduce:

```bash
python scripts/evaluate.py runs/E_coco runs/A_centernet --frames data/own_frames --out docs/results/own_frames
python scripts/evaluate.py runs/E_coco --frames data/own_frames --input-size 1280 --out docs/results/own_frames_1280
```

## Demo video command

```bash
# weights: https://github.com/Abdallah-Afifi/csce4603-object-detection/releases/tag/weights-E -> runs/E_coco/best.pt
python scripts/predict.py --weights runs/E_coco/best.pt --source <video> --thresh 0.44 --input-size 1280 --save demo_pred.mp4
```

At 1280 px the model is slower than at 384 (about 11 times more pixels). If the video plays too slowly with `--show`, render with `--save` and record the saved file.

## AI use

If you draft any of the section with an AI tool, say so. The report's AI-use statement has a line for you to confirm.

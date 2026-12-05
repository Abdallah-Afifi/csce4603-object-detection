Name: Youssef Badawy

# Evaluation (Youssef Badawy)

_Draft for the report (about 1.25 pages). Tables are left empty; they are filled from `scripts/evaluate.py` output once runs A–E and the reviewed campus frames are scored. Code: `src/evaluate.py` (metrics), `scripts/evaluate.py` (test-set report), `scripts/predict.py` (images, video, webcam)._

## Protocol

Every model is scored the same way, on data it never trained on:

1. **Validation split** (10% of VOC 07+12 trainval): used to pick the best epoch during training and the score threshold for precision/recall (see below).
2. **VOC 2007 test** (4,952 images): used once per finished model, for the reported numbers.
3. **Our campus frames** (150 frames, hand-labelled): the same metrics, as a test on new input. The threshold still comes from the VOC validation split.

Predictions and labels are compared in the same 384×384 letterboxed coordinates the network sees. The detector keeps up to 100 boxes per image with score ≥ 0.01, so the whole precision–recall curve is available.

## Matching a detection to an object

We follow the PASCAL VOC rule. For each class, detections from all images are sorted from highest to lowest score. Each one is matched to the ground-truth box of the same class with which it has the highest IoU (intersection over union: overlap area divided by combined area).

- IoU ≥ 0.5 and the object not yet matched → **true positive (TP)**.
- IoU < 0.5, or the object was already matched by a higher-scoring box (a duplicate) → **false positive (FP)**.
- Objects that no detection matched → **false negatives (FN)**, i.e. missed objects.
- Objects marked *difficult* (very small, mostly hidden or ambiguous) are not counted as objects to find, and a detection that lands on one is ignored, neither TP nor FP.

## Average precision and mAP@0.5

Lowering the score threshold one detection at a time traces a precision–recall curve for each class, where precision = TP / (TP + FP) and recall = TP / (number of non-difficult objects). Average precision (AP) is the area under that curve, and **mAP@0.5** is the mean of the five per-class APs. We report it two ways:

- **All-point AP** (VOC 2010 onwards): the curve is made non-increasing (each precision replaced by the best precision at any higher recall) and the exact area is summed. This is our main number.
- **11-point AP** (the official VOC 2007 test metric): the mean of the best precision at recall 0, 0.1, …, 1.0. We report it so our numbers can be compared with papers that report VOC 2007 results.

mAP does not depend on any threshold, so it is the fairest number for comparing runs A–E.

## Precision, recall and F1 at one threshold

A deployed detector must draw boxes above one fixed score. We pick that threshold on the **validation** split, as the score with the highest F1 = 2PR / (P + R), and then report precision, recall and F1 on the test set at that same threshold. Choosing it on the test set would tune the reported numbers to the test data.

We also report the **error rate** = (FP + FN) / (TP + FP + FN): the share of all decisions that were wrong, counting both false alarms and missed objects.

## Confusion matrix

The detection confusion matrix has one row and one column per class plus a **background** row and column. Detections above the threshold are matched to objects regardless of class (best IoU ≥ 0.5, each object at most once):

- **Diagonal:** objects found with the right class.
- **Off-diagonal class cells:** objects found but given the wrong class, e.g. a bus called a car.
- **Background column:** real objects that no detection matched (missed).
- **Background row:** detections that match no object (false alarms), split by the predicted class.

The background–background cell is empty by definition. Difficult objects are left out, as in mAP. The matrix tells apart two errors that mAP mixes together: confusing classes and missing objects altogether.

## Speed (FPS)

`scripts/evaluate.py` measures FPS with **batch size 1**, the setting of a live camera. It times the network and box decoding together on 50 test images after 5 warm-up images, synchronising the GPU before and after timing so queued work is counted. Image loading and resizing are not timed. The number is on our laptop GPU (Apple M5 Pro, `mps`).

`scripts/predict.py` shows a live FPS in the video overlay. That figure is lower because it also counts reading, resizing and drawing each frame, and it is smoothed over recent frames. In the report we quote the `evaluate.py` figure as the model's speed and the overlay figure as the end-to-end speed of the demo.

## Results

| Run | Head | Aug. | Extra data | mAP@0.5 | mAP (VOC07 11-pt) | AP person | AP car | AP bicycle | AP motorbike | AP bus | Threshold | P | R | F1 | Error rate | FPS |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A | CenterNet | yes | – | | | | | | | | | | | | | |
| B | CenterNet | no | – | | | | | | | | | | | | | |
| C | Grid | yes | – | | | | | | | | | | | | | |
| D | Grid | no | – | | | | | | | | | | | | | |
| E | CenterNet | yes | COCO subset | | | | | | | | | | | | | |

_Table X. VOC 2007 test (4,952 images). Threshold = best F1 on the validation split. FPS = batch 1, network + decode._

| Run | mAP@0.5 | AP person | AP car | AP motorbike | AP bus | P | R | F1 | Error rate |
|---|---|---|---|---|---|---|---|---|---|
| A | | | | | | | | | |
| E | | | | | | | | | |

_Table Y. Our campus frames (150 frames). Bicycle is left out: the videos contain almost none._

_[Figures: P–R curves of A–E on VOC 2007 test (`pr_curve.png`); confusion matrix of the final model (`confusion_matrix.png`). One or two sentences on each: which class drops most, and whether errors are mostly in the background row/column or between classes.]_

_AI use: parts of the evaluation code, tests and this section were drafted with an AI assistant (Claude) and checked by me against the code and the results._

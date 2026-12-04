# NMS after the CenterNet peak decode (checkpoint model, epoch 40, VOC 2007 only)

`python scripts/nms_sweep.py runs/checkpoint_voc07/best.pt`. The IoU threshold is chosen on **val**; test is reported only.

| Split | NMS IoU | mAP@0.5 | best F1 | precision | recall | at score |
|---|---|---|---|---|---|---|
| val | none (peaks only) | 0.310 | 0.397 | 0.404 | 0.390 | 0.22 |
| val | 0.7 | 0.348 | 0.426 | 0.434 | 0.417 | 0.20 |
| val | **0.6 (chosen)** | **0.353** | 0.429 | 0.445 | 0.414 | 0.20 |
| val | 0.5 | 0.350 | 0.431 | 0.453 | 0.412 | 0.20 |
| test | none (peaks only) | 0.266 | 0.418 | 0.450 | 0.391 | 0.23 |
| test | **0.6 (chosen)** | **0.312** | 0.445 | 0.467 | 0.425 | 0.21 |

(The test rows' "best F1" columns pick the threshold on test and are shown only to compare the decodes; the reported operating point is always the val threshold, see `scripts/evaluate.py`.) The 3×3 max-pool alone left several peaks on large objects; removing those duplicates raises precision and, through AP, recall at every threshold. Since then `CenterNet.decode` uses `nms_iou=0.6` by default. The `test_eval/` numbers in this folder were made before this change.

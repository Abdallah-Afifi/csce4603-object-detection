| Run | epoch | mAP@0.5 | mAP (VOC07 11-pt) | AP person | AP car | AP bicycle | AP motorbike | AP bus | threshold | precision | recall | F1 | error rate | FPS |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| E_coco | 50 | 0.298 | 0.297 | 0.489 | 0.661 | nan | 0.029 | 0.014 | 0.44 | 0.859 | 0.465 | 0.604 | 0.568 | 90 |
| A_centernet | 45 | 0.108 | 0.123 | 0.152 | 0.239 | nan | 0.034 | 0.006 | 0.35 | 0.731 | 0.129 | 0.220 | 0.877 | 99 |

Test set: data/own_frames, 150 images. Threshold = best F1 on the validation split (not tuned on test). Error rate = (FP + FN) / (TP + FP + FN). FPS = batch 1, model + decode, on mps. Test images letterboxed to 384 px.

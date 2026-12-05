| Run | epoch | mAP@0.5 | mAP (VOC07 11-pt) | AP person | AP car | AP bicycle | AP motorbike | AP bus | threshold | precision | recall | F1 | error rate | FPS |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| E_coco | 50 | 0.818 | 0.789 | 0.794 | 0.846 | 0.793 | 0.823 | 0.832 | 0.44 | 0.811 | 0.712 | 0.758 | 0.390 | 127 |
| A_centernet | 45 | 0.632 | 0.622 | 0.667 | 0.705 | 0.623 | 0.611 | 0.554 | 0.35 | 0.753 | 0.570 | 0.649 | 0.520 | 122 |
| C_grid | 40 | 0.518 | 0.516 | 0.566 | 0.574 | 0.533 | 0.451 | 0.465 | 0.31 | 0.620 | 0.580 | 0.599 | 0.572 | 141 |
| B_noaug | 10 | 0.190 | 0.224 | 0.310 | 0.206 | 0.176 | 0.179 | 0.079 | 0.24 | 0.400 | 0.305 | 0.346 | 0.791 | 132 |
| D_grid_noaug | 10 | 0.084 | 0.116 | 0.137 | 0.097 | 0.055 | 0.097 | 0.031 | 0.23 | 0.245 | 0.235 | 0.240 | 0.864 | 146 |

Test set: VOC2007 test, 4952 images. Threshold = best F1 on the validation split (not tuned on test). Error rate = (FP + FN) / (TP + FP + FN). FPS = batch 1, model + decode, on mps.

| Run | epoch | mAP@0.5 | mAP (VOC07 11-pt) | AP person | AP car | AP bicycle | AP motorbike | AP bus | threshold | precision | recall | F1 | error rate | FPS |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| E_coco_1280px | 50 | 0.744 | 0.715 | 0.881 | 0.928 | nan | 0.859 | 0.307 | 0.44 | 0.935 | 0.789 | 0.856 | 0.252 | 25 |

Test set: data/own_frames, 150 images. Threshold = best F1 on the validation split (not tuned on test). Error rate = (FP + FN) / (TP + FP + FN). FPS = batch 1, model + decode, on mps. Test images letterboxed to 1280 px.

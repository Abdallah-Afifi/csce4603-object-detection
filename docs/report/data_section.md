# Data (Mariam Abdelaal)

_Draft for the report (about 1.25 pages). Numbers in **bold brackets [like this]** are filled in once runs B and E and the reviewed frame labels exist. All other numbers come from `docs/figures/class_counts.md` and `docs/results/checkpoint_voc07/`._

## Datasets

We train and validate on **PASCAL VOC 2007 + 2012 trainval** and test on **VOC 2007 test**, keeping only our five classes: person, car, bicycle, motorbike and bus. VOC is a standard detection benchmark with hand-drawn boxes, so our test numbers can be compared with published ones. The VOC 2007 test set (4,952 images) is used once per model, for the final numbers only.

| Class | train images | train objects | val objects | test objects |
|---|---:|---:|---:|---:|
| person | 5,480 | 11,900 | 1,605 | 5,227 |
| car | 1,702 | 2,963 | 367 | 1,541 |
| bicycle | 715 | 955 | 121 | 389 |
| motorbike | 679 | 916 | 150 | 369 |
| bus | 552 | 748 | 83 | 254 |
| **all** | **7,320** | **17,482** | **2,326** | **7,780** |

_Table 1. Objects per class in the 5-class subset (`scripts/dataset_stats.py`). Train excludes difficult objects; val and test include them (347 and 1,176 difficult)._

We also built **our own test set**: 150 frames from 4 phone videos filmed on and around campus, labelled with the same classes (**[n]** objects; `docs/own_frames_README.md`). It tests the model on a new camera, place and street scene. It is never used for training or for choosing a threshold.

## Preparation

- **Filtering.** Objects of other VOC classes are ignored. Training uses an image only if it contains at least one of our classes: 7,339 trainval images have none, and 237 more have only "difficult" objects. Validation and test keep every image, because a false detection on an image without our classes must still count against precision.
- **Split.** The 16,551 trainval images are shuffled with a fixed seed and split 90/10 into train and validation, with no image in both. Validation picks the best epoch and the score threshold. As a safety check, the loader drops an image id seen twice and removes any VOC 2007 test image from train/val; on the real data neither check found anything.
- **Difficult objects** (marked by the VOC annotators as very small, heavily occluded or ambiguous) are removed from training and ignored by mAP, following the VOC protocol.
- **Resize.** Images are letterboxed to 384×384: the longer side is scaled to 384 and the rest is padded, so objects keep their shape. The padding uses the mean colour, which is exactly 0 after normalisation. Prediction calls the same `preprocess()` function and maps boxes back with its inverse, so training and testing see identical input.

## Augmentation

Training from random weights on about 7,300 images over-fits quickly, so each training image is changed at random every time it is read. Boxes are transformed together with the image.

| Augmentation | Setting | Effect on boxes |
|---|---|---|
| Random crop | p = 0.5; 30–100% of each side, aspect 0.5–2 | kept if the object's centre is inside, then clipped |
| Horizontal flip | p = 0.5 | x mirrored |
| Colour (HSV) | hue ±10°, saturation and brightness ×0.6–1.4 | none |

Run B is run A without augmentation, trained for the same number of epochs. Augmentation changes test mAP from **[B]** to **[A]**. _[One sentence on what this says, e.g. whether B's validation loss rises after epoch [n] while A's keeps falling (`plot_runs.py` figure).]_

Unit tests check that boxes stay on their objects. They build a small VOC-format folder in which every object is a coloured block, and confirm after resizing and augmentation that each returned box still covers its block. The tests caught deliberately introduced errors in the flip, crop and padding offsets.

## Class imbalance

Person makes up 68% of training objects; bus has 16 times fewer (748). At the checkpoint (VOC 2007 only, 40 epochs) the rarest classes had the lowest AP: bus 0.10 and bicycle 0.20, against 0.38 for person and 0.39 for car. Data is not the only factor. Car has 4 times fewer objects than person but the same AP, so how distinctive a class looks also matters. Run E adds COCO 2017 images of our classes as extra training data (`scripts/prepare_coco.py`): every image with a bicycle, motorbike, car or bus, but at most **[12,000]** person-only images, to raise the share of the rare classes. This changed test mAP from **[A]** to **[E]** and bus AP from **[x]** to **[y]**.

## Our own test set

We filmed four phone videos (2.5 minutes in total): two of campus plazas, standing still, and two from a car on the road next to campus in the late afternoon, the second facing the low sun with strong glare. We took 150 frames, spread evenly over each video and choosing the sharpest of neighbouring frames to avoid motion blur. The road videos got more frames because they contain the vehicle classes. A pretrained COCO detector drew first-pass boxes, which were then reviewed frame by frame following the VOC rules, by hand for one road video and with an AI assistant for all four (see the AI-use statement): boxes on people shown on billboards, on golf carts, pickups and trucks were deleted, missed objects added, boxes fixed, and objects under about 20 px marked difficult. After review the set has 937 people, 1,776 cars, 39 motorbikes and 15 buses (2,767 objects, 917 of them difficult and so ignored by mAP); no bicycles appear, so that class is scored on VOC only. A script checks that every frame is labelled, that class names are exactly ours, and that boxes and image sizes match. On these frames the model reaches mAP **[n]**, against **[A]** on VOC 2007 test. _[One sentence on why: e.g. Cairo minibuses and pickups look unlike VOC vehicles, cars seen from behind at a distance, sunset glare.]_

_AI use: parts of the data code, tests and this section were drafted with an AI assistant (Claude) and checked by me against the code and the results. The first-pass boxes on our own frames came from a pretrained detector and were corrected by hand._

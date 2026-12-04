# Data (owner: Mariam Abdelaal)

How the dataset is obtained, laid out and loaded. Code: `src/dataset.py`. Figures and counts: `scripts/show_samples.py`, `scripts/dataset_stats.py`.

## 1. Download

PASCAL VOC, three archives from the official site (about 2.8 GB in total):

| Archive | Contents | Used for |
|---|---|---|
| `VOCtrainval_06-Nov-2007.tar` | VOC 2007 trainval, 5,011 images | train / val |
| `VOCtest_06-Nov-2007.tar` | VOC 2007 test, 4,952 images | test only |
| `VOCtrainval_11-May-2012.tar` | VOC 2012 trainval, 11,540 images | train / val |

Extract all three into the same folder. The 2007 test archive unpacks into the same `VOC2007/` folder as the 2007 trainval archive, which is what we want:

```
data/VOCdevkit/
  VOC2007/  Annotations/  JPEGImages/  ImageSets/Main/{trainval,test}.txt
  VOC2012/  Annotations/  JPEGImages/  ImageSets/Main/trainval.txt
```

```bash
mkdir -p data && cd data
tar -xf VOCtrainval_06-Nov-2007.tar && tar -xf VOCtest_06-Nov-2007.tar && tar -xf VOCtrainval_11-May-2012.tar
```

### COCO, extra training data (run E)

COCO 2017 is the other dataset the handout recommends. We use it only as extra **training** data; validation and test stay on VOC. `scripts/prepare_coco.py` reads the COCO annotations (`annotations_trainval2017.zip`, 253 MB), keeps the boxes of person, bicycle, car, motorcycle (our motorbike) and bus, and downloads only the images it selects instead of the 19 GB image archive:

| | train2017 | val2017 |
|---|---|---|
| images with at least one of our classes | 69,241 | 2,935 |
| skipped: contain a crowd region of our classes (no per-object boxes) | 5,569 | 244 |
| kept: every image with a car, bicycle, motorbike or bus | 16,018 | 707 |
| kept: person-only images (seeded sample, capped at 12,000) | 12,000 of 47,654 | 1,984 |
| **selected** | **28,018** | **2,691** |

Each image is decoded and its size checked against the annotation before it is saved. `COCO5Dataset` (in `src/dataset.py`) reads the resulting `data/coco/coco5_<split>.json` and returns the same format as `VOC5Dataset`, with the same letterbox and augmentation.

## 2. Optional: sharing on Kaggle

We train on the laptop, where VOC is in `data/VOCdevkit`. Only if someone trains on Kaggle (optional, see `docs/training.md`): upload the `VOCdevkit` folder once as a private Kaggle dataset and share it with the team (Datasets → New Dataset → upload, then Settings → Sharing). The training notebook finds the folder that contains both `VOC2007/` and `VOC2012/` under `/kaggle/input` by itself. Scripts take the path with `--set data.voc_root=/kaggle/input/<dataset>/VOCdevkit`.

## 3. What the loader does

| Step | Rule | Why |
|---|---|---|
| Classes | keep person, car, bicycle, motorbike, bus (ids 0-4 in that order); every other object is ignored | the 5 classes in our plan |
| Images | train uses an image only if it has at least one of the 5 classes; val and test keep every image | images with only other classes teach little in training, but evaluation must count false positives on them |
| Duplicates | VOC 2012 re-uses some VOC 2007 images under the same number (`2007_000032`). Each image is used once | otherwise one photo can land in both train and val |
| Test images | any image in the VOC 2007 test list is removed from train/val | the test set stays unseen |
| Train / val | images sorted by id, shuffled with `seed`, 10% to val. Fixed by the seed; train and val never share an image | repeatable model selection |
| Difficult objects | dropped from train (and images left with no objects are skipped); kept in val/test and flagged, so mAP can ignore them | the VOC rule for training and scoring |
| Coordinates | VOC boxes are 1-based and inclusive; converted to continuous `xyxy` (`xmin - 1, ymin - 1, xmax, ymax`) | correct box sizes |
| Resize | letterbox: longer side to 384, aspect ratio kept, padded with the mean colour (exactly 0 after normalising) | objects are not stretched; `predict.py` uses the same `preprocess()` |
| Normalise | RGB, ImageNet mean/std (just a fixed scaling; no pretrained weights are used) | stable training |

`predict.py` should call `preprocess(frame)` to get the network input and `boxes_to_original(boxes, info)` to map predicted boxes back to the frame.

## 4. Augmentation (training only)

Applied to the original image before the letterbox; boxes are transformed with the image. Settings live in `AUG` in `src/dataset.py`.

| Augmentation | Setting | What happens to the boxes |
|---|---|---|
| Random crop | probability 0.5; the crop covers 30-100% of each side, aspect 0.5-2 | an object is kept if its centre is inside the crop, then clipped to the crop; at least one object always survives |
| Horizontal flip | probability 0.5 | x coordinates mirrored |
| Colour | always: hue ±10°, saturation and brightness ×0.6-1.4 (HSV) | unchanged |

After augmentation, training boxes smaller than 2 px in the 384×384 input are dropped. Validation and test keep every box, so mAP is never computed on a filtered ground truth. Run B (`centernet_voc5_noaug.yaml`) turns all of this off, which is how the report measures what augmentation contributes.

Randomness comes from PyTorch's random generator, which the DataLoader seeds separately for each worker, so workers do not produce identical augmentations and a seeded run is repeatable.

## 5. Figures and counts for the checkpoint and report

```bash
python scripts/show_samples.py  --set data.voc_root=<path to VOCdevkit>   # docs/figures/augmented_samples.png
python scripts/dataset_stats.py --set data.voc_root=<path to VOCdevkit>   # docs/figures/class_counts.{csv,md,png}
```

`dataset_stats.py` prints the table of images and objects per class for train, val and test, the share of objects that are person, and how many images were removed as duplicates, as test images or for having none of our classes. Paste `class_counts.md` into the report; the person-class imbalance is discussed there.

Both scripts also take `--fake`, which runs them on a small generated VOC-format folder with no download.

## 6. Tests

- `tests/test_dataset_fake_voc.py` runs on every push. It builds a tiny VOC-format folder (`tests/fake_voc.py`) with the same edge cases as the real data (07/12 duplicates, a 2007 test image inside 2012, difficult-only images, images with only other classes) and checks the interface, the split, the filtering, and that boxes still sit on their objects after resize and augmentation.
- `tests/test_dataset_contract.py` runs the same interface checks on the real VOC once it is in `data/VOCdevkit`.

## 7. Our own videos and labelled frames (test only)

3–5 phone videos filmed on and around campus. About 150 frames from them are labelled by hand and used **only for testing**, never for training. They are the handout's "test video provided by the project team".

**Filming.** Landscape, 1080p or 720p, steady, daylight plus at least one harder clip (dusk, crowds, far away). Aim for all five classes: the campus buses and the gate traffic give cars and buses; bikes and motorbikes are rarer, so film them when you see them.

**Picking frames.** Take frames spread over every video (e.g. one every 2 s), so they are not near-copies:

```bash
python scripts/extract_frames.py videos/*.mp4 --every 2 --out data/own_frames/JPEGImages
```

Frames written by OpenCV are stored upright, which avoids the EXIF-rotation problem of phone photos.

**Labelling.** Use labelImg (`pip install labelImg`, choose "PascalVOC" format) or CVAT (export "Pascal VOC 1.1"). Class names must be exactly `person`, `car`, `bicycle`, `motorbike`, `bus`. Box every visible object of these classes; tick "difficult" for objects too small or too hidden to be fair (they are then ignored, as in VOC). Frames with none of our classes are kept: they test false positives.

```
data/own_frames/
  JPEGImages/clip1_0001.jpg ...
  Annotations/clip1_0001.xml ...      # one Pascal VOC XML per frame
```

**First-pass labels, checking, preview.** First-pass boxes were proposed by a pretrained COCO detector (YOLO11x, run once outside this code base with the ultralytics library), so reviewers correct boxes instead of drawing every one; every frame is then reviewed by hand. The detector is only a labelling aid for our test frames: it is not part of our pipeline and never touches training. `scripts/check_campus_labels.py` must report 0 errors before scoring: it catches unlabelled frames, wrong class names (e.g. `motorcycle`), XML sizes that do not match the image, and boxes outside the image, and writes `label_counts.md` and `docs/figures/own_frames_preview.png`. The labelling rules, including the decisions on local vehicles, are in [`docs/own_frames_README.md`](own_frames_README.md).

**Scoring.** `python scripts/evaluate.py runs/E_coco runs/A_centernet --frames data/own_frames --out docs/results/own_frames` gives mAP, precision, recall, error rate and the confusion matrix on our frames (`src.dataset.FramesDataset` reads the folder). The score threshold is still chosen on the VOC validation split.

**Dataset zip for the submission.** The videos, `own_frames/` and a short README (where and when each clip was filmed, the phone, frame count per clip, and the labelling rules above). Built by `python scripts/make_dataset_zip.py` (→ `dist/own_dataset.zip`; it refuses while the checker reports errors), with [`docs/own_frames_README.md`](own_frames_README.md) as the README.

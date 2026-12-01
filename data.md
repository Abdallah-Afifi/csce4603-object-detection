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

## 2. Optional: sharing on Kaggle

We train on the laptop, where VOC is in `data/VOCdevkit`. Only if someone trains on Kaggle (optional, see `docs/training.md`): upload the `VOCdevkit` folder once as a private Kaggle dataset and share it with the team (Datasets → New Dataset → upload, then Settings → Sharing). The training notebook finds the folder that contains both `VOC2007/` and `VOC2012/` under `/kaggle/input` by itself. Scripts take the path with `--set data.voc_root=/kaggle/input/<dataset>/VOCdevkit`.

## 3. What the loader does

| Step | Rule | Why |
|---|---|---|
| Classes | keep person, car, bicycle, motorbike, bus (ids 0-4 in that order); every other object is ignored | the 5 classes in our plan |
| Images | train uses an image only if it has at least one of the 5 classes; val and test keep every image | images with only other classes teach little in training, but evaluation must count false positives on them |
| Duplicates | safety check: every image gets an id `<year>_<number>`, and an id seen twice is used once. On the real data it found none: all 16,551 trainval images of VOC 2007 + 2012 are distinct | one photo must never land in both train and val |
| Test images | any image in the VOC 2007 test list is removed from train/val (on the real data: none were found) | the test set stays unseen |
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

- `tests/test_dataset_fake_voc.py` runs on every push. It builds a tiny VOC-format folder (`tests/fake_voc.py`) with edge cases the real data could have (07/12 duplicates, a 2007 test image inside 2012, difficult-only images, images with only other classes) and checks the interface, the split, the filtering, and that boxes still sit on their objects after resize and augmentation.
- `tests/test_coco5.py`: the COCO subset script (with local `file://` "downloads"), `COCO5Dataset`, and VOC + COCO concatenated by `train.py`.
- `tests/test_campus_tools.py`: frame extraction from generated videos, the label checker (missing labels, wrong class names, rotated sizes, boxes outside the image), the zip, and loading the frames as a VOC test split.
- `tests/test_dataset_contract.py` runs the same interface checks on the real VOC once it is in `data/VOCdevkit`.

## 7. Our own campus videos (test only)

Full description, labelling rules and privacy note: [`docs/campus_dataset.md`](campus_dataset.md), which also goes into the dataset zip as its README.

```bash
python scripts/extract_frames.py videos/*.mp4 --total 150      # sharp, spread-out frames -> data/VOCdevkit/VOC2026
# label the frames (Pascal VOC XML into data/VOCdevkit/VOC2026/Annotations/)
python scripts/check_campus_labels.py                          # must report 0 errors; writes label_counts.md + preview figure
python scripts/evaluate.py runs/A_centernet --test-set 2026 test --out docs/results/campus
python scripts/make_dataset_zip.py                             # dist/campus_dataset.zip (frames, labels, README)
```

The frames live in a VOC-format folder named `VOC2026` next to `VOC2007/` and `VOC2012/`, so `VOC5Dataset` and `scripts/evaluate.py` read them with no new code. No config lists 2026 in `data.train_sets`, so they are never trained on. The score threshold is still chosen on the VOC validation split.

## 8. Bonus: COCO images of our 5 classes (extra training data)

Training from scratch is limited by data, and VOC has few bicycles, motorbikes and buses. COCO has many more.

```bash
# 1. download annotations_trainval2017.zip (241 MB) from cocodataset.org and unzip it into data/coco/
# 2. download only the images we need (the full train2017 archive is 18 GB):
python scripts/make_coco5_subset.py --annotations data/coco/annotations/instances_train2017.json \
    --out data/coco5 --max-images 15000 --drop-person-only
python scripts/make_coco5_subset.py --annotations ... --dry-run     # see the counts first
# 3. train run A with COCO added (val and test stay on VOC):
python scripts/train.py --config configs/centernet_voc5_coco.yaml --out runs/A_coco
```

| Step | Rule |
|---|---|
| Classes | COCO person, car, bicycle, bus, and motorcycle (renamed motorbike); everything else ignored |
| Images | only images with at least one of our classes; `--max-images` keeps a seeded random subset |
| Person-only images | `--drop-person-only` skips them, to give the rare classes a larger share (person is about 68% of VOC objects) |
| Crowd boxes | COCO `iscrowd` regions (one box around a group) are dropped, like VOC difficult objects |
| Bad files | every downloaded image is checked against its annotated size; failures are left out of the annotation file |

`COCO5Dataset` returns exactly what VOC train returns and uses the same letterbox and augmentation, so `train.py` concatenates the two through `data.extra_train`. `data/coco5/subset_counts.md` has the per-class counts for the report. Comparing `A_coco` with run A on VOC 2007 test shows what the extra data adds.

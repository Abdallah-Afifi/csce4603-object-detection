# Our own test set: campus videos and labelled frames (owner: Mariam Abdelaal)

Frames from our own phone videos, labelled by hand with the 5 classes. They test the model on new input: a different camera, place, light and street scene from PASCAL VOC. **They are never used for training or for choosing the score threshold.** This file is also the README of the dataset zip.

## 1. Contents

| Video | Length | Where | Frames | Main content |
|---|---:|---|---:|---|
| IMG_4413.mov (→ `campus1_*`) | 24 s | AUC plaza by the AUC sign, daylight, steady | 12 | people, mostly far away |
| IMG_4415_2.mov (→ `campus2_*`) | 36 s | AUC courtyard, daylight, steady | 28 | people at several distances, golf carts (not labelled) |
| IMG_4422_2.mov (→ `campus3_*`) | 46 s | road near campus under the monorail, from a moving car, late afternoon | 55 | cars, motorbikes, minibuses, people |
| IMG_4423.mov (→ `campus4_*`) | 40 s | same road two minutes later, from a moving car, low sun with strong glare | 55 | cars, motorbikes, minibuses, pickups |

Filmed with an iPhone 15 Pro (1080p, 30 fps; the first video in 4K at 60 fps): the two campus videos on 3 Dec 2026 around noon (11:59 and 12:08), the two road videos on 4 Dec 2026 at 16:31 and 16:33. The frames were taken from the original files and resized to 1280×720. The videos in `videos/` are compressed copies (1024×576, 30 fps) of the same clips. **150 frames** in total. `label_counts.md` has the frames and objects per class.

Known gap: the videos contain almost no bicycles, so bicycle results on this set are not meaningful.

## 2. Folder layout

```
own_dataset/
  README.md                       this file
  label_counts.md                 frames and objects per class
  frames_manifest.csv             frame id -> source video, frame number, time (s), sharpness
  final_demo_with_campus_figures.ipynb   the project's final notebook, run, with the campus-frame figures
                                  (the public copy on GitHub leaves those two figures out)
  videos/                         the source videos
  own_frames/
    JPEGImages/campus3_000816.jpg   frame 816 of the third video, 1280x720
    Annotations/campus3_000816.xml  its labels (Pascal VOC XML)
```

Put `own_frames/` at `data/own_frames/` in the project and score a model with:

```bash
python scripts/evaluate.py runs/A_centernet --frames data/own_frames --out docs/results/own_frames
```

## 3. How it was made

1. **Filming.** Phone held steady, landscape. The two plaza videos were filmed standing still; the two road videos from the passenger seat of a moving car, through the windscreen.
2. **Frame selection.** Frames are spread evenly over each video, so they are about a second apart rather than near-copies. Around each position the sharpest of a few neighbouring frames (variance of the Laplacian) was kept, to avoid motion blur. The road videos got more frames because they change faster and contain the vehicle classes.
3. **First-pass labels.** A pretrained detector (YOLO11x, trained on COCO, run once with the ultralytics library; it is a labelling aid, not part of our code or pipeline) drew boxes for our 5 classes on every frame. Objects under 20 px tall were marked difficult. Four golf carts it called "motorbike" were removed.
4. **Review.** Every frame was checked against the rules in section 4. The campus4 frames were first reviewed by hand by Youssef Badawy (editing the XML files). Then all 150 frames were reviewed with an AI assistant (Claude), which inspected each frame and zoomed crops of it and edited the labels through a small script that logs every change with a reason. In total 46 boxes were deleted (people on billboards, a storefront and a truck labelled bus, a golf cart, a pickup, duplicates), 240 missed objects added (most of them small and marked difficult), boxes covering two objects split or fixed, and difficult flags corrected. Uncertain cases (about 20, listed for a person to check) were left as difficult so they do not affect the score. A second pass re-checked every change that affects the score (every deletion, class change, and new box not marked difficult) and found one error, a truck labelled bus, which was deleted.
5. **Checking** (`scripts/check_campus_labels.py`). Every frame has an XML and every XML a frame. Class names are exactly ours, each XML's size matches its image, and every box lies inside the image. The preview figure (`docs/figures/own_frames_preview.png`) was inspected by eye.
6. **Packaging** (`scripts/make_dataset_zip.py`). This refuses to build while the check reports errors.

## 4. Labelling rules

These follow the PASCAL VOC guidelines, so our scores are comparable with the VOC test set.

- **Label every visible person, car, bicycle, motorbike and bus**, including parked vehicles and people in the background.
- **Tight boxes** around the visible part. If an object is cut off by the frame edge, box the part inside the frame.
- **Occluded objects:** box the visible part if you can still tell what it is.
- **Difficult:** tick it when the object is very small (roughly under 20 px tall in the 1280×720 frame), mostly hidden, or you are not sure of its class. mAP ignores difficult objects.
- **Rider on a bicycle or motorbike:** two boxes, one for the person and one for the vehicle.
- **Not labelled:** people or vehicles on billboards, posters, screens or reflections; the toy on the car's dashboard; golf carts, tuk-tuks and trucks (not our classes, so a detection on them counts as a false positive, as it would in VOC).
- **Local vehicles.** Decided by the team: microbuses (white or beige passenger vans) → **car**, as VOC counts vans as cars; the blue public minibuses → **bus**, as VOC counts minibuses as buses; pickup trucks → **not labelled**, since COCO (our extra training data) labels them "truck", which is not one of our classes.
- **Exact names:** `person`, `car`, `bicycle`, `motorbike`, `bus`, lower case. The checker flags anything else.

## 5. AI use

The first-pass boxes came from a pretrained detector (step 3). The scripts were written with help from an AI assistant (Claude), and the same assistant did the frame-by-frame label review described in step 4, after a teammate's hand review of the campus4 frames. Its changes are logged with a reason, every change that affects the score was re-checked in a second pass, and the uncertain objects are marked difficult so they cannot change the score.

## 6. Privacy

The frames show people on and around campus, and number plates on the road. The dataset is for this course only: submit it to the instructors and do not publish it.

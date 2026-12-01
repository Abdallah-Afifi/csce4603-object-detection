# Campus test set (owner: Mariam Abdelaal)

Our own test images: frames from phone videos filmed on and around campus, labelled by hand with the 5 classes. They test the model on new input (different camera, place, light and street scene from PASCAL VOC). **They are never used for training.**

Fields marked _[fill in]_ are filled after filming.

## 1. Contents

| | |
|---|---|
| Videos | _[fill in: number]_ videos, _[fill in: total length]_, filmed _[fill in: dates]_ with _[fill in: phone model]_ |
| Places | _[fill in: e.g. AUC main gate, the road to the gate, campus parking, the bus stop]_ |
| Frames | _[fill in]_ frames picked by `scripts/extract_frames.py` (see 3), longer side 1280 px |
| Labels | Pascal VOC XML, one file per frame; counts in `label_counts.md` |
| Classes | person, car, bicycle, motorbike, bus (same names and meaning as in the model) |

`label_counts.md` (written by `scripts/check_campus_labels.py`) has the number of frames and objects per class.

## 2. Folder layout

```
campus_dataset/
  README.md                  this file
  label_counts.md            frames and objects per class
  frames_manifest.csv        frame id -> source video, frame number, time (s), sharpness
  VOC2026/
    JPEGImages/campus1_000123.jpg      frame 123 of video 1
    Annotations/campus1_000123.xml     its labels (Pascal VOC XML)
    ImageSets/Main/test.txt            all frame ids
```

`VOC2026` is a made-up "year", so the folder sits next to `VOC2007/` and `VOC2012/` in `data/VOCdevkit/` and the project code reads it like any VOC test set.

## 3. How it was made

1. **Filming.** Phone held steady at walking pace, landscape, daylight and _[fill in: other conditions, e.g. dusk]_. Scenes chosen to contain all 5 classes, including the rarer bicycle, motorbike and bus.
2. **Frame selection** (`scripts/extract_frames.py videos/*.mp4 --total 150`). Each video gets an equal share of frames, spread evenly over its length so frames are seconds apart rather than near-copies. Around each position the sharpest of a few neighbouring frames (variance of the Laplacian) is kept, to avoid motion blur.
3. **Labelling** in _[fill in: CVAT / makesense.ai]_, exported as Pascal VOC XML into `Annotations/`, following the rules in section 4.
4. **Checking** (`scripts/check_campus_labels.py`). Every frame has an XML, class names are exactly ours, the size in each XML matches its image, and every box lies inside the image. The preview figure (`docs/figures/campus_labels_preview.png`) was inspected by eye.
5. **Packaging** (`scripts/make_dataset_zip.py`). This refuses to build while the check reports errors.

## 4. Labelling rules

These follow the PASCAL VOC guidelines, so our scores are comparable with the VOC test set.

- **Label every visible person, car, bicycle, motorbike and bus**, including parked vehicles and people in the background.
- **Tight boxes** around the visible part of the object. If an object is cut off by the frame edge, box the part inside the frame.
- **Occluded objects:** box the visible part if you can still tell what it is.
- **Difficult:** tick "difficult" when the object is very small (roughly under 20 px tall in the 1280-px frame), mostly hidden, or you are not sure of its class. mAP ignores difficult objects: the model is neither rewarded nor punished for them.
- **Rider on a bicycle or motorbike:** two boxes, one for the person and one for the vehicle.
- **Not labelled:** people or vehicles on posters, screens or reflections, and toy or model vehicles.
- **Local vehicles.** Decide once and write the decision here: scooters → motorbike; microbuses → _[fill in: bus or car, as agreed]_; tuk-tuks and trucks are not our classes and are not labelled (a detection on them counts as a false positive, as it would in VOC).
- **Exact names:** `person`, `car`, `bicycle`, `motorbike`, `bus`, lower case. The checker flags anything else (for example `motorcycle`).

## 5. Using it

```bash
unzip campus_dataset.zip && cp -r campus_dataset/VOC2026 data/VOCdevkit/
python scripts/evaluate.py runs/A_centernet --test-set 2026 test --out docs/results/campus
```

The score threshold is still chosen on the VOC validation split, never on these frames.

## 6. Privacy

The frames show people on and around campus, with faces visible. The dataset is for this course only: submit it to the instructors and do not publish it.

# Demo day, 9 Dec: run sheet and question bank

The demo and questions are worth **15 marks**. The handout says: "Every team member presents part of the demo and must be able to answer questions on any part of the project." So **everyone reads the whole question bank**, not only their own part.

Slides: the "CSCE 4603 Demo Presentation" deck (16 slides; speaker notes on every slide say who talks and what to say).

## 1. Who presents what (about 12 minutes plus questions)

| Slides | Presenter | Time |
|---|---|---|
| 1–2: title, the task, headline results | Abdallah | 1 min |
| 3–5: data, augmentation, our campus test set | Mariam | 2 min 10 s |
| 6–9: model, training from scratch, comparison of five runs, training curves | Abdallah | 3 min |
| 10–13: prediction and metrics, confusion matrix, campus results, bonus | Youssef | 3 min |
| 14: failure cases | Mariam | 50 s |
| 15: **live demo** | Youssef runs and narrates; Abdallah stands by | 1–2 min |
| 16: takeaways, questions | Abdallah | 30 s |

Hand-overs are written at the end of each speaker's notes ("I hand over to …").

## 2. Live demo: set up before class

On Abdallah's laptop (it has the weights, the videos and the environment):

1. Charge the laptop and bring the charger. Turn on Do Not Disturb and close other apps.
2. Open a terminal **before** presenting and leave it ready:
   ```bash
   cd ~/csce4603-object-detection
   source .venv/bin/activate
   ```
3. Do one dry run before class, so the model and GPU are warm and macOS has granted any permissions:
   ```bash
   python scripts/predict.py --weights runs/E_coco/best.pt --source videos/campus3_IMG_4422_2.mp4 --input-size 1024 --thresh 0.44 --show --max-frames 60
   ```
4. Mirror the display to the projector and check the video window is visible on it.

No internet is needed for the demo.

### The demo itself (slide 15)

```bash
python scripts/predict.py --weights runs/E_coco/best.pt --source videos/campus3_IMG_4422_2.mp4 --input-size 1024 --thresh 0.44 --show
```

- Point out: a box per object with class and score; the FPS counter top left (about 20 live); cars and motorbikes on the road. Press **q** to stop.
- If there is time, the courtyard video for people: `--source videos/campus2_IMG_4415_2.mp4`.
- Optional, **only if it worked in the dry run**: the webcam, `--source 0`, pointed at the audience (people are our strongest class).
- The script also writes `<video>_pred.mp4` next to the input; delete those afterwards.

### Backups, in order

1. The script fails: open `dist/CSCE4603_demo.mp4`, the pre-recorded run of the same script on four campus clips.
2. The laptop fails: the notebook `notebooks/final_demo.ipynb` on GitHub has every figure and result saved in it.

## 3. Numbers to know by heart

| | |
|---|---|
| Final model (run E), VOC 2007 test | **0.818 mAP@0.5**, P 0.81, R 0.71 at threshold 0.44, 127 FPS |
| Our campus frames, 384 px / 1280 px | **0.298 / 0.744 mAP**; at 1280: P 0.94, R 0.79 |
| Augmentation (B → A) | 0.190 → 0.632, **+44 points** |
| Heatmap vs grid head (A vs C) | 0.632 vs 0.518, **+11** |
| COCO data (A → E) | 0.632 → 0.818, **+19**; bus AP 0.55 → 0.83 |
| Model size | 11.98M parameters (backbone 11.20M, neck 0.57M, each head 0.07M); 9.5 G MACs per 384×384 image |
| Data | VOC 07+12: 7,320 train images, 17,482 objects; VOC 2007 test: 4,952 images; COCO added: 30,709 images |
| Campus set | 4 videos, 150 frames, 2,767 objects (917 difficult), iPhone 15 Pro |
| Training | AdamW lr 0.001, batch 32, 60 epochs (90 for E), about 11.5 h for E on an Apple M5 Pro laptop GPU |

## 4. Question bank

Short answers. If you don't know, say what you do know and offer to show it in the code or notebook. Never guess a number.

### The task and the rules

- **Did you use a pretrained model or YOLO?** No. Every weight is learned from random initialisation. The handout allows an existing architecture if it is trained from scratch; we wrote our own implementation of the CenterNet idea from the paper. A pretrained COCO detector was used only once, as a labelling aid to draw first boxes on our campus frames, which were then reviewed by hand; it is not part of our pipeline.
- **Why these five classes?** They are the road-scene classes in VOC and COCO that appear around campus, and they test small objects (people far away) and rare ones (bus, motorbike).
- **Why CenterNet and not a two-stage detector like Faster R-CNN?** One stage, no anchor boxes and no box matching, so fewer hyperparameters and simpler to train from scratch. The output step is non-maximum suppression on a heatmap, which links to the course (Canny edge thinning, Harris corners).

### Data (Mariam's part, everyone should know it)

- **How did you split the data?** VOC 07+12 trainval split 90/10 into train and validation with a fixed seed; VOC 2007 test used only for final numbers. The loader checks that no image is in two splits.
- **What does letterbox mean, and why?** Scale the longer side to 384 and pad the rest with the mean colour, so objects keep their aspect ratio. A plain resize would squash them. Prediction uses the same function and inverts it to map boxes back.
- **Why add COCO?** Class imbalance: person is 68% of VOC training objects and bus has 16 times fewer; the rare classes had the lowest AP. COCO images of our classes raised bus AP from 0.55 to 0.83. COCO's "motorcycle" maps to our "motorbike"; crowd annotations are skipped; trucks are not our class.
- **Which augmentations, and how do you know they're right?** Random crop (p 0.5, 30–100% of each side), horizontal flip, HSV colour change. Boxes are transformed with the image; a box is kept only if its centre stays inside the crop. Unit tests on synthetic coloured blocks check every box still covers its block.
- **What is a "difficult" object?** VOC's flag for objects too small, hidden or ambiguous. mAP ignores them: a detection on one is neither a hit nor a false positive, and missing one is not a miss. On our frames, objects under about 20 px tall are marked difficult.
- **How did you label your own frames?** A pretrained detector drew first-pass boxes as an aid; every frame was reviewed by hand against the VOC rules and verified with an AI assistant, with every change logged. People on billboards are not labelled; pickups, trucks and golf carts are not our classes; white microbuses count as car, blue minibuses as bus, as VOC does.
- **Why are there no bicycles in your frames?** None passed during filming. So bicycle is scored only on VOC.

### Model and training (Abdallah's part)

- **Walk us through the architecture.** Stem of three 3×3 convs → ResNet-18-layout backbone (four stages, 64 to 512 channels, 1/4 to 1/32 resolution) → FPN-style neck that upsamples ×2, adds a 1×1 lateral projection and smooths with a 3×3 conv, back to 1/4 (96×96) → three heads (3×3 conv, ReLU, 1×1 conv): heatmap (5 channels), size (2), offset (2).
- **What does each head do?** Heatmap: one channel per class, peak at each object's centre. Size: box width and height at that point. Offset: where the true centre sits inside its 4-pixel cell, recovering the precision lost by downsampling.
- **How are training targets made?** Each box becomes a 2-D Gaussian on its class's channel, value 1 at the centre cell; the radius grows with box size (CornerNet's rule, so that a box shifted within the radius still overlaps the true box by IoU ≥ 0.7).
- **Explain the loss.** Focal loss on the heatmap (α = 2, β = 4): at a centre, −(1−p)² log p; elsewhere, −(1−y)⁴ p² log(1−p). Over 99.9% of the 46,080 cells are background; the factors shrink the loss of easy cells, and (1−y)⁴ penalises cells near a centre less. L1 loss on size (weight 0.1) and offset (weight 1) at centre cells only.
- **How do you get boxes out?** Sigmoid on the heatmap; a cell is a detection if it is the maximum of its 3×3 neighbourhood (a 3×3 max-pool compared with the map); keep the top 100; box from size and offset; undo the letterbox; class-wise NMS at IoU 0.6.
- **Why add NMS if CenterNet claims it doesn't need it?** Large objects sometimes left two peaks. We chose IoU 0.6 on validation; it raised the checkpoint model's test mAP from 0.266 to 0.312 on the same weights.
- **What made training from scratch stable?** Small 3×3 stem instead of 7×7 + max-pool (DSOD); last BatchNorm scale in each residual block initialised to zero, so blocks start as identity (Goyal et al.); heatmap bias set so it starts at probability 0.1 (at 0.5 the background cells swamp the first steps and training diverged).
- **Optimiser and schedule?** AdamW, learning rate 0.001, weight decay 0.0001 (none on BatchNorm and biases), 3-epoch linear warm-up then cosine decay to 1%, batch 32, gradient clipping at 10, exponential moving average of the weights (0.9998) used for validation and saving.
- **How did you pick the epoch?** Validation mAP every 5 epochs (every 2 for E); we keep the best. E peaked at epoch 50 of 90.
- **What is the grid baseline?** Our own head following the YOLO v1 idea on the same backbone, a 24×24 grid: the cell holding an object's centre predicts its box, objectness and class. Loss weights as YOLO v1 (box ×5, empty-cell objectness ×0.5). Two objects whose centres share a 16-pixel cell can't both be learned, which is one reason it scores 11 points lower.
- **How do you know the code is right?** We checked boxes encoded into targets decode back unchanged; the full model memorises 8 real images within a few hundred steps; 86 automated tests cover targets, losses, data, training, metrics and prediction.
- **Why is there overfitting in B and D?** No augmentation: by epoch 15, B's training loss is 0.87 and validation loss 6.49; the model memorises the 7,320 training images.

### Prediction and evaluation (Youssef's part)

- **What is IoU?** Area of overlap divided by area of union of two boxes. A detection counts as correct at IoU ≥ 0.5.
- **What is mAP@0.5?** For each class, sort detections by score, mark each as true or false positive (matched to the highest-IoU ground-truth box of that class; IoU ≥ 0.5 and not already taken), and compute the precision–recall curve; AP is the area under it; mAP is the mean over classes. We report all-point AP and the VOC 2007 11-point version.
- **Why do you need a threshold if you have mAP?** mAP needs no threshold and compares models. A detector in use draws only boxes above one score, so precision, recall, F1 and error rate are at one threshold: the best F1 on VOC validation (0.44 for E). Never tuned on a test set.
- **What is your error rate?** (FP + FN) / (TP + FP + FN): the share of wrong decisions, counting false alarms and missed objects. E on VOC: 0.39.
- **Read the confusion matrix.** Rows true class, columns predicted class, plus a "missed" column and a "false positive" row. The diagonal dominates: 33 of 4,725 matched detections got the wrong class. The main errors are 1,347 missed people and 815 false people on background.
- **How is FPS measured?** Batch 1, network plus decoding, on the laptop GPU, 50 images after 5 warm-up images, synchronising the GPU. Reading and resizing images are not timed. The live demo shows lower FPS (about 20) because drawing, display and writing the video are included.
- **Why does the model do worse on your frames at 384 px?** A 1280-px frame shrinks 3.3× to 384, so a 30-px person becomes 9 px, about two cells of the output map. VOC images shrink only 1.3×. Recall on objects under 30 px is 0.28 at 384 px and 0.70 at 1280 px; on objects over 100 px it is 0.88–0.89 at both, which shows the cause is scale.
- **How can the same weights run at 1280 px?** The network is fully convolutional: no fixed-size layer, so any input size works; at 1280 px objects keep the scale seen in training. Cost: 11× more pixels, 25 FPS instead of 90.
- **1024 px scored higher (0.778). Why report 1280?** 1280 is the frames' native width, the natural setting. Picking 1024 because it scored best on the test frames would be tuning on the test set.
- **Did you get the bonus?** Not on the whole set with the VOC threshold (P 0.94, R 0.79). A threshold chosen on the road videos gives the plaza videos P 0.93, R 0.88, which meets it; the other direction gives 0.89 / 0.81, which does not. A threshold of 0.38 reaches 0.86 / 0.85 on all frames, but it is chosen on the test frames, so we don't claim it.
- **Why does the demo use 1024 px, not 1280?** The demo videos are compressed copies 1024 px wide, so 1024 is their native width; same principle.

### Failure cases and next steps

- **Name three failure cases and their causes.** Billboard faces detected as person (no cue the face is printed; few billboards in VOC/COCO). Road signs as cars (a distant car is also a small dark box). Pickups called bus or car and microbuses missed (no close match in the training data). Also: overlapping walkers (the 3×3 peak filter keeps one centre) and cars cut by the frame edge.
- **Was glare a problem?** Not a main one: at 384 px the video filmed into the low sun scored higher (0.34) than the one two minutes earlier without glare (0.22).
- **What would you do with more time?** Train at a larger input size or with multi-scale crops; add hard negatives from local streets (billboards, pickups); try a lower NMS overlap for people.

### Course topics (likely)

- **Where does the course show up?** Convolution and filtering (every layer), non-maximum suppression (as in Canny and Harris), image pyramids (the FPN-style neck), resizing and interpolation (letterbox), data augmentation, CNN training with backpropagation, precision/recall/confusion matrix for evaluation.
- **How did you use AI tools?** Say what the report's AI-use statement says: the assistant helped review parts of the code; drafts of a few report sections were written with its help and then edited by the section's author; and it verified the campus labels after the hand review. All training runs were started and monitored by us, all numbers come from our scripts' output files, and we can explain every part.

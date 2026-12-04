# Training guide

Owner: Abdallah Afifi. Code: `src/model.py`, `src/targets.py`, `src/losses.py`, `src/train_utils.py`, `scripts/train.py`.

## How the model works (what to say in the demo)

1. **Backbone (ResNet-18-sized, about 11M parameters, random initialisation).** A stem of three 3×3 convolutions brings the image to 1/4 resolution, then four stages of residual blocks produce feature maps at 1/4, 1/8, 1/16 and 1/32 resolution. Deeper maps "know" more about what is in the image but are coarse.
   - We use three 3×3 convs instead of ResNet's 7×7 + max-pool stem because small stacked convs train better from scratch (DSOD).
   - The last BatchNorm of each residual block starts at zero, so every block starts as an identity mapping. This makes training from scratch more stable.
2. **Upsampling neck (FPN-style top-down path).** It starts from the 1/32 map, upsamples ×2, adds a 1×1-projected copy of the backbone map at that scale, and smooths with a 3×3 conv. Repeating this down to 1/4 resolution gives a 96×96 map that is both high-resolution (good for small, far-away people and bikes) and semantically strong.
3. **CenterNet heads (objects as points).** Three small conv heads run on the 96×96 map:
   - `heatmap` [5×96×96]: one channel per class, with a peak at each object's centre.
   - `wh` [2×96×96]: box width and height, read at the peak.
   - `offset` [2×96×96]: where the true centre falls inside its cell, which recovers the precision lost by downsampling ×4.
4. **Targets.** For each ground-truth box we draw a 2-D Gaussian on its class channel, with value 1 at the centre cell. Its radius grows with the box size, using the heuristic from CornerNet that the original CenterNet code reuses. Cells near a centre are therefore penalised less for firing.
5. **Losses.**
   - Focal loss on the heatmap. Background cells vastly outnumber centres; focal loss down-weights easy cells, and the `(1 - gt)^4` term penalises cells next to a centre less.
   - L1 loss on `wh` and `offset`, at centre cells only.
   - Total = 1.0·heatmap + 0.1·wh + 1.0·offset.
6. **Decoding.** Take the sigmoid of the heatmap. A cell is a detection if it is the maximum of its 3×3 neighbourhood. Keep the top 100 peaks, then build boxes from `wh` and `offset`. Large objects sometimes make several peaks (duplicate boxes, a failure case of the checkpoint model), so a class-wise NMS at IoU 0.6 follows. The threshold was chosen on the validation split; it raised the checkpoint model's test mAP from 0.266 to 0.312 (`docs/results/checkpoint_voc07/nms_sweep.md`).
7. **Comparison baseline: our own grid head (idea from YOLO v1, no YOLO code or weights).** This uses the same backbone and the same neck design (stopping at stride 16), with a 24×24 grid. The cell that contains an object's centre predicts one box (centre in the cell, sqrt of the size), an objectness score and the class; outputs then go through NMS. If two objects fall in the same cell, only one can be learned. The training log counts these as `grid_collisions`, a concrete number for the report.

## Training recipe

| Setting | Value | Why |
|---|---|---|
| Optimiser | AdamW, lr 1e-3, weight decay 1e-4 (not on BN/bias) | stable from scratch |
| Schedule | 3-epoch linear warm-up, then cosine to 1e-5 | big early steps on random weights destabilise BatchNorm |
| Epochs | 120 | from-scratch training needs long schedules (He et al., "Rethinking ImageNet Pre-training") |
| Batch | 32 at 384×384 | |
| EMA | exponential moving average of the weights (decay 0.9998); validation and `best.pt` use the EMA weights | smoother and usually more accurate than the raw weights |
| Mixed precision | float16 on CUDA, losses in float32 | about 2× faster on a T4 |
| Safety | gradient clipping at 10, non-finite steps skipped, atomic checkpoint writes, automatic resume | multi-hour runs on preemptible notebooks |

## Running

```bash
# 0. Pipeline check without any dataset (well under a minute on a laptop)
python scripts/train.py --config configs/smoke_synthetic.yaml --out runs/smoke

# 1. Can the model memorise 8 real images? Saves docs/figures/overfit_check.png
python scripts/overfit_check.py --config configs/centernet_voc5.yaml

# 2. The four comparison runs, one after another, 60 epochs each (about 5.5 h on the laptop)
sh scripts/run_comparison.sh            # A_centernet, C_grid, B_noaug, D_grid_noaug in runs/

# 2b. Run E, the final model: A plus COCO images of our classes (about 12 h)
python scripts/prepare_coco.py --split train2017
python scripts/prepare_coco.py --split val2017
caffeinate -i python scripts/train.py --config configs/centernet_voc5_coco.yaml --out runs/E_coco

# 3. Report figure + table
python scripts/plot_runs.py runs/A_centernet runs/B_noaug runs/C_grid runs/D_grid_noaug --out docs/figures/runs.png
python scripts/evaluate.py runs/A_centernet runs/B_noaug runs/C_grid runs/D_grid_noaug runs/E_coco --out docs/results/final
python scripts/model_summary.py --config configs/centernet_voc5.yaml
```

Any config value can be overridden: `--set train.epochs=60 train.batch_size=16`.
Re-running the same command, with the same `--set` values, resumes from `runs/<name>/last.pt`. A changed schedule (epochs, batch size, learning rate) is refused unless you pass `--allow-config-change`.

## Where we train: Abdallah's laptop (main)

The runs train on an Apple M5 Pro laptop GPU (PyTorch MPS backend), which is about as fast as Kaggle's free T4. Measured speeds:

| Run | Config | What it tests | Epochs | Time on the laptop |
|---|---|---|---|---|
| A | `centernet_voc5.yaml` | main model, heatmap head | 60 | about 1.7 h (88 images/s) |
| B | `centernet_voc5_noaug.yaml` | A without augmentation | 60 | about 1.7 h |
| C | `grid_voc5.yaml` | our grid head instead of the heatmap head | 60 | about 1.1 h |
| D | `grid_voc5_noaug.yaml` | C without augmentation | 60 | about 1.1 h |
| E | `centernet_voc5_coco.yaml` | A + 30,700 COCO images of our classes (final and demo model) | 90 | about 12 h |

A–D are the comparison (heatmap vs grid head, each with and without augmentation) and use the same data and the same 60-epoch budget. E is not part of that comparison: it shows what more data adds. Its validation and test sets are still VOC, so its numbers compare directly with A.

Run them one after another, overnight, with the laptop plugged in. `caffeinate -i` keeps macOS awake, and an interrupted run resumes when you re-run the same command:

```bash
caffeinate -i python scripts/train.py --config configs/centernet_voc5.yaml --out runs/A_centernet
```

- **A–D must use the same epoch count**, because the comparison is only fair at the same budget. `run_comparison.sh` sets it for all four (`EPOCHS=120 sh scripts/run_comparison.sh` for a longer budget).
- Run E after the comparison runs; the GPU runs one job at a time.
- PASCAL VOC is already in `data/VOCdevkit` on the laptop (see `docs/data.md` to download it elsewhere).

## Optional: Kaggle (free GPU) for parallel runs

`notebooks/train_kaggle.ipynb` trains the same code on a free Kaggle GPU. Use it to run B or C at the same time as A on the laptop, for longer runs or COCO data for the bonus, or when a teammate needs to train without the laptop.

- **Setup:** set the accelerator to GPU T4 ×2 or P100, turn the internet on, and add a VOC dataset whose `VOC2007/` (trainval and test extracted together) and `VOC2012/` sit in one folder.
- **Limits:** sessions last up to 12 h and the GPU quota is about 30 h a week.
- **Resuming after a timeout:**
  1. Open the notebook's saved output version and add it as an input.
  2. Set `RESUME_FROM` to its `runs/<name>` folder.
  3. Run the same command again.
- **Use the same config and epochs as the laptop runs,** so the results are comparable.

## For Youssef: using the trained model

```python
from src.model import load_model
model, cfg = load_model("runs/A_centernet/best.pt", device="cuda")   # eval mode, EMA weights
out = model(batch)                                   # batch: [B, 3, 384, 384], same preprocessing as the dataset
dets = model.decode(out, score_thresh=0.3)           # list of {"boxes" xyxy in 384-px input coords, "scores", "labels"}
names = cfg["classes"]                               # label id -> name
```

Use the same call for the grid model; `load_model` reads the head type from the checkpoint. Prepare frames with `src.dataset.preprocess(frame)` and map boxes back with `src.dataset.boxes_to_original(boxes, info)`; `scripts/predict.py` already does both.

## Bonus (precision and recall > 85%): levers in this code

- **More data (run E):** COCO images of the same 5 classes through `data.extra_train` (`COCO5Dataset`, `scripts/prepare_coco.py`). Every image with a car, bicycle, motorbike or bus is used, plus 12,000 sampled person-only images (person already dominates VOC); images with crowd regions are skipped. This is the biggest gain when training from scratch.
- **Longer training:** set a larger `train.epochs` from the start. Resuming with a different `epochs`, batch size or learning rate is refused, because the cosine schedule would jump; `--allow-config-change` overrides this.
- **Larger input:** `--set input_size=512` helps small objects but is about 1.8× slower.
- **Operating point:** report precision and recall at the score threshold that maximises F1, and show the full P–R curve on the VOC test set and on our own video frames.

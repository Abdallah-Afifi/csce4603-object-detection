"""Duplicate-box fix for CenterNet: VOC mAP and best F1 with and without class-wise NMS after the
3x3 peak decode, on val (where the IoU threshold is chosen) and test. Owner: Abdallah Afifi

    python scripts/nms_sweep.py runs/checkpoint_voc07/best.pt
"""
import sys; ROOT = __import__('pathlib').Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import torch
from pathlib import Path
from torch.utils.data import DataLoader
from src import dataset as D
from src.model import load_model
from src.evaluate import voc_map, best_f1_threshold
from src.train_utils import pick_device
dev = pick_device()
model, cfg = load_model(sys.argv[1] if len(sys.argv) > 1 else ROOT / 'runs/checkpoint_voc07/best.pt', device=dev)
root = ROOT / 'data/VOCdevkit'; data = cfg['data']
common = dict(input_size=384, val_fraction=data.get('val_fraction', .1), seed=data.get('seed', 0))
sets = {'val': D.VOC5Dataset(root, sets=[tuple(s) for s in data['train_sets']], split='val', **common),
        'test': D.VOC5Dataset(root, sets=[(2007, 'test')], split='test', **common)}
settings = [None, 0.7, 0.6, 0.5]
for name, ds in sets.items():
    preds = {s: [] for s in settings}; gts = []
    for imgs, tg in DataLoader(ds, batch_size=16, num_workers=0, collate_fn=lambda b: (torch.stack([x[0] for x in b]), [x[1] for x in b])):
        with torch.no_grad():
            out = model(imgs.to(dev))
        for s in settings:
            preds[s] += [{k: v.cpu() for k, v in d.items()} for d in model.decode(out, score_thresh=0.01, max_det=100, nms_iou=s)]
        gts += [{k: t[k] for k in ('boxes', 'labels', 'difficult')} for t in tg]
    for s in settings:
        m = voc_map(preds[s], gts, 5); f = best_f1_threshold(preds[s], gts, 5)
        print(f"{name} nms={s}: mAP {m['mAP']:.4f} | best F1 {f['f1']:.3f} (P {f['precision']:.3f} R {f['recall']:.3f} @ {f['score_thresh']:.2f})", flush=True)

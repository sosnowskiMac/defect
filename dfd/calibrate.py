"""Pick decision thresholds using only held-out GOOD images (+ synthetic CutPaste defects)."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from sklearn.metrics import precision_recall_curve

from dfd.model import PatchCore

from dfd.data import list_images, to_tensor_norm


def best_f1_threshold(scores, labels):
    p, r, t = precision_recall_curve(labels, scores)
    f1 = 2 * p * r / (p + r + 1e-12)
    return float(t[int(np.argmax(f1[:-1]))])


def _scores(model, tensors, bs=8):
    S, M = [], []
    for i in range(0, len(tensors), bs):
        s, m = model.predict(torch.stack(tensors[i:i + bs]))
        S.append(s); M.append(m)
    return torch.cat(S).numpy(), torch.cat(M).numpy()


def calibrate(model, val_paths, log=print):
    """thr = mean + 3*std of image scores of held-out good images (single threshold for image+pixels)"""
    size = model.size
    good_t = []
    for p in val_paths:
        im = Image.open(p).convert("RGB").resize((size, size), Image.BILINEAR)
        good_t.append(to_tensor_norm(im))
    g_scores, _ = _scores(model, good_t)
    thr_good = float(g_scores.mean() + 3 * g_scores.std())
    thr_good = max(thr_good, float(g_scores.max()) * 1.001)

    chosen = {"image_thr": thr_good, "pixel_thr": thr_good}
    out = {**chosen,
           "mode": "good_3sigma",
           "good_thr": thr_good,
           "val_good_mean": float(g_scores.mean()), "val_good_std": float(g_scores.std()),
           "val_good_max": float(g_scores.max()),
           "n_val_good": len(g_scores)}
    log(f"calibration : image_thr={out['image_thr']:.3f} pixel_thr={out['pixel_thr']:.3f} "
        f"(good max {out['val_good_max']:.3f})")
    return out

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True)
    ap.add_argument("--images", required=True)
    
    a = ap.parse_args()
    
    paths = list_images(Path(a.images))
    assert paths, f"no images in {a.images}"

    model = PatchCore.load(a.model)
    out = calibrate(model, paths)
    print(json.dumps(out, indent=2))
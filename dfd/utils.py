"""Metrics, plots and automatic report generation."""
from __future__ import annotations
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from .data import MEAN, STD


def denorm(t: torch.Tensor) -> np.ndarray:
    m, s = torch.tensor(MEAN).view(3, 1, 1), torch.tensor(STD).view(3, 1, 1)
    return (t.cpu() * s + m).clamp(0, 1).permute(1, 2, 0).numpy()


def overlay(img: np.ndarray, mask: np.ndarray, color=(1, 0, 0), alpha=0.5) -> np.ndarray:
    out = img.copy()
    mask = mask.astype(bool)
    out[mask] = (1 - alpha) * out[mask] + alpha * np.array(color)
    return out


def iou_dice(pred: np.ndarray, gt: np.ndarray):
    pred, gt = pred.astype(bool), gt.astype(bool)
    inter, union = (pred & gt).sum(), (pred | gt).sum()
    iou = inter / union if union else 1.0
    tot = pred.sum() + gt.sum()
    return float(iou), float(2 * inter / tot) if tot else 1.0


def vis_grid(rows, path):
    """rows: dicts(img, gt, heat, pred, title). Columns: image | ground truth | heatmap | predicted mask."""
    vmax = max(r["heat"].max() for r in rows)
    fig, ax = plt.subplots(len(rows), 4, figsize=(10, 2.5 * len(rows)), squeeze=False)
    for i, r in enumerate(rows):
        ax[i, 0].imshow(r["img"]); ax[i, 0].set_ylabel(r["title"], fontsize=7)
        ax[i, 1].imshow(overlay(r["img"], r["gt"], (0, 1, 0)))
        ax[i, 2].imshow(r["heat"], cmap="jet", vmin=0, vmax=vmax)
        ax[i, 3].imshow(overlay(r["img"], r["pred"]))
        for j in range(4):
            ax[i, j].set_xticks([]); ax[i, j].set_yticks([])
    for j, t in enumerate(["image", "ground truth", "anomaly heatmap", "predicted mask"]):
        ax[0, j].set_title(t, fontsize=9)
    fig.tight_layout(); fig.savefig(path, dpi=110); plt.close(fig)


def make_report(out: Path, res: dict, cfg: dict):
    """Write report.md next to the figures produced by evaluate.py."""
    f = lambda v: "n/a" if v is None else f"{v:.3f}"
    L = [f"# Defect detection report: `{Path(cfg.get('data','?')).name}`", "",
         "## 1. Method",
         f"- Model: PatchCore with pretrained **{cfg.get('backbone')}** (frozen), input {cfg.get('size')}x{cfg.get('size')}",
         f"- Trained on **{cfg.get('n_train')} defect-free images** (+{cfg.get('n_val')} held out for calibration)",
         f"- Augmentation: level **{cfg.get('aug', 'none')}**, {cfg.get('aug_copies', 0)} augmented passes, flips {'off' if cfg.get('no_flip') else 'on'}",
         f"- Memory bank: {cfg.get('bank_size'):,} patch vectors (coreset ratio {cfg.get('coreset_ratio')})" if cfg.get('bank_size') else "",
         f"- Thresholds ({res['calibration'].get('mode', 'good_3sigma')}): image {res['calibration']['image_thr']:.3f}, pixel {res['calibration']['pixel_thr']:.3f}",
         "", "![augmentations](augmentation_preview.png)" if (out / "augmentation_preview.png").exists() else None, "",
         "## 2. Test set", f"- {res['n_good']} good / {res['n_defect']} defective images", "",
         "## 3. Results", "", "| Metric | Value |", "|---|---|",
         f"| Image AUROC | {f(res['image_auroc'])} |", f"| Accuracy | {f(res['accuracy'])} |",
         f"| Precision | {f(res['precision'])} |", f"| Recall | {f(res['recall'])} |", f"| F1 | {f(res['f1'])} |",
         f"| Pixel AUROC | {f(res['pixel_auroc'])} |", f"| Mean IoU (defective imgs) | {f(res['mean_iou'])} |",
         f"| Mean Dice (defective imgs) | {f(res['mean_dice'])} |", "",
         "![confusion](confusion_matrix.png) ![roc](roc_curve.png) ![hist](score_histogram.png)", "",
         "### Per defect type", "", "| Type | N | Detected / flagged rate | Mean IoU | Mean Dice |", "|---|---|---|---|---|"]
    for t, d in res["per_type"].items():
        L.append(f"| {t} | {d['n']} | {f(d['flag_rate'])} | {f(d.get('iou'))} | {f(d.get('dice'))} |")
    L += ["", "(for `good`, the flag rate is the false-positive rate)", "",
          "## 4. Qualitative examples", "![samples](samples.png)", "",
          "## 5. Notes", "- Defect *types* are not learned (training sees only good images); per-type rows come from test folder names.",
          "- Per-image scores: `per_image.csv`; raw numbers: `results.json`."]
    (out / "report.md").write_text("\n".join(l for l in L if l is not None))

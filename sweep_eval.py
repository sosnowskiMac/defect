"""Sweep thresholds and/or model directories on test/ and compare metrics."""
import argparse, csv, itertools, json
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader
from tqdm import tqdm

from dfd.data import TestDataset
from dfd.model import PatchCore
from dfd.utils import iou_dice


def parse_floats(raw: str | None) -> list[float]:
    if not raw:
        return []
    return [float(x.strip()) for x in raw.split(",") if x.strip()]


def collect_predictions(model_dir: Path, data_dir: str, batch_size: int, workers: int, device: str):
    model = PatchCore.load(model_dir / "model.pt", device)
    ds = TestDataset(data_dir, model.size)
    dl = DataLoader(ds, batch_size, num_workers=workers)

    samples = []
    for img, mask, label, dtype, path in tqdm(dl, desc=f"predict [{model_dir.name}]"):
        scores, maps = model.predict(img)
        for i in range(len(scores)):
            samples.append({
                "path": path[i],
                "type": dtype[i],
                "label": int(label[i]),
                "score": float(scores[i]),
                "hm": maps[i].numpy(),
                "gt": mask[i, 0].numpy() > 0.5,
            })

    # Dataset-level AUROCs depend on raw scores/maps, not thresholds
    y = np.array([x["label"] for x in samples])
    s = np.array([x["score"] for x in samples])
    img_auroc = float(roc_auc_score(y, s)) if len(set(y)) == 2 else None

    pix_s, pix_y = [], []
    for x in samples:
        if x["label"] == 1 and x["gt"].any():
            pix_s.append(x["hm"][::4, ::4].ravel())
            pix_y.append(x["gt"][::4, ::4].ravel())
        elif x["label"] == 0:
            pix_s.append(x["hm"][::4, ::4].ravel())
            pix_y.append(np.zeros_like(x["gt"][::4, ::4].ravel()))
    pix_auroc = None
    if pix_s:
        ps, py = np.concatenate(pix_s), np.concatenate(pix_y)
        pix_auroc = float(roc_auc_score(py, ps)) if 0 < py.sum() < len(py) else None

    return model.calib, samples, img_auroc, pix_auroc


def evaluate_thresholds(samples, img_auroc, pix_auroc, image_thr: float, pixel_thr: float):
    y = np.array([x["label"] for x in samples])
    s = np.array([x["score"] for x in samples])
    p = (s > image_thr).astype(int)

    tp = int(((p == 1) & (y == 1)).sum())
    tn = int(((p == 0) & (y == 0)).sum())
    fp = int(((p == 1) & (y == 0)).sum())
    fn = int(((p == 0) & (y == 1)).sum())

    div = lambda a_, b_: (a_ / b_) if b_ else 0.0
    acc = div(tp + tn, len(y))
    prec = div(tp, tp + fp)
    rec = div(tp, tp + fn)
    f1 = div(2 * prec * rec, prec + rec) if (prec + rec) else 0.0

    all_iou, all_dice = [], []
    for x in samples:
        if x["label"] == 1 and x["gt"].any():
            pred_mask = x["hm"] > pixel_thr
            iou, dice = iou_dice(pred_mask, x["gt"])
            all_iou.append(iou)
            all_dice.append(dice)

    return {
        "image_thr": round(float(image_thr), 4),
        "pixel_thr": round(float(pixel_thr), 4),
        "image_auroc": round(img_auroc, 4) if img_auroc is not None else None,
        "pixel_auroc": round(pix_auroc, 4) if pix_auroc is not None else None,
        "accuracy": round(acc, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "mean_iou": round(float(np.mean(all_iou)), 4) if all_iou else None,
        "mean_dice": round(float(np.mean(all_dice)), 4) if all_dice else None,
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", required=True)
    ap.add_argument("--model_dirs", nargs="+", required=True, help="one or more model run dirs")
    ap.add_argument("--image_thrs", default="", help="comma-separated image thresholds (defaults to calib)")
    ap.add_argument("--pixel_thrs", default="", help="comma-separated pixel thresholds (defaults to calib)")
    ap.add_argument("--out", default="runs/sweep_comparison")
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--sort_by", default="f1", choices=["f1", "mean_dice", "mean_iou", "accuracy", "recall", "precision"])
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    custom_it = parse_floats(args.image_thrs)
    custom_pt = parse_floats(args.pixel_thrs)

    summary_rows = []
    for mdir_str in args.model_dirs:
        mdir = Path(mdir_str)
        calib, samples, img_auroc, pix_auroc = collect_predictions(
            mdir, args.data, args.batch_size, args.workers, args.device
        )
        it_list = custom_it or [float(calib["image_thr"])]
        pt_list = custom_pt or [float(calib["pixel_thr"])]

        for it, pt in itertools.product(it_list, pt_list):
            row = {"model_dir": str(mdir)}
            row.update(evaluate_thresholds(samples, img_auroc, pix_auroc, it, pt))
            summary_rows.append(row)

    summary_rows.sort(key=lambda r: (r[args.sort_by] is not None, r[args.sort_by] or -1.0), reverse=True)

    csv_path = out / "comparison.csv"
    fieldnames = list(summary_rows[0].keys()) if summary_rows else []
    with open(csv_path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(summary_rows)
    (out / "comparison.json").write_text(json.dumps(summary_rows, indent=2))

    print(f"\nTop configurations sorted by {args.sort_by} (saved to {csv_path}):\n")
    cols = ["model_dir", "image_thr", "pixel_thr", "f1", "precision", "recall", "mean_dice", "mean_iou", "fp", "fn"]
    print(" | ".join(f"{c:>12}" for c in cols))
    print("-" * (15 * len(cols)))
    for r in summary_rows[:15]:
        print(" | ".join(f"{str(r[c]):>12}" for c in cols))


if __name__ == "__main__":
    main()
"""Evaluate on test/, write metrics + figures + report.md into <model_dir>/report."""
import argparse, csv, json, shutil
from collections import defaultdict
from pathlib import Path

import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve
from torch.utils.data import DataLoader
from tqdm import tqdm

from dfd.data import TestDataset
from dfd.model import PatchCore
from dfd.utils import denorm, iou_dice, make_report, vis_grid


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", required=True)
    ap.add_argument("--model_dir", required=True)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--per_type_vis", type=int, default=3)
    a = ap.parse_args()

    md = Path(a.model_dir); out = md / "report"; out.mkdir(exist_ok=True)
    model = PatchCore.load(md / "model.pt", a.device)
    cfg = json.loads((md / "train_config.json").read_text()); cfg["data"] = a.data
    c = model.calib
    ds = TestDataset(a.data, model.size)
    dl = DataLoader(ds, a.batch_size, num_workers=a.workers)

    rec, pix_s, pix_y, ious, vis = [], [], [], defaultdict(list), []
    seen = defaultdict(int)
    for img, mask, label, dtype, path in tqdm(dl, desc="evaluating"):
        scores, maps = model.predict(img)
        for i in range(len(scores)):
            gt, hm = mask[i, 0].numpy() > 0.5, maps[i].numpy()
            pred = hm > c["pixel_thr"]
            r = dict(path=path[i], type=dtype[i], label=int(label[i]), score=float(scores[i]),
                     pred=int(scores[i] > c["image_thr"]))
            if label[i] == 1 and gt.any():
                r["iou"], r["dice"] = iou_dice(pred, gt)
                ious[dtype[i]].append((r["iou"], r["dice"]))
                pix_s.append(hm[::4, ::4].ravel()); pix_y.append(gt[::4, ::4].ravel())
            elif label[i] == 0:
                pix_s.append(hm[::4, ::4].ravel()); pix_y.append(np.zeros_like(gt[::4, ::4].ravel()))
            rec.append(r)
            if seen[dtype[i]] < a.per_type_vis:
                seen[dtype[i]] += 1
                vis.append(dict(img=denorm(img[i]), gt=gt, heat=hm, pred=pred,
                                title=f"{dtype[i]}\nscore {scores[i]:.2f}"))

    y = np.array([r["label"] for r in rec]); s = np.array([r["score"] for r in rec]); p = np.array([r["pred"] for r in rec])
    tp, tn = int(((p == 1) & (y == 1)).sum()), int(((p == 0) & (y == 0)).sum())
    fp, fn = int(((p == 1) & (y == 0)).sum()), int(((p == 0) & (y == 1)).sum())
    div = lambda a_, b_: a_ / b_ if b_ else None
    pa = None
    if pix_s:
        ps, py = np.concatenate(pix_s), np.concatenate(pix_y)
        pa = float(roc_auc_score(py, ps)) if 0 < py.sum() < len(py) else None
    allv = [v for l in ious.values() for v in l]
    per_type = {}
    for t in sorted({r["type"] for r in rec}):
        rs = [r for r in rec if r["type"] == t]
        d = dict(n=len(rs), flag_rate=float(np.mean([r["pred"] for r in rs])))
        if ious.get(t):
            d["iou"], d["dice"] = (float(np.mean([v[k] for v in ious[t]])) for k in (0, 1))
        per_type[t] = d
    prec, rec_ = div(tp, tp + fp), div(tp, tp + fn)
    res = dict(n_good=int((y == 0).sum()), n_defect=int((y == 1).sum()),
               image_auroc=float(roc_auc_score(y, s)) if len(set(y)) == 2 else None,
               accuracy=(tp + tn) / len(y), precision=prec, recall=rec_,
               f1=div(2 * prec * rec_, prec + rec_) if prec and rec_ else None,
               pixel_auroc=pa, mean_iou=float(np.mean([v[0] for v in allv])) if allv else None,
               mean_dice=float(np.mean([v[1] for v in allv])) if allv else None,
               confusion=dict(tp=tp, tn=tn, fp=fp, fn=fn), per_type=per_type, calibration=c)
    (out / "results.json").write_text(json.dumps(res, indent=2))
    with open(out / "per_image.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["path", "type", "label", "score", "pred", "iou", "dice"], restval="")
        w.writeheader(); w.writerows(rec)

    # figures
    if res["image_auroc"] is not None:
        fpr, tpr, _ = roc_curve(y, s)
        plt.figure(figsize=(4, 4)); plt.plot(fpr, tpr); plt.plot([0, 1], [0, 1], "--", c="gray")
        plt.xlabel("FPR"); plt.ylabel("TPR"); plt.title(f"ROC (AUROC {res['image_auroc']:.3f})")
        plt.tight_layout(); plt.savefig(out / "roc_curve.png", dpi=110); plt.close()
    plt.figure(figsize=(5, 3.5))
    plt.hist(s[y == 0], 30, alpha=.6, label="good"); plt.hist(s[y == 1], 30, alpha=.6, label="defective")
    plt.axvline(c["image_thr"], c="k", ls="--", label="threshold"); plt.legend(); plt.xlabel("image anomaly score")
    plt.tight_layout(); plt.savefig(out / "score_histogram.png", dpi=110); plt.close()
    plt.figure(figsize=(3.6, 3.4)); cm = np.array([[tn, fp], [fn, tp]]); plt.imshow(cm, cmap="Blues")
    for (i, j), v in np.ndenumerate(cm): plt.text(j, i, v, ha="center", va="center", fontsize=14)
    plt.xticks([0, 1], ["pred good", "pred defect"]); plt.yticks([0, 1], ["true good", "true defect"])
    plt.tight_layout(); plt.savefig(out / "confusion_matrix.png", dpi=110); plt.close()
    vis_grid(vis, out / "samples.png")
    if (md / "augmentation_preview.png").exists():
        shutil.copy(md / "augmentation_preview.png", out)
    make_report(out, res, cfg)
    print(json.dumps({k: v for k, v in res.items() if k not in ("per_type", "calibration")}, indent=2))
    print(f"report -> {out/'report.md'}")


if __name__ == "__main__":
    main()

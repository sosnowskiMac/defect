"""Fit the model on defect-free images only."""
import argparse, json, math, random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from dfd.data import GoodDataset, eval_transform, list_images, split_train_val
from dfd.model import PatchCore, pick_device
from dfd.calibrate import calibrate


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", required=True, help="category folder containing train/good")
    ap.add_argument("--out", default="runs/exp", help="output dir")
    ap.add_argument("--backbone", default="wide_resnet50_2", help="wide_resnet50_2 | resnet50 | resnet18")
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--coreset_ratio", type=float, default=0.2)
    ap.add_argument("--max_patches", type=int, default=400_000)
    ap.add_argument("--val_frac", type=float, default=0.1, help="good images held out for threshold calibration")
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--no_pretrained", action="store_true", help="random weights (offline smoke tests only!)")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    paths = list_images(Path(a.data) / "train" / "good")
    assert paths, f"no images in {a.data}/train/good"
    train_p, val_p = split_train_val(paths, a.val_frac, a.seed)
    print(f"{len(paths)} good images -> {len(train_p)} train / {len(val_p)} calibration | device {pick_device(a.device)}")

    model = PatchCore(a.backbone, a.size, a.device, pretrained=not a.no_pretrained)

    passes = [eval_transform(a.size)]
    total = math.ceil(len(train_p) / a.batch_size) * len(passes)

    def batches():
        for tf in passes:
            yield from DataLoader(GoodDataset(train_p, tf), a.batch_size, num_workers=a.workers)

    model.fit(tqdm(batches(), total=total, desc="features"), a.coreset_ratio, a.max_patches, a.seed)
    model.calib = calibrate(model, val_p)
    model.save(out / "model.pt")
    cfg = {**vars(a), "n_train": len(train_p), "n_val": len(val_p), "bank_size": int(model.bank.shape[0])}
    (out / "train_config.json").write_text(json.dumps(cfg, indent=2))
    print(f"saved -> {out/'model.pt'}")


if __name__ == "__main__":
    main()

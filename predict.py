"""Classify new image(s) and save defect masks / overlays / heatmaps."""
import argparse, csv
from pathlib import Path

import matplotlib; matplotlib.use("Agg")
import matplotlib.cm as cm
import numpy as np
from PIL import Image

from dfd.data import list_images, to_tensor_norm
from dfd.model import PatchCore
from dfd.utils import overlay


def next_out_dir(base: Path) -> Path:
    if not base.exists():
        return base
    i = 1
    while True:
        cand = base.parent / f"{base.name}_{i:02d}"
        if not cand.exists():
            return cand
        i += 1


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("input", help="image file or folder")
    ap.add_argument("--model", required=True, help="path to model.pt")
    ap.add_argument("--out", default="predictions")
    ap.add_argument("--image_thr", type=float); ap.add_argument("--pixel_thr", type=float)
    ap.add_argument("--device", default="auto")
    a = ap.parse_args()

    model = PatchCore.load(a.model, a.device)
    it = a.image_thr or model.calib["image_thr"]; pt = a.pixel_thr or model.calib["pixel_thr"]
    inp = Path(a.input); files = [inp] if inp.is_file() else list_images(inp)
    out = next_out_dir(Path(a.out)); out.mkdir(parents=True, exist_ok=True)
    rows = []
    for f in files:
        rel = f.parent.relative_to(inp) if inp.is_dir() else Path(".")
        sub_out = out / rel
        sub_out.mkdir(parents=True, exist_ok=True)
        im = Image.open(f).convert("RGB"); W, H = im.size
        small = im.resize((model.size, model.size), Image.BILINEAR)
        s, m = model.predict(to_tensor_norm(small)[None])
        s, m = float(s[0]), m[0].numpy()
        mask = m > pt
        verdict =    "defective" if s > it else "good"
        if verdict == "good":
            mask[:] = False
        Image.fromarray((mask * 255).astype(np.uint8)).resize((W, H), Image.NEAREST).save(sub_out / f"{f.stem}_mask.png")
        sm = np.array(small).astype(np.float32) / 255
        Image.fromarray((overlay(sm, mask) * 255).astype(np.uint8)).save(sub_out / f"{f.stem}_overlay.png")
        heat = cm.jet(np.clip(m / (2 * it), 0, 1))[..., :3]
        Image.fromarray((heat * 255).astype(np.uint8)).save(sub_out / f"{f.stem}_heatmap.png")
        rows.append((f.name, verdict, round(s, 4), round(float(mask.mean()) * 100, 2)))
        print(f"{f.name}: {verdict} (score {s:.3f}, thr {it:.3f}, defect area {rows[-1][3]}%)")
    with open(sub_out / "predictions.csv", "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["file", "verdict", "score", "defect_area_pct"]); w.writerows(rows)


if __name__ == "__main__":
    main()

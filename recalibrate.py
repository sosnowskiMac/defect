import argparse
from pathlib import Path

from dfd.model import PatchCore


def main():
    ap = argparse.ArgumentParser(description="Recalibrate thresholds on good images only.")
    ap.add_argument("--model", required=True, help="path to existing model.pt")
    ap.add_argument("--sigma", type=float, default=4.0, help="std multiplier above good mean")
    a = ap.parse_args()

    model = PatchCore.load(a.model)
    thr = model.calib["val_good_mean"] + a.sigma * model.calib["val_good_std"]
    model.calib["mode"] = f"good_{a.sigma:g}sigma"
    model.calib["good_thr"] = thr
    model.calib["image_thr"] = thr
    model.calib["pixel_thr"] = thr
    model.save(a.model)
    print(f"updated calibration in {a.model}")


if __name__ == "__main__":
    main()
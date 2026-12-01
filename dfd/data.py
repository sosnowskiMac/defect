"""Datasets, augmentation pipelines and CutPaste synthetic defects."""
from __future__ import annotations
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
import torchvision.transforms as T

IMG_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
FILL = tuple(int(m * 255) for m in MEAN)


def list_images(folder) -> list[Path]:
    return sorted(p for p in Path(folder).rglob("*") if p.suffix.lower() in IMG_EXT)


def to_tensor_norm(img: Image.Image) -> torch.Tensor:
    return T.Normalize(MEAN, STD)(T.ToTensor()(img))


def eval_transform(size: int):
    return T.Compose([T.Resize((size, size)), T.ToTensor(), T.Normalize(MEAN, STD)])


def split_train_val(paths, frac=0.1, seed=0):
    paths = list(paths)
    rng = random.Random(seed)
    rng.shuffle(paths)
    n_val = max(3, int(len(paths) * frac))
    return paths[n_val:], paths[:n_val]


class GoodDataset(Dataset):
    def __init__(self, paths, transform):
        self.paths, self.tf = list(paths), transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        return self.tf(Image.open(self.paths[i]).convert("RGB"))


class TestDataset(Dataset):
    def __init__(self, root, size):
        root = Path(root)
        self.size, self.tf = size, eval_transform(size)
        self.items = []
        for d in sorted((root / "test").iterdir()):
            if not d.is_dir():
                continue
            for p in list_images(d):
                m = None
                if d.name != "good":
                    cands = list((root / "ground_truth" / d.name).glob(f"{p.stem}_mask.*"))
                    m = cands[0] if cands else None
                self.items.append((p, m, 0 if d.name == "good" else 1, d.name))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        p, m, label, dtype = self.items[i]
        img = self.tf(Image.open(p).convert("RGB"))
        if m is not None:
            mk = Image.open(m).convert("L").resize((self.size, self.size), Image.NEAREST)
            mask = torch.from_numpy((np.array(mk) > 127).astype(np.float32))[None]
        else:
            mask = torch.zeros(1, self.size, self.size)
        return img, mask, label, dtype, str(p)
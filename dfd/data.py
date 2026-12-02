"""Datasets and input augmentation pipelines."""
from __future__ import annotations
import math
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
import torchvision.transforms as T
from torchvision.transforms import InterpolationMode

IMG_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
FILL = tuple(int(m * 255) for m in MEAN)

AUG_LEVELS = (
    "none",
    "flips",
    "d4",
    "crop_scale",
    "rot_small",
    "rot_naive_fill",
    "rot_reflect",
    "rot_360",
    "affine",
    "photo_mild",
    "color_heavy",
    "blur_noise",
    "light",
    "medium",
    "rot_sym",
)


class AddGaussianNoise:
    def __init__(self, std: float = 0.015):
        self.std = std

    def __call__(self, t: torch.Tensor) -> torch.Tensor:
        return (t + torch.randn_like(t) * self.std).clamp(0.0, 1.0)


class Rot90Transform:
    """Exact lattice 90-degree multiple rotation (zero resampling artifacts)."""
    def __init__(self, k: int | None = None, hflip: bool = False):
        self.k = k
        self.hflip = hflip

    def __call__(self, t: torch.Tensor) -> torch.Tensor:
        k = random.choice((1, 2, 3)) if self.k is None else self.k
        out = torch.rot90(t, k=k, dims=(1, 2))
        if self.hflip:
            out = torch.flip(out, dims=(2,))
        return out


def list_images(folder) -> list[Path]:
    return sorted(p for p in Path(folder).rglob("*") if p.suffix.lower() in IMG_EXT)


def to_tensor_norm(img: Image.Image) -> torch.Tensor:
    return T.Normalize(MEAN, STD)(T.ToTensor()(img))


def eval_transform(size: int):
    return T.Compose([T.Resize((size, size)), T.ToTensor(), T.Normalize(MEAN, STD)])


def _reflect_geom(size: int, geom_op):
    """Apply geometric PIL transform after reflect-padding so corners have no synthetic border fill."""
    pad = max(8, math.ceil(size * 0.28))
    return [
        T.Resize((size, size)),
        T.Pad(pad, padding_mode="reflect"),
        geom_op,
        T.CenterCrop(size),
    ]


def aug_transform(size: int, level: str = "light", no_flip: bool = False):
    """Build a single stochastic/deterministic training augmentation pipeline."""
    if level == "none":
        return eval_transform(size)

    bilin = InterpolationMode.BILINEAR
    flips = [] if no_flip else [T.RandomHorizontalFlip(), T.RandomVerticalFlip()]

    if level == "flips":
        ops = [T.Resize((size, size)), *flips]
    elif level == "d4":
        return T.Compose([
            T.Resize((size, size)),
            *flips,
            T.ToTensor(),
            Rot90Transform(k=None),
            T.Normalize(MEAN, STD),
        ])
    elif level == "crop_scale":
        ops = [
            T.RandomResizedCrop((size, size), scale=(0.92, 1.0), ratio=(0.98, 1.02), interpolation=bilin),
            *([] if no_flip else [T.RandomHorizontalFlip()]),
        ]
    elif level == "rot_small":
        ops = [*_reflect_geom(size, T.RandomRotation(10, interpolation=bilin))]
    elif level == "rot_naive_fill":
        ops = [T.Resize((size, size)), T.RandomRotation(15, interpolation=bilin, fill=FILL)]
    elif level == "rot_reflect":
        ops = [*_reflect_geom(size, T.RandomRotation(15, interpolation=bilin))]
    elif level == "rot_360":
        ops = [*_reflect_geom(size, T.RandomRotation(180, interpolation=bilin)), *flips]
    elif level == "affine":
        ops = [*_reflect_geom(size, T.RandomAffine(degrees=5, translate=(0.04, 0.04), scale=(0.96, 1.04), interpolation=bilin))]
    elif level == "photo_mild":
        ops = [T.Resize((size, size)), T.ColorJitter(brightness=0.10, contrast=0.10)]
    elif level == "color_heavy":
        ops = [T.Resize((size, size)), T.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.25, hue=0.08)]
    elif level == "blur_noise":
        return T.Compose([
            T.Resize((size, size)),
            T.GaussianBlur(kernel_size=3, sigma=(0.1, 0.8)),
            T.ToTensor(),
            AddGaussianNoise(0.015),
            T.Normalize(MEAN, STD),
        ])
    elif level == "light":
        ops = [
            *_reflect_geom(size, T.RandomAffine(degrees=3, translate=(0.02, 0.02), scale=(0.98, 1.02), interpolation=bilin)),
            *flips,
            T.ColorJitter(brightness=0.08, contrast=0.08),
        ]
    elif level == "medium":
        ops = [
            *_reflect_geom(size, T.RandomAffine(degrees=10, translate=(0.04, 0.04), scale=(0.95, 1.05), interpolation=bilin)),
            *flips,
            T.ColorJitter(brightness=0.10, contrast=0.10),
        ]
    elif level == "rot_sym":
        ops = [
            *_reflect_geom(size, T.RandomRotation(180, interpolation=bilin)),
            *flips,
            T.ColorJitter(brightness=0.08, contrast=0.08),
        ]
    else:
        raise ValueError(f"Unknown augmentation level: {level!r} (choices: {AUG_LEVELS})")

    return T.Compose([*ops, T.ToTensor(), T.Normalize(MEAN, STD)])


def build_passes(size: int, aug: str = "none", aug_copies: int = 2, no_flip: bool = False) -> list:
    """Return list of transforms: [base_eval_tf, *augmented_tfs]."""
    base = eval_transform(size)
    if aug == "none" or aug_copies <= 0:
        return [base]
    if aug == "flips" and not no_flip:
        det = [
            T.Compose([T.Resize((size, size)), T.RandomHorizontalFlip(p=1.0), T.ToTensor(), T.Normalize(MEAN, STD)]),
            T.Compose([T.Resize((size, size)), T.RandomVerticalFlip(p=1.0), T.ToTensor(), T.Normalize(MEAN, STD)]),
            T.Compose([T.Resize((size, size)), T.RandomHorizontalFlip(p=1.0), T.RandomVerticalFlip(p=1.0),
                       T.ToTensor(), T.Normalize(MEAN, STD)]),
        ]
        return [base, *det[:aug_copies]]
    if aug == "d4":
        det = [
            T.Compose([T.Resize((size, size)), T.ToTensor(), Rot90Transform(k=1), T.Normalize(MEAN, STD)]),
            T.Compose([T.Resize((size, size)), T.ToTensor(), Rot90Transform(k=2), T.Normalize(MEAN, STD)]),
            T.Compose([T.Resize((size, size)), T.ToTensor(), Rot90Transform(k=3), T.Normalize(MEAN, STD)]),
        ]
        if not no_flip:
            det += [
                T.Compose([T.Resize((size, size)), T.ToTensor(), Rot90Transform(k=0, hflip=True), T.Normalize(MEAN, STD)]),
                T.Compose([T.Resize((size, size)), T.ToTensor(), Rot90Transform(k=1, hflip=True), T.Normalize(MEAN, STD)]),
            ]
        return [base, *det[:aug_copies]]
    return [base, *[aug_transform(size, aug, no_flip=no_flip) for _ in range(aug_copies)]]


def save_aug_preview(paths, passes: list, out_path: Path, n_imgs: int = 3):
    """Save a visual grid comparing original vs augmented training views."""
    if len(passes) <= 1 or not paths:
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    sample_paths = list(paths[:n_imgs])
    cols = min(len(passes), 5)
    m = torch.tensor(MEAN).view(3, 1, 1)
    s = torch.tensor(STD).view(3, 1, 1)
    fig, ax = plt.subplots(len(sample_paths), cols, figsize=(2.4 * cols, 2.4 * len(sample_paths)), squeeze=False)
    for i, p in enumerate(sample_paths):
        im = Image.open(p).convert("RGB")
        for j in range(cols):
            t = passes[j](im)
            vis = (t * s + m).clamp(0, 1).permute(1, 2, 0).numpy()
            ax[i, j].imshow(vis)
            ax[i, j].set_xticks([])
            ax[i, j].set_yticks([])
            if i == 0:
                ax[i, j].set_title("original" if j == 0 else f"aug pass {j}", fontsize=9)
    fig.tight_layout()
    fig.savefig(out_path, dpi=110)
    plt.close(fig)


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

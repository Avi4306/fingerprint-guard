from __future__ import annotations

import math
import random
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}


def collect_image_paths(root: Path) -> list[Path]:
    paths = sorted(p for p in Path(root).rglob("*") if p.suffix.lower() in IMAGE_EXTENSIONS)
    if not paths:
        raise FileNotFoundError(f"No images found under {root}")
    return paths


def split_train_val(paths: Sequence[Path], val_fraction: float = 0.1) -> tuple[list[Path], list[Path]]:
    """Deterministic split by sorted order. Validation images never overlap with training images."""
    if len(paths) < 2:
        raise ValueError("Need at least two images: one for training and one for validation")
    n_val = max(1, int(len(paths) * val_fraction))
    return list(paths[:-n_val]), list(paths[-n_val:])


class ImageFolderDataset(Dataset):
    """Random crops with flips for training, centered crops for validation. Output is (3, H, W) in [0, 1]."""

    def __init__(self, paths: Sequence[Path], crop_size: int, train: bool) -> None:
        self.paths = list(paths)
        self.crop_size = crop_size
        self.train = train

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int) -> torch.Tensor:
        c = self.crop_size
        with Image.open(self.paths[index]) as img:
            img = img.convert("RGB")
        w, h = img.size
        if min(w, h) < c:
            scale = c / min(w, h)
            img = img.resize((math.ceil(w * scale), math.ceil(h * scale)), Image.Resampling.BICUBIC)
            w, h = img.size

        arr = np.asarray(img, dtype=np.float32) / 255.0
        if self.train:
            top = random.randint(0, h - c)
            left = random.randint(0, w - c)
        else:
            top, left = (h - c) // 2, (w - c) // 2
        arr = arr[top : top + c, left : left + c]
        if self.train and random.random() < 0.5:
            arr = arr[:, ::-1]
        return torch.from_numpy(np.ascontiguousarray(arr.transpose(2, 0, 1)))


class SyntheticTextureDataset(Dataset):
    """
    Generated smooth textures with noise. Used for smoke tests and for trying the
    pipeline without a dataset. Not a substitute for real training images.
    """

    def __init__(self, count: int, size: int, seed: int) -> None:
        rng = np.random.default_rng(seed)
        self.images: list[torch.Tensor] = []
        for _ in range(count):
            grid = rng.random((4, 4, 3))
            base = Image.fromarray((grid * 255).astype(np.uint8)).resize(
                (size, size), Image.Resampling.BICUBIC
            )
            arr = np.asarray(base, dtype=np.float32) / 255.0
            arr = np.clip(arr + rng.normal(0.0, 0.03, arr.shape), 0.0, 1.0).astype(np.float32)
            self.images.append(torch.from_numpy(arr.transpose(2, 0, 1).copy()))

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, index: int) -> torch.Tensor:
        return self.images[index]

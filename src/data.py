"""
src/data.py
===========
TrashNet access (no torch dependency): sample listing, deterministic
train/val/test split, and loading of the held-out test images used by the
belt simulator.

Expected layout (extract TrashNet "dataset-resized" here):
    data/trashnet/cardboard/*.jpg
    data/trashnet/glass/*.jpg
    data/trashnet/metal/*.jpg
    data/trashnet/paper/*.jpg
    data/trashnet/plastic/*.jpg
    data/trashnet/trash/*.jpg
"""
from __future__ import annotations

import os

import cv2
import numpy as np

from .config import CLASSES, DATA_ROOT, ROI_H, ROI_W, SEED

_EXTS = ('.jpg', '.jpeg', '.png')


def list_samples(root: str = DATA_ROOT) -> tuple[list[str], list[int]]:
    """Return (paths, labels) for every image, ordered by class then file name."""
    if not os.path.isdir(root):
        raise FileNotFoundError(
            f'{root} not found. Download TrashNet (garythung/trashnet, '
            f'dataset-resized.zip) and extract the six class folders into it.'
        )
    paths: list[str] = []
    labels: list[int] = []
    for ci, cname in enumerate(CLASSES):
        d = os.path.join(root, cname)
        if not os.path.isdir(d):
            raise FileNotFoundError(f'missing class folder: {d}')
        for fn in sorted(os.listdir(d)):
            if fn.lower().endswith(_EXTS):
                paths.append(os.path.join(d, fn))
                labels.append(ci)
    return paths, labels


def split_indices(n: int, seed: int = SEED) -> tuple[list[int], list[int], list[int]]:
    """Deterministic 70/15/15 split. The test part is never used for training."""
    perm = np.random.default_rng(seed).permutation(n).tolist()
    a, b = int(0.70 * n), int(0.85 * n)
    return perm[:a], perm[a:b], perm[b:]


def load_test_items(root: str = DATA_ROOT, seed: int = SEED) -> tuple[list[np.ndarray], list[int]]:
    """Load held-out test images as BGR uint8 arrays of size (ROI_H, ROI_W)."""
    paths, labels = list_samples(root)
    _, _, test_idx = split_indices(len(paths), seed)
    imgs: list[np.ndarray] = []
    labs: list[int] = []
    for i in test_idx:
        im = cv2.imread(paths[i], cv2.IMREAD_COLOR)
        if im is None:
            continue
        imgs.append(cv2.resize(im, (ROI_W, ROI_H), interpolation=cv2.INTER_AREA))
        labs.append(labels[i])
    return imgs, labs

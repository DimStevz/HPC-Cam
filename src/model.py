"""
src/model.py
============
Classifier builders. Heads are sized for the six TrashNet classes.
"""
from __future__ import annotations

import os

import torch
from torchvision import models

from .config import CKPT_DIR, NUM_CLASSES, SEED


def ckpt_path(arch: str) -> str:
    """Default checkpoint location for an architecture."""
    return os.path.join(CKPT_DIR, f'{arch}.pt')


def build_model(arch: str, ckpt: str | None = None, seed: int = SEED) -> torch.nn.Module:
    """
    Build an ImageNet-pretrained classifier with a NUM_CLASSES head.

    If *ckpt* is given its state_dict is loaded (fine-tuned weights).
    Without a checkpoint the head is random and predictions are meaningless.
    """
    torch.manual_seed(seed)
    if arch == 'resnet50':
        m = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
        m.fc = torch.nn.Linear(m.fc.in_features, NUM_CLASSES)
    elif arch == 'mobilenet_v3_large':
        m = models.mobilenet_v3_large(weights=models.MobileNet_V3_Large_Weights.IMAGENET1K_V2)
        m.classifier[3] = torch.nn.Linear(m.classifier[3].in_features, NUM_CLASSES)
    else:
        raise ValueError(f'unsupported arch {arch!r}')
    if ckpt:
        m.load_state_dict(torch.load(ckpt, map_location='cpu'))
    return m.eval()

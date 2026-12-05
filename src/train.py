"""
src/train.py
============
Fine-tune an ImageNet-pretrained classifier on TrashNet so that the
benchmark measures a model that actually works (accuracy is meaningful).

Usage (from project root):
    python -m src.train                          # ResNet-50
    python -m src.train --arch mobilenet_v3_large

Writes checkpoints/<arch>.pt (best validation epoch) and
results/train_<arch>.json (validation + test accuracy, per-class accuracy).
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from .config import (CKPT_DIR, CLASSES, DATA_ROOT, IMAGE_SIZE, IMAGENET_MEAN, IMAGENET_STD,
                     NUM_CLASSES, PHYSICAL_CORES, RESULTS_DIR, SEED)
from .data import list_samples, split_indices
from .model import build_model, ckpt_path


class TrashDataset(Dataset):
    def __init__(self, paths: list[str], labels: list[int], tf) -> None:
        self.paths, self.labels, self.tf = paths, labels, tf

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i: int):
        return self.tf(Image.open(self.paths[i]).convert('RGB')), self.labels[i]


def make_loaders(root: str, bs: int, workers: int):
    paths, labels = list_samples(root)
    tr, va, te = split_indices(len(paths), SEED)
    norm = transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)
    train_tf = transforms.Compose([
        transforms.RandomResizedCrop(IMAGE_SIZE, scale=(0.6, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(0.2, 0.2, 0.2),
        transforms.ToTensor(), norm])
    eval_tf = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)), transforms.ToTensor(), norm])

    def ds(idx, tf):
        return TrashDataset([paths[i] for i in idx], [labels[i] for i in idx], tf)

    kw = dict(num_workers=workers, persistent_workers=workers > 0, pin_memory=True)
    return (DataLoader(ds(tr, train_tf), bs, shuffle=True, drop_last=True, **kw),
            DataLoader(ds(va, eval_tf), bs, **kw),
            DataLoader(ds(te, eval_tf), bs, **kw))


@torch.inference_mode()
def evaluate(model, loader, device) -> tuple[float, np.ndarray]:
    model.eval()
    preds, labs = [], []
    for x, y in loader:
        preds.append(model(x.to(device)).argmax(1).cpu())
        labs.append(y)
    p, l = torch.cat(preds).numpy(), torch.cat(labs).numpy()
    per_class = np.array([(p[l == c] == c).mean() if (l == c).any() else np.nan for c in range(NUM_CLASSES)])
    return float((p == l).mean()), per_class


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--arch', default='resnet50', choices=['resnet50', 'mobilenet_v3_large'])
    ap.add_argument('--epochs', type=int, default=10)
    ap.add_argument('--bs', type=int, default=32)
    ap.add_argument('--lr', type=float, default=1e-4, help='backbone lr; head uses 10x')
    ap.add_argument('--data-root', default=DATA_ROOT)
    a = ap.parse_args()

    device = 'cuda'
    assert torch.cuda.is_available(), 'CUDA is not available'
    train_l, val_l, test_l = make_loaders(a.data_root, a.bs, min(8, PHYSICAL_CORES))

    model = build_model(a.arch).to(device)
    head = list(model.fc.parameters()) if a.arch == 'resnet50' else list(model.classifier[3].parameters())
    head_ids = {id(p) for p in head}
    body = [p for p in model.parameters() if id(p) not in head_ids]
    opt = torch.optim.AdamW([{'params': body, 'lr': a.lr}, {'params': head, 'lr': a.lr * 10}], weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs * len(train_l))
    scaler = torch.amp.GradScaler('cuda')
    loss_fn = torch.nn.CrossEntropyLoss(label_smoothing=0.1)

    os.makedirs(CKPT_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)
    best = -1.0
    for ep in range(a.epochs):
        model.train()
        tot = 0.0
        for x, y in train_l:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast('cuda', torch.float16):
                loss = loss_fn(model(x), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot += loss.item()
        va, _ = evaluate(model, val_l, device)
        print(f'epoch {ep + 1}/{a.epochs}  loss {tot / len(train_l):.3f}  val acc {va:.4f}')
        if va > best:
            best = va
            torch.save(model.state_dict(), ckpt_path(a.arch))

    model.load_state_dict(torch.load(ckpt_path(a.arch), map_location=device))
    te, per_class = evaluate(model, test_l, device)
    print(f'best val {best:.4f}  test {te:.4f}')
    with open(os.path.join(RESULTS_DIR, f'train_{a.arch}.json'), 'w') as f:
        json.dump({'arch': a.arch, 'epochs': a.epochs, 'val_acc': best, 'test_acc': te,
                   'per_class_acc': dict(zip(CLASSES, [None if np.isnan(v) else float(v) for v in per_class]))},
                  f, indent=2)


if __name__ == '__main__':
    main()

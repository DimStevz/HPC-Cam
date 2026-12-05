"""
src/pipeline.py
===============
Inference engines for the optimisation ladder.

BaselineEngine   (O0): per frame, crop each lane ROI, PIL + torchvision
                       preprocessing on the CPU, FP32 forward, blocking readback.
OptimizedEngine  (O1+): crop ROIs into a pinned uint8 buffer, upload uint8,
                       resize/normalise on the GPU, optional FP16 +
                       channels_last, async submit with CUDA event so the
                       runtime can overlap CPU work with GPU work.

Both return a handle whose result() is an ndarray (n_frames, n_lanes, 2)
holding [predicted class, confidence] per lane.

submit(frames, prof) accepts an optional dict. When given, the engine
inserts CUDA synchronisation points and accumulates per-stage wall time
(seconds) under: cpu_prep, h2d, gpu_preproc, forward, d2h_post.
Profiling mode serialises the pipeline and is for bottleneck analysis only.
"""
from __future__ import annotations

import os
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

from .config import (FRAME_H, FRAME_W, IMAGE_SIZE, IMAGENET_MEAN, IMAGENET_STD, EngineCfg)
from .model import build_model, ckpt_path

torch.backends.cudnn.benchmark = True
_now = time.perf_counter


def _add(prof: dict | None, key: str, dt: float) -> None:
    if prof is not None:
        prof[key] = prof.get(key, 0.0) + dt


class DoneHandle:
    """Result already available on the host."""

    def __init__(self, res: np.ndarray) -> None:
        self._r = res

    def ready(self) -> bool:
        return True

    def result(self) -> np.ndarray:
        return self._r


class GpuHandle:
    """Result in a pinned host buffer, valid once the CUDA event completes."""

    def __init__(self, pinned: torch.Tensor, n_rows: int, event, n_frames: int, n_lanes: int) -> None:
        self.p, self.n, self.ev, self.nf, self.nl = pinned, n_rows, event, n_frames, n_lanes

    def ready(self) -> bool:
        return self.ev.query()

    def result(self) -> np.ndarray:
        self.ev.synchronize()
        return self.p[:self.n].numpy().copy().reshape(self.nf, self.nl, 2)


# --------------------------------------------------------------------------- #
class BaselineEngine:
    """O0: CPU preprocessing, FP32, one frame per forward pass, synchronous."""

    def __init__(self, cfg: EngineCfg, model: torch.nn.Module, rois: list, device: str) -> None:
        self.cfg, self.model, self.rois, self.dev = cfg, model, rois, device
        self.tf = transforms.Compose([
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ])

    @torch.inference_mode()
    def submit(self, frames: list[np.ndarray], prof: dict | None = None) -> DoneHandle:
        sync = torch.cuda.synchronize if prof is not None else (lambda: None)
        t0 = _now()
        tensors = []
        for f in frames:
            for (x, y, w, h) in self.rois:
                rgb = cv2.cvtColor(f[y:y + h, x:x + w], cv2.COLOR_BGR2RGB)
                tensors.append(self.tf(Image.fromarray(rgb)))
        xb = torch.stack(tensors)
        t1 = _now()
        xb = xb.to(self.dev)
        sync()
        t2 = _now()
        out = self.model(xb)
        sync()
        t3 = _now()
        conf, pred = out.softmax(1).max(1)
        res = torch.stack([pred.float(), conf], 1).cpu().numpy()      # blocking readback
        t4 = _now()
        _add(prof, 'cpu_prep', t1 - t0)
        _add(prof, 'h2d', t2 - t1)
        _add(prof, 'forward', t3 - t2)
        _add(prof, 'd2h_post', t4 - t3)
        return DoneHandle(res.reshape(len(frames), len(self.rois), 2))


class OptimizedEngine:
    """O1+: GPU preprocessing, optional FP16/channels_last, async submit."""

    def __init__(self, cfg: EngineCfg, model: torch.nn.Module, rois: list, device: str) -> None:
        self.cfg, self.model, self.rois, self.dev = cfg, model, rois, device
        self.fp16 = cfg.precision == 'fp16'
        self.dtype = torch.float16 if self.fp16 else torch.float32
        w, h = rois[0][2], rois[0][3]
        max_rows = cfg.max_batch_frames * len(rois)
        # double-buffered pinned staging: batch k+1 is filled while batch k may still be in flight
        self.pin_in = [torch.empty((max_rows, h, w, 3), dtype=torch.uint8).pin_memory() for _ in range(2)]
        self.pin_out = [torch.empty((max_rows, 2), dtype=torch.float32).pin_memory() for _ in range(2)]
        self.slot = 0
        self.mean = (torch.tensor(IMAGENET_MEAN, device=device) * 255).view(1, 3, 1, 1)
        self.std = (torch.tensor(IMAGENET_STD, device=device) * 255).view(1, 3, 1, 1)

    @torch.inference_mode()
    def submit(self, frames: list[np.ndarray], prof: dict | None = None) -> GpuHandle:
        sync = torch.cuda.synchronize if prof is not None else (lambda: None)
        n = len(frames) * len(self.rois)
        slot = self.slot
        self.slot ^= 1

        t0 = _now()
        buf = self.pin_in[slot].numpy()                 # shares memory with the pinned tensor
        i = 0
        for f in frames:
            for (x, y, w, h) in self.rois:
                buf[i] = f[y:y + h, x:x + w]
                i += 1
        t1 = _now()

        xb = self.pin_in[slot][:n].to(self.dev, non_blocking=True)
        sync()
        t2 = _now()

        xb = xb.permute(0, 3, 1, 2).flip(1).float()     # NHWC uint8 BGR -> NCHW float RGB
        xb = F.interpolate(xb, size=(IMAGE_SIZE, IMAGE_SIZE), mode='bilinear',
                           antialias=True, align_corners=False)
        xb = (xb - self.mean) / self.std
        xb = xb.to(self.dtype)
        if self.fp16:
            xb = xb.contiguous(memory_format=torch.channels_last)
        sync()
        t3 = _now()

        out = self.model(xb)
        sync()
        t4 = _now()

        conf, pred = out.float().softmax(1).max(1)
        po = self.pin_out[slot]
        po[:n].copy_(torch.stack([pred.float(), conf], 1), non_blocking=True)
        ev = torch.cuda.Event()
        ev.record()
        t5 = _now()

        _add(prof, 'cpu_prep', t1 - t0)
        _add(prof, 'h2d', t2 - t1)
        _add(prof, 'gpu_preproc', t3 - t2)
        _add(prof, 'forward', t4 - t3)
        _add(prof, 'd2h_post', t5 - t4)        # launch cost; profile wrapper adds the wait
        return GpuHandle(po, n, ev, len(frames), len(self.rois))


# --------------------------------------------------------------------------- #
def build_engine(cfg: EngineCfg, rois: list, device: str = 'cuda'):
    """Build model + engine for *cfg* and warm it up for every batch size it can see."""
    assert torch.cuda.is_available(), 'CUDA is not available'
    ck = ckpt_path(cfg.arch)
    if not os.path.exists(ck):
        print(f'[warn] {ck} not found: head is random, accuracy numbers are meaningless. Run src.train first.')
        ck = None
    model = build_model(cfg.arch, ck).to(device)
    if cfg.precision == 'fp16':
        model = model.half().to(memory_format=torch.channels_last)
    model.eval()
    eng = BaselineEngine(cfg, model, rois, device) if cfg.preproc == 'cpu' \
        else OptimizedEngine(cfg, model, rois, device)

    # Cover every ROI. A laptop camera can be wider than the 1280x720 belt frame.
    need_h = max(FRAME_H, max(y + h for (_, y, _, h) in rois))
    need_w = max(FRAME_W, max(x + w for (x, _, w, _) in rois))
    dummy = np.random.default_rng(0).integers(0, 255, (need_h, need_w, 3), dtype=np.uint8)
    for nf in range(1, cfg.max_batch_frames + 1):
        for _ in range(5):
            eng.submit([dummy] * nf).result()
    torch.cuda.synchronize()
    return eng


def free_engine(eng) -> None:
    """Release GPU memory held by an engine."""
    del eng
    torch.cuda.empty_cache()

"""
src/sim_belt.py
===============
Conveyor-belt simulator. Pre-renders a loop of camera frames in RAM so that
rendering cost never enters the measured pipeline.

Each of LANES lanes carries held-out TrashNet items moving down the frame.
A fixed inspection zone (ROI) per lane is what the classifier sees. Ground
truth is exposed per frame: gt[t, lane] is the item's class while the item
is aligned with the zone (simulated photo-eye trigger), else -1.
"""
from __future__ import annotations

import numpy as np

from .config import (ALIGN_TOL_PX, BELT_SPEED_PX, FRAME_H, FRAME_W, LANES, ROI_H,
                     ROI_W, SEED, ZONE_Y, default_rois)


class SimBelt:
    """Pre-rendered belt video with per-frame ground truth."""

    def __init__(self, images: list[np.ndarray], labels: list[int],
                 n_frames: int = 240, speed: int = BELT_SPEED_PX, seed: int = SEED) -> None:
        rng = np.random.default_rng(seed)
        self.rois = default_rois()
        self.n_frames = n_frames
        self.frames = np.empty((n_frames, FRAME_H, FRAME_W, 3), np.uint8)
        self.gt = np.full((n_frames, LANES), -1, np.int64)

        spacing = 2 * ROI_H                          # one item per 480 px of belt
        n_items = (speed * n_frames) // spacing + 3
        start = rng.integers(0, spacing, LANES)
        pick = rng.integers(0, len(images), (LANES, n_items))
        base = self._background()

        for t in range(n_frames):
            f = np.roll(base, (speed * t) % FRAME_H, axis=0)
            for lane in range(LANES):
                x0 = lane * ROI_W
                for k in range(n_items):
                    y = int(start[lane]) + speed * t - k * spacing   # top edge of item k
                    if y <= -ROI_H or y >= FRAME_H:
                        continue
                    y0, y1 = max(y, 0), min(y + ROI_H, FRAME_H)
                    j = int(pick[lane, k])
                    f[y0:y1, x0:x0 + ROI_W] = images[j][y0 - y:y1 - y]
                    if abs(y - ZONE_Y) <= ALIGN_TOL_PX:
                        self.gt[t, lane] = labels[j]
            self.frames[t] = f

    @staticmethod
    def _background() -> np.ndarray:
        """Dark belt with scrolling cleats and lane dividers."""
        bg = np.full((FRAME_H, FRAME_W, 3), 55, np.uint8)
        rows = (np.arange(FRAME_H) % 40) < 4
        bg[rows] = 78
        for lane in range(1, LANES):
            bg[:, lane * ROI_W - 2:lane * ROI_W + 2] = 25
        return bg


def build_sim(n_frames: int = 240, root: str | None = None) -> SimBelt:
    """Load the TrashNet test split and render the belt loop."""
    from .data import load_test_items
    from .config import DATA_ROOT
    imgs, labs = load_test_items(root or DATA_ROOT)
    return SimBelt(imgs, labs, n_frames=n_frames)

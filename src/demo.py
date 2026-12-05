"""
src/demo.py
===========
Live OpenCV demo of the sorting station. One engine runs at a time on the
same paced stream; switch engines live to see the effect of the optimisations
under identical load.

Keys:  1..N switch engine   r reset stats   s save screenshot   q / Esc quit

Usage (from project root):
    python -m src.demo                                   # sim belt, O0 vs O4
    python -m src.demo --configs O0 O2 O4 --fps 120
    python -m src.demo --source webcam:0                 # hold an item in the box
    python -m src.demo --source webcam:1 --no-mirror     # second camera, overhead view
"""
from __future__ import annotations

import argparse
import time
from collections import deque

import cv2
import numpy as np

from .config import CLASSES, DEFAULT_BUDGET_MS, DEFAULT_FPS, LANES, ROI_H, ROI_W, get_cfg
from .pipeline import build_engine
from .sim_belt import build_sim
from .stream import Runtime, SimProvider, WebcamProvider
from .sysmon import Monitor

FONT = cv2.FONT_HERSHEY_SIMPLEX

# BGR, same order as CLASSES. Camera overlay only.
CLASS_COLOR = (
    (42, 118, 196),     # cardboard
    (210, 170, 70),     # glass
    (190, 190, 190),    # metal
    (70, 190, 230),     # paper
    (196, 90, 196),     # plastic
    (70, 70, 210),      # trash
)


def put(img, text, org, scale=0.6, color=(255, 255, 255), th=2):
    """Draw text once on a dark backing box (readable on any background)."""
    (tw, tht), base = cv2.getTextSize(text, FONT, scale, th)
    x, y = org
    cv2.rectangle(img, (x - 3, y - tht - 4), (x + tw + 3, y + base + 2), (0, 0, 0), -1)
    cv2.putText(img, text, (x, y), FONT, scale, color, th, cv2.LINE_AA)


def draw(latest, rois, gt, snap, gpu, budget, names):
    idx, frame, pred, conf, lat, _ = latest
    img = frame.copy()
    for lane, (x, y, w, h) in enumerate(rois):
        g = int(gt[idx, lane]) if gt is not None and idx >= 0 else -1
        p = int(pred[lane])
        if g >= 0:
            color = (0, 200, 0) if p == g else (0, 0, 230)
            label = f'{CLASSES[p].upper()} {conf[lane] * 100:.0f}%'
        else:
            color, label = (150, 150, 150), 'no item'
        cv2.rectangle(img, (x, y), (x + w, y + h), color, 2)
        put(img, label, (x + 6, y - 10), 0.6, color)
        if g >= 0:
            put(img, f'truth: {CLASSES[g]}', (x + 6, y + h + 24), 0.55, (255, 255, 255), 1)

    ov = img.copy()
    cv2.rectangle(ov, (8, 8), (470, 205), (0, 0, 0), -1)
    img = cv2.addWeighted(ov, 0.55, img, 0.45, 0)
    drop = snap['drop_pct']
    lines = [
        (f'ENGINE  {snap["engine"]}', (255, 255, 255)),
        (f'processed {snap["fps"]:6.1f} fps   ({LANES} lanes/frame)', (255, 255, 255)),
        (f'dropped   {drop:5.1f} %', (0, 0, 230) if drop > 1 else (0, 200, 0)),
        ('latency p50/p95  ' + (f'{snap["lat_p50"]:.1f} / {snap["lat_p95"]:.1f} ms' if snap['lat_p50'] else '-'),
         (255, 255, 255)),
        ('within budget    ' + (f'{100 * snap["hit"]:.1f} %  (<= {budget:.0f} ms)' if snap['hit'] is not None else '-'),
         (255, 255, 255)),
        (f'GPU util {gpu:.0f} %' if gpu is not None else 'GPU util n/a', (255, 255, 255)),
        ('accuracy (aligned items) ' + (f'{100 * snap["accuracy"]:.1f} %' if snap['accuracy'] is not None else '-'),
         (255, 255, 255)),
    ]
    for i, (t, c) in enumerate(lines):
        put(img, t, (18, 32 + 25 * i), 0.55, c, 1)
    put(img, '  '.join(f'[{i + 1}] {n}' for i, n in enumerate(names)), (18, img.shape[0] - 14), 0.55, (0, 255, 255), 1)
    return img


class LabelSmoother:
    """Short confidence-weighted vote so the camera label does not flicker."""

    def __init__(self, n: int = 8, min_conf: float = 0.40) -> None:
        self.hist: deque[tuple[int, float]] = deque(maxlen=n)
        self.min_conf = min_conf

    def clear(self) -> None:
        self.hist.clear()

    def update(self, pred: int, conf: float) -> tuple[int, float]:
        self.hist.append((int(pred), float(conf)))
        if len(self.hist) < 3:
            return -1, float(conf)
        scores = np.zeros(len(CLASSES), dtype=np.float64)
        for p, c in self.hist:
            if 0 <= p < len(CLASSES):
                scores[p] += max(c, 0.0)
        total = float(scores.sum())
        if total <= 0:
            return -1, float(conf)
        i = int(scores.argmax())
        mean_c = float(np.mean([c for p, c in self.hist if p == i]))
        if mean_c < self.min_conf or scores[i] / total < 0.45:
            return -1, mean_c
        return i, mean_c


def camera_roi(frame_w: int, frame_h: int) -> tuple[int, int, int, int]:
    """Largest 4:3 box that stays on screen and leaves room for the status bar."""
    max_w = max(2, int(frame_w * 0.72))
    max_h = max(2, int(frame_h * 0.62))
    if max_w * ROI_H > max_h * ROI_W:
        h = max_h
        w = int(h * ROI_W / ROI_H)
    else:
        w = max_w
        h = int(w * ROI_H / ROI_W)
    w = max(2, min(w, frame_w))
    h = max(2, min(h, frame_h))
    w -= w % 2
    h -= h % 2
    return max(0, (frame_w - w) // 2), max(0, (frame_h - h) // 2), w, h


def webcam_index(source: str) -> int:
    if ':' not in source:
        return 0
    tail = source.split(':', 1)[1].strip()
    if not tail:
        return 0
    try:
        return int(tail)
    except ValueError as exc:
        raise SystemExit(f'bad camera index in {source!r}; use webcam or webcam:0') from exc


def focus_roi(frame: np.ndarray, x: int, y: int, w: int, h: int) -> np.ndarray:
    dim = cv2.addWeighted(frame, 0.38, np.zeros_like(frame), 0, 0)
    dim[y:y + h, x:x + w] = frame[y:y + h, x:x + w]
    return dim


def stroke_corners(img, x: int, y: int, w: int, h: int, color, th: int = 3) -> None:
    arm = max(16, min(48, w // 5, h // 5))
    x2, y2 = x + w - 1, y + h - 1
    segs = (
        ((x, y), (x + arm, y)), ((x, y), (x, y + arm)),
        ((x2, y), (x2 - arm, y)), ((x2, y), (x2, y + arm)),
        ((x, y2), (x + arm, y2)), ((x, y2), (x, y2 - arm)),
        ((x2, y2), (x2 - arm, y2)), ((x2, y2), (x2, y2 - arm)),
    )
    for a, b in segs:
        cv2.line(img, a, b, color, th, cv2.LINE_AA)


def fit_text(img, text: str, org: tuple[int, int], color, scale: float = 0.5) -> None:
    x, _y = org
    max_w = img.shape[1] - x - 12
    while scale > 0.34:
        (tw, _), _ = cv2.getTextSize(text, FONT, scale, 1)
        if tw <= max_w:
            break
        scale -= 0.02
    cv2.putText(img, text, org, FONT, scale, color, 1, cv2.LINE_AA)


def draw_camera(latest, roi, snap, gpu, budget, names, label):
    """One inspection box on a live camera frame. Outside the box is dimmed."""
    x, y, w, h = roi
    cls_i, conf = label
    conf = float(np.clip(conf, 0.0, 1.0))
    img = focus_roi(latest[1], x, y, w, h)
    if cls_i < 0:
        color = (170, 170, 170)
        title = 'HOLD ITEM IN THE BOX'
    else:
        color = CLASS_COLOR[cls_i]
        title = f'{CLASSES[cls_i].upper()}  {conf * 100:.0f}%'
    stroke_corners(img, x, y, w, h, color)
    scan = y + int((time.time() * 140) % max(h, 1))
    cv2.line(img, (x + 8, scan), (x + w - 8, scan), tuple(int(c * 0.55) for c in color), 1, cv2.LINE_AA)
    put(img, title, (x + 14, min(y + 42, y + h - 36)), 0.85, color, 2)
    bar_w = max(1, w - 28)
    bar_y = y + h - 22
    cv2.rectangle(img, (x + 14, bar_y), (x + 14 + bar_w, bar_y + 8), (24, 24, 24), -1)
    cv2.rectangle(img, (x + 14, bar_y), (x + 14 + int(bar_w * conf), bar_y + 8), color, -1)

    H, W = img.shape[:2]
    bar_h = 62
    if y + h > H - bar_h - 4:
        y0, y1, t1, t2 = 0, bar_h, 24, 46
    else:
        y0, y1, t1, t2 = H - bar_h, H, H - 36, H - 14
    cv2.rectangle(img, (0, y0), (W, y1), (10, 10, 10), -1)
    drop = snap['drop_pct']
    lat = f'{snap["lat_p50"]:.0f}/{snap["lat_p95"]:.0f}ms' if snap['lat_p50'] else '-'
    hit = f'{100 * snap["hit"]:.0f}%' if snap['hit'] is not None else '-'
    gpu_s = f'{gpu:.0f}%' if gpu is not None else 'n/a'
    status = (f'{snap["engine"]}   {snap["fps"]:4.0f} fps   drop {drop:3.0f}%   '
              f'{lat}   hit {hit}  <={budget:.0f}ms   gpu {gpu_s}')
    keys = '  '.join(f'[{i + 1}] {n}' for i, n in enumerate(names)) + '    r reset   s shot   q quit'
    tone = (0, 80, 230) if drop > 1 else (235, 235, 235)
    fit_text(img, status, (16, t1), tone, 0.5)
    fit_text(img, keys, (16, t2), (0, 220, 220), 0.5)
    return img


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--configs', nargs='*', default=['O0_baseline', 'O4_batching'])
    ap.add_argument('--fps', type=float, default=DEFAULT_FPS)
    ap.add_argument('--budget-ms', type=float, default=DEFAULT_BUDGET_MS)
    ap.add_argument('--source', default='sim', help="'sim', 'webcam', or 'webcam:<index>'")
    ap.add_argument('--scale', type=float, default=None, help='display scale (sim 0.8, camera 1.0)')
    ap.add_argument('--mirror', action=argparse.BooleanOptionalAction, default=True,
                    help='selfie flip for a laptop webcam; --no-mirror for an overhead camera')
    a = ap.parse_args()

    webcam = a.source.startswith('webcam')
    provider = None
    rt = None
    mon = None
    try:
        if webcam:
            device = webcam_index(a.source)
            provider = WebcamProvider(device, mirror=a.mirror)
            fw, fh = provider.size
            roi = camera_roi(fw, fh)
            rois, gt, n_lanes, pace = [roi], None, 1, 'cam'
            x, y, w, h = roi
            rate = f'{provider.fps:.0f} fps' if provider.fps > 1 else 'native rate'
            print(f'camera {device}: {fw}x{fh} @ {rate} via {provider.backend}, box {w}x{h} at ({x}, {y})')
            if a.mirror:
                print('preview is mirrored. pass --no-mirror if the camera looks down at a belt.')
            print('hold a waste item inside the box.')
        else:
            belt = build_sim()
            provider, gt, rois, n_lanes, pace = SimProvider(belt.frames), belt.gt, belt.rois, LANES, 'fps'

        cfgs = [get_cfg(n) for n in a.configs]
        names = [c.name for c in cfgs]
        print('loading engines...')
        engines = {c.name: build_engine(c, rois) for c in cfgs}

        rt = Runtime(engines, names[0], provider, n_lanes, pace=pace, fps=a.fps,
                     budget_ms=a.budget_ms, gt=gt)
        mon = Monitor()
        mon.start()
        rt.start()
        smoother = LabelSmoother()
        scale = a.scale if a.scale is not None else (1.0 if webcam else 0.8)
        win = 'Waste sorting station'
        while True:
            latest = rt.latest
            img = None
            if latest is not None:
                snap = rt.snapshot()
                if webcam:
                    shown = smoother.update(int(latest[2][0]), float(latest[3][0]))
                    img = draw_camera(latest, rois[0], snap, mon.current_gpu, a.budget_ms, names, shown)
                else:
                    img = draw(latest, rois, gt, snap, mon.current_gpu, a.budget_ms, names)
                if scale != 1.0:
                    img = cv2.resize(img, None, fx=scale, fy=scale)
                cv2.imshow(win, img)
            k = cv2.waitKey(30) & 0xFF
            if k in (ord('q'), 27):
                break
            if k == ord('r'):
                rt.reset_stats()
                smoother.clear()
            if k == ord('s') and img is not None:
                cv2.imwrite(f'screenshot_{int(time.time())}.png', img)
            if ord('1') <= k < ord('1') + len(names):
                rt.switch(names[k - ord('1')])
                smoother.clear()
    finally:
        if rt is not None:
            rt.stop()
        if mon is not None:
            mon.stop()
        if provider is not None:
            provider.close()
        cv2.destroyAllWindows()


if __name__ == '__main__':
    main()

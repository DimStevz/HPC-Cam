"""
src/stream.py
=============
Real-time stream runtime (no torch dependency; engines are injected).

    source thread  --bounded queue-->  worker thread (gather -> submit -> collect)

* The source emits frames at a fixed rate ('fps'), as fast as the consumer
  allows ('max', back-pressure, no drops), or at camera speed ('cam').
* In 'fps' and 'cam' modes a full queue drops the new frame, like a real
  camera buffer. A dropped frame is a missed frame.
* Latency of a frame = result ready time - capture time.
* The worker supports deadline batching and depth-2 software pipelining
  (async submit; the previous batch is collected after the next is launched).
* The active engine can be switched at runtime (used by the live demo).
"""
from __future__ import annotations

import queue
import sys
import threading
import time
from collections import deque

import numpy as np


# --------------------------------------------------------------------------- #
# Frame providers
# --------------------------------------------------------------------------- #
class SimProvider:
    """Replays pre-rendered frames from RAM in a loop."""

    def __init__(self, frames: np.ndarray) -> None:
        self.frames = frames

    def get(self, k: int) -> tuple[int, np.ndarray]:
        i = k % len(self.frames)
        return i, self.frames[i]

    def close(self) -> None:
        pass


def _camera_backends(cv2) -> list[tuple[str, int]]:
    """Prefer the backend that actually delivers frames on this OS."""
    if sys.platform == 'win32':
        names = ('CAP_DSHOW', 'CAP_MSMF', 'CAP_ANY')
    elif sys.platform == 'darwin':
        names = ('CAP_AVFOUNDATION', 'CAP_ANY')
    else:
        names = ('CAP_V4L2', 'CAP_ANY')
    found = []
    for name in names:
        backend = getattr(cv2, name, None)
        if backend is not None:
            found.append((name.removeprefix('CAP_').lower(), int(backend)))
    return found


def _open_capture(cv2, device: int):
    tried = []
    for name, backend in _camera_backends(cv2):
        cap = cv2.VideoCapture(device, backend)
        if cap.isOpened():
            return cap, name
        tried.append(name)
        cap.release()
    raise RuntimeError(
        f'cannot open webcam {device} (tried {", ".join(tried) or "none"}). '
        f'Close other apps using it, or pass webcam:1 if this is not camera 0.'
    )


def _configure_capture(cv2, cap, size: tuple[int, int], fps: float, mjpg: bool) -> None:
    w, h = size
    if mjpg:
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, int(w))
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(h))
    cap.set(cv2.CAP_PROP_FPS, float(fps))
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)


def _prime_capture(cap, tries: int = 12):
    """Read a few frames so exposure can settle. Returns the last good one."""
    frame = None
    for _ in range(tries):
        ok, got = cap.read()
        if ok and got is not None:
            frame = got
    return frame


class WebcamProvider:
    """Live camera. Locks the size of the first good frame; no stretch unless a later frame drifts."""

    def __init__(self, device: int = 0, size: tuple[int, int] = (1280, 720),
                 mirror: bool = True, fps: float = 30.0) -> None:
        import cv2
        self.cv2 = cv2
        self.mirror = mirror
        frame = None
        # MJPG lets a lot of laptop webcams actually hit 720p. Some cameras reject it.
        for mjpg in (True, False):
            self.cap, self.backend = _open_capture(cv2, device)
            _configure_capture(cv2, self.cap, size, fps, mjpg)
            frame = _prime_capture(self.cap)
            if frame is not None:
                break
            self.cap.release()
        if frame is None:
            raise RuntimeError(f'webcam {device} opened but returned no frames')
        self.size = (int(frame.shape[1]), int(frame.shape[0]))
        reported = float(self.cap.get(cv2.CAP_PROP_FPS) or 0.0)
        self.fps = reported if reported > 1 else float(fps)
        self._probe = frame

    def get(self, k: int) -> tuple[int, np.ndarray]:
        if self._probe is not None:
            f = self._probe
            self._probe = None
        else:
            f = None
            for _ in range(8):
                ok, got = self.cap.read()
                if ok and got is not None:
                    f = got
                    break
            if f is None:
                raise RuntimeError('webcam read failed')
        if (f.shape[1], f.shape[0]) != self.size:
            f = self.cv2.resize(f, self.size)
        if self.mirror:
            f = self.cv2.flip(f, 1)
        return -1, f

    def close(self) -> None:
        self.cap.release()


# --------------------------------------------------------------------------- #
# Statistics
# --------------------------------------------------------------------------- #
class Stats:
    """Per-frame results since the last reset."""

    def __init__(self) -> None:
        self.lat: list[float] = []
        self.win: deque[tuple[float, float]] = deque()   # (t_done, latency_ms), last ~5 s
        self.correct = 0
        self.total = 0

    def add(self, lat_ms: float, t_done: float) -> None:
        self.lat.append(lat_ms)
        self.win.append((t_done, lat_ms))
        while self.win and t_done - self.win[0][0] > 5.0:
            self.win.popleft()


# --------------------------------------------------------------------------- #
# Runtime
# --------------------------------------------------------------------------- #
class Runtime:
    """
    Parameters
    ----------
    engines : dict name -> engine. An engine has `.cfg` (EngineCfg-like with
        overlap, max_batch_frames, deadline_ms) and `.submit(frames)` returning
        a handle with `.result()` -> ndarray (n_frames, n_lanes, 2) = [pred, conf].
    pace : 'fps' | 'max' | 'cam'
    gt : optional ground truth array (n_loop_frames, n_lanes), -1 = no item.
    """

    def __init__(self, engines: dict, first: str, provider, n_lanes: int,
                 pace: str = 'fps', fps: float = 120.0, max_frames: int | None = None,
                 budget_ms: float = 100.0, queue_size: int = 4, gt: np.ndarray | None = None) -> None:
        assert pace in ('fps', 'max', 'cam')
        self.engines, self.name = engines, first
        self.provider, self.n_lanes = provider, n_lanes
        self.pace, self.fps, self.max_frames = pace, fps, max_frames
        self.budget_ms, self.gt = budget_ms, gt

        self.q: queue.Queue = queue.Queue(maxsize=queue_size)
        self.lock = threading.Lock()
        self.stop_evt = threading.Event()
        self.src_done = threading.Event()
        self.done = threading.Event()
        self.stats = Stats()
        self.offered = 0
        self.dropped = 0
        self.latest: tuple | None = None     # (idx, frame, pred, conf, latency_ms, engine_name)
        self.t_start = 0.0
        self.t_end: float | None = None
        self._switch: str | None = None
        self._threads: list[threading.Thread] = []

    # ------------------------------------------------------------------ #
    def start(self) -> None:
        self.t_start = time.perf_counter()
        self._threads = [threading.Thread(target=self._source, daemon=True),
                         threading.Thread(target=self._worker, daemon=True)]
        for t in self._threads:
            t.start()

    def wait(self, timeout: float | None = None) -> bool:
        return self.done.wait(timeout)

    def stop(self) -> None:
        self.stop_evt.set()
        for t in self._threads:
            t.join(timeout=5)

    def switch(self, name: str) -> None:
        """Request an engine switch; applied by the worker between batches."""
        if name in self.engines:
            self._switch = name

    def reset_stats(self) -> None:
        self._apply_switch(self.name)

    # ------------------------------------------------------------------ #
    def _source(self) -> None:
        t0 = time.perf_counter()
        period = 1.0 / self.fps if self.pace == 'fps' else 0.0
        k = 0
        try:
            while not self.stop_evt.is_set() and (self.max_frames is None or k < self.max_frames):
                if self.pace == 'fps':
                    target = t0 + k * period
                    while True:
                        rem = target - time.perf_counter()
                        if rem <= 0:
                            break
                        time.sleep(rem - 0.001 if rem > 0.002 else 0)
                    t_cap = target
                idx, frame = self.provider.get(k)
                if self.pace != 'fps':
                    t_cap = time.perf_counter()
                msg = (k, t_cap, idx, frame)
                with self.lock:
                    self.offered += 1
                if self.pace == 'max':
                    while not self.stop_evt.is_set():
                        try:
                            self.q.put(msg, timeout=0.1)
                            break
                        except queue.Full:
                            pass
                else:
                    try:
                        self.q.put_nowait(msg)
                    except queue.Full:
                        with self.lock:
                            self.dropped += 1
                k += 1
        finally:
            self.src_done.set()

    def _gather(self, cfg, first_timeout: float) -> list:
        try:
            batch = [self.q.get(timeout=first_timeout)]
        except queue.Empty:
            return []
        end = time.perf_counter() + cfg.deadline_ms / 1000.0
        while len(batch) < cfg.max_batch_frames:
            rem = end - time.perf_counter()
            try:
                batch.append(self.q.get(timeout=rem) if rem > 0 else self.q.get_nowait())
            except queue.Empty:
                break
        return batch

    def _worker(self) -> None:
        pending = None                                   # (handle, batch, engine_name)
        try:
            while True:
                sw = self._switch
                if sw is not None:
                    if pending:
                        self._collect(*pending)
                        pending = None
                    self._apply_switch(sw)
                    self._switch = None
                name = self.name
                eng = self.engines[name]
                cfg = eng.cfg
                batch = self._gather(cfg, 0.002 if pending else 0.05)
                if batch:
                    h = eng.submit([m[3] for m in batch])
                    if pending:
                        self._collect(*pending)
                    if cfg.overlap:
                        pending = (h, batch, name)
                    else:
                        self._collect(h, batch, name)
                        pending = None
                else:
                    if pending:
                        self._collect(*pending)
                        pending = None
                    if (self.src_done.is_set() and self.q.empty()) or self.stop_evt.is_set():
                        break
        finally:
            self.t_end = time.perf_counter()
            self.done.set()

    def _apply_switch(self, name: str) -> None:
        with self.lock:
            self.name = name
            self.stats = Stats()
            self.offered = 0
            self.dropped = 0
            self.t_start = time.perf_counter()
            self.t_end = None
        while True:
            try:
                self.q.get_nowait()
            except queue.Empty:
                break

    def _collect(self, h, batch: list, name: str) -> None:
        res = h.result()
        t = time.perf_counter()
        with self.lock:
            if name != self.name:
                return
            for j, (k, t_cap, idx, frame) in enumerate(batch):
                self.stats.add((t - t_cap) * 1000.0, t)
                if self.gt is not None and idx >= 0:
                    g = self.gt[idx]
                    m = g >= 0
                    if m.any():
                        pred = res[j, :, 0].astype(np.int64)
                        self.stats.correct += int((pred[m] == g[m]).sum())
                        self.stats.total += int(m.sum())
            k, t_cap, idx, frame = batch[-1]
            self.latest = (idx, frame, res[-1, :, 0].astype(np.int64), res[-1, :, 1],
                           (t - t_cap) * 1000.0, name)

    # ------------------------------------------------------------------ #
    def snapshot(self, window: float = 2.0) -> dict:
        """Rolling metrics for the live HUD."""
        now = time.perf_counter()
        with self.lock:
            w = [l for (t, l) in self.stats.win if now - t <= window]
            offered, dropped, processed = self.offered, self.dropped, len(self.stats.lat)
            acc = self.stats.correct / self.stats.total if self.stats.total else None
            name = self.name
        return {
            'engine': name,
            'fps': len(w) / window,
            'lat_p50': float(np.percentile(w, 50)) if w else None,
            'lat_p95': float(np.percentile(w, 95)) if w else None,
            'hit': float(np.mean(np.array(w) <= self.budget_ms)) if w else None,
            'drop_pct': 100.0 * dropped / offered if offered else 0.0,
            'offered': offered, 'processed': processed, 'accuracy': acc,
        }

    def summarize(self) -> dict:
        """Final metrics for a benchmark run."""
        with self.lock:
            lat = np.array(self.stats.lat)
            offered, dropped = self.offered, self.dropped
            correct, total = self.stats.correct, self.stats.total
            elapsed = (self.t_end or time.perf_counter()) - self.t_start
        n = len(lat)
        out = {
            'offered': offered, 'processed': n, 'dropped': dropped,
            'elapsed_s': elapsed,
            'throughput_fps': n / elapsed if elapsed > 0 else 0.0,
            'lanes_per_s': n * self.n_lanes / elapsed if elapsed > 0 else 0.0,
            'drop_rate': dropped / offered if offered else 0.0,
            'deadline_hit': float((lat <= self.budget_ms).sum() / offered) if offered else 0.0,
            'accuracy_aligned': (correct / total) if total else None,
            'aligned_samples': total,
        }
        if n:
            out.update({'lat_ms_mean': float(lat.mean()), 'lat_ms_p50': float(np.percentile(lat, 50)),
                        'lat_ms_p95': float(np.percentile(lat, 95)), 'lat_ms_p99': float(np.percentile(lat, 99)),
                        'lat_ms_max': float(lat.max())})
        return out

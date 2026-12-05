"""
src/stream_bench.py
===================
Runs the optimisation ladder on the simulated sorting station.

Modes
-----
max    Source runs as fast as the consumer allows (no drops). Measures the
       sustainable capacity in frames/s. Latency here is queue-dominated and
       not reported as a real-time metric.
paced  Source emits frames at --fps like a real camera; a full queue drops the
       frame. Measures dropped frames, p50/p95/p99 latency and the share of
       frames decided within the budget (--budget-ms).

Usage (from project root):
    python -m src.stream_bench                        # all ladder rungs, both modes
    python -m src.stream_bench --fps auto             # paced rate = 1.5x O0 capacity
    python -m src.stream_bench --configs O0 O4 --repeats 3
    python -m src.stream_bench --configs O0 O4 O4m    # include MobileNetV3 variant
"""
from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import asdict

import numpy as np
import torch

from .config import DEFAULT_BUDGET_MS, DEFAULT_FPS, LADDER, LANES, RESULTS_DIR, get_cfg
from .pipeline import build_engine, free_engine
from .sim_belt import build_sim
from .stream import Runtime, SimProvider
from .sysmon import Monitor


def one_run(eng, belt, mode: str, fps: float, a) -> dict:
    n_frames = a.max_frames if mode == 'max' else int(fps * a.seconds)
    rt = Runtime({eng.cfg.name: eng}, eng.cfg.name, SimProvider(belt.frames), LANES,
                 pace='max' if mode == 'max' else 'fps', fps=fps, max_frames=n_frames,
                 budget_ms=a.budget_ms, gt=belt.gt)
    mon = Monitor()
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    mon.start()
    rt.start()
    rt.wait()
    rt.stop()
    mon.stop()
    s = rt.summarize()
    s.update(mon.summary())
    s['gpu_peak_mem_mb'] = torch.cuda.max_memory_allocated() / 2 ** 20
    return s


def mean_of(runs: list[dict]) -> dict:
    keys = {k for r in runs for k, v in r.items() if isinstance(v, (int, float)) and v is not None}
    return {k: float(np.mean([r[k] for r in runs if r.get(k) is not None])) for k in keys
            if any(r.get(k) is not None for r in runs)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--configs', nargs='*', default=[c.name for c in LADDER])
    ap.add_argument('--mode', choices=['max', 'paced', 'both'], default='both')
    ap.add_argument('--fps', default=str(DEFAULT_FPS), help="camera rate, or 'auto' = 1.5x O0 capacity")
    ap.add_argument('--seconds', type=float, default=15.0, help='duration of a paced run')
    ap.add_argument('--max-frames', type=int, default=2000, help='frames in a max-throughput run')
    ap.add_argument('--budget-ms', type=float, default=DEFAULT_BUDGET_MS)
    ap.add_argument('--repeats', type=int, default=3)
    ap.add_argument('--cooldown', type=float, default=3.0, help='seconds between runs')
    a = ap.parse_args()

    names = [get_cfg(n).name for n in a.configs]
    if a.fps == 'auto':
        assert names[0].startswith('O0'), "--fps auto needs O0_baseline as the first config"
        assert a.mode in ('max', 'both'), "--fps auto needs max mode"
    fps = None if a.fps == 'auto' else float(a.fps)
    modes = ['max', 'paced'] if a.mode == 'both' else [a.mode]

    belt = build_sim()
    os.makedirs(os.path.join(RESULTS_DIR, 'raw'), exist_ok=True)

    for name in names:
        cfg = get_cfg(name)
        eng = build_engine(cfg, belt.rois)
        for mode in modes:
            if mode == 'paced' and fps is None:
                raise SystemExit('paced rate unknown; include max mode with O0 first')
            runs = []
            for r in range(a.repeats):
                s = one_run(eng, belt, mode, fps or 0.0, a)
                runs.append(s)
                print(f'[{name}/{mode}] repeat {r + 1}/{a.repeats}: {s["throughput_fps"]:.1f} fps, '
                      f'drop {100 * s["drop_rate"]:.1f}%, p95 {s.get("lat_ms_p95", float("nan")):.1f} ms')
                time.sleep(a.cooldown)
            m = mean_of(runs)
            if name.startswith('O0') and mode == 'max' and fps is None:
                fps = round(1.5 * m['throughput_fps'])
                print(f'>> auto paced rate = {fps:.0f} fps (1.5x O0 capacity)')
            with open(os.path.join(RESULTS_DIR, 'raw', f'{name}__{mode}.json'), 'w') as f:
                json.dump({'config': asdict(cfg), 'mode': mode, 'fps_target': fps if mode == 'paced' else None,
                           'budget_ms': a.budget_ms, 'lanes': LANES, 'repeats': runs, 'mean': m}, f, indent=2)
        free_engine(eng)


if __name__ == '__main__':
    main()

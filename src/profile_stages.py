"""
src/profile_stages.py
=====================
Bottleneck analysis. Runs every ladder configuration in a serialised,
synchronised mode and reports where the time of one frame goes:

    cpu_prep     crop + (PIL/torchvision | pinned-buffer copy)
    h2d          host-to-device copy
    gpu_preproc  GPU resize + normalise (O1+)
    forward      network forward pass
    d2h_post     softmax + device-to-host readback

Run the baseline first and read its dominant stage: that stage decides which
optimisation is justified. Output: results/bottleneck.json and a printed table.

Usage:
    python -m src.profile_stages [--frames 240] [--configs O0 O1 O2 O3 O4]
"""
from __future__ import annotations

import argparse
import json
import os
import time

from .config import LADDER, RESULTS_DIR, get_cfg
from .pipeline import build_engine, free_engine
from .sim_belt import build_sim

STAGES = ('cpu_prep', 'h2d', 'gpu_preproc', 'forward', 'd2h_post')


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--frames', type=int, default=240)
    ap.add_argument('--configs', nargs='*', default=[c.name for c in LADDER])
    a = ap.parse_args()

    belt = build_sim()
    out: dict[str, dict] = {}
    for name in a.configs:
        cfg = get_cfg(name)
        eng = build_engine(cfg, belt.rois)
        nf, prof, done = cfg.max_batch_frames, {}, 0
        t_wall = time.perf_counter()
        for i in range(0, a.frames, nf):
            batch = [belt.frames[(i + j) % belt.n_frames] for j in range(nf)]
            h = eng.submit(batch, prof)
            t0 = time.perf_counter()
            h.result()
            prof['d2h_post'] = prof.get('d2h_post', 0.0) + (time.perf_counter() - t0)
            done += nf
        wall = time.perf_counter() - t_wall
        ms = {k: 1000.0 * prof.get(k, 0.0) / done for k in STAGES}
        ms['total'] = sum(ms.values())
        ms['serial_fps'] = done / wall
        out[cfg.name] = ms
        free_engine(eng)

    os.makedirs(RESULTS_DIR, exist_ok=True)
    with open(os.path.join(RESULTS_DIR, 'bottleneck.json'), 'w') as f:
        json.dump(out, f, indent=2)

    print(f'\nms per frame ({4} lanes), serialised with sync points')
    print(f'{"config":<18}' + ''.join(f'{s:>13}' for s in STAGES) + f'{"total":>10}')
    for n, ms in out.items():
        print(f'{n:<18}' + ''.join(f'{ms[s]:>13.2f}' for s in STAGES) + f'{ms["total"]:>10.2f}')
    first = next(iter(out))
    shares = {s: out[first][s] / out[first]['total'] for s in STAGES}
    dom = max(shares, key=shares.get)
    print(f'\nDominant stage of {first}: {dom} ({100 * shares[dom]:.0f}% of frame time)')


if __name__ == '__main__':
    main()

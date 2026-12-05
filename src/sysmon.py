"""
src/sysmon.py
=============
Background sampler for GPU and CPU utilisation (nvidia-smi + psutil).
GPU fields are None when nvidia-smi is unavailable.
"""
from __future__ import annotations

import os
import subprocess
import threading
import time

import numpy as np
import psutil


def _gpu_util() -> tuple[float, float] | None:
    try:
        flags = 0x08000000 if os.name == 'nt' else 0   # no console window on Windows
        out = subprocess.run(
            ['nvidia-smi', '--query-gpu=utilization.gpu,memory.used',
             '--format=csv,noheader,nounits'],
            capture_output=True, text=True, timeout=3, creationflags=flags,
        ).stdout.strip().splitlines()[0]
        u, m = (float(v) for v in out.split(','))
        return u, m
    except Exception:
        return None


class Monitor:
    """Samples utilisation every *interval* seconds until stopped."""

    def __init__(self, interval: float = 0.5) -> None:
        self.interval = interval
        self._stop = threading.Event()
        self._t: threading.Thread | None = None
        self.gpu: list[float] = []
        self.cpu: list[float] = []
        self.current_gpu: float | None = None

    def _run(self) -> None:
        psutil.cpu_percent(interval=None)
        while not self._stop.is_set():
            time.sleep(self.interval)
            g = _gpu_util()
            if g is not None:
                self.gpu.append(g[0])
                self.current_gpu = g[0]
            self.cpu.append(psutil.cpu_percent(interval=None))

    def start(self) -> None:
        self._stop.clear()
        self.gpu.clear()
        self.cpu.clear()
        self._t = threading.Thread(target=self._run, daemon=True)
        self._t.start()

    def stop(self) -> None:
        self._stop.set()
        if self._t:
            self._t.join(timeout=5)

    def summary(self) -> dict:
        return {
            'gpu_util_mean': float(np.mean(self.gpu)) if self.gpu else None,
            'gpu_util_max': float(np.max(self.gpu)) if self.gpu else None,
            'cpu_util_mean': float(np.mean(self.cpu)) if self.cpu else None,
        }

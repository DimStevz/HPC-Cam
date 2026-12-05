"""
src/env_check.py
================
Verifies the runtime environment and writes results/env.json.
Run this first; it exits with an assertion error if CUDA is not available.
"""
from __future__ import annotations

import json
import os
import platform

import psutil
import torch
import torchvision

from .config import LOGICAL_CORES, PHYSICAL_CORES


def main() -> None:
    assert torch.cuda.is_available(), (
        'CUDA is not available; stop and tell the user'
    )

    info = {
        'torch': torch.__version__,
        'torchvision': torchvision.__version__,
        'cuda_available': True,
        'gpu': torch.cuda.get_device_name(0),
        'gpu_vram_gb': round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1),
        'cpu_physical_cores': PHYSICAL_CORES,
        'cpu_logical_cores': LOGICAL_CORES,
        'ram_gb': round(psutil.virtual_memory().total / 1e9, 1),
        'os': platform.platform(),
        'python': platform.python_version(),
    }

    os.makedirs('results', exist_ok=True)
    with open('results/env.json', 'w') as f:
        json.dump(info, f, indent=2)

    print(json.dumps(info, indent=2))


if __name__ == '__main__':
    main()


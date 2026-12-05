"""
src/config.py
=============
Every tunable value for the conveyor-belt waste-sorting project.

Scenario parameters (belt geometry, lanes, budget) describe the simulated
sorting station. Engine configurations (EngineCfg) describe the optimisation
ladder O0..O4 that the benchmark compares.
"""
from __future__ import annotations

from dataclasses import dataclass

import psutil

# --------------------------------------------------------------------------- #
# Task
# --------------------------------------------------------------------------- #
# Alphabetical order = the order of folders in the TrashNet dataset.
CLASSES: tuple[str, ...] = ('cardboard', 'glass', 'metal', 'paper', 'plastic', 'trash')
NUM_CLASSES: int = len(CLASSES)
IMAGE_SIZE: int = 224
IMAGENET_MEAN: tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: tuple[float, float, float] = (0.229, 0.224, 0.225)
SEED: int = 0

DATA_ROOT: str = 'data/trashnet'      # <DATA_ROOT>/<class>/*.jpg
CKPT_DIR: str = 'checkpoints'
RESULTS_DIR: str = 'results'

# --------------------------------------------------------------------------- #
# Simulated sorting station (assumptions, documented in README)
# --------------------------------------------------------------------------- #
FRAME_W, FRAME_H = 1280, 720          # camera frame
LANES: int = 4                        # parallel belt lanes under one camera
ROI_W, ROI_H = 320, 240               # inspection zone per lane (4:3, like TrashNet)
ZONE_Y: int = 240                     # top edge of the inspection zone
BELT_SPEED_PX: int = 6                # belt travel per frame
ALIGN_TOL_PX: int = 48                # item counts as "in the zone" within this offset

DEFAULT_FPS: float = 120.0            # camera frame rate of the scenario
DEFAULT_BUDGET_MS: float = 100.0      # capture -> decision deadline

PHYSICAL_CORES: int = psutil.cpu_count(logical=False) or 1
LOGICAL_CORES: int = psutil.cpu_count(logical=True) or 1


def default_rois() -> list[tuple[int, int, int, int]]:
    """Return one (x, y, w, h) inspection zone per lane."""
    return [(lane * ROI_W, ZONE_Y, ROI_W, ROI_H) for lane in range(LANES)]


# --------------------------------------------------------------------------- #
# Inference engine configurations
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class EngineCfg:
    """One rung of the optimisation ladder."""

    name: str
    preproc: str = 'cpu'            # 'cpu' (PIL + torchvision) | 'gpu' (uint8 upload, GPU resize)
    precision: str = 'fp32'         # 'fp32' | 'fp16' (fp16 also enables channels_last)
    overlap: bool = False           # software-pipelined async submit (depth 2)
    max_batch_frames: int = 1       # frames per forward pass (x LANES crops)
    deadline_ms: float = 0.0        # max wait to fill a batch after the first frame
    arch: str = 'resnet50'


LADDER: tuple[EngineCfg, ...] = (
    EngineCfg('O0_baseline'),
    EngineCfg('O1_gpu_preproc', preproc='gpu'),
    EngineCfg('O2_fp16', preproc='gpu', precision='fp16'),
    EngineCfg('O3_overlap', preproc='gpu', precision='fp16', overlap=True),
    EngineCfg('O4_batching', preproc='gpu', precision='fp16', overlap=True,
              max_batch_frames=4, deadline_ms=4.0),
)

# Optional extra: same as O4 with a lighter backbone (needs its own checkpoint).
EXTRA: tuple[EngineCfg, ...] = (
    EngineCfg('O4m_mobilenet', preproc='gpu', precision='fp16', overlap=True,
              max_batch_frames=4, deadline_ms=4.0, arch='mobilenet_v3_large'),
)

ALL_CFGS: tuple[EngineCfg, ...] = LADDER + EXTRA


def get_cfg(name: str) -> EngineCfg:
    """Look up an EngineCfg by exact name or unique prefix (e.g. 'O3')."""
    hits = [c for c in ALL_CFGS if c.name == name or c.name.startswith(name + '_')]
    if len(hits) != 1:
        raise KeyError(f'unknown or ambiguous config {name!r}; options: {[c.name for c in ALL_CFGS]}')
    return hits[0]

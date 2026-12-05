# Waste Sorting Real-Time Conveyor Belt: Project Overview & Demo Guide

---

## 1. Project Overview

### 1.1 The Problem & Industrial Scenario
In an automated recycling facility, waste items travel along a high-speed conveyor belt under an inspection camera towards pneumatic or mechanical diverters. 
- **The Challenge:** To correctly sort items into their respective bins, the inference pipeline must classify each item *before* it passes the diverter. If inference latency spikes or frames are dropped, items reach the sorting gates unclassified and end up in the wrong bin.
- **Conveyor Setup:** 
  - 1 camera overseeing **4 parallel belt lanes**.
  - Fixed inspection zone per lane ($320 \times 240$ px ROI).
  - Target camera frame rate: **120 FPS** (or auto-scaled).
  - Real-time deadline budget: **100 ms** (from image capture to diverter decision).
- **Target Hardware:** Laptop / Edge workstation with NVIDIA RTX 4060 GPU.
- **Model:** ResNet-50 fine-tuned on the TrashNet dataset (**6 classes**: *cardboard, glass, metal, paper, plastic, trash*).

---

### 1.2 The Optimization Ladder (Cumulative Stages)

Rather than guessing optimizations, the project uses empirical profiling to identify bottlenecks and eliminate them systematically:

| Level | Name | Strategy | Bottleneck Addressed |
|---|---|---|---|
| **O0** | **Baseline** | CPU-based PIL + Torchvision preproc, FP32, 1 frame/forward, synchronous blocking readback | Reference implementation |
| **O1** | **GPU Preproc** | Crop into pinned host memory buffer, upload raw uint8 tensor, resize & normalize directly on CUDA cores | Eliminates CPU preprocessing & reduces PCIe transfer bandwidth |
| **O2** | **FP16 + Channels Last** | Mixed precision FP16 inference with `channels_last` (NHWC) memory format | Tensor Core acceleration & memory footprint reduction |
| **O3** | **Software Pipelining** | Depth-2 asynchronous double-buffering using CUDA events (`submit()` doesn't block CPU) | Eliminates CPU-GPU synchronization idle gaps |
| **O4** | **Deadline Micro-Batching** | Micro-batching up to 4 frames (16 ROI crops) with a strict 4 ms timeout | Amortizes CUDA kernel launch overhead & maximizes GPU occupancy |

---

### 1.3 Key Measured Results (Benchmark Summary)

Fine-tuning ResNet-50 achieved **96.84% test accuracy** on the held-out TrashNet test split.

#### Bottleneck Profiling (`profile_stages`):
- **O0 Baseline Time Breakdown:** `forward` pass (10.18 ms, ~64%) and `cpu_prep` (5.01 ms, ~31%) dominated frame time (total 15.91 ms).
- **O1 Impact:** Cut CPU preprocessing from **5.01 ms down to 0.12 ms** (total frame time dropped to 8.99 ms).
- **O4 Impact:** Batched execution dropped forward pass from **10.18 ms down to 2.84 ms** per frame equivalent (total frame time **3.27 ms**, ~4.9× speedup in serialized execution).

#### Maximum Capacity Throughput (`stream_bench`):
- **O0 Baseline:** 36.2 FPS
- **O1 GPU Preprocessing:** 100.2 FPS (**2.77×** speedup)
- **O2 FP16:** 101.5 FPS (**2.80×** speedup)
- **O4 Batching:** **282.2 FPS** (**7.79×** speedup, GPU utilization 87%)

---

## 2. How to Run and Interact with the Live Demo

Because GUI windows (`cv2.imshow`) require an active, interactive desktop user session, the demo must be launched from your terminal (PowerShell, Command Prompt, or VS Code terminal).

### Step 1: Open Your Terminal
Open PowerShell, CMD, or the VS Code integrated terminal and navigate to the project directory:
```powershell
cd e:\All-code\highperformance\revision2
```

---

### Step 2: Launch the Demo

#### Option A: Standard Simulation Belt Demo (Recommended)
This runs the pre-rendered 4-lane conveyor belt simulation with ground truth tracking:
```powershell
python -m src.demo
```

#### Option B: Compare More Ladder Rungs
Compare baseline O0, intermediate O2 (FP16), and O4 (batching):
```powershell
python -m src.demo --configs O0 O2 O4
```

#### Option C: Live Webcam Mode
Hold real waste items (plastic bottle, paper, soda can, cardboard) in front of your camera:
```powershell
python -m src.demo --source webcam:0
```

---

### Step 3: Interacting with the Demo Window

> [!IMPORTANT]
> **Click on the OpenCV window** titled `"Waste sorting station"` so it receives active keyboard focus. Pressing keys in the terminal will not trigger actions—the keystrokes must be directed into the visual window.

#### Controls / Hotkeys:
| Key | Action | Description |
|---|---|---|
| `1` | **Switch to Engine 1** | By default switches to `O0_baseline` |
| `2` | **Switch to Engine 2** | By default switches to `O4_batching` (or next configured engine) |
| `3` .. `N` | **Switch Engine** | Select corresponding engine if more configs were passed via `--configs` |
| `r` | **Reset Stats** | Flushes queue and restarts rolling averages |
| `s` | **Save Screenshot** | Saves a timestamped `.png` snapshot of current belt + HUD |
| `q` or `Esc` | **Quit** | Closes the demo cleanly |

---

### Step 4: Reading the Live HUD Overlay

The semi-transparent black overlay in the top-left corner displays real-time telemetry:

1. **`ENGINE`**: Currently active optimization pipeline (e.g. `O0_baseline` vs `O4_batching`).
2. **`processed`**: Sustainable frames per second delivered by the inference worker.
3. **`dropped`**: Percentage of camera frames dropped due to queue saturation (Green if $<1\%$, Red if dropped).
4. **`latency p50/p95`**: Median and 95th-percentile capture-to-decision time in milliseconds.
5. **`within budget`**: Percentage of frames processed within the 100 ms diverter deadline.
6. **`GPU util`**: Current GPU processing load sampled from `nvidia-smi`.
7. **`accuracy`**: Live accuracy on items aligned in the inspection zone compared to simulated photo-eye ground truth.

---

## 3. Directory & Artifacts Reference

- **Model Checkpoint:** `checkpoints/resnet50.pt`
- **Training Report:** `results/train_resnet50.json`
- **Bottleneck Analysis:** `results/bottleneck.json`
- **Benchmark Raw Data:** `results/raw/*.json`
- **Summary Metrics:** `results/summary.csv` and `results/summary.md`
- **Visual Plots:**
  - Capacity & Speedup: `results/figures/fig_ladder_throughput.png`
  - Real-Time Paced Analysis: `results/figures/fig_realtime.png`
  - Per-Stage Bottlenecks: `results/figures/fig_bottleneck.png`

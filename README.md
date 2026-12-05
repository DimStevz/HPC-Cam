# Real-Time Waste Sorting on a Conveyor Belt: Bottleneck-Driven GPU Optimization

A simulated multi-lane sorting station classifies TrashNet items (cardboard, glass, metal, paper, plastic, trash) under a real-time deadline. The project profiles the inference pipeline, removes the measured bottlenecks step by step, and demonstrates the result in a live OpenCV application.

---

## 1. Use case

| Item | Definition |
| --- | --- |
| Problem | A recycling line must decide the material class of each item before it reaches the diverter. A pipeline that cannot keep up with the camera drops frames or decides too late, and the item is mis-sorted. |
| Scenario | One camera above 4 parallel belt lanes. Each lane has a fixed inspection zone. Every frame yields 4 crops that must be classified. |
| Requirement | Sustain the camera rate with no dropped frames, and decide within the latency budget (capture to result). |
| Hardware | One NVIDIA RTX 4060 Laptop GPU. |
| Model | ResNet-50 (ImageNet pretrained), fine-tuned on TrashNet. Optional: MobileNetV3-Large for a speed/accuracy comparison. |

Scenario parameters are assumptions, set in `src/config.py`:

| Parameter | Default | Meaning |
| --- | --- | --- |
| `LANES` | 4 | lanes per camera |
| `DEFAULT_FPS` | 120 | camera frame rate (`--fps auto` sets 1.5x the O0 capacity instead) |
| `DEFAULT_BUDGET_MS` | 100 | capture-to-decision deadline. Example derivation: diverter 0.30 m after the zone, belt 1.0 m/s gives 300 ms, minus 200 ms actuator and margin |
| Frame / zone | 1280x720 / 320x240 | 4:3 zone matches TrashNet images |

Change these to match a real line. The camera rate and budget should come from belt speed and diverter distance, not from what makes the baseline look bad.

---

## 2. Mapping to the project requirements

| Requirement | How it is met |
| --- | --- |
| Practical objective and clear use case | Section 1: real-time sorting with a deadline, a specific application, a specific device. |
| Bottleneck analysis with measurable improvement | `src.profile_stages` attributes per-frame time to stages (CPU prep, H2D, GPU preprocessing, forward, readback). `src.stream_bench` compares the ladder O0 to O4 on capacity, dropped frames, latency percentiles, deadline hit rate, GPU/CPU utilisation, and accuracy retained. |
| Working demonstration | `src.demo`: live OpenCV application with overlay, live HUD, and live switching between baseline and optimized pipelines on the same stream. |

---

## 3. Optimisation ladder (cumulative)

| ID | Change | Targets |
| --- | --- | --- |
| O0 | Baseline: per frame, PIL + torchvision preprocessing on CPU, FP32, one frame per forward, blocking readback | reference |
| O1 | Crop into pinned uint8 buffer, upload uint8, resize + normalise on the GPU | CPU preprocessing, transfer volume |
| O2 | FP16 + channels_last | forward pass |
| O3 | Async submit with CUDA events, depth-2 software pipelining, double-buffered pinned memory | CPU/GPU idle gaps |
| O4 | Deadline micro-batching across frames (up to 4 frames = 16 crops, max wait 4 ms) | kernel-launch overhead, low GPU occupancy at batch 4 |
| O4m | (optional) O4 with MobileNetV3-Large | forward pass, at an accuracy cost |

Which steps matter is decided by `profile_stages`, not assumed. If a stage turns out to be small in the baseline profile, the step that targets it will show a small gain, and that is a valid result.

Evidence from the earlier CIFAR-10 benchmark (archived in `legacy_cifar/`): in the GPU run 40.5 s of 42.3 s was data wait and 0.78 s was compute, so the data pipeline, not the GPU, was the bottleneck. That benchmark also mislabeled 200-image quick runs as "full test set". The new pipeline does not use DataLoader worker processes, which removes the Windows spawn cost that dominated those runs.

---

## 4. Setup

Requirements: Python 3.10+, PyTorch with CUDA and torchvision already installed (do not reinstall), RTX 4060.

```bash
pip install -r requirements.txt
```

Dataset: download TrashNet (`garythung/trashnet`, `dataset-resized.zip`) and extract so that this layout exists:

```
data/trashnet/cardboard/*.jpg
data/trashnet/glass/*.jpg
data/trashnet/metal/*.jpg
data/trashnet/paper/*.jpg
data/trashnet/plastic/*.jpg
data/trashnet/trash/*.jpg
```

Before measuring: plug in the laptop, select the High/Ultimate Performance power plan, close other GPU-heavy applications. Thermal or power throttling changes the numbers.

---

## 5. Workflow

```bash
python -m src.env_check                 # writes results/env.json
python -m src.train                     # fine-tune ResNet-50 -> checkpoints/resnet50.pt
python -m src.profile_stages            # bottleneck analysis -> results/bottleneck.json
python -m src.stream_bench --fps auto   # or --fps 120; all ladder rungs, max + paced modes
python -m src.analyze                   # tables + figures in results/
python -m src.demo                      # live demo, keys 1/2 switch O0 / O4
```

Optional MobileNetV3 comparison:

```bash
python -m src.train --arch mobilenet_v3_large
python -m src.stream_bench --configs O0 O4 O4m --fps 120
```

Demo options: `--configs O0 O2 O4` for more engines, `--source webcam:0` to hold a real item in the box, `--fps`, `--budget-ms`, `--scale`. Keys: `1..N` switch engine, `r` reset stats, `s` screenshot, `q`/Esc quit.

---

## 6. Metrics

| Metric | Mode | Meaning |
| --- | --- | --- |
| `throughput_fps` | max | sustained frames/s with back-pressure (capacity) |
| `speedup` | max | capacity relative to O0 |
| `drop_rate` | paced | share of camera frames lost because the queue was full |
| `deadline_hit` | paced | share of offered frames decided within the budget (dropped frames count as misses) |
| `lat_ms_p50/p95/p99` | paced | capture-to-result latency |
| `accuracy_aligned`, `acc_delta_pp` | both | accuracy on frames where an item is aligned with the zone, and change relative to O0 (FP16 or preprocessing drift) |
| `gpu_util_mean`, `cpu_util_mean`, `gpu_peak_mem_mb` | both | resource use |

`max` mode latency is queue-dominated and is not a real-time metric. Use `paced` mode for latency and drops.

---

## 7. Layout

```
src/config.py          scenario + ladder configuration
src/data.py            TrashNet listing, deterministic 70/15/15 split
src/train.py           fine-tuning
src/sim_belt.py        belt simulator (pre-rendered frames + ground truth)
src/pipeline.py        BaselineEngine, OptimizedEngine, build_engine
src/stream.py          real-time runtime (source thread, queue, batching, pipelining)
src/sysmon.py          GPU/CPU utilisation sampler
src/profile_stages.py  bottleneck analysis
src/stream_bench.py    ladder benchmark
src/analyze.py         summary tables and figures
src/demo.py            OpenCV live demo
legacy_cifar/          archived CIFAR-10 benchmark (previous version)
```

---

## 8. Known limitations

- The belt is simulated from held-out TrashNet photos on a synthetic background. Accuracy on real belt footage will differ, and TrashNet has few "trash" samples.
- The inspection-zone trigger is simulated (item alignment from ground truth). A real line would use a photo-eye or a detector.
- Status of this revision: the code was written without access to the RTX 4060. The simulator, runtime, data split, analysis and HUD were tested with synthetic inputs. The GPU engines, training and profiling scripts were only syntax-checked and have never been executed. No results are included. Expect to fix small issues on the first run.

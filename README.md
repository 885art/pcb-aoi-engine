# PCB AOI High-Performance Defect Detection Engine

[![CI (Ruff Lint & Pytest)](https://github.com/885art/pcb-aoi-engine/actions/workflows/ci.yml/badge.svg)](https://github.com/885art/pcb-aoi-engine/actions/workflows/ci.yml)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-blue)](pyproject.toml)
[![CUDA 12.4 / TensorRT 10.16](https://img.shields.io/badge/CUDA%2012.4-TensorRT%2010.16-76B900)](Dockerfile)
[![FastAPI + Prometheus](https://img.shields.io/badge/FastAPI-Prometheus-009688)](src/api/main.py)

An end-to-end **Automated Optical Inspection (AOI)** system engineered for high-resolution Printed Circuit Board (PCB) defect detection — spanning **leak-free motherboard group splitting**, **overlapping tiled YOLOv11s + SAHI evaluation**, **TensorRT FP16 / INT8 PTQ acceleration**, and a **containerized GPU-sliced FastAPI + Prometheus inference microservice**.

---

## 1. Problem Statement & Industrial AOI Challenge

Industrial PCB inspection images are typically **5–7 Megapixels** (`2240×2016` to `3056×2464` in PKU-Market-PCB), whereas critical copper/solder defects (`missing_hole`, `mouse_bite`, `open_circuit`, `short`, `spur`, `spurious_copper`) average only **~64×63 pixels** (~0.08% of the board area).

- **Why naive downscaling fails**: Resizing a `3056×2464` PCB directly to `640×640` shrinks a `40 px` defect down to ~`8 px`, destroying copper-trace edges and causing both missed tiny defects and severe false positives (`260 FP` on 120 unseen boards).
- **Why standard SAHI is too slow for inline AOI**: Running PyTorch FP32 sequentially over ~25 SAHI tiles takes **203.27 ms/board**, largely bottlenecked by CPU tile copying, host-device transfers, and PyTorch kernel launch overhead.
- **Our Solution**:
  1. **Strict Zero-Leakage Data Pipeline**: Group-split by **PCB Motherboard Template ID** before tiling + Train-only INT8 calibration set.
  2. **Tiled YOLOv11s + Class-Aware NMS-IOS**: Cuts full-board false positives by **74.2%** (`260 → 67`), lifting Precision by **+21.07%** and F1 by **+13.09%** on unseen motherboards.
  3. **GPU-Sliced TensorRT INT8 Microservice**: Uploads the full high-res PCB to VRAM once, slices 640×640 tiles directly on GPU, and pipelines native TensorRT `execute_async_v3` calls with zero mid-loop CPU synchronization — accelerating full-board inference from **203.27 ms → 47.18 ms P50 (4.3× faster)** inside Docker on RTX 4090.

---

## 2. System Architecture

```mermaid
flowchart LR
    A["High-Res PCB Image\n(2240x2016 ~ 3056x2464)"] --> B["FastAPI Service\n(Uvicorn --workers 1)"]
    B --> C["Single Full-Image Upload\nto GPU VRAM (RGB Norm)"]
    C --> D["In-VRAM 640x640\nOverlapping Slicer (20%)"]
    D --> E["Native TensorRT 10.16\nINT8 / FP16 Async Stream\n(Fallback: ONNX CUDA)"]
    E --> F["GPU Vectorized Filter +\nFull-Image Coord Projection"]
    F --> G["Class-Aware NMS-IOS\n(IOS >= 0.50, IoU >= 0.50)"]
    G --> H["JSON Defect Report\n(Class, Conf, Pixel BBox, Latency)"]
    B --> I["Prometheus /metrics\n(RPS, Latency Histogram, Defect Counters)"]
```

---

## 3. Phase 1: Leak-Free Motherboard Group Split & Tiling Pipeline

Dataset: **PKU-Market-PCB** (693 full-resolution images, 693 1:1 Pascal VOC XMLs, 2,953 ground-truth defects across 6 classes; `rotation/` excluded to prevent angle-variant leakage).

### Strict Anti-Leakage Guarantees ([scripts/prepare_pcb_tiles.py](scripts/prepare_pcb_tiles.py))
- **Motherboard-Level Group Split (Before Tiling)**: Images are grouped strictly by PCB Template ID prefix (`01, 04–12`) so the exact same PCB layout never appears in two splits (`Train ∩ Val = ∅`, `Train ∩ Test = ∅`, `Val ∩ Test = ∅`).
- **640×640 Overlapping Tiling**: `stride = 512` (20% overlap = `128 px`, larger than median defect size `64 px`), with edge clamping (no black padding). Clipped boxes require `visibility >= 0.40` and `>= 4 px` (verified **100%** of all 2,953 GT defects retained).
- **Controlled Negative Background Sampling**: Keeps 13–17% pure-background negative tiles stratified across motherboards to suppress false positives without diluting training gradients.
- **Train-Only INT8 PTQ Calibration Set**: 256 stratified tiles (223 positive balanced across all 6 classes + 33 background) sampled **exclusively from `train`** (`data/processed/pcb_calib.yaml`), guaranteeing 0% `val`/`test` exposure during TensorRT INT8 calibration.

| Split | Motherboard IDs | Orig Images | Total 640×640 Tiles | Positive Tiles | Background Neg Tiles | Tiled BBoxes |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Train** | `01, 04, 05, 06, 07, 08` (6 boards) | 481 (69.4%) | 3,214 | 2,795 | 419 (13.0%) | 3,352 |
| **Val** | `09, 10` (2 boards) | 92 (13.3%) | 897 | 780 | 117 (13.0%) | 964 |
| **Test** | `11, 12` (2 boards) | 120 (17.3%) | 1,133 | 944 | 189 (16.7%) | 1,141 |
| **INT8 Calib** | Subset of Train (`01, 04–08`) | — | **256** | 223 | 33 (12.9%) | 255 |

---

## 4. Phase 2: Model Comparison, SAHI Evaluation & TensorRT Quantization Benchmark

Both models were trained on **NVIDIA GeForce RTX 4090 (24 GB VRAM)** with identical hyperparameters (`yolo11s.pt`, `imgsz=640`, `epochs=60`, `patience=15`, `seed=42`, `flipud=0.5`, `fliplr=0.5`) and identical `6/2/2` motherboard splits.

### Table 1: Full-Image Fair Evaluation on 120 Unseen Test PCBs (Boards `11, 12` | 606 GT Defects)

Evaluated in original full-image pixel coordinates (`conf=0.25, IoU=0.50` for operating-point P/R/F1; `conf=0.01` PR curve for `mAP@50` & `mAP@50-95`).

| Method | Precision | Recall | F1 Score | mAP@50 | mAP@50-95 | TP / FP / FN | Avg Latency (ms/img) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline Full (640 resize)** | 0.6848 | 0.9323 | 0.7897 | 0.8928 | 0.4131 | 565 / 260 / 41 | 26.45 |
| **Tiled YOLOv11s + SAHI (640, ov=0.2, NMS-IOS)** | **0.8955** | **0.9472** | **0.9206** | **0.9131** | **0.4277** | **574 / 67 / 32** | 203.27 |
| **Delta (SAHI vs Baseline)** | **+21.07%** | **+1.49%** | **+13.09%** | **+2.03%** | **+1.46%** | **FP -74.2% / FN -22.0%** | +176.82 ms |

#### Per-Class Breakdown (Recall & AP@50)
| Defect Class | GT | Baseline Recall | SAHI Recall | Δ Recall | Baseline AP@50 | SAHI AP@50 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `missing_hole` | 102 | 0.9118 | **0.9314** | +0.0196 | 0.9267 | 0.9066 |
| `mouse_bite` | 100 | 0.8700 | **0.9700** | **+0.1000** | 0.9089 | **0.9405** |
| `open_circuit` | 101 | 0.9703 | **1.0000** | +0.0297 | 0.9820 | **0.9935** |
| `short` | 101 | 0.9703 | 0.9208 | -0.0495 | 0.9698 | 0.8747 |
| `spur` | 101 | 0.9208 | 0.8911 | -0.0297 | 0.9503 | 0.7959 |
| `spurious_copper` | 101 | 0.9505 | **0.9703** | +0.0198 | 0.6193 | **0.9676** |

> **Honest Error Analysis (`spur` & `short`)**:
> While Tiled + SAHI delivered dramatic gains on tiny edge/island defects (`mouse_bite` Recall **+10.0%**, `open_circuit` **100% Recall**, `spurious_copper` AP@50 **+34.83%**, and overall FP reduced by **74.2%**), `short` (-4.95% Recall) and `spur` (-2.97% Recall, 32 FPs on unseen boards) trailed slightly on full-board evaluation. Inspection shows two concrete causes:
> 1. **Loss of Global Trace Context**: On unseen board layouts (`11, 12`), closely routed parallel buses and legitimate sharp trace corners can resemble a `spur` or `short` inside an isolated `640×640` crop without seeing the surrounding bus symmetry.
> 2. **Residual Overlap-Edge Ambiguity**: Switching SAHI from `NMS+IOU` to `NMS+IOS` raised overall Precision from `0.8052 → 0.8955`, yet a few elongated `spur` predictions split near tile boundaries still require larger overlap or multi-scale context.
>
> **Actionable Future Improvements**: Multi-scale tiling (`640` + `960`), hard-negative mining on defect-free `PCB_USED` templates from training boards, or reference-subtraction (golden-board diff) fusion for `short`/`spur`.

#### Visual Comparisons (Baseline Missed Tiny Defects Rescued by Tiled + SAHI)

![Baseline vs SAHI - Spur](assets/compare_full_vs_sahi_01_11_spur_08.png)
![Baseline vs SAHI - Spurious Copper](assets/compare_full_vs_sahi_02_11_spurious_copper_09.png)
![Baseline vs SAHI - Mouse Bite](assets/compare_full_vs_sahi_03_11_mouse_bite_04.png)

---

### Table 2: Inference Acceleration Benchmark (RTX 4090 | Test 1,133 Tiles | Warmup 50, Runs 300)

Measured with `torch.cuda.synchronize()` wrapping every timed iteration (`batch=1`, `imgsz=640`). Full JSON/Markdown logs: [reports/phase2_benchmark.json](reports/phase2_benchmark.json), [reports/phase2_summary.md](reports/phase2_summary.md).

| Runtime Format | File Size (MB) | mAP@50 | mAP@50-95 | Recall | Pure GPU Mean (ms) | E2E P50 (ms) | E2E P95 (ms) | E2E P99 (ms) | E2E FPS | Speedup (GPU / E2E) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **PyTorch FP32 (`.pt`)** | 18.29 | 0.9573 | 0.4806 | 0.9571 | 4.97 | 5.55 | 7.39 | 9.57 | 171.5 | 1.00× / 1.00× |
| **ONNX Runtime CUDA (`.onnx`)** | 36.18 | **0.9619** | **0.4815** | 0.9604 | 4.16 | 4.30 | 5.53 | 6.15 | 223.0 | 1.19× / 1.30× |
| **TensorRT FP16 (`.engine`)** | 20.81 | 0.9618 | 0.4812 | **0.9606** | **0.89** | **1.27** | **1.56** | **1.75** | **763.2** | **5.58× / 4.45×** |
| **TensorRT INT8 (`.engine`)** | **10.88** | 0.9560 | 0.4700 | 0.9559 | **0.75** | **1.12** | **1.33** | **1.45** | **864.7** | **6.62× / 5.04×** |

#### CUDA 12.4 Compatibility Troubleshooting Log
During Phase 2–3 dependency locking on `PyTorch 2.6.0+cu124`, three real-world version traps were diagnosed and permanently resolved in [requirements.txt](requirements.txt):
1. **TensorRT 11 (CUDA 13) breaking change**: Default `pip install tensorrt` pulled `11.5` (`tensorrt_cu13`), which removed legacy PTQ `BuilderFlag.INT8`/`FP16` and `int8_calibrator`. Resolved by pinning **`tensorrt-cu12==10.16.1.11`**.
2. **ONNX Runtime silent CPU fallback**: `onnxruntime-gpu==1.32.0` required CUDA 13 (`libcublasLt.so.13`) and fell back to CPU. Resolved by pinning **`onnxruntime-gpu==1.23.2`** (CUDA 12 + cuDNN 9) with `ort.preload_dlls()`.
3. **ONNX IR version & `sympy` solver conflict**: `onnx==1.23.2` emitted IR v14 (unsupported by ORT 1.23.2 max IR v11), and `onnxslim==0.1.100` conflicted with PyTorch's `sympy==1.13.1`. Resolved by pinning **`onnx==1.19.1`** and **`onnxslim==0.1.57`** for clean single-pass Docker builds.

---

## 5. Phase 3: Production GPU-Sliced FastAPI Service & Docker Deployment

### Live Container Full-Image Benchmark (20 Unseen Test PCBs: `2282×2248` & `2529×2530`, 25 Tiles/Board)
| Pipeline | Backend | Full-Board Server P50 | Full-Board Server Mean | HTTP E2E RTT P50 | Speedup vs PyTorch+SAHI |
| :--- | :--- | :---: | :---: | :---: | :---: |
| Phase 2 Research Pipeline | PyTorch FP32 + SAHI | 200.17 ms | 203.27 ms | — | 1.00× |
| **Phase 3 Docker GPU Service** | **Native TensorRT INT8 (In-VRAM Slicer)** | **47.18 ms** | **51.60 ms** | **76.04 ms** | **4.31× (P50)** |

> Server breakdown (25 tiles/board): `preprocess 2.68 ms` + `infer 48.63 ms` + `postprocess 0.29 ms` | PyTorch VRAM footprint: **25.5 MB**.

### One-Command Docker GPU Deployment
Hardware-specific `.engine` files are **never baked into the Docker image**. Instead, `./models` is bind-mounted at runtime, and [scripts/entrypoint.sh](scripts/entrypoint.sh) automatically verifies TensorRT deserialization compatibility against the container's GPU/TensorRT version (rebuilding from `yolo11s_pcb_tiled.pt` in-place if missing or `REBUILD_ENGINE=1`).

```bash
# 1. Build CUDA 12 + TensorRT 10.16 image
docker compose build

# 2. Launch FastAPI GPU service (single Uvicorn worker to prevent CUDA context duplication)
docker compose up -d --wait

# Optional: Launch with Prometheus monitoring stack (UI on http://localhost:9090)
docker compose --profile monitoring up -d

# 3. Stop and release GPU memory
docker compose down
```

### API Usage Examples

```bash
# Health check (backend, GPU status, VRAM, warmup status)
curl -s http://localhost:8000/health | jq

# Predict defects on a high-resolution PCB image
curl -s -X POST "http://localhost:8000/predict?conf_threshold=0.25&ios_threshold=0.50" \
  -F "file=@data/raw/PCB_DATASET/images/Missing_hole/11_missing_hole_01.jpg" | jq

# Scrape Prometheus metrics
curl -s http://localhost:8000/metrics | grep "^pcb_aoi_"
```

### Local Lint & CI Testing (CPU-Only Mock Engine)
```bash
.venv/bin/ruff check .
.venv/bin/pytest -v
```

---

## 6. Project Structure

```text
pcb-aoi-engine/
├── .github/workflows/ci.yml          # GitHub Actions CI (ruff check + CPU-only pytest)
├── assets/                           # Visual comparison figures (Baseline vs SAHI zoom-ins)
├── monitoring/prometheus.yml         # Prometheus scrape config for /metrics
├── reports/
│   ├── phase2_benchmark.json         # Structured Phase 2 evaluation & acceleration data
│   └── phase2_summary.md             # Detailed Phase 2 Markdown report
├── scripts/
│   ├── prepare_pcb_tiles.py          # Phase 1: Group-split + multiprocessing 640x640 tiling + INT8 calib
│   ├── prepare_pcb_full.py           # Phase 2: Symlink full-image baseline YOLO dataset
│   ├── train_yolo.py                 # Reproducible YOLOv11s trainer (full & tiled modes)
│   ├── eval_full_image.py            # 120 unseen Test PCBs fair comparison + visual plots
│   ├── export_and_benchmark.py       # Reusable ONNX/TRT-FP16/TRT-INT8 exporter & latency benchmark
│   └── entrypoint.sh                 # Container TensorRT engine compatibility check / auto-rebuild
├── src/
│   ├── api/
│   │   ├── main.py                   # FastAPI app (lifespan warmup, /health, /predict, /metrics)
│   │   └── schemas.py                # Pydantic request/response contracts
│   └── inference/
│       ├── tiling.py                 # Pure-NumPy tiling grid, box projection & Class-Aware NMS-IOS
│       └── engine.py                 # GPU-sliced TensorRT execute_async_v3 + ONNX CUDA fallback
├── tests/
│   ├── test_tiling_and_split.py      # Tiling coverage, coord projection, NMS-IOS & zero-leakage tests
│   └── test_api.py                   # FastAPI /health, /predict, /metrics tests (Mock engine)
├── Dockerfile                        # CUDA 12.6 runtime + Ubuntu 24.04 + locked Python 3.12 venv
├── docker-compose.yml                # NVIDIA GPU passthrough + healthcheck + optional Prometheus
├── pyproject.toml                    # Ruff & Pytest configuration
├── requirements.txt                  # Locked CUDA 12.4 + TensorRT 10.16 + FastAPI dependencies
└── README.md
```

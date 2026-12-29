# PCB AOI High-Performance Defect Detection Engine

[![CI (Ruff Lint & Pytest)](https://github.com/885art/pcb-aoi-engine/actions/workflows/ci.yml/badge.svg)](https://github.com/885art/pcb-aoi-engine/actions/workflows/ci.yml)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-blue)](pyproject.toml)
[![CUDA 12.4 / TensorRT 10.16](https://img.shields.io/badge/CUDA%2012.4-TensorRT%2010.16-76B900)](Dockerfile)
[![FastAPI + Prometheus](https://img.shields.io/badge/FastAPI-Prometheus-009688)](src/api/main.py)

An end-to-end **Automated Optical Inspection (AOI)** system engineered for high-resolution Printed Circuit Board (PCB) defect detection — covering **leak-free motherboard group splitting**, **validation-driven SAHI postprocessing selection**, **TensorRT FP16 / INT8 PTQ acceleration with full-image accuracy verification**, **evidence-backed visual error auditing**, and a **containerized GPU-sliced FastAPI + Prometheus inference microservice**.

---

### Phase 4 at a glance (all measured on one RTX 4090, desktop apps running)

| | Before (Phase 3) | After (Phase 4) |
| :--- | :---: | :---: |
| Full board, in memory, mean | 35.3 ms | **11.4 ms** Python, **9.9 ms** C++ |
| HTTP throughput, 8 clients | 17.1 boards/s | **98.1 boards/s** |
| HTTP p95 latency, 8 clients | 874 ms | **85 ms** |
| `/health` p95 during that load | 185 ms | **2.2 ms** |
| Test accuracy (P / R / mAP@50) | 0.8925 / 0.9455 / 0.9119 | 0.8925 / 0.9455 / 0.9116 |

Details: [section 6](#6-phase-4-production-upgrade). Interview notes (Chinese): [docs/INTERVIEW_QA.md](docs/INTERVIEW_QA.md). Failure cases: [docs/failure_cases.html](docs/failure_cases.html) (download and open).

---

## 1. Problem Statement & Industrial AOI Challenge

Industrial PCB inspection images are typically **5–7 Megapixels** (`2240×2016` to `3056×2464` in PKU-Market-PCB), whereas critical copper/solder defects (`missing_hole`, `mouse_bite`, `open_circuit`, `short`, `spur`, `spurious_copper`) average only **~64×63 pixels** (~0.08% of the board area).

- **Why naive downscaling fails**: Resizing a `3056×2464` PCB directly to `640×640` shrinks a `40 px` defect down to ~`8 px`, blurring copper-trace boundaries and producing severe false positives (`260 FP` on 120 unseen Test boards, `Precision = 0.6848`).
- **Why off-the-shelf SAHI is too slow for inline AOI**: Running PyTorch FP32 sequentially over ~25 SAHI tiles takes **166.72 ms/board** (in-memory, `conf=0.25`) due to per-tile CPU copying, host-device transfers, and PyTorch launch overhead.
- **Our End-to-End Solution**:
  1. **Zero-Leakage Data Pipeline**: Group-split by **PCB Motherboard Template ID** before tiling + Train-only INT8 PTQ calibration set + postprocessing rule selected strictly on **Validation** boards (`09, 10`).
  2. **Tiled YOLOv11s + Class-Aware NMS-IOS**: Cuts full-board false positives by **74.2%** (`260 → 67`), raising Precision by **+21.07%** and F1 by **+13.09%** on unseen Test motherboards (`11, 12`).
  3. **GPU-Sliced TensorRT FP16/INT8 Microservice**: Uploads the full high-res PCB to VRAM once, slices 640×640 tiles directly on GPU, and pipelines native TensorRT `execute_async_v3` calls with zero mid-loop CPU sync — achieving **4.95× in-memory speedup** (`166.72 ms → 33.66 ms` at identical `conf=0.25`) while matching SAHI full-image accuracy (`mAP@50 0.9119 vs 0.9131`, `Recall 0.9455 vs 0.9472`).

---

## 2. System Architecture

```mermaid
flowchart LR
    C["Inspection stations"] -->|"POST /predict"| G{"Queue full?"}
    subgraph API["FastAPI, one worker"]
        G -->|"yes"| R["503 + Retry-After"]
        G -->|"no"| D["Decode threads\nJPEG + image quality"]
        D --> Q["Micro-batcher\nmax 4 boards, 4 ms, 2 s deadline"]
        Q --> E
        subgraph E["GPU thread: Python or C++ core"]
            direction TB
            E1["Upload each board once"] --> E2["Slice 640x640 tiles in VRAM"]
            E2 --> E3["TensorRT FP16, up to 32 tiles per run"]
            E3 --> E4["GPU threshold filter"] --> E5["Class-aware NMS-IOS"]
        end
        E --> J["JSON defects"]
        E --> M["Drift monitor\nPSI, yield, brightness, sharpness"]
    end
    M --> P["Prometheus\n9 alert rules"] --> F["Grafana dashboard"]
```

---

## 3. Phase 1: Leak-Free Motherboard Group Split & Tiling Pipeline

Dataset: **PKU-Market-PCB** (693 full-resolution images, 693 1:1 Pascal VOC XMLs, 2,953 ground-truth defects across 6 classes; `rotation/` excluded to prevent angle-variant leakage).

### Anti-Leakage Guarantees ([scripts/prepare_pcb_tiles.py](scripts/prepare_pcb_tiles.py))
- **Motherboard-Level Group Split (Before Tiling)**: Images are partitioned strictly by PCB Template ID prefix (`01, 04–12`) so no motherboard spans splits (`Train ∩ Val = ∅`, `Train ∩ Test = ∅`, `Val ∩ Test = ∅`).
- **640×640 Overlapping Tiling**: `stride = 512` (20% overlap = `128 px`, larger than median defect size `64 px`), with edge clamping (no black padding). Clipped boxes require `visibility >= 0.40` and `>= 4 px` (verified **100%** of all 2,953 GT defects retained).
- **Controlled Negative Background Sampling**: Retains 13–17% pure-background negative tiles stratified across motherboards to suppress false positives without diluting training gradients.
- **Train-Only INT8 PTQ Calibration Set**: 256 stratified tiles (223 positive balanced across all 6 classes + 33 background) sampled **exclusively from `train`** (`data/processed/pcb_calib.yaml`), guaranteeing 0% `val`/`test` exposure during TensorRT INT8 calibration.

| Split | Motherboard IDs | Orig Images | Total 640×640 Tiles | Positive Tiles | Background Neg Tiles | Tiled BBoxes |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Train** | `01, 04, 05, 06, 07, 08` (6 boards) | 481 (69.4%) | 3,214 | 2,795 | 419 (13.0%) | 3,352 |
| **Val** | `09, 10` (2 boards) | 92 (13.3%) | 897 | 780 | 117 (13.0%) | 964 |
| **Test** | `11, 12` (2 boards) | 120 (17.3%) | 1,133 | 944 | 189 (16.7%) | 1,141 |
| **INT8 Calib** | Subset of Train (`01, 04–08`) | — | **256** | 223 | 33 (12.9%) | 255 |

---

## 4. Phase 2: Validation Selection, Full-Image Evaluation & Acceleration Benchmark

Both models were trained on **NVIDIA GeForce RTX 4090 (24 GB VRAM)** with identical hyperparameters (`yolo11s.pt`, `imgsz=640`, `epochs=60`, `patience=15`, `seed=42`, `flipud=0.5`, `fliplr=0.5`) and identical `6/2/2` motherboard splits.

### 4.1 Postprocessing Rule Selection on Validation Boards (`09, 10` | 92 Full-Res PCBs, 467 GT)

To avoid tuning hyperparameters on the Test set, tile-merging strategies were compared strictly on the **Validation** boards (`conf=0.25, IoU=0.50` for P/R/F1; `conf=0.01` PR curve for mAP):

| Val Postprocessing Strategy (92 Val PCBs) | Precision | Recall | F1 Score | mAP@50 | mAP@50-95 | TP / FP / FN |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| SAHI `NMS + IOU (0.50)` | 0.6957 | **0.9743** | 0.8118 | 0.9303 | 0.4827 | 455 / 199 / 12 |
| **SAHI `NMS + IOS (0.50)` (Selected)** | **0.7640** | 0.9636 | **0.8523** | **0.9344** | **0.4850** | **450 / 139 / 17** |

`NMS + IOS` (Intersection over Smaller area) eliminates **30.2%** of partial-slice boundary duplicate FPs on Val (`199 → 139`) while improving F1 (`+4.05%`), mAP@50 (`+0.41%`), and mAP@50-95 (`+0.23%`), and was locked before Test evaluation.

---

### 4.2 Full-Image Evaluation on 120 Unseen Test PCBs (Boards `11, 12` | 606 GT Defects)

Evaluated in original full-image pixel coordinates using the exact same evaluator across Baseline, PyTorch+SAHI, and our Phase 3 GPU-sliced Deploy Engines ([scripts/eval_full_image.py](scripts/eval_full_image.py), [scripts/validate_deploy_engine.py](scripts/validate_deploy_engine.py)):

| Pipeline | Precision | Recall | F1 Score | mAP@50 | mAP@50-95 | TP / FP / FN | Board 11 (F1 / mAP50) | Board 12 (F1 / mAP50) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline Full (640 resize)** | 0.6848 | 0.9323 | 0.7897 | 0.8928 | 0.4131 | 565 / 260 / 41 | — | — |
| **Tiled PyTorch FP32 + SAHI (`NMS-IOS`)** | 0.8955 | **0.9472** | **0.9206** | **0.9131** | **0.4277** | 574 / 67 / 32 | — | — |
| **Deploy Engine TensorRT FP16 (Default)** | 0.8925 | 0.9455 | 0.9183 | 0.9119 | 0.4271 | 573 / 69 / 33 | 0.8921 / 0.8791 | 0.9450 / 0.9402 |
| **Deploy Engine TensorRT INT8 (PTQ)** | **0.9316** | 0.8993 | 0.9152 | 0.8976 | 0.4097 | 545 / 40 / 61 | 0.8844 / 0.8738 | 0.9453 / 0.9335 |

> **Production Precision Decision (Why `FP16` is Default, Not `INT8`)**:
> End-to-end full-image validation exposed an important real-world quantization trade-off that tile-level mAP alone hid:
> - **Deploy TensorRT FP16** faithfully reproduces PyTorch+SAHI accuracy (`mAP@50 0.9119 vs 0.9131`, `Recall 0.9455 vs 0.9472`, within ~0.1%) while accelerating full-image inference **4.95×**.
> - **Deploy TensorRT INT8** shifts predicted confidences slightly lower, reducing FPs (`69 → 40`, Precision `0.9316`) at the cost of **-4.62% Recall** (`0.9455 → 0.8993`) at `conf=0.25` for only `2.1 ms` additional speedup (`31.54 ms vs 33.66 ms`).
> - Because escaping defects (low Recall) are far costlier than 2 ms in manufacturing AOI, **`MODEL_PRECISION=fp16` is the production default** in [docker-compose.yml](docker-compose.yml), while `MODEL_PRECISION=int8` (`10.88 MB`) remains configurable for memory-constrained edge devices.

#### Per-Class Breakdown (Baseline vs Tiled + SAHI on 120 Unseen Test PCBs)
| Defect Class | GT | Baseline Recall | SAHI Recall | Δ Recall | Baseline AP@50 | SAHI AP@50 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `missing_hole` | 102 | 0.9118 | **0.9314** | +0.0196 | 0.9267 | 0.9066 |
| `mouse_bite` | 100 | 0.8700 | **0.9700** | **+0.1000** | 0.9089 | **0.9405** |
| `open_circuit` | 101 | 0.9703 | **1.0000** | +0.0297 | 0.9820 | **0.9935** |
| `short` | 101 | 0.9703 | 0.9208 | -0.0495 | 0.9698 | 0.8747 |
| `spur` | 101 | 0.9208 | 0.8911 | -0.0297 | 0.9503 | 0.7959 |
| `spurious_copper` | 101 | 0.9505 | **0.9703** | +0.0198 | 0.6193 | **0.9676** |

---

### 4.3 Evidence-Backed Error Analysis (`spur` & `short` on Deploy TensorRT FP16)

Rather than speculating about why `spur` and `short` scored lower AP@50 on unseen boards, every single FP and FN from **Deploy TensorRT FP16** on Test boards `11` & `12` was programmatically categorized and visually inspected ([reports/deploy_validation_audit.json](reports/deploy_validation_audit.json)):

| Class | Total FP | FP Root-Cause Breakdown | Total FN | FN Root-Cause Breakdown |
| :--- | :---: | :--- | :---: | :--- |
| **`short`** | **10** (B11: 5, B12: 5) | **8 / 10 (80.0%)** `IoU < 0.50` box localization on real `short` GT;<br>2 / 10 (20.0%) confused with `spur`;<br>**0 / 10 background false alarms** | **8** (B11: 4, B12: 4) | **8 / 8 (100%)** `low_iou_localization (<0.50)` on real `short`;<br>**0 / 8 completely missed** |
| **`spur`** | **34** (B11: 26, B12: 8) | **19 / 34 (55.9%)** cross-class confusion on `spurious_copper` GT;<br>**12 / 34 (35.3%)** `IoU < 0.50` tight/partial box on real `spur` GT;<br>2 / 34 confused with `short`;<br>**only 1 / 34 (2.9%) background false alarm** | **12** (B11: 7, B12: 5) | **11 / 12 (91.7%)** `low_iou_localization (<0.50)` on real `spur`;<br>1 / 12 misclassified as `mouse_bite`;<br>**0 / 12 completely missed** |

**What visual inspection of the error crops reveals**:
1. **Zero completely missed `short` or `spur` defects**: Every single `short` FN (8/8) and 11/12 `spur` FNs were actually detected directly on top of the true defect, but scored `0.28 ≤ IoU < 0.50` (typically `0.45–0.49`, e.g., `12_short_06 IoU=0.499`, `11_short_07 IoU=0.47`, `11_spur_09 IoU=0.46`) because PKU-PCB manual GT boxes around bridges/elongated spurs vary between wide rectangles and square padding — causing strict `IoU >= 0.50` to double-penalize the same box as both 1 FP and 1 FN.
2. **Cross-class ontology overlap (`spur` vs `spurious_copper`)**: 55.9% of `spur` FPs (19/34) fire on top of a `spurious_copper` defect touching a trace. Adding a targeted class-agnostic suppression pass between `{spur, spurious_copper}` or higher box-loss weight / CIoU tuning is the most direct next step.

![Deploy FP16 Error Audit - Spur](assets/error_audit_spur.png)
![Deploy FP16 Error Audit - Short](assets/error_audit_short.png)

#### Visual Comparisons (Baseline Missed Tiny Defects Rescued by Tiled + SAHI)

![Baseline vs SAHI - Spur](assets/compare_full_vs_sahi_01_11_spur_08.png)
![Baseline vs SAHI - Spurious Copper](assets/compare_full_vs_sahi_02_11_spurious_copper_09.png)
![Baseline vs SAHI - Mouse Bite](assets/compare_full_vs_sahi_03_11_mouse_bite_04.png)

---

### 4.4 Single-Tile Acceleration Benchmark (RTX 4090 | Test 1,133 Tiles | Warmup 50, Runs 300)

Measured with `torch.cuda.synchronize()` wrapping every timed iteration (`batch=1`, `imgsz=640`). Full logs: [reports/phase2_benchmark.json](reports/phase2_benchmark.json), [reports/phase2_summary.md](reports/phase2_summary.md).

| Runtime Format | File Size (MB) | mAP@50 | mAP@50-95 | Recall | Pure GPU Mean (ms) | E2E P50 (ms) | E2E P95 (ms) | E2E P99 (ms) | E2E FPS | Speedup (GPU / E2E) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **PyTorch FP32 (`.pt`)** | 18.29 | 0.9573 | 0.4806 | 0.9571 | 4.97 | 5.55 | 7.39 | 9.57 | 171.5 | 1.00× / 1.00× |
| **ONNX Runtime CUDA (`.onnx`)** | 36.18 | **0.9619** | **0.4815** | 0.9604 | 4.16 | 4.30 | 5.53 | 6.15 | 223.0 | 1.19× / 1.30× |
| **TensorRT FP16 (`.engine`)** | 20.81 | 0.9618 | 0.4812 | **0.9606** | **0.89** | **1.27** | **1.56** | **1.75** | **763.2** | **5.58× / 4.45×** |
| **TensorRT INT8 (`.engine`)** | **10.88** | 0.9560 | 0.4700 | 0.9559 | **0.75** | **1.12** | **1.33** | **1.45** | **864.7** | **6.62× / 5.04×** |

#### CUDA 12.4 Compatibility Troubleshooting Log
During dependency locking on `PyTorch 2.6.0+cu124`, three real-world version traps were diagnosed and resolved in [requirements.txt](requirements.txt):
1. **TensorRT 11 (CUDA 13) breaking change**: Default `pip install tensorrt` pulled `11.5` (`tensorrt_cu13`), which removed legacy PTQ `BuilderFlag.INT8`/`FP16` and `int8_calibrator`. Resolved by pinning **`tensorrt-cu12==10.16.1.11`**.
2. **ONNX Runtime silent CPU fallback**: `onnxruntime-gpu==1.32.0` required CUDA 13 (`libcublasLt.so.13`) and fell back to CPU. Resolved by pinning **`onnxruntime-gpu==1.23.2`** (CUDA 12 + cuDNN 9) with `ort.preload_dlls()`.
3. **ONNX IR version & `sympy` solver conflict**: `onnx==1.23.2` emitted IR v14 (unsupported by ORT 1.23.2 max IR v11), and `onnxslim==0.1.100` conflicted with PyTorch's `sympy==1.13.1`. Resolved by pinning **`onnx==1.19.1`** and **`onnxslim==0.1.57`** for clean single-pass Docker builds.

---

## 5. Phase 3: Apples-to-Apples Full-Image Latency & Docker GPU Service

### 5.1 Apples-to-Apples Full-Image Latency Benchmark (30 Unseen Test PCBs, Identical `conf=0.25`, `NMS-IOS`)

All four pipelines benchmarked on the **exact same 30 Test PCBs** (15× Board 11 `2282×2248` + 15× Board 12 `2529×2530`, 25 tiles/board) at identical **`conf=0.25`**, with `torch.cuda.synchronize()`, reporting both pre-decoded in-memory compute and end-to-end JPEG decode (`cv2.imdecode`) + inference ([scripts/validate_deploy_engine.py](scripts/validate_deploy_engine.py)):

| Pipeline (30 Test PCBs, `conf=0.25`, `NMS-IOS`) | In-Memory Mean (P50) | Speedup (In-Mem) | From-JPEG Mean | Speedup (From-JPEG) |
| :--- | :---: | :---: | :---: | :---: |
| **PyTorch FP32 + SAHI** | 166.72 ms (166.32 ms) | 1.00× | 190.76 ms | 1.00× |
| **Deploy Engine ONNX CUDA** | 133.20 ms (133.07 ms) | 1.25× | 152.53 ms | 1.25× |
| **Deploy Engine TensorRT FP16 (Default)** | **33.66 ms (33.23 ms)** | **4.95×** | **51.89 ms** | **3.68×** |
| **Deploy Engine TensorRT INT8** | **31.54 ms (31.28 ms)** | **5.29×** | **50.58 ms** | **3.77×** |

> **Live Docker Container HTTP Verification** (`docker compose up -d --wait`, 20 unseen Test PCBs via `POST /predict`):
> - Healthcheck ready in **6.2 s** (`vram_allocated_mb: 25.52`, `warmed_up: true`).
> - Container HTTP E2E RTT (including multipart JPEG upload + `cv2.imdecode` + TensorRT inference + JSON serialization): **P50 = 76.04 ms / Mean = 77.91 ms** (server-side compute P50 = **47.18 ms**).

### 5.2 One-Command Docker GPU Deployment
Hardware-specific `.engine` files are **never baked into the Docker image**. Instead, `./models` is bind-mounted at runtime, and [scripts/entrypoint.sh](scripts/entrypoint.sh) verifies TensorRT deserialization compatibility against the container's GPU/TensorRT version (rebuilding from `yolo11s_pcb_tiled.pt` in-place if missing or `REBUILD_ENGINE=1`).

```bash
# 1. Build CUDA 12 + TensorRT 10.16 image
docker compose build

# 2. Launch FastAPI GPU service (default MODEL_PRECISION=fp16; Uvicorn --workers 1)
docker compose up -d --wait

# Optional: Switch to INT8 engine or launch with Prometheus UI (http://localhost:9090)
MODEL_PRECISION=int8 docker compose --profile monitoring up -d

# 3. Stop and release GPU memory
docker compose down
```

### 5.3 API Usage Examples

```bash
# Health check (backend, GPU status, VRAM, warmup status)
curl -s http://localhost:8000/health | jq

# Predict defects on a high-resolution PCB image
curl -s -X POST "http://localhost:8000/predict?conf_threshold=0.25&ios_threshold=0.50" \
  -F "file=@data/raw/PCB_DATASET/images/Missing_hole/11_missing_hole_01.jpg" | jq

# Scrape Prometheus metrics
curl -s http://localhost:8000/metrics | grep "^pcb_aoi_"
```

### 5.4 Local Lint & CI Testing (CPU-Only Mock Engine)
```bash
.venv/bin/ruff check .
.venv/bin/pytest -v
```

---

## 6. Phase 4: Production Upgrade

Raw results are in [reports/phase4/](reports/phase4/). Every latency file records the GPU load of *other* processes just before the run (6–27% here, from desktop applications), so absolute numbers can improve on a dedicated machine. Phase 3 numbers above were measured earlier under different background load; comparisons below only use runs made together.

### 6.1 C++ core vs Python: where the time goes

[cpp/](cpp/) implements preprocessing, tiling, TensorRT execution, filtering and NMS in C++17. CUDA kernels are compiled at start-up with NVRTC, so building needs only `g++` and pip packages. Python and C++ return **identical detections on all 30 benchmark boards** (15 × board 11, 15 × board 12, 25 tiles each).

| Mean ms per board | Python, batch 1 | C++, batch 1 | Python, batch 32 | C++, batch 32 |
| :--- | :---: | :---: | :---: | :---: |
| **End to end (async)** | **35.35** | **33.68** | **11.40** | **9.86** |
| End to end P95 | 36.75 | 34.85 | 12.47 | 11.14 |
| *Stages, with a sync after each:* | | | | |
| Tile layout | 0.07 | 0.00 | 0.05 | 0.00 |
| H2D | 1.44 | 1.37 | 1.52 | 1.42 |
| GPU preprocess and slicing | 1.79 | 0.80 | 0.92 | 0.19 |
| TensorRT inference | 34.24 | 34.27 | 8.26 | 8.26 |
| GPU filter and D2H | 2.09 | 0.97 | 0.73 | 0.12 |
| NMS postprocess | 0.36 | 0.02 | 0.36 | 0.02 |

- **The bottleneck was the batch size, not Python.** Running 25 tiles in one execution instead of 25 executions gives 3.1×. C++ alone gives 1.05×.
- **C++ matters once batching is fixed.** Removing Python work and tile copies saves another 1.5 ms (1.16×). The same core as a standalone executable takes 9.79 ms, so the pybind11 binding costs almost nothing. With page-locked input it takes 9.12 ms.
- **Launch cost dominates at batch 1.** Even C++ needs 29.6 ms of CPU time to issue 25 executions, against 2.6 ms with batching.

### 6.2 INT8 diagnosis

Test boards 11 and 12, 606 defects. FP16 is the deployed precision.

| Engine | Size | In-memory latency (Python) | P / R at conf 0.25 | mAP@50 | mAP@50-95 | conf from Val¹ | P / R at that conf |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| TensorRT FP32 | 42.8 MB | 52.6 ms | 0.8925 / 0.9455 | 0.9101 | 0.4275 | 0.55 | 0.9313 / 0.9389 |
| **TensorRT FP16** | 20.8 MB | 35.5 ms | 0.8925 / 0.9455 | **0.9119** | 0.4273 | 0.56 | **0.9311 / 0.9373** |
| INT8 min-max (Phase 3) | 10.9 MB | 33.9 ms | 0.9316 / 0.8993 | 0.8976 | 0.4096 | 0.15 | 0.9149 / 0.9406 |
| INT8 entropy | 10.9 MB | – | 0.8644 / 0.9257 | 0.8812 | 0.3992 | 0.28 | 0.8669 / 0.9241 |
| INT8 entropy + FP16 head | 12.2 MB | 33.0 ms | 0.8565 / 0.9257 | 0.8807 | 0.4084 | 0.35 | 0.8728 / 0.9175 |

¹ Highest threshold that reaches 95% recall on Val boards 09 and 10, then applied to Test unchanged. Latency is batch 1, 30 boards.

| Recall at conf 0.25 | Defects | FP16 | INT8 min-max | INT8 entropy + FP16 head |
| :--- | :---: | :---: | :---: | :---: |
| under 52 px | 62 | 0.984 | 0.984 | 0.952 |
| 52–63 px | 140 | 0.971 | 0.971 | 0.979 |
| 63–76 px | 209 | 0.943 | 0.895 | 0.923 |
| 76 px and over | 195 | 0.918 | **0.826** | 0.882 |

1. **The recall loss is mostly a score shift.** On Test, 28 of the 61 INT8 misses are correct boxes scoring below 0.25 (FP16: 2 of 33). Moving the threshold from 0.25 to 0.15, chosen on Val, restores recall from 0.899 to 0.941. The remaining gap to FP16 at its own Val threshold is not significant (95% CI: recall −0.018 to +0.025, precision −0.038 to +0.006).
2. **Small defects are not the ones that suffer.** The largest defects lose most, and by class `spurious_copper` (0.970 → 0.772) and `short` (0.921 → 0.832). No Test defect is COCO-small: the smallest is 38 px.
3. **TensorRT INT8 builds are not repeatable by default.** Kernels are chosen by timing them, so four builds of one specification differed from the first in 39–66 layers, and precision at 95% Val recall ranged from 0.736 to 0.879. A fixed timing cache made repeated builds bit-identical. All variants were therefore compared over three fixed caches.
4. **Mixed precision won on Val and lost on Test.** Entropy calibration with an FP16 head was best on Val (precision at 95% recall 0.910 vs 0.797 for min-max) but did not generalize to the Test boards. Two motherboards per split are too few to choose a quantization recipe reliably. This is reported as a negative result; the choice was not revised using Test.
5. **Decision: keep FP16.** INT8 saves about 1.6 ms per board at batch 1, which does not justify the calibration risk on this GPU.

A side finding: the stride-32 (P5) output never exceeds a score of 0.01 on any of the 212 Val and Test boards, so that branch is a pruning candidate.

[docs/failure_cases.html](docs/failure_cases.html) shows all 208 missed or false detections side by side for four engines, with ground truth, predictions, scores and filters.

### 6.3 Serving under load

`/predict` used to run inference inside the event loop, which also blocked `/health` and `/metrics`. It now decodes in a thread pool, groups up to 4 boards for at most 4 ms, and protects itself: at most 32 pending requests (then `503` with `Retry-After`), and a 2 s deadline (`504`). Expired requests are dropped before they reach the GPU.

![Load test](assets/phase4_load_test.png)

Closed-loop Locust clients posting real Test JPEGs from the same machine, 12 s per level, no errors other than deliberate 503s:

| Mode | Peak boards/s | 8 clients: p50 / p95 / p99 | 32 clients: p95 | 64 clients: boards/s | `/health` p95, 32 clients |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Phase 3 direct | 17.8 | 535 / 874 / 925 ms | 3,791 ms | 16.2, p99 10.5 s | 576 ms |
| Queue + thread pool, batch-1 engine | 28.0 | 282 / 286 / 288 ms | 1,167 ms | 24.0 | 6.4 ms |
| + batched engine | 83.1 | 95 / 99 / 115 ms | 417 ms | 71.6 | 2.3 ms |
| **+ C++ core** | **100.4** | **80 / 85 / 112 ms** | **327 ms** | **92.9**, p99 436 ms | **2.3 ms** |

Beyond about 8 clients the GPU is saturated: more clients only add queueing time. Boards are 2282×2248 or 2529×2530.

### 6.4 Observability and drift

```bash
MODEL_PATH=/app/models/phase4/fp16_b32.engine docker compose --profile monitoring up -d --build --wait
# Grafana http://localhost:3000   Prometheus http://localhost:9090/alerts
.venv/bin/python -m scripts.simulate_drift live      # clean, dim, defocus, noise, recovered
docker compose --profile monitoring down
```

Production has no labels, so the service compares a rolling window of 60 boards with [monitoring/drift_reference.json](monitoring/drift_reference.json), recorded on the even Test images. The other 60 images were degraded and checked against ground truth:

![Drift](assets/phase4_drift.png)

- **Confidence tracks real quality.** Over 17 conditions, the Spearman correlation with true precision is 0.985 for mean confidence and −0.941 for PSI.
- **Degraded images mainly cause false alarms first.** With blur sigma 1.8 px, recall is still 0.931 while precision falls from 0.918 to 0.522.
- **Image statistics name the cause, not the damage.** Sharpness is normalized by brightness, so a weak lamp does not look like a defocused lens.
- **The model is fragile to JPEG settings.** Re-encoding at quality 95 raises false alarms from 26 to 86, although quality 85 does not. Compression augmentation is the clearest next training step.

Live run through the Docker stack: 250 boards per phase at 5 boards/s, all 1,250 requests returned 200.

| Phase | PSI | Mean confidence | Defects per board | Brightness / sharpness | Alerts firing at the end | Cause alert after |
| :--- | :---: | :---: | :---: | :---: | :--- | :---: |
| Clean | 0.06 | 0.731 | 99% | 100% / 100% | none | – |
| Dim light (gain 0.55) | 0.38 | 0.638 | 128% | 55% / 109% | `LightingDecay`, `ConfidenceDrift` | 26 s |
| Defocus (1.8 px) | 1.44 | 0.559 | 169% | 100% / 5% | `CameraDefocus`, `ConfidenceDrift`, `DefectYieldSurge` | 24 s |
| Noise (sigma 20) | 1.33 | 0.566 | 182% | 101% / 155% | `SensorNoise`, `ConfidenceDrift`, `DefectYieldSurge` | 32 s |
| Recovered | 0.06 | 0.731 | 99% | 100% / 100% | none | – |

![Grafana dashboard during the live run](assets/phase4_grafana.png)

### 6.5 Reproduce

```bash
scripts/reproduce_phase4.sh            # C++ build, engines, benchmarks, report, load test, drift
scripts/reproduce_phase4.sh --quant    # also the three-seed INT8 study
ENGINE_BACKEND=cpp MODEL_PATH=models/phase4/fp16_b32.engine \
  .venv/bin/uvicorn src.api.main:app --workers 1    # serve with the C++ core
```

**Limits.** The Docker image serves the Python backend; the C++ core and the load test ran on the host, not in the container. Without `MODEL_PATH`, the container uses the Phase 3 batch-1 engine. Load generator and server shared one machine under WSL2. Drift conditions are synthetic.

---

## 7. Project Structure

```text
pcb-aoi-engine/
├── .github/workflows/ci.yml          # GitHub Actions CI (ruff check + CPU-only pytest)
├── assets/                           # Visual comparison & FP16 error-audit contact sheets
├── cpp/                              # Phase 4: C++ TensorRT core, pybind11 modules, benchmark, CMake
├── docs/                             # Interview Q&A, self-contained failure-case report
├── loadtest/locustfile.py            # Phase 4: Locust user
├── monitoring/                       # Prometheus config, alert rules + tests, Grafana, drift reference
├── reports/
│   ├── phase2_benchmark.json         # Structured Phase 2 evaluation & acceleration data
│   ├── phase2_summary.md             # Detailed Phase 2 Markdown report
│   └── deploy_validation_audit.json  # Deploy FP16/INT8 full-image accuracy, fair latency & error audit
├── scripts/
│   ├── prepare_pcb_tiles.py          # Phase 1: Group-split + multiprocessing 640x640 tiling + INT8 calib
│   ├── prepare_pcb_full.py           # Phase 2: Symlink full-image baseline YOLO dataset
│   ├── train_yolo.py                 # Reproducible YOLOv11s trainer (full & tiled modes)
│   ├── eval_full_image.py            # 120 unseen Test PCBs Baseline vs SAHI evaluation + visual plots
│   ├── export_and_benchmark.py       # Reusable ONNX/TRT-FP16/TRT-INT8 exporter & latency benchmark
│   ├── validate_deploy_engine.py     # Deploy engine accuracy, apples-to-apples latency & error audit
│   ├── bench_cpp_vs_python.py        # Phase 4: stage-by-stage latency comparison
│   ├── quant_lab.py                  # Phase 4: calibration, sensitivity and mixed-precision study
│   ├── precision_report.py           # Phase 4: FP32/FP16/INT8 Test comparison + HTML report
│   ├── run_load_test.py              # Phase 4: Locust sweep and plots
│   ├── simulate_drift.py             # Phase 4: offline and live degradation study
│   ├── reproduce_phase4.sh           # Phase 4: everything above in one command
│   └── entrypoint.sh                 # Container TensorRT engine compatibility check / auto-rebuild
├── src/
│   ├── api/
│   │   ├── main.py                   # FastAPI app (lifespan warmup, /health, /predict, /metrics)
│   │   ├── schemas.py                # Pydantic request/response contracts
│   │   └── batcher.py                # Phase 4: micro-batching, backpressure, deadlines
│   ├── evaluation/                   # Phase 4: FN/FP reasons, size buckets, GPU load snapshot
│   ├── monitoring/                   # Phase 4: metrics, drift monitor, degradations
│   ├── quantization/                 # Phase 4: TensorRT builder, precision rules
│   └── inference/
│       ├── cpp_engine.py             # Phase 4: drop-in engine backed by the C++ core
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

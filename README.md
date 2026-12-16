# PCB AOI High-Performance Defect Detection Engine

[![Python 3.12](https://img.shields.io/badge/Python-3.12-blue)](pyproject.toml)
[![CUDA 12.4 / TensorRT 10.16](https://img.shields.io/badge/CUDA%2012.4-TensorRT%2010.16-76B900)](Dockerfile)
[![FastAPI + Prometheus](https://img.shields.io/badge/FastAPI-Prometheus-009688)](src/api/main.py)

> CI workflow is defined in [.github/workflows/ci.yml](.github/workflows/ci.yml) (`ruff check .` + CPU-only `pytest -v`). Once pushed to GitHub, add the live workflow badge `![CI](https://github.com/<owner>/<repo>/actions/workflows/ci.yml/badge.svg)`.

An end-to-end **Automated Optical Inspection (AOI)** system engineered for high-resolution Printed Circuit Board (PCB) defect detection — covering **leak-free motherboard group splitting**, **validation-driven SAHI postprocessing selection**, **TensorRT FP16 / INT8 PTQ acceleration with full-image accuracy verification**, **evidence-backed visual error auditing**, and a **containerized GPU-sliced FastAPI + Prometheus inference microservice**.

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
    A["High-Res PCB Image\n(2240x2016 ~ 3056x2464)"] --> B["FastAPI Service\n(Uvicorn --workers 1)"]
    B --> C["Single Full-Image Upload\nto GPU VRAM (RGB Norm)"]
    C --> D["In-VRAM 640x640\nOverlapping Slicer (20%)"]
    D --> E["Native TensorRT 10.16\nFP16 / INT8 Async Stream\n(Fallback: ONNX CUDA)"]
    E --> F["GPU Vectorized Filter +\nFull-Image Coord Projection"]
    F --> G["Class-Aware NMS-IOS\n(IOS >= 0.50, IoU >= 0.50)"]
    G --> H["JSON Defect Report\n(Class, Conf, Pixel BBox, Latency)"]
    B --> I["Prometheus /metrics\n(RPS, Latency Histogram, Defect Counters)"]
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

## 6. Project Structure

```text
pcb-aoi-engine/
├── .github/workflows/ci.yml          # GitHub Actions CI (ruff check + CPU-only pytest)
├── assets/                           # Visual comparison & FP16 error-audit contact sheets
├── monitoring/prometheus.yml         # Prometheus scrape config for /metrics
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

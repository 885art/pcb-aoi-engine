# Phase 2 實驗總結報告：模型對照、SAHI 全圖評估與 TensorRT 量化壓測

- **硬體與環境**：NVIDIA GeForce RTX 4090 (24 GB VRAM)｜Python 3.12.3｜PyTorch `2.6.0+cu124`｜Ultralytics `8.4.240`｜SAHI `0.14.2`
- **推論加速套件（CUDA 12.4 相容鎖定）**：`onnx==1.19.1`、`onnxslim==0.1.57`、`onnxruntime-gpu==1.23.2`、`tensorrt-cu12==10.16.1.11`
- **防洩漏分群**：嚴格沿用 Phase 1 母板 Group Split（`Train: 01, 04, 05, 06, 07, 08`｜`Val: 09, 10`｜`Test: 11, 12`），所有 Test 評估與 INT8 PTQ 校準均 0 洩漏。
- **Val 後處理選定（92 張 Val 全圖、467 框）**：`NMS+IOU (0.50)` F1=`0.8118` / mAP@50=`0.9303` / FP=`199` vs **`NMS+IOS (0.50)` F1=`0.8523` (+4.05%) / mAP@50=`0.9344` / FP=`139` (-30.2%)**，嚴格依 Val 結果選定 `NMS+IOS` 後再評測 Test。

---

## 表一：120 張未見母板 Test 原圖公平對決（Baseline 原圖縮放 vs Tiled + SAHI）

在完全相同的 120 張未見母板高解析度原圖（母板 `11, 12`，共 606 個原始解析度 GT 瑕疵框）上，以統一原圖像素座標評估（作業點 `conf=0.25, IoU=0.50`；`mAP@50` 統一於 `conf=0.01` 計算完整 PR 曲線）：

### 整體指標對照
| 方法 | Precision | Recall | F1 Score | mAP@50 | mAP@50-95 | TP / FP / FN | 平均全圖耗時 (ms/img) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline Full (640 縮放)** | 0.6848 | 0.9323 | 0.7897 | 0.8928 | 0.4131 | 565 / 260 / 41 | 26.45 |
| **Tiled YOLOv11s + SAHI (640, ov=0.2, NMS-IOS)** | **0.8955** | **0.9472** | **0.9206** | **0.9131** | **0.4277** | **574 / 67 / 32** | 203.27 |
| **差異 (SAHI vs Baseline)** | **+21.07%** | **+1.49%** | **+13.09%** | **+2.03%** | **+1.46%** | **FP -74.2% / FN -22.0%** | +176.82 ms |

### 6 種瑕疵類別細部對比（Recall & AP@50）
| 瑕疵類別 | GT 框數 | Baseline Recall | SAHI Recall | Recall 變化 | Baseline AP@50 | SAHI AP@50 | AP@50 變化 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `missing_hole` | 102 | 0.9118 | **0.9314** | +0.0196 | 0.9267 | 0.9066 | -0.0201 |
| `mouse_bite` | 100 | 0.8700 | **0.9700** | **+0.1000** | 0.9089 | **0.9405** | +0.0316 |
| `open_circuit` | 101 | 0.9703 | **1.0000** | +0.0297 | 0.9820 | **0.9935** | +0.0115 |
| `short` | 101 | 0.9703 | 0.9208 | -0.0495 | 0.9698 | 0.8747 | -0.0951 |
| `spur` | 101 | 0.9208 | 0.8911 | -0.0297 | 0.9503 | 0.7959 | -0.1544 |
| `spurious_copper` | 101 | 0.9505 | **0.9703** | +0.0198 | 0.6193 | **0.9676** | **+0.3483** |

### 關鍵洞察與視覺化對比
- **大幅抑制誤報並提升微小瑕疵召回**：原圖壓縮至 640×640 導致微細銅箔與走線紋理失真，Baseline 產生高達 **260 個誤報（FP）**（尤其 `spurious_copper` 誤報 121 次、AP@50 僅 `0.6193`），同時在 `mouse_bite` 漏檢率高達 13%。導入 Tiled + SAHI（搭配 `NMS + IOS >= 0.5` 抑制切片重疊邊界局部重複框）後，FP 銳減 **74.2%**（260 → 67）、Precision 暴增 **+21.07%**、F1 躍升至 **0.9206**，`mouse_bite` Recall 提升 **+10.0%**、`open_circuit` 達成 **100% Recall**。
- **對比視覺化成果**（含局部放大視窗）：
  - `assets/compare_full_vs_sahi_01_11_spur_08.png`
  - `assets/compare_full_vs_sahi_02_11_spurious_copper_09.png`
  - `assets/compare_full_vs_sahi_03_11_mouse_bite_04.png`

---

## 表二：推論加速格式精準度與延遲壓測（PyTorch / ONNX / TensorRT FP16 & INT8）

- **精準度評測集**：Test 切片集（母板 `11, 12`，共 **1,133 張 640×640 tile**，`batch=1`）。
- **INT8 校準集**：嚴格使用 `data/processed/pcb_calib.yaml`（256 張 Train-Only 切片，已斷言驗證 0 筆來自 Val/Test）。
- **延遲壓測條件**：Warmup **50** 次、量測 **300** 次，前後皆以 `torch.cuda.synchronize()` 嚴格同步 GPU。

| 推論格式 | 檔案大小 (MB) | mAP@50 | mAP@50-95 | Recall | 純 GPU 推論 Mean (ms) | E2E P50 (ms) | E2E P95 (ms) | E2E P99 (ms) | E2E Throughput (FPS) | GPU / E2E 加速比 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **PyTorch FP32 (`.pt`)** | 18.29 | 0.9573 | 0.4806 | 0.9571 | 4.97 | 5.55 | 7.39 | 9.57 | 171.5 | 1.00× / 1.00× |
| **ONNX Runtime CUDA (`.onnx`)** | 36.18 | **0.9619** | **0.4815** | 0.9604 | 4.16 | 4.30 | 5.53 | 6.15 | 223.0 | 1.19× / 1.30× |
| **TensorRT FP16 (`.engine`)** | 20.81 | 0.9618 | 0.4812 | **0.9606** | **0.89** | **1.27** | **1.56** | **1.75** | **763.2** | **5.58× / 4.45×** |
| **TensorRT INT8 (`.engine`)** | **10.88** | 0.9560 | 0.4700 | 0.9559 | **0.75** | **1.12** | **1.33** | **1.45** | **864.7** | **6.62× / 5.04×** |

### 關鍵工程發現與 CUDA 12.4 相容性紀錄
1. **極致推論加速與極低量化掉點**：
   - **TensorRT FP16**：相較 PyTorch FP32 達成純 GPU **5.58× 加速（0.89 ms/tile）**、E2E **763.2 FPS（4.45×）**，且 `mAP@50` / `Recall` **完全零掉點**。
   - **TensorRT INT8（Train-Only PTQ）**：達成純 GPU **6.62× 加速（0.75 ms/tile）**、E2E **864.7 FPS（5.04×）**、E2E P99 僅 **1.45 ms**、模型體積縮減至 **10.88 MB**（較 `.pt` 減少 40.5%、較 `.onnx` 減少 69.9%），而 `mAP@50` 僅微降 **-0.13%**（`0.9573 → 0.9560`）、`Recall` 僅降 **-0.12%**。
   - 若以每張高解析度 PCB 約 25 張切片估算，搭配 TensorRT INT8 引擎（純 GPU `0.75 ms × 25 ≈ 18.8 ms`），後續在 Phase 3 服務化中將能大幅突破 PyTorch+SAHI 的 203 ms 瓶頸，滿足產線即時 AOI 節拍需求。
2. **CUDA 12.4 相容性排障紀錄（已寫入 `requirements.txt` 鎖定）**：
   - 預設 `pip install tensorrt` 與 `onnxruntime-gpu` 會拉取 CUDA 13 建置版（`tensorrt 11.5` 移除 PTQ `BuilderFlag.INT8`/`FP16` 與 `int8_calibrator`；`onnxruntime-gpu 1.32.0` 依賴 `libcublasLt.so.13` 導致退回 CPU）。
   - 改鎖定 **`tensorrt-cu12==10.16.1.11`**、**`onnxruntime-gpu==1.23.2`**（搭配 `ort.preload_dlls()` 銜接 PyTorch 內建 CUDA 12.4 + cuDNN 9）、**`onnx==1.19.1`**（相容 ORT 1.23.2 最大 IR v11 限制）與 **`onnxslim==0.1.57`**（與 `torch==2.6.0+cu124` 的 `sympy==1.13.1` 零衝突），全鏈路 GPU 加速與單次 Docker build 均驗證通過。
3. **部署引擎全圖驗證補充（詳見 `reports/deploy_validation_audit.json`）**：
   - Phase 3 GPU 切片 `Deploy TensorRT FP16` 於 120 張 Test 全圖達 `mAP@50 = 0.9119 / F1 = 0.9183 / Recall = 0.9455`（與 PyTorch+SAHI 幾乎一致），同條件 `conf=0.25` 記憶體內耗時 `33.66 ms`（較 SAHI `166.72 ms` 加速 **4.95×**）。
   - `Deploy TensorRT INT8` 雖僅快 `2.1 ms`（`31.54 ms`），但於全圖 `conf=0.25` 下 Recall 降至 `0.8993`（-4.62%），故產線預設採 **`FP16`**。

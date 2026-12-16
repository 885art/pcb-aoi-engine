#!/usr/bin/env python3
"""Export YOLOv11s to ONNX / TensorRT FP16 / TensorRT INT8 and benchmark accuracy & latency.

Designed to be idempotent and re-runnable inside Docker containers (Phase 3) so TensorRT
engines can always be rebuilt for the exact target GPU & TensorRT runtime version.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import shutil
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("YOLO_CONFIG_DIR", "/tmp/Ultralytics")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import cv2
import numpy as np
import onnxruntime as ort
import torch
import yaml
from ultralytics import YOLO
from ultralytics.nn.autobackend import AutoBackend

if hasattr(ort, "preload_dlls"):
    ort.preload_dlls()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export YOLOv11s to ONNX/TRT-FP16/TRT-INT8 and run accuracy & latency benchmarks."
    )
    parser.add_argument(
        "--weights",
        type=Path,
        default=Path("models/yolo11s_pcb_tiled.pt"),
        help="Trained PyTorch weights path.",
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=Path("data/processed/pcb_tiles.yaml"),
        help="Tiled dataset YAML for Test-set accuracy evaluation.",
    )
    parser.add_argument(
        "--calib-data",
        type=Path,
        default=Path("data/processed/pcb_calib.yaml"),
        help="Train-only calibration dataset YAML for TensorRT INT8 PTQ.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("models"),
        help="Directory to store exported ONNX and TensorRT engine files.",
    )
    parser.add_argument("--imgsz", type=int, default=640, help="Inference image size.")
    parser.add_argument("--workspace", type=int, default=4, help="TensorRT builder workspace (GiB).")
    parser.add_argument("--warmup", type=int, default=50, help="Warmup iterations for latency benchmark.")
    parser.add_argument("--runs", type=int, default=300, help="Timed iterations for latency benchmark.")
    parser.add_argument("--skip-export", action="store_true", help="Skip model export if files exist.")
    parser.add_argument("--skip-eval", action="store_true", help="Skip Test-set mAP evaluation.")
    parser.add_argument(
        "--export-only",
        action="store_true",
        help="Only export requested model artifacts and exit (used by Docker entrypoint).",
    )
    parser.add_argument(
        "--export-target",
        choices=("all", "fp16", "int8", "onnx"),
        default="all",
        help="Which artifact(s) to export when running export.",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=Path("reports/export_benchmark.json"),
        help="Output benchmark JSON path.",
    )
    return parser.parse_args()


def verify_calib_anti_leakage(calib_yaml_path: Path) -> int:
    """Assert INT8 PTQ calibration YAML strictly references train-split tiles only."""
    cfg = yaml.safe_load(calib_yaml_path.read_text(encoding="utf-8"))
    base_dir = Path(cfg["path"])
    val_entry = Path(cfg["val"])
    calib_txt = val_entry if val_entry.is_absolute() else (base_dir / val_entry)
    if not calib_txt.is_file():
        raise FileNotFoundError(f"Calibration list file not found: {calib_txt}")

    lines = [ln.strip() for ln in calib_txt.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if len(lines) < 50:
        raise ValueError(f"Too few calibration images ({len(lines)}) in {calib_txt}")

    for ln in lines:
        img_p = (base_dir / ln).resolve()
        if not img_p.is_file():
            raise FileNotFoundError(f"Missing calibration tile: {img_p}")
        if img_p.parent.name != "train":
            raise AssertionError(f"INT8 calibration leakage detected! Non-train file: {img_p}")

    print(f"[AUDIT] Verified INT8 calibration set: {len(lines)} images, 100% strictly in train split.")
    return len(lines)


def export_models(
    weights: Path,
    calib_yaml: Path,
    output_dir: Path,
    imgsz: int,
    workspace: int,
    export_target: str = "all",
) -> dict[str, Path]:
    """Export TRT FP16, TRT INT8 (train-only calib), and clean simplified ONNX FP32."""
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = weights.stem

    onnx_target = output_dir / f"{stem}.onnx"
    fp16_target = output_dir / f"{stem}_fp16.engine"
    int8_target = output_dir / f"{stem}_int8.engine"

    # Work on a temporary copy of weights inside output_dir so intermediate artifacts stay clean
    work_pt = output_dir / f"_{stem}_export_tmp.pt"
    shutil.copy2(weights, work_pt)

    try:
        # 1. TensorRT FP16
        if export_target in ("all", "fp16"):
            print("\n[EXPORT] Exporting TensorRT FP16 engine...")
            model_fp16 = YOLO(str(work_pt))
            exported_fp16 = Path(
                model_fp16.export(
                    format="engine",
                    imgsz=imgsz,
                    batch=1,
                    half=True,
                    device=0,
                    workspace=workspace,
                    simplify=True,
                    verbose=False,
                )
            )
            shutil.move(str(exported_fp16), str(fp16_target))
            print(f"[EXPORT] Saved -> {fp16_target} ({fp16_target.stat().st_size / 1e6:.2f} MB)")
            del model_fp16
            gc.collect()
            torch.cuda.empty_cache()

        # 2. TensorRT INT8 PTQ (strictly calibrated on train-only pcb_calib.yaml)
        if export_target in ("all", "int8"):
            verify_calib_anti_leakage(calib_yaml)
            print("\n[EXPORT] Exporting TensorRT INT8 engine (train-only PTQ calibration)...")
            model_int8 = YOLO(str(work_pt))
            exported_int8 = Path(
                model_int8.export(
                    format="engine",
                    imgsz=imgsz,
                    batch=1,
                    int8=True,
                    data=str(calib_yaml.resolve()),
                    device=0,
                    workspace=workspace,
                    simplify=True,
                    verbose=False,
                )
            )
            shutil.move(str(exported_int8), str(int8_target))
            print(f"[EXPORT] Saved -> {int8_target} ({int8_target.stat().st_size / 1e6:.2f} MB)")
            del model_int8
            gc.collect()
            torch.cuda.empty_cache()

        # 3. Clean Simplified ONNX FP32 (exported last so TRT builder cannot overwrite it)
        if export_target in ("all", "onnx"):
            print("\n[EXPORT] Exporting simplified ONNX FP32 model...")
            model_onnx = YOLO(str(work_pt))
            exported_onnx = Path(
                model_onnx.export(
                    format="onnx",
                    imgsz=imgsz,
                    batch=1,
                    opset=17,
                    simplify=True,
                    dynamic=False,
                    device=0,
                    verbose=False,
                )
            )
            shutil.move(str(exported_onnx), str(onnx_target))
            print(f"[EXPORT] Saved -> {onnx_target} ({onnx_target.stat().st_size / 1e6:.2f} MB)")
            del model_onnx
            gc.collect()
            torch.cuda.empty_cache()
    finally:
        # Clean up temporary weights & intermediate export files
        for tmp_p in output_dir.glob(f"_{stem}_export_tmp*"):
            if tmp_p.is_file():
                tmp_p.unlink()

    return {
        "pytorch_fp32": weights,
        "onnx_cuda": onnx_target,
        "tensorrt_fp16": fp16_target,
        "tensorrt_int8": int8_target,
    }


def evaluate_on_test_tiles(model_path: Path, data_yaml: Path, imgsz: int) -> dict[str, float]:
    """Run Ultralytics validation on the 1,133 Test tiles (batch=1) for uniform comparison."""
    model = YOLO(str(model_path), task="detect")
    metrics = model.val(
        data=str(data_yaml.resolve()),
        split="test",
        imgsz=imgsz,
        batch=1,
        device=0,
        plots=False,
        verbose=False,
    )
    res = {
        "precision": round(float(metrics.box.mp), 4),
        "recall": round(float(metrics.box.mr), 4),
        "map50": round(float(metrics.box.map50), 4),
        "map50_95": round(float(metrics.box.map), 4),
    }
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return res


def benchmark_latency(
    model_path: Path,
    sample_bgr: np.ndarray,
    imgsz: int,
    warmup: int,
    runs: int,
    is_onnx: bool = False,
) -> dict[str, Any]:
    """Measure both pure GPU forward latency and E2E (Preprocess+Infer+NMS) latency."""
    device = torch.device("cuda:0")

    # 1. Pure GPU forward pass latency via AutoBackend (ensures exact engine/ORT CUDA execution)
    backend = AutoBackend(
        model=str(model_path),
        device=device,
        dnn=False,
        fp16=False,
        fuse=True,
        verbose=False,
    )
    backend.eval()

    # Verify ONNX Runtime actually uses CUDAExecutionProvider
    ort_providers: list[str] | None = None
    if is_onnx and hasattr(backend, "session"):
        ort_providers = backend.session.get_providers()
        if "CUDAExecutionProvider" not in ort_providers:
            raise RuntimeError(f"ONNX Runtime did not attach CUDAExecutionProvider: {ort_providers}")

    dtype = torch.float16 if getattr(backend, "fp16", False) else torch.float32
    x = torch.from_numpy(
        np.ascontiguousarray(sample_bgr[:, :, ::-1].transpose(2, 0, 1))
    ).unsqueeze(0).to(device=device, dtype=dtype) / 255.0

    with torch.no_grad():
        for _ in range(warmup):
            _ = backend(x)
        torch.cuda.synchronize()

        gpu_times_ms: list[float] = []
        for _ in range(runs):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            _ = backend(x)
            torch.cuda.synchronize()
            gpu_times_ms.append((time.perf_counter() - t0) * 1000.0)

    del backend, x
    gc.collect()
    torch.cuda.empty_cache()

    # 2. E2E latency (Preprocess + GPU Infer + NMS) via YOLO predict pipeline
    model = YOLO(str(model_path), task="detect")
    for _ in range(warmup):
        _ = model.predict(sample_bgr, imgsz=imgsz, conf=0.25, iou=0.5, device=0, verbose=False)
    torch.cuda.synchronize()

    e2e_times_ms: list[float] = []
    for _ in range(runs):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        _ = model.predict(sample_bgr, imgsz=imgsz, conf=0.25, iou=0.5, device=0, verbose=False)
        torch.cuda.synchronize()
        e2e_times_ms.append((time.perf_counter() - t0) * 1000.0)

    del model
    gc.collect()
    torch.cuda.empty_cache()

    gpu_arr = np.array(gpu_times_ms, dtype=np.float64)
    e2e_arr = np.array(e2e_times_ms, dtype=np.float64)

    result: dict[str, Any] = {
        "gpu_infer_ms": {
            "mean": round(float(np.mean(gpu_arr)), 3),
            "p50": round(float(np.percentile(gpu_arr, 50)), 3),
            "p95": round(float(np.percentile(gpu_arr, 95)), 3),
            "p99": round(float(np.percentile(gpu_arr, 99)), 3),
        },
        "e2e_ms": {
            "mean": round(float(np.mean(e2e_arr)), 3),
            "p50": round(float(np.percentile(e2e_arr, 50)), 3),
            "p95": round(float(np.percentile(e2e_arr, 95)), 3),
            "p99": round(float(np.percentile(e2e_arr, 99)), 3),
        },
        "gpu_fps": round(1000.0 / float(np.mean(gpu_arr)), 1),
        "e2e_fps": round(1000.0 / float(np.mean(e2e_arr)), 1),
    }
    if ort_providers is not None:
        result["ort_providers"] = ort_providers
    return result


def pick_sample_test_tile(data_yaml: Path) -> tuple[Path, np.ndarray]:
    cfg = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    test_dir = Path(cfg["path"]) / cfg["test"]
    sample_path = sorted(test_dir.glob("*.jpg"))[0]
    img = cv2.imread(str(sample_path), cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError(f"Failed to load sample test tile: {sample_path}")
    return sample_path, img


def main() -> None:
    args = parse_args()
    if not args.weights.is_file():
        raise FileNotFoundError(f"Trained weights not found: {args.weights}")

    if args.skip_export:
        stem = args.weights.stem
        model_paths = {
            "pytorch_fp32": args.weights,
            "onnx_cuda": args.output_dir / f"{stem}.onnx",
            "tensorrt_fp16": args.output_dir / f"{stem}_fp16.engine",
            "tensorrt_int8": args.output_dir / f"{stem}_int8.engine",
        }
    else:
        model_paths = export_models(
            weights=args.weights,
            calib_yaml=args.calib_data,
            output_dir=args.output_dir,
            imgsz=args.imgsz,
            workspace=args.workspace,
            export_target=args.export_target,
        )

    if args.export_only:
        print("[DONE] Export-only mode finished.")
        return

    sample_path, sample_bgr = pick_sample_test_tile(args.data)
    print(f"\n[BENCH] Using sample test tile: {sample_path} ({sample_bgr.shape[1]}x{sample_bgr.shape[0]})")

    labels = {
        "pytorch_fp32": "PyTorch FP32 (.pt)",
        "onnx_cuda": "ONNX Runtime CUDA (.onnx)",
        "tensorrt_fp16": "TensorRT FP16 (.engine)",
        "tensorrt_int8": "TensorRT INT8 (.engine)",
    }

    records: dict[str, Any] = {}
    for key in ("pytorch_fp32", "onnx_cuda", "tensorrt_fp16", "tensorrt_int8"):
        m_path = model_paths[key]
        if not m_path.is_file():
            raise FileNotFoundError(f"Expected model artifact missing: {m_path}")
        size_mb = round(m_path.stat().st_size / (1024 * 1024), 2)
        print(f"\n[RUN] {labels[key]} -> {m_path} ({size_mb} MB)")

        acc = {} if args.skip_eval else evaluate_on_test_tiles(m_path, args.data, args.imgsz)
        lat = benchmark_latency(
            m_path,
            sample_bgr=sample_bgr,
            imgsz=args.imgsz,
            warmup=args.warmup,
            runs=args.runs,
            is_onnx=(key == "onnx_cuda"),
        )
        records[key] = {
            "label": labels[key],
            "path": str(m_path),
            "size_mb": size_mb,
            "accuracy": acc,
            "latency": lat,
        }
        print(
            f"  mAP@50={acc.get('map50', 'N/A')} | mAP@50-95={acc.get('map50_95', 'N/A')} | "
            f"Recall={acc.get('recall', 'N/A')} | GPU={lat['gpu_infer_ms']['mean']:.2f}ms | "
            f"E2E P50/P95/P99={lat['e2e_ms']['p50']:.2f}/{lat['e2e_ms']['p95']:.2f}/{lat['e2e_ms']['p99']:.2f}ms | "
            f"E2E FPS={lat['e2e_fps']}"
        )

    output = {
        "hardware": {
            "gpu": torch.cuda.get_device_name(0),
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
        },
        "config": {
            "imgsz": args.imgsz,
            "batch": 1,
            "warmup": args.warmup,
            "runs": args.runs,
            "test_data": str(args.data),
            "calib_data": str(args.calib_data),
        },
        "models": records,
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(output, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print("\n" + "=" * 116)
    print(f"INFERENCE ACCELERATION BENCHMARK (RTX 4090 | Test Tiles: 1,133 | Warmup={args.warmup}, Runs={args.runs})")
    print("=" * 116)
    print(
        f"  {'Format':<26} | {'Size MB':>7} | {'mAP50':>6} | {'mAP50-95':>8} | {'Recall':>6} | "
        f"{'GPU ms':>7} | {'E2E P50':>7} | {'E2E P95':>7} | {'E2E P99':>7} | {'E2E FPS':>7}"
    )
    print("  " + "-" * 114)
    for key in ("pytorch_fp32", "onnx_cuda", "tensorrt_fp16", "tensorrt_int8"):
        r = records[key]
        a = r["accuracy"]
        lat = r["latency"]
        print(
            f"  {r['label']:<26} | {r['size_mb']:>7.2f} | {a.get('map50', 0):>6.4f} | "
            f"{a.get('map50_95', 0):>8.4f} | {a.get('recall', 0):>6.4f} | "
            f"{lat['gpu_infer_ms']['mean']:>7.2f} | {lat['e2e_ms']['p50']:>7.2f} | "
            f"{lat['e2e_ms']['p95']:>7.2f} | {lat['e2e_ms']['p99']:>7.2f} | {lat['e2e_fps']:>7.1f}"
        )
    print(f"\nSaved benchmark JSON: {args.output_json}")


if __name__ == "__main__":
    main()

"""High-performance GPU-sliced PCB AOI inference engine (TensorRT primary, ONNX CUDA fallback).

Uploads the full high-resolution PCB image to GPU once, slices 640x640 overlapping tiles
directly in VRAM, executes native TensorRT `execute_async_v3` (or ONNX Runtime CUDA fallback),
and merges cross-tile predictions using Class-Aware NMS-IOS.
"""

from __future__ import annotations

import json
import logging
import os
import struct
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch

from src.inference.tiling import (
    CLASS_NAMES,
    Detection,
    class_aware_nms_ios,
    decode_yolo_output,
    generate_tile_grid,
    project_tile_boxes_to_image,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class InferenceResult:
    image_width: int
    image_height: int
    num_tiles: int
    backend: str
    detections: list[Detection]
    preprocess_ms: float
    infer_ms: float
    postprocess_ms: float
    total_ms: float


class _TensorRTBackend:
    """Native TensorRT 10.x runner using pre-allocated PyTorch CUDA buffers."""

    def __init__(self, engine_path: Path) -> None:
        import tensorrt as trt

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA GPU is required for TensorRT inference.")

        raw_bytes = engine_path.read_bytes()
        engine_bytes, self.metadata = self._strip_ultralytics_header(raw_bytes)

        self._trt_logger = trt.Logger(trt.Logger.WARNING)
        self._runtime = trt.Runtime(self._trt_logger)
        self._engine = self._runtime.deserialize_cuda_engine(engine_bytes)
        if self._engine is None:
            raise RuntimeError(f"Failed to deserialize TensorRT engine: {engine_path}")

        self._context = self._engine.create_execution_context()
        if self._context is None:
            raise RuntimeError(f"Failed to create TensorRT execution context: {engine_path}")

        self.input_name: str | None = None
        self.output_name: str | None = None
        for i in range(self._engine.num_io_tensors):
            name = self._engine.get_tensor_name(i)
            mode = self._engine.get_tensor_mode(name)
            if mode == trt.TensorIOMode.INPUT:
                self.input_name = name
            elif mode == trt.TensorIOMode.OUTPUT:
                self.output_name = name

        if self.input_name is None or self.output_name is None:
            raise RuntimeError("Could not locate input/output tensors in TensorRT engine.")

        in_shape = tuple(int(d) for d in self._engine.get_tensor_shape(self.input_name))
        out_shape = tuple(int(d) for d in self._engine.get_tensor_shape(self.output_name))
        in_dtype = self._trt_to_torch_dtype(self._engine.get_tensor_dtype(self.input_name))
        out_dtype = self._trt_to_torch_dtype(self._engine.get_tensor_dtype(self.output_name))

        self.input_shape = in_shape
        self.output_shape = out_shape
        self.input_dtype = in_dtype

        # Pre-allocate persistent GPU buffers and bind once for zero-allocation execution
        self._input_buf = torch.empty(in_shape, dtype=in_dtype, device="cuda:0")
        self._output_buf = torch.empty(out_shape, dtype=out_dtype, device="cuda:0")
        self._batch_out_buf = torch.empty((64, out_shape[1], out_shape[2]), dtype=out_dtype, device="cuda:0")
        self._context.set_tensor_address(self.input_name, int(self._input_buf.data_ptr()))
        self._context.set_tensor_address(self.output_name, int(self._output_buf.data_ptr()))
        self._stream = torch.cuda.Stream(device="cuda:0")

    @staticmethod
    def _strip_ultralytics_header(raw_bytes: bytes) -> tuple[bytes, dict[str, Any]]:
        if len(raw_bytes) > 4:
            meta_len = struct.unpack("<I", raw_bytes[:4])[0]
            if 2 <= meta_len <= min(1_048_576, len(raw_bytes) - 4):
                try:
                    meta = json.loads(raw_bytes[4 : 4 + meta_len].decode("utf-8"))
                    if isinstance(meta, dict):
                        return raw_bytes[4 + meta_len :], meta
                except (UnicodeDecodeError, json.JSONDecodeError):
                    pass
        return raw_bytes, {}

    @staticmethod
    def _trt_to_torch_dtype(trt_dtype: Any) -> torch.dtype:
        import tensorrt as trt

        mapping = {
            trt.float32: torch.float32,
            trt.float16: torch.float16,
            trt.int32: torch.int32,
            trt.int8: torch.int8,
        }
        if trt_dtype not in mapping:
            raise ValueError(f"Unsupported TensorRT dtype: {trt_dtype}")
        return mapping[trt_dtype]

    def infer_gpu_tile(self, tile_chw_gpu: torch.Tensor) -> torch.Tensor:
        """Run single 640x640 GPU tile tensor (1, 3, H, W) and return output GPU tensor."""
        with torch.cuda.stream(self._stream):
            self._input_buf.copy_(tile_chw_gpu)
            ok = self._context.execute_async_v3(self._stream.cuda_stream)
            if not ok:
                raise RuntimeError("TensorRT execute_async_v3 returned False.")
        self._stream.synchronize()
        return self._output_buf

    def infer_tile_batch_gpu(
        self,
        full_chw_gpu: torch.Tensor,
        grid: list[tuple[int, int]],
        tile_size: int,
        conf_threshold: float,
    ) -> list[tuple[int, int, np.ndarray, np.ndarray, np.ndarray]]:
        """Pipeline all tile TRT executions on one CUDA stream with zero mid-loop CPU sync."""
        num_tiles = len(grid)
        if num_tiles > self._batch_out_buf.shape[0]:
            self._batch_out_buf = torch.empty(
                (num_tiles, self.output_shape[1], self.output_shape[2]),
                dtype=self._output_buf.dtype,
                device="cuda:0",
            )

        with torch.cuda.stream(self._stream):
            for idx, (tx, ty) in enumerate(grid):
                tile = full_chw_gpu[:, ty : ty + tile_size, tx : tx + tile_size]
                self._input_buf[0].copy_(tile)
                ok = self._context.execute_async_v3(self._stream.cuda_stream)
                if not ok:
                    raise RuntimeError("TensorRT execute_async_v3 returned False.")
                self._batch_out_buf[idx].copy_(self._output_buf[0])

            # Single vectorized GPU confidence filter across all tiles (one D2H transfer total)
            all_out = self._batch_out_buf[:num_tiles]  # (T, 4 + nc, 8400)
            cls_scores = all_out[:, 4:, :]  # (T, nc, 8400)
            max_scores, cls_ids = torch.max(cls_scores, dim=1)  # (T, 8400)
            hit_indices = torch.nonzero(max_scores >= conf_threshold, as_tuple=False)  # (K, 2)

            if hit_indices.numel() == 0:
                self._stream.synchronize()
                return []

            t_idx = hit_indices[:, 0]
            a_idx = hit_indices[:, 1]
            kept_xywh = all_out[t_idx, :4, a_idx]  # (K, 4)
            kept_scores = max_scores[t_idx, a_idx]  # (K,)
            kept_cls = cls_ids[t_idx, a_idx]  # (K,)

            t_idx_np = t_idx.cpu().numpy()
            xywh_np = kept_xywh.cpu().numpy()
            scores_np = kept_scores.cpu().numpy().astype(np.float32)
            cls_np = kept_cls.cpu().numpy().astype(np.int64)

        self._stream.synchronize()

        cx, cy = xywh_np[:, 0], xywh_np[:, 1]
        bw, bh = xywh_np[:, 2], xywh_np[:, 3]
        xyxy_all = np.stack(
            [cx - bw * 0.5, cy - bh * 0.5, cx + bw * 0.5, cy + bh * 0.5],
            axis=1,
        ).astype(np.float32)

        results: list[tuple[int, int, np.ndarray, np.ndarray, np.ndarray]] = []
        for uniq_t in np.unique(t_idx_np):
            mask = t_idx_np == uniq_t
            tx, ty = grid[int(uniq_t)]
            results.append((tx, ty, xyxy_all[mask], scores_np[mask], cls_np[mask]))
        return results


class _ONNXRuntimeBackend:
    """ONNX Runtime CUDA (with CPU fallback) runner."""

    def __init__(self, onnx_path: Path) -> None:
        import onnxruntime as ort

        if hasattr(ort, "preload_dlls"):
            ort.preload_dlls()

        providers = (
            ["CUDAExecutionProvider", "CPUExecutionProvider"]
            if torch.cuda.is_available()
            else ["CPUExecutionProvider"]
        )
        self._session = ort.InferenceSession(str(onnx_path), providers=providers)
        self.active_providers = self._session.get_providers()
        self.input_name = self._session.get_inputs()[0].name
        self.output_name = self._session.get_outputs()[0].name
        self.input_dtype = torch.float32

    def infer_tile_batch_cpu(
        self,
        full_chw_np: np.ndarray,
        grid: list[tuple[int, int]],
        tile_size: int,
        conf_threshold: float,
    ) -> list[tuple[int, int, np.ndarray, np.ndarray, np.ndarray]]:
        results: list[tuple[int, int, np.ndarray, np.ndarray, np.ndarray]] = []
        for tx, ty in grid:
            tile = np.ascontiguousarray(
                full_chw_np[:, ty : ty + tile_size, tx : tx + tile_size][None, ...]
            )
            raw = self._session.run([self.output_name], {self.input_name: tile})[0]
            xyxy, scores, cls_ids = decode_yolo_output(raw, conf_threshold=conf_threshold)
            if len(xyxy) > 0:
                results.append((tx, ty, xyxy, scores, cls_ids))
        return results


class PCBAOIEngine:
    """Thread-safe tiled AOI inference engine supporting TensorRT (.engine) and ONNX (.onnx)."""

    def __init__(
        self,
        models_dir: Path | str = "models",
        model_path: Path | str | None = None,
        precision: str = "fp16",
        tile_size: int = 640,
        overlap: float = 0.20,
        default_conf: float = 0.25,
        default_ios: float = 0.50,
    ) -> None:
        self.models_dir = Path(models_dir)
        self.tile_size = tile_size
        self.overlap = overlap
        self.default_conf = default_conf
        self.default_ios = default_ios
        self.class_names = CLASS_NAMES
        self._lock = threading.Lock()
        self.warmed_up = False

        resolved_path, backend_type = self._resolve_model(model_path, precision)
        self.model_path = resolved_path
        self.backend_type = backend_type

        self._trt_backend: _TensorRTBackend | None = None
        self._ort_backend: _ONNXRuntimeBackend | None = None

        if backend_type.startswith("tensorrt"):
            try:
                self._trt_backend = _TensorRTBackend(resolved_path)
                logger.info("Loaded TensorRT backend (%s): %s", backend_type, resolved_path)
            except Exception as exc:
                onnx_fallback = self.models_dir / "yolo11s_pcb_tiled.onnx"
                if model_path is None and onnx_fallback.is_file():
                    logger.warning(
                        "TensorRT load failed (%s); falling back to ONNX Runtime: %s",
                        exc,
                        onnx_fallback,
                    )
                    self.model_path = onnx_fallback
                    self._ort_backend = _ONNXRuntimeBackend(onnx_fallback)
                    self.backend_type = (
                        "onnx_cuda"
                        if "CUDAExecutionProvider" in self._ort_backend.active_providers
                        else "onnx_cpu"
                    )
                else:
                    raise
        else:
            self._ort_backend = _ONNXRuntimeBackend(resolved_path)
            self.backend_type = (
                "onnx_cuda"
                if "CUDAExecutionProvider" in self._ort_backend.active_providers
                else "onnx_cpu"
            )
            logger.info(
                "Loaded ONNX Runtime backend (%s, providers=%s): %s",
                self.backend_type,
                self._ort_backend.active_providers,
                resolved_path,
            )

    def _resolve_model(
        self, explicit_path: Path | str | None, precision: str
    ) -> tuple[Path, str]:
        if explicit_path is not None:
            p = Path(explicit_path)
            if not p.is_file():
                raise FileNotFoundError(f"Explicit model path not found: {p}")
            if p.suffix == ".engine":
                tag = "tensorrt_int8" if "int8" in p.stem.lower() else "tensorrt_fp16"
                return p, tag
            if p.suffix == ".onnx":
                return p, "onnx_cuda"
            raise ValueError(f"Unsupported model extension '{p.suffix}' (expected .engine or .onnx)")

        prec = precision.lower().strip()
        candidates: list[tuple[Path, str]]
        if prec == "fp16":
            candidates = [
                (self.models_dir / "yolo11s_pcb_tiled_fp16.engine", "tensorrt_fp16"),
                (self.models_dir / "yolo11s_pcb_tiled_int8.engine", "tensorrt_int8"),
                (self.models_dir / "yolo11s_pcb_tiled.onnx", "onnx_cuda"),
            ]
        elif prec == "onnx":
            candidates = [
                (self.models_dir / "yolo11s_pcb_tiled.onnx", "onnx_cuda"),
            ]
        else:
            candidates = [
                (self.models_dir / "yolo11s_pcb_tiled_int8.engine", "tensorrt_int8"),
                (self.models_dir / "yolo11s_pcb_tiled_fp16.engine", "tensorrt_fp16"),
                (self.models_dir / "yolo11s_pcb_tiled.onnx", "onnx_cuda"),
            ]

        for path, btype in candidates:
            if path.is_file():
                return path, btype

        searched = ", ".join(str(c[0]) for c in candidates)
        raise FileNotFoundError(f"No supported TensorRT/ONNX model found. Searched: {searched}")

    def warmup(self, runs: int = 5) -> float:
        """Warm up GPU memory allocators and kernels to eliminate cold-start latency."""
        t0 = time.perf_counter()
        dummy = np.zeros((self.tile_size, self.tile_size, 3), dtype=np.uint8)
        for _ in range(runs):
            self.predict_bgr(dummy, conf_threshold=0.9)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        self.warmed_up = True
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        logger.info("Engine warmup complete (%d runs) in %.1f ms", runs, elapsed_ms)
        return round(elapsed_ms, 2)

    def predict_bytes(
        self,
        image_bytes: bytes,
        conf_threshold: float | None = None,
        ios_threshold: float | None = None,
    ) -> InferenceResult:
        """Decode raw image bytes and run tiled AOI defect detection."""
        arr = np.frombuffer(image_bytes, dtype=np.uint8)
        img_bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img_bgr is None:
            raise ValueError("Invalid or unsupported image file.")
        return self.predict_bgr(
            img_bgr,
            conf_threshold=conf_threshold,
            ios_threshold=ios_threshold,
        )

    def predict_bgr(
        self,
        img_bgr: np.ndarray,
        conf_threshold: float | None = None,
        ios_threshold: float | None = None,
    ) -> InferenceResult:
        """Run full-image GPU-sliced inference on an OpenCV BGR image."""
        conf = self.default_conf if conf_threshold is None else float(conf_threshold)
        ios = self.default_ios if ios_threshold is None else float(ios_threshold)

        orig_h, orig_w = img_bgr.shape[:2]
        t_start = time.perf_counter()

        # Pad bottom-right only when input image is smaller than tile_size
        if orig_h < self.tile_size or orig_w < self.tile_size:
            pad_h = max(orig_h, self.tile_size)
            pad_w = max(orig_w, self.tile_size)
            padded = np.zeros((pad_h, pad_w, 3), dtype=np.uint8)
            padded[:orig_h, :orig_w] = img_bgr
            work_bgr = padded
        else:
            work_bgr = img_bgr

        work_h, work_w = work_bgr.shape[:2]
        grid = generate_tile_grid(work_w, work_h, tile_size=self.tile_size, overlap=self.overlap)

        with self._lock:
            if self._trt_backend is not None:
                # Single H2D transfer of full image -> RGB CHW float normalized directly on GPU
                gpu_bgr = torch.from_numpy(np.ascontiguousarray(work_bgr)).to(
                    device="cuda:0", non_blocking=False
                )
                gpu_rgb_chw = (
                    gpu_bgr.flip(-1).permute(2, 0, 1).to(dtype=self._trt_backend.input_dtype)
                    / 255.0
                )
                torch.cuda.synchronize()
                t_pre = time.perf_counter()

                tile_outputs = self._trt_backend.infer_tile_batch_gpu(
                    full_chw_gpu=gpu_rgb_chw,
                    grid=grid,
                    tile_size=self.tile_size,
                    conf_threshold=conf,
                )
                t_inf = time.perf_counter()
            else:
                assert self._ort_backend is not None
                rgb_chw = (
                    np.ascontiguousarray(work_bgr[:, :, ::-1].transpose(2, 0, 1)).astype(np.float32)
                    / 255.0
                )
                t_pre = time.perf_counter()
                tile_outputs = self._ort_backend.infer_tile_batch_cpu(
                    full_chw_np=rgb_chw,
                    grid=grid,
                    tile_size=self.tile_size,
                    conf_threshold=conf,
                )
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                t_inf = time.perf_counter()

        # Project all surviving tile detections back to full-image pixel space + Class-Aware NMS-IOS
        all_boxes: list[np.ndarray] = []
        all_scores: list[np.ndarray] = []
        all_cls: list[np.ndarray] = []
        for tx, ty, xyxy, scores, cls_ids in tile_outputs:
            proj = project_tile_boxes_to_image(xyxy, tx=tx, ty=ty, img_width=orig_w, img_height=orig_h)
            all_boxes.append(proj)
            all_scores.append(scores)
            all_cls.append(cls_ids)

        if all_boxes:
            detections = class_aware_nms_ios(
                boxes_xyxy=np.concatenate(all_boxes, axis=0),
                scores=np.concatenate(all_scores, axis=0),
                class_ids=np.concatenate(all_cls, axis=0),
                ios_threshold=ios,
                iou_threshold=0.50,
                class_names=self.class_names,
            )
        else:
            detections = []

        t_end = time.perf_counter()
        return InferenceResult(
            image_width=orig_w,
            image_height=orig_h,
            num_tiles=len(grid),
            backend=self.backend_type,
            detections=detections,
            preprocess_ms=round((t_pre - t_start) * 1000.0, 2),
            infer_ms=round((t_inf - t_pre) * 1000.0, 2),
            postprocess_ms=round((t_end - t_inf) * 1000.0, 2),
            total_ms=round((t_end - t_start) * 1000.0, 2),
        )

    def health_info(self) -> dict[str, Any]:
        cuda_ok = torch.cuda.is_available()
        gpu_name = torch.cuda.get_device_name(0) if cuda_ok else "CPU"
        vram_alloc_mb = round(torch.cuda.memory_allocated(0) / (1024 * 1024), 2) if cuda_ok else 0.0
        return {
            "status": "ok",
            "backend": self.backend_type,
            "model_path": str(self.model_path),
            "cuda_available": cuda_ok,
            "gpu_name": gpu_name,
            "vram_allocated_mb": vram_alloc_mb,
            "tile_size": self.tile_size,
            "overlap": self.overlap,
            "warmed_up": self.warmed_up,
        }


def create_engine_from_env() -> PCBAOIEngine:
    """Factory reading deployment parameters from environment variables."""
    model_path = os.getenv("MODEL_PATH") or None
    models_dir = os.getenv("MODELS_DIR", "models")
    precision = os.getenv("MODEL_PRECISION", "fp16")
    tile_size = int(os.getenv("TILE_SIZE", "640"))
    overlap = float(os.getenv("TILE_OVERLAP", "0.20"))
    conf = float(os.getenv("CONF_THRESHOLD", "0.25"))
    ios = float(os.getenv("IOS_THRESHOLD", "0.50"))
    return PCBAOIEngine(
        models_dir=models_dir,
        model_path=model_path,
        precision=precision,
        tile_size=tile_size,
        overlap=overlap,
        default_conf=conf,
        default_ios=ios,
    )

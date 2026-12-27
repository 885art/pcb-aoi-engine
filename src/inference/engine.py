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

# (tile_x, tile_y, xyxy, scores, class_ids) in tile-local pixel coordinates
TileOutput = tuple[int, int, np.ndarray, np.ndarray, np.ndarray]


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

        # A dynamic-batch engine reports -1; its real upper bound lives in the shape profile
        self.dynamic_batch = in_shape[0] == -1
        self.max_batch = (
            int(self._engine.get_tensor_profile_shape(self.input_name, 0)[2][0])
            if self.dynamic_batch
            else in_shape[0]
        )
        self.input_shape = (self.max_batch, *in_shape[1:])
        # 640x640 always yields (4 + nc, 8400); TRT may report symbolic dims for dynamic engines
        self.output_shape = (self.max_batch, *out_shape[1:])
        self.input_dtype = in_dtype

        # Pre-allocate persistent GPU buffers and bind once for zero-allocation execution
        self._input_buf = torch.empty(self.input_shape, dtype=in_dtype, device="cuda:0")
        self._output_buf = torch.empty(self.output_shape, dtype=out_dtype, device="cuda:0")
        self._batch_out_buf = torch.empty((64, *out_shape[1:]), dtype=out_dtype, device="cuda:0")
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

    def _execute(self) -> None:
        if not self._context.execute_async_v3(self._stream.cuda_stream):
            raise RuntimeError("TensorRT execute_async_v3 returned False.")

    def enqueue_tiles(self, tiles: list[torch.Tensor]) -> torch.Tensor:
        """Enqueue every (3, H, W) tile and return the (T, 4 + nc, A) output view (not yet synced)."""
        num_tiles = len(tiles)
        if num_tiles > self._batch_out_buf.shape[0]:
            self._batch_out_buf = torch.empty(
                (num_tiles, *self.output_shape[1:]), dtype=self._output_buf.dtype, device="cuda:0"
            )
        with torch.cuda.stream(self._stream):
            for start in range(0, num_tiles, self.max_batch):
                chunk = tiles[start : start + self.max_batch]
                for slot, tile in enumerate(chunk):
                    self._input_buf[slot].copy_(tile)
                if self.dynamic_batch:
                    self._context.set_input_shape(
                        self.input_name, (len(chunk), *self.input_shape[1:])
                    )
                self._execute()
                self._batch_out_buf[start : start + len(chunk)].copy_(self._output_buf[: len(chunk)])
        return self._batch_out_buf[:num_tiles]

    def filter_to_host(
        self, all_out: torch.Tensor, conf_per_tile: list[float]
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Vectorized GPU confidence filter; returns (tile_idx, xyxy, scores, class_ids) on host."""
        with torch.cuda.stream(self._stream):
            max_scores, cls_ids = torch.max(all_out[:, 4:, :], dim=1)  # (T, A)
            if len(set(conf_per_tile)) == 1:
                hits = max_scores >= conf_per_tile[0]
            else:  # a micro-batch may mix requests with different thresholds
                hits = max_scores >= torch.tensor(conf_per_tile, device="cuda:0")[:, None]
            hit_indices = torch.nonzero(hits, as_tuple=False)  # (K, 2)
            t_idx, a_idx = hit_indices[:, 0], hit_indices[:, 1]
            t_idx_np = t_idx.cpu().numpy()
            xywh_np = all_out[t_idx, :4, a_idx].cpu().numpy()
            scores_np = max_scores[t_idx, a_idx].cpu().numpy().astype(np.float32)
            cls_np = cls_ids[t_idx, a_idx].cpu().numpy().astype(np.int64)
        self._stream.synchronize()

        half = xywh_np[:, 2:] * 0.5
        xyxy = np.concatenate([xywh_np[:, :2] - half, xywh_np[:, :2] + half], axis=1)
        return t_idx_np, xyxy.astype(np.float32), scores_np, cls_np

    def infer_images(
        self,
        images: list[tuple[torch.Tensor, list[tuple[int, int]], float]],
        tile_size: int,
    ) -> list[list[TileOutput]]:
        """Run the tiles of several (chw, grid, conf) images through one shared execution queue."""
        # The images were produced on torch's default stream, which callers sync beforehand.
        tiles = [
            chw[:, ty : ty + tile_size, tx : tx + tile_size]
            for chw, grid, _ in images
            for tx, ty in grid
        ]
        conf_per_tile = [conf for _, grid, conf in images for _ in grid]
        t_idx, xyxy, scores, cls_ids = self.filter_to_host(self.enqueue_tiles(tiles), conf_per_tile)

        results: list[list[TileOutput]] = []
        offset = 0
        for _, grid, _ in images:
            per_image: list[TileOutput] = []
            for local, (tx, ty) in enumerate(grid):
                mask = t_idx == offset + local
                if mask.any():
                    per_image.append((tx, ty, xyxy[mask], scores[mask], cls_ids[mask]))
            results.append(per_image)
            offset += len(grid)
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
                known = (t for t in ("int8", "fp32", "fp16") if t in p.stem.lower())
                return p, f"tensorrt_{next(known, 'fp16')}"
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

    @staticmethod
    def decode(image_bytes: bytes) -> np.ndarray:
        """Decode JPEG/PNG bytes to BGR. Thread-safe; OpenCV releases the GIL while decoding."""
        img_bgr = cv2.imdecode(np.frombuffer(image_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
        if img_bgr is None:
            raise ValueError("Invalid or unsupported image file.")
        return img_bgr

    def predict_bytes(
        self,
        image_bytes: bytes,
        conf_threshold: float | None = None,
        ios_threshold: float | None = None,
    ) -> InferenceResult:
        """Decode raw image bytes and run tiled AOI defect detection."""
        return self.predict_bgr(self.decode(image_bytes), conf_threshold, ios_threshold)

    def predict_bgr(
        self,
        img_bgr: np.ndarray,
        conf_threshold: float | None = None,
        ios_threshold: float | None = None,
    ) -> InferenceResult:
        """Run full-image GPU-sliced inference on an OpenCV BGR image."""
        return self.predict_batch([img_bgr], [conf_threshold], [ios_threshold])[0]

    def _pad_to_tile(self, img_bgr: np.ndarray) -> np.ndarray:
        """Pad bottom-right only when the image is smaller than one tile."""
        h, w = img_bgr.shape[:2]
        if h >= self.tile_size and w >= self.tile_size:
            return img_bgr
        padded = np.zeros((max(h, self.tile_size), max(w, self.tile_size), 3), dtype=np.uint8)
        padded[:h, :w] = img_bgr
        return padded

    def predict_batch(
        self,
        images_bgr: list[np.ndarray],
        conf_thresholds: list[float | None] | None = None,
        ios_thresholds: list[float | None] | None = None,
    ) -> list[InferenceResult]:
        """Infer several full images together, sharing tile batches across images.

        The latency fields of every result describe the whole batch, because that is how long
        each caller really waited for the GPU.
        """
        n = len(images_bgr)
        confs = [
            self.default_conf if c is None else float(c) for c in (conf_thresholds or [None] * n)
        ]
        ioss = [self.default_ios if i is None else float(i) for i in (ios_thresholds or [None] * n)]

        t_start = time.perf_counter()
        work = [self._pad_to_tile(im) for im in images_bgr]
        grids = [
            generate_tile_grid(im.shape[1], im.shape[0], self.tile_size, self.overlap) for im in work
        ]

        with self._lock:
            if self._trt_backend is not None:
                # One H2D transfer per full image -> RGB CHW float normalized directly on GPU
                dtype = self._trt_backend.input_dtype
                gpu_images = [
                    torch.from_numpy(np.ascontiguousarray(im))
                    .to(device="cuda:0", non_blocking=False)
                    .flip(-1)
                    .permute(2, 0, 1)
                    .to(dtype=dtype)
                    / 255.0
                    for im in work
                ]
                torch.cuda.synchronize()
                t_pre = time.perf_counter()
                tile_outputs = self._trt_backend.infer_images(
                    list(zip(gpu_images, grids, confs, strict=True)), self.tile_size
                )
                t_inf = time.perf_counter()
            else:
                assert self._ort_backend is not None
                chw_images = [
                    np.ascontiguousarray(im[:, :, ::-1].transpose(2, 0, 1)).astype(np.float32)
                    / 255.0
                    for im in work
                ]
                t_pre = time.perf_counter()
                tile_outputs = [
                    self._ort_backend.infer_tile_batch_cpu(chw, grid, self.tile_size, conf)
                    for chw, grid, conf in zip(chw_images, grids, confs, strict=True)
                ]
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                t_inf = time.perf_counter()

        detections = [
            self._merge_tiles(outs, im.shape[1], im.shape[0], ios)
            for outs, im, ios in zip(tile_outputs, images_bgr, ioss, strict=True)
        ]
        t_end = time.perf_counter()
        return [
            InferenceResult(
                image_width=im.shape[1],
                image_height=im.shape[0],
                num_tiles=len(grid),
                backend=self.backend_type,
                detections=dets,
                preprocess_ms=round((t_pre - t_start) * 1000.0, 2),
                infer_ms=round((t_inf - t_pre) * 1000.0, 2),
                postprocess_ms=round((t_end - t_inf) * 1000.0, 2),
                total_ms=round((t_end - t_start) * 1000.0, 2),
            )
            for im, grid, dets in zip(images_bgr, grids, detections, strict=True)
        ]

    def _merge_tiles(
        self, tile_outputs: list[TileOutput], img_w: int, img_h: int, ios: float
    ) -> list[Detection]:
        """Project tile detections to full-image pixels and merge with Class-Aware NMS-IOS."""
        if not tile_outputs:
            return []
        boxes = [
            project_tile_boxes_to_image(xyxy, tx=tx, ty=ty, img_width=img_w, img_height=img_h)
            for tx, ty, xyxy, _, _ in tile_outputs
        ]
        return class_aware_nms_ios(
            boxes_xyxy=np.concatenate(boxes, axis=0),
            scores=np.concatenate([o[3] for o in tile_outputs], axis=0),
            class_ids=np.concatenate([o[4] for o in tile_outputs], axis=0),
            ios_threshold=ios,
            iou_threshold=0.50,
            class_names=self.class_names,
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

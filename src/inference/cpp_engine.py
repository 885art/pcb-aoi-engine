"""PCBAOIEngine drop-in that runs the C++ TensorRT core (build it with `cpp/build.sh`).

The C++ call releases the GIL for its whole duration, so the asyncio loop and the JPEG decode
threads keep running while the GPU works.
"""

from __future__ import annotations

import importlib.util
import os
import sys
import time
from pathlib import Path
from types import ModuleType
from typing import Any

import cv2
import numpy as np

from src.inference.tiling import CLASS_NAMES, Detection, generate_tile_grid

DEFAULT_BUILD_DIR = Path(__file__).resolve().parents[2] / "cpp" / "build"


def load_cpp_module(name: str = "pcb_aoi_cpp") -> ModuleType:
    """Import a compiled module from CPP_BUILD_DIR (default: cpp/build)."""
    if name in sys.modules:
        return sys.modules[name]
    build_dir = Path(os.getenv("CPP_BUILD_DIR", str(DEFAULT_BUILD_DIR)))
    candidates = sorted(build_dir.glob(f"{name}.*.so"))
    if not candidates:
        raise ImportError(f"{name} is not built in {build_dir}. Run cpp/build.sh first.")
    spec = importlib.util.spec_from_file_location(name, candidates[0])
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    sys.modules[name] = module
    return module


class CppPCBAOIEngine:
    """Same public methods as PCBAOIEngine, backed by the C++ pipeline."""

    def __init__(
        self,
        model_path: Path | str,
        tile_size: int = 640,
        overlap: float = 0.20,
        default_conf: float = 0.25,
        default_ios: float = 0.50,
    ) -> None:
        self.model_path = Path(model_path)
        if not self.model_path.is_file():
            raise FileNotFoundError(self.model_path)
        self.tile_size = tile_size
        self.overlap = overlap
        self.default_conf = default_conf
        self.default_ios = default_ios
        self.pipeline = load_cpp_module().Pipeline(str(self.model_path), tile_size, overlap)
        known = (t for t in ("int8", "fp32", "fp16") if t in self.model_path.stem.lower())
        self.backend_type = f"cpp_tensorrt_{next(known, 'fp16')}"
        self.warmed_up = False

    @staticmethod
    def decode(image_bytes: bytes) -> np.ndarray:
        img = cv2.imdecode(np.frombuffer(image_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError("Invalid or unsupported image file.")
        return img

    def warmup(self, runs: int = 5) -> float:
        t0 = time.perf_counter()
        dummy = np.zeros((self.tile_size, self.tile_size, 3), dtype=np.uint8)
        for _ in range(runs):
            self.predict_bgr(dummy, conf_threshold=0.9)
        self.warmed_up = True
        return round((time.perf_counter() - t0) * 1000.0, 2)

    def predict_bytes(
        self,
        image_bytes: bytes,
        conf_threshold: float | None = None,
        ios_threshold: float | None = None,
    ) -> Any:
        return self.predict_bgr(self.decode(image_bytes), conf_threshold, ios_threshold)

    def predict_bgr(
        self,
        img_bgr: np.ndarray,
        conf_threshold: float | None = None,
        ios_threshold: float | None = None,
    ) -> Any:
        return self.predict_batch([img_bgr], [conf_threshold], [ios_threshold])[0]

    def predict_batch(
        self,
        images_bgr: list[np.ndarray],
        conf_thresholds: list[float | None] | None = None,
        ios_thresholds: list[float | None] | None = None,
    ) -> list[Any]:
        from src.inference.engine import InferenceResult

        n = len(images_bgr)
        confs = [self.default_conf if c is None else c for c in (conf_thresholds or [None] * n)]
        ioss = [self.default_ios if i is None else i for i in (ios_thresholds or [None] * n)]
        arrays, t = self.pipeline.predict(images_bgr, confs, ioss)
        results = []
        for img, rows in zip(images_bgr, arrays, strict=True):
            h, w = img.shape[:2]
            grid = generate_tile_grid(
                max(w, self.tile_size), max(h, self.tile_size), self.tile_size, self.overlap
            )
            dets = [
                Detection(int(c), CLASS_NAMES[int(c)], s, x1, y1, x2, y2)
                for x1, y1, x2, y2, s, c in rows.tolist()
            ]
            results.append(
                InferenceResult(
                    image_width=w,
                    image_height=h,
                    num_tiles=len(grid),
                    backend=self.backend_type,
                    detections=dets,
                    # GPU stages run asynchronously, so only their sum is observable here
                    preprocess_ms=0.0,
                    infer_ms=round(t["total"] - t["post"], 2),
                    postprocess_ms=round(t["post"], 2),
                    total_ms=round(t["total"], 2),
                )
            )
        return results

    def health_info(self) -> dict[str, Any]:
        import torch

        return {
            "status": "ok",
            "backend": self.backend_type,
            "model_path": str(self.model_path),
            "cuda_available": True,
            "gpu_name": torch.cuda.get_device_name(0),
            "vram_allocated_mb": round(self.pipeline.device_bytes / 2**20, 2),
            "tile_size": self.tile_size,
            "overlap": self.overlap,
            "warmed_up": self.warmed_up,
        }

"""TensorRT 10.x builder with selectable calibration and per-module FP16 fallback.

Implicit quantization is used (calibrator + `BuilderFlag.INT8`). Calibration always runs on a
static batch-1 graph and is stored as a cache file; every later build (sensitivity sweep, mixed
precision, dynamic batch) reuses that cache, so all variants share identical activation ranges.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import tensorrt as trt

from src.quantization.layers import head_guard_precision, head_index, module_index

CALIB_ALGOS = {
    "minmax": trt.CalibrationAlgoType.MINMAX_CALIBRATION,
    "entropy": trt.CalibrationAlgoType.ENTROPY_CALIBRATION_2,
}
_BASES = {"minmax": trt.IInt8MinMaxCalibrator, "entropy": trt.IInt8EntropyCalibrator2}


@dataclass
class BuildSpec:
    onnx: Path
    output: Path
    precision: str  # fp32 | fp16 | int8
    calib_cache: Path | None = None
    calib_algo: str = "minmax"
    calib_images: Sequence[Path] = field(default_factory=tuple)
    fp16_modules: Iterable[int] = ()
    head_guard: bool = True
    max_batch: int | None = None  # set together with a dynamic-batch ONNX
    imgsz: int = 640
    opt_level: int = 3  # 0-1 build in seconds: enough to compare accuracy, never to compare speed
    # TensorRT picks kernels by timing them, so two builds of one spec differ in dozens of layers and
    # INT8 accuracy moves with them. A shared cache of timings makes builds repeatable.
    timing_cache: Path | None = None
    update_timing_cache: bool = True  # False: read-only seed, safe for parallel builds


def load_tile_chw(path: Path) -> np.ndarray:
    """Same preprocessing as deployment: BGR -> RGB, /255, CHW float32."""
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(path)
    return np.ascontiguousarray(bgr[:, :, ::-1].transpose(2, 0, 1), dtype=np.float32) / 255.0


def _make_calibrator(spec: BuildSpec) -> Any:
    """Create a calibrator that reads the cache if present, else feeds `calib_images`."""
    import torch

    base = _BASES[spec.calib_algo]
    cache = spec.calib_cache
    images = iter(spec.calib_images)

    class _Calibrator(base):  # type: ignore[misc, valid-type]
        def __init__(self) -> None:
            base.__init__(self)
            self._keep: Any = None

        def get_batch_size(self) -> int:
            return 1

        def get_batch(self, names: list[str]) -> list[int] | None:
            path = next(images, None)
            if path is None:
                return None
            self._keep = torch.from_numpy(load_tile_chw(path)[None]).cuda()
            return [int(self._keep.data_ptr())]

        def read_calibration_cache(self) -> bytes | None:
            return cache.read_bytes() if cache is not None and cache.is_file() else None

        def write_calibration_cache(self, data: Any) -> None:
            if cache is not None:
                cache.parent.mkdir(parents=True, exist_ok=True)
                cache.write_bytes(bytes(data))

    return _Calibrator()


def _apply_precision_rules(network: Any, spec: BuildSpec) -> int:
    layers = [network.get_layer(i) for i in range(network.num_layers)]
    head = head_index(layer.name for layer in layers)
    fallback = set(spec.fp16_modules)
    pinned = 0
    for layer in layers:
        if not any(
            layer.get_output(j).dtype == trt.float32 for j in range(layer.num_outputs)
        ) or layer.type in (trt.LayerType.CONSTANT, trt.LayerType.SHAPE):
            continue
        wanted = (
            head_guard_precision(layer.name, layer.type == trt.LayerType.ACTIVATION, head)
            if spec.head_guard
            else None
        )
        if head in fallback and layer.name != f"/model.{head}/Sigmoid":
            # The guard keeps SiLU sigmoids in FP32, but they fuse with FP16 convs once the whole
            # head falls back, and TensorRT has no kernel for the mix. Keep only the class scores.
            wanted = None
        if wanted is not None:  # head guard: same calls as Ultralytics' exporter
            dtype = trt.float32 if wanted == "fp32" else trt.float16
            layer.precision = dtype
            for j in range(layer.num_outputs):
                if layer.get_output(j).dtype == trt.float32:
                    layer.set_output_type(j, dtype)
            pinned += 1
        elif module_index(layer.name) in fallback:
            layer.precision = trt.float16
            pinned += 1
    return pinned


def conv_weight_precisions(engine: Any) -> dict[str, int]:
    """Count the weight precision TensorRT really chose for every convolution it kept."""
    info = json.loads(engine.create_engine_inspector().get_engine_information(trt.LayerInformationFormat.JSON))
    counts: Counter[str] = Counter()
    for layer in info.get("Layers", []):
        if isinstance(layer, dict) and isinstance(layer.get("Weights"), dict):
            counts[str(layer["Weights"].get("Type", "unknown"))] += 1
    return dict(counts)


def build_engine(spec: BuildSpec) -> dict[str, Any]:
    """Build and save one engine. Returns size, pinned-layer count and real conv precisions."""
    if spec.precision not in ("fp32", "fp16", "int8"):
        raise ValueError(f"Unknown precision: {spec.precision}")

    builder = trt.Builder(trt.Logger(trt.Logger.ERROR))
    network = builder.create_network()
    parser = trt.OnnxParser(network, trt.Logger(trt.Logger.ERROR))
    if not parser.parse_from_file(str(spec.onnx)):
        errors = "; ".join(str(parser.get_error(i)) for i in range(parser.num_errors))
        raise RuntimeError(f"ONNX parse failed for {spec.onnx}: {errors}")

    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 4 << 30)
    config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
    config.builder_optimization_level = spec.opt_level
    timing = None
    if spec.timing_cache is not None:
        seed = spec.timing_cache.read_bytes() if spec.timing_cache.is_file() else b""
        timing = config.create_timing_cache(seed)
        config.set_timing_cache(timing, ignore_mismatch=False)
    pinned = 0
    calibrator = None  # must outlive builder.build_serialized_network
    if spec.precision in ("fp16", "int8"):
        config.set_flag(trt.BuilderFlag.FP16)
    if spec.precision == "int8":
        config.set_flag(trt.BuilderFlag.INT8)
        calibrator = _make_calibrator(spec)
        config.int8_calibrator = calibrator
        pinned = _apply_precision_rules(network, spec)
        if pinned:
            config.set_flag(trt.BuilderFlag.OBEY_PRECISION_CONSTRAINTS)

    if spec.max_batch is not None:
        inp = network.get_input(0)
        if inp.shape[0] != -1:
            raise ValueError("max_batch requires an ONNX exported with a dynamic batch dimension.")
        size = (3, spec.imgsz, spec.imgsz)
        profile = builder.create_optimization_profile()
        profile.set_shape(
            inp.name, min=(1, *size), opt=(spec.max_batch, *size), max=(spec.max_batch, *size)
        )
        config.add_optimization_profile(profile)

    blob = builder.build_serialized_network(network, config)
    if blob is None:
        raise RuntimeError(f"TensorRT build failed for {spec.output}")
    del calibrator
    if timing is not None and spec.update_timing_cache:
        spec.timing_cache.write_bytes(bytes(timing.serialize()))
    data = bytes(blob)
    spec.output.parent.mkdir(parents=True, exist_ok=True)
    spec.output.write_bytes(data)

    engine = trt.Runtime(trt.Logger(trt.Logger.ERROR)).deserialize_cuda_engine(data)
    return {
        "path": str(spec.output),
        "size_mb": round(len(data) / 2**20, 2),
        "pinned_layers": pinned,
        "conv_weight_types": conv_weight_precisions(engine),
    }

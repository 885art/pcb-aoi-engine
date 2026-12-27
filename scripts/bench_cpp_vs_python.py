#!/usr/bin/env python3
"""Stage-by-stage latency of the Python and C++ pipelines on the 30 boards used in Phase 3.

Two measurements per method:
  normal   the real asynchronous pipeline, end to end (this is the number to quote)
  profile  a sync after every stage, so stages are exact but their sum is larger than `normal`

Methods are interleaved image by image, so background GPU load hits all of them equally.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch

from src.evaluation.dataset import load_split
from src.evaluation.environment import gpu_snapshot
from src.inference.cpp_engine import CppPCBAOIEngine
from src.inference.engine import PCBAOIEngine
from src.inference.tiling import generate_tile_grid

STAGES = ("prepare", "h2d", "gpu_pre", "infer", "filter_d2h", "post")
BENCH_EXE = Path("cpp/build/pcb_aoi_bench")
CONF, IOS, TILE = 0.25, 0.5, 640


def python_normal(engine: PCBAOIEngine, img: np.ndarray) -> dict[str, float]:
    t0 = time.perf_counter()
    engine.predict_bgr(img, CONF, IOS)
    return {"total": (time.perf_counter() - t0) * 1e3}


def python_profile(engine: PCBAOIEngine, img: np.ndarray) -> dict[str, float]:
    """The same operations as PCBAOIEngine.predict_batch with a sync after each stage."""
    b = engine._trt_backend
    assert b is not None
    out = dict.fromkeys(STAGES, 0.0)
    mark = start = time.perf_counter()

    def lap(stage: str) -> None:
        nonlocal mark
        torch.cuda.synchronize()
        now = time.perf_counter()
        out[stage] += (now - mark) * 1e3
        mark = now

    grid = generate_tile_grid(img.shape[1], img.shape[0], TILE, engine.overlap)
    lap("prepare")
    gpu = torch.from_numpy(img).to("cuda:0")
    lap("h2d")
    chw = gpu.flip(-1).permute(2, 0, 1).to(b.input_dtype) / 255.0
    lap("gpu_pre")
    with torch.cuda.stream(b._stream):
        for first in range(0, len(grid), b.max_batch):
            chunk = grid[first : first + b.max_batch]
            for slot, (x, y) in enumerate(chunk):
                b._input_buf[slot].copy_(chw[:, y : y + TILE, x : x + TILE])
            lap("gpu_pre")
            if b.dynamic_batch:
                b._context.set_input_shape(b.input_name, (len(chunk), *b.input_shape[1:]))
            b._execute()
            lap("infer")
            b._batch_out_buf[first : first + len(chunk)].copy_(b._output_buf[: len(chunk)])
            lap("filter_d2h")
    t_idx, xyxy, scores, cls = b.filter_to_host(b._batch_out_buf[: len(grid)], [CONF] * len(grid))
    lap("filter_d2h")
    tiles = [
        (x, y, xyxy[m], scores[m], cls[m])
        for k, (x, y) in enumerate(grid)
        if (m := t_idx == k).any()
    ]
    engine._merge_tiles(tiles, img.shape[1], img.shape[0], IOS)
    lap("post")
    out["total"] = (time.perf_counter() - start) * 1e3
    return out


def python_enqueue(engine: PCBAOIEngine, img: np.ndarray) -> dict[str, float]:
    """CPU time to issue all tile work vs the time the GPU needs to finish it."""
    b = engine._trt_backend
    assert b is not None
    grid = generate_tile_grid(img.shape[1], img.shape[0], TILE, engine.overlap)
    chw = torch.from_numpy(img).cuda().flip(-1).permute(2, 0, 1).to(b.input_dtype) / 255.0
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    b.enqueue_tiles([chw[:, y : y + TILE, x : x + TILE] for x, y in grid])
    t1 = time.perf_counter()
    b._stream.synchronize()
    return {"enqueue": (t1 - t0) * 1e3, "gpu_done": (time.perf_counter() - t0) * 1e3}


def cpp(engine: CppPCBAOIEngine, img: np.ndarray, profile: bool) -> dict[str, float]:
    t0 = time.perf_counter()
    _, t = engine.pipeline.predict([img], [CONF], [IOS], profile)
    total = (time.perf_counter() - t0) * 1e3  # measured from Python: includes the binding cost
    row = {"total": total, "enqueue": t["enqueue"]}
    if profile:
        row |= {s: t[s] for s in ("prepare", "h2d", "gpu_pre", "infer", "post")}
        row["filter_d2h"] = t["filter"] + t["d2h"]
    return row


def bench_executable(engine: Path, images: list[np.ndarray], repeats: int, pinned: bool) -> list[dict]:
    with tempfile.TemporaryDirectory() as tmp:
        paths = []
        for i, img in enumerate(images):
            paths.append(f"{tmp}/{i:02d}.ppm")
            cv2.imwrite(paths[-1], img)
        cmd = [str(BENCH_EXE), str(engine), str(repeats), str(CONF), str(int(pinned)), *paths]
        lines = subprocess.run(cmd, check=True, capture_output=True, text=True).stdout.splitlines()
    return [r for r in map(json.loads, lines) if r["mode"] == "normal"]


def summarize(rows: list[dict[str, float]]) -> dict[str, dict[str, float]]:
    out = {}
    for key in rows[0]:
        if isinstance(rows[0][key], str):
            continue
        v = np.array([r[key] for r in rows])
        out[key] = {
            "mean": round(float(v.mean()), 3),
            **{f"p{q}": round(float(np.percentile(v, q)), 3) for q in (50, 95, 99)},
        }
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--output", type=Path, default=Path("reports/phase4/cpp_vs_python.json"))
    parser.add_argument("--engines", nargs="+", default=[
        "models/yolo11s_pcb_tiled_fp16.engine", "models/phase4/fp16_b32.engine",
    ])  # fmt: skip
    args = parser.parse_args()

    paths, _ = load_split("test")
    picked = [p for b in ("11_", "12_") for p in [q for q in paths if q.stem.startswith(b)][:15]]
    images = [cv2.imread(str(p), cv2.IMREAD_COLOR) for p in picked]
    report: dict[str, Any] = {
        "environment": gpu_snapshot(),
        "boards": len(images),
        "repeats": args.repeats,
        "tiles_per_board": len(generate_tile_grid(images[0].shape[1], images[0].shape[0])),
        "conf": CONF,
        "engines": {},
    }
    for name in map(Path, args.engines):
        py, cc = PCBAOIEngine(model_path=name), CppPCBAOIEngine(name)
        for img in images[:10]:
            py.predict_bgr(img)
            cc.predict_bgr(img)
        # Both must return the same detections, or the comparison is meaningless
        mismatches = sum(
            py.predict_bgr(im).detections != cc.predict_bgr(im).detections for im in images
        )
        rows: dict[str, list[dict[str, float]]] = {
            k: [] for k in ("python", "python_profile", "python_enqueue", "cpp", "cpp_profile")
        }
        for _ in range(args.repeats):
            for img in images:
                rows["python"].append(python_normal(py, img))
                rows["cpp"].append(cpp(cc, img, False))
        for _ in range(args.repeats):
            for img in images:
                rows["python_profile"].append(python_profile(py, img))
                rows["cpp_profile"].append(cpp(cc, img, True))
                rows["python_enqueue"].append(python_enqueue(py, img))
        result = {k: summarize(v) for k, v in rows.items()}
        result["cpp_device_mb"] = round(cc.pipeline.device_bytes / 2**20, 1)
        del py, cc
        torch.cuda.empty_cache()
        for pinned in (False, True):
            key = "cpp_executable_pinned" if pinned else "cpp_executable"
            result[key] = summarize(bench_executable(name, images, args.repeats, pinned))
        result["boards_with_different_detections"] = mismatches
        report["engines"][name.name] = result
        print(f"\n{name.name}  (boards with different detections: {mismatches})")
        for k in ("python", "cpp", "cpp_executable", "cpp_executable_pinned"):
            print(f"  {k:22s}", result[k]["total"])
        for k in ("python_profile", "cpp_profile"):
            print(f"  {k:22s}", {s: result[k][s]["mean"] for s in (*STAGES, "total")})
        print("  python enqueue/gpu_done", {k: v["mean"] for k, v in result["python_enqueue"].items()},
              "| cpp enqueue", result["cpp"]["enqueue"]["mean"])  # fmt: skip
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=1) + "\n")
    print(report["environment"])


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""INT8 diagnosis: calibration strategies, per-module sensitivity and mixed precision.

TensorRT times kernels while building, so two builds of one spec differ in dozens of layers and
INT8 accuracy moves with them. Every variant is therefore built with the same SEEDS fixed timing
caches, and variants are compared on the mean over seeds.

Every choice (calibration, fallback modules, threshold) is made on Val boards 09/10. Test boards
11/12 are only read by scripts/precision_report.py.

  python -m scripts.quant_lab onnx                      # dynamic-batch ONNX
  python -m scripts.quant_lab calibrate --algo entropy --size 256
  python -m scripts.quant_lab seed --seed 0             # fixed timing cache, for seeds 0, 1, 2
  python -m scripts.quant_lab trial --cache entropy256 --modules 22 23
  python -m scripts.quant_lab sweep --cache entropy256 --shard 0/6
  python -m scripts.quant_lab summary
  python -m scripts.quant_lab build --name int8_mixed   # deployable engine, full kernel search
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path
from typing import Any

import numpy as np

from src.evaluation.dataset import GroundTruth, load_split, predict_split
from src.evaluation.errors import recall_by_size, recall_precision_curve, threshold_for_recall

OUT = Path("models/phase4")
LAB = Path("reports/phase4/quant_lab")
SUMMARY = Path("reports/phase4/quant_lab_summary.json")
STATIC_ONNX = Path("models/yolo11s_pcb_tiled.onnx")
DYN_ONNX = OUT / "yolo11s_pcb_tiled_dyn.onnx"
WEIGHTS = Path("models/yolo11s_pcb_tiled.pt")
OP_CONF, MAP_CONF = 0.25, 0.01
SEEDS = 3
# INT8 shifts scores, so a fixed threshold mixes "worse ranking" with "different score scale".
# Precision at a fixed recall compares the ranking only.
TARGET_RECALL = 0.95
CONF_GRID = np.round(np.arange(0.02, 0.60, 0.01), 2)


def evaluate(gts: GroundTruth, preds: dict[str, np.ndarray], conf: float = OP_CONF) -> dict[str, Any]:
    """Phase 2 evaluator (identical AP definition) plus recall by defect size."""
    from scripts.eval_full_image import Detection, GTBox, evaluate_predictions

    gt = {
        s: [GTBox(*map(float, b), cls_id=int(c)) for b, c in zip(boxes, cls, strict=True)]
        for s, (boxes, cls) in gts.items()
    }
    pr = {s: [Detection(*map(float, r[:5]), cls_id=int(r[5])) for r in rows] for s, rows in preds.items()}
    m = evaluate_predictions(gt, pr, op_conf=conf, iou_thr=0.5)
    at_target = threshold_for_recall(recall_precision_curve(gts, preds, CONF_GRID), TARGET_RECALL)
    return {
        "at_target_recall": dict(zip(("conf", "recall", "precision"), at_target, strict=True))
        if at_target
        else None,
        "conf": round(conf, 4),
        "overall": m["overall"],
        "per_class": m["per_class"],
        "recall_by_size": recall_by_size(gts, preds, conf),
    }


def predict_engine(engine_path: Path, split: str) -> tuple[GroundTruth, dict[str, np.ndarray]]:
    from src.inference.engine import PCBAOIEngine

    images, gts = load_split(split)
    engine = PCBAOIEngine(model_path=engine_path)
    engine.warmup(3)

    def run(bgr: np.ndarray) -> np.ndarray:
        dets = engine.predict_bgr(bgr, conf_threshold=MAP_CONF).detections
        rows = [[d.x1, d.y1, d.x2, d.y2, d.confidence, d.class_id] for d in dets]
        return np.array(rows, dtype=np.float32).reshape(-1, 6)

    return gts, predict_split(run, images)


def timing_path(seed: int) -> Path:
    return OUT / f"timing_seed{seed}.cache"


def trial(cache: str, modules: list[int], seed: int) -> None:
    """Fast accuracy-only build (optimization level 0), evaluated on Val, then deleted."""
    from src.quantization.trt_builder import BuildSpec, build_engine

    name = f"{cache}__{'-'.join(map(str, modules)) or 'none'}__s{seed}"
    target = LAB / f"{name}.json"
    if target.is_file():
        return
    path = OUT / f"_trial_int8_{name}.engine"
    info = build_engine(
        BuildSpec(
            STATIC_ONNX,
            path,
            "int8",
            OUT / f"{cache}.cache",
            "entropy" if cache.startswith("entropy") else "minmax",
            fp16_modules=modules,
            opt_level=0,
            timing_cache=timing_path(seed),
            update_timing_cache=False,
        )
    )
    try:
        val = evaluate(*predict_engine(path, "val"))
    finally:
        path.unlink()
    record = {"cache": cache, "modules": modules, "seed": seed, **info, "val": val}
    LAB.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(record, indent=1) + "\n")
    print(name, val["overall"], val["at_target_recall"], flush=True)


def calib_list(size: int) -> list[Path]:
    """`size` tiles evenly spaced over the train-only calibration list, or extra train tiles."""
    base = Path("data/processed")
    tiles = [base / ln for ln in (base / "calib.txt").read_text().split()]
    if size > len(tiles):
        known = set(tiles)
        pool = [p for p in sorted((base / "images/train").glob("*.jpg")) if p not in known]
        picks = np.linspace(0, len(pool) - 1, size - len(tiles)).astype(int)
        tiles += [pool[i] for i in picks]
    else:
        tiles = [tiles[i] for i in np.linspace(0, len(tiles) - 1, size).astype(int)]
    if any(p.resolve().parent.name != "train" for p in tiles):
        raise AssertionError("Calibration tiles must come from the train split only.")
    return tiles


def cmd_onnx(_: argparse.Namespace) -> None:
    import onnx
    from ultralytics import YOLO

    OUT.mkdir(parents=True, exist_ok=True)
    tmp = OUT / "_dyn_tmp.pt"
    shutil.copy2(WEIGHTS, tmp)
    exported = Path(
        YOLO(str(tmp)).export(format="onnx", imgsz=640, opset=17, simplify=True, dynamic=True, device="cpu")
    )
    model = onnx.load(str(exported))
    for axis in (2, 3):  # only the batch stays dynamic
        dim = model.graph.input[0].type.tensor_type.shape.dim[axis]
        dim.ClearField("dim_param")
        dim.dim_value = 640
    onnx.save(model, str(DYN_ONNX))
    exported.unlink()
    tmp.unlink()


def cmd_calibrate(args: argparse.Namespace) -> None:
    from src.quantization.trt_builder import BuildSpec, build_engine

    cache, tmp = OUT / f"{args.algo}{args.size}.cache", OUT / f"_calib_{args.algo}{args.size}.engine"
    build_engine(
        BuildSpec(STATIC_ONNX, tmp, "int8", cache, args.algo, calib_list(args.size), opt_level=0)
    )
    tmp.unlink()


def cmd_seed(args: argparse.Namespace) -> None:
    from src.quantization.trt_builder import BuildSpec, build_engine

    tmp = OUT / f"_seed{args.seed}.engine"
    timing_path(args.seed).unlink(missing_ok=True)
    build_engine(
        BuildSpec(
            STATIC_ONNX, tmp, "int8", OUT / "minmax256.cache", opt_level=0,
            timing_cache=timing_path(args.seed),
        )
    )
    tmp.unlink()


def cmd_trial(args: argparse.Namespace) -> None:
    for seed in args.seeds:
        trial(args.cache, args.modules, seed)


def cmd_sweep(args: argparse.Namespace) -> None:
    k, n = map(int, args.shard.split("/"))
    # Modules 11, 12, 14, 15, 18 and 21 are Upsample/Concat: they hold no weights to protect
    modules = [m for m in range(24) if m not in (11, 12, 14, 15, 18, 21)]
    jobs = [(m, seed) for m in modules for seed in range(SEEDS)]
    for m, seed in jobs[k::n]:
        trial(args.cache, [m], seed)


# Deployable engines: (ONNX, precision, calibration cache, FP16 modules, max batch)
FINAL: dict[str, tuple[Path, str, str | None, tuple[int, ...], int | None]] = {
    "fp32": (STATIC_ONNX, "fp32", None, (), None),
    "fp16_b32": (DYN_ONNX, "fp16", None, (), 32),
    "int8_entropy": (STATIC_ONNX, "int8", "entropy256", (), None),
    "int8_mixed": (STATIC_ONNX, "int8", "entropy256", (23,), None),
}


def cmd_build(args: argparse.Namespace) -> None:
    """Full optimization level. Keep the GPU idle meanwhile: kernels are chosen by timing them."""
    from src.quantization.trt_builder import BuildSpec, build_engine

    onnx_path, precision, cache, modules, max_batch = FINAL[args.name]
    t0 = time.perf_counter()
    info = build_engine(
        BuildSpec(
            onnx_path,
            OUT / f"{args.name}.engine",
            precision,
            OUT / f"{cache}.cache" if cache else None,
            "entropy",
            fp16_modules=modules,
            max_batch=max_batch,
            timing_cache=OUT / "timing_full.cache",
        )
    )
    print(args.name, info, f"{time.perf_counter() - t0:.0f} s", flush=True)


def cmd_summary(_: argparse.Namespace) -> None:
    groups: dict[tuple[str, tuple[int, ...]], list[dict[str, Any]]] = {}
    for f in sorted(LAB.glob("*__s*.json")):
        rec = json.loads(f.read_text())
        groups.setdefault((rec["cache"], tuple(rec["modules"])), []).append(rec["val"])
    rows = []
    for (cache, modules), vals in groups.items():
        def stat(values: list[float]) -> dict[str, float]:
            return {k: round(float(f(values)), 4) for k, f in (("mean", np.mean), ("min", min), ("max", max))}

        rows.append(
            {
                "calibration": cache,
                "fp16_modules": list(modules),
                "builds": len(vals),
                **{k: stat([v["overall"][k] for v in vals]) for k in ("recall", "precision", "map50", "map50_95")},
                # Unreachable target recall counts as zero precision
                "precision_at_r95": stat([(v["at_target_recall"] or {"precision": 0})["precision"] for v in vals]),
            }
        )
    rows.sort(key=lambda r: -r["precision_at_r95"]["mean"])
    SUMMARY.write_text(json.dumps(rows, indent=1) + "\n")
    for r in rows:
        p = r["precision_at_r95"]
        print(
            f"{r['calibration']:11s} fp16={str(r['fp16_modules']):22s} n={r['builds']} "
            f"P@R95={p['mean']:.3f} [{p['min']:.3f},{p['max']:.3f}] R={r['recall']['mean']:.3f} "
            f"P={r['precision']['mean']:.3f} mAP50={r['map50']['mean']:.3f} mAP50-95={r['map50_95']['mean']:.3f}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = parser.add_subparsers(required=True)
    sub.add_parser("onnx").set_defaults(func=cmd_onnx)
    p = sub.add_parser("calibrate")
    p.add_argument("--algo", choices=("minmax", "entropy"), required=True)
    p.add_argument("--size", type=int, required=True)
    p.set_defaults(func=cmd_calibrate)
    p = sub.add_parser("seed")
    p.add_argument("--seed", type=int, required=True)
    p.set_defaults(func=cmd_seed)
    p = sub.add_parser("trial")
    p.add_argument("--cache", required=True)
    p.add_argument("--modules", type=int, nargs="*", default=[])
    p.add_argument("--seeds", type=int, nargs="*", default=list(range(SEEDS)))
    p.set_defaults(func=cmd_trial)
    p = sub.add_parser("sweep")
    p.add_argument("--shard", default="0/1")
    p.add_argument("--cache", required=True)
    p.set_defaults(func=cmd_sweep)
    p = sub.add_parser("build")
    p.add_argument("--name", choices=tuple(FINAL), required=True)
    p.set_defaults(func=cmd_build)
    sub.add_parser("summary").set_defaults(func=cmd_summary)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Unified reproducible YOLOv11s training script for PCB AOI (Baseline full-image & Tiled)."""

from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path

os.environ.setdefault("YOLO_CONFIG_DIR", "/tmp/Ultralytics")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

from ultralytics import YOLO


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train YOLOv11s for PCB AOI (full or tiled).")
    parser.add_argument(
        "--mode",
        choices=("full", "tiled"),
        required=True,
        help="Training mode: 'full' (baseline resize 640) or 'tiled' (640x640 tiles).",
    )
    parser.add_argument(
        "--weights",
        type=Path,
        default=Path("models/yolo11s.pt"),
        help="Pretrained YOLO weights path.",
    )
    parser.add_argument("--imgsz", type=int, default=640, help="Training image size.")
    parser.add_argument("--epochs", type=int, default=60, help="Max training epochs.")
    parser.add_argument("--patience", type=int, default=15, help="Early stopping patience.")
    parser.add_argument("--batch", type=int, default=None, help="Batch size override.")
    parser.add_argument("--workers", type=int, default=8, help="Dataloader workers.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--device", type=str, default="0", help="CUDA device.")
    parser.add_argument(
        "--cache",
        type=str,
        default="ram",
        help="Image cache mode ('ram', 'disk', or 'false').",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.mode == "full":
        data_yaml = Path("data/processed/pcb_full.yaml")
        run_name = "baseline_full_yolo11s"
        export_pt = Path("models/yolo11s_pcb_full.pt")
        batch = args.batch if args.batch is not None else 16
    else:
        data_yaml = Path("data/processed/pcb_tiles.yaml")
        run_name = "tiled_yolo11s"
        export_pt = Path("models/yolo11s_pcb_tiled.pt")
        batch = args.batch if args.batch is not None else 32

    if not data_yaml.is_file():
        raise FileNotFoundError(f"Dataset YAML not found: {data_yaml}")

    cache_val: bool | str = False if args.cache.lower() == "false" else args.cache

    print(
        f"[TRAIN] mode={args.mode} | data={data_yaml} | weights={args.weights} | "
        f"imgsz={args.imgsz} | epochs={args.epochs} | patience={args.patience} | "
        f"batch={batch} | workers={args.workers} | seed={args.seed}"
    )

    model = YOLO(str(args.weights))
    results = model.train(
        data=str(data_yaml),
        epochs=args.epochs,
        patience=args.patience,
        imgsz=args.imgsz,
        batch=batch,
        workers=args.workers,
        device=args.device,
        seed=args.seed,
        deterministic=True,
        cache=cache_val,
        project=str(Path("runs/detect").resolve()),
        name=run_name,
        exist_ok=True,
        flipud=0.5,
        fliplr=0.5,
        hsv_h=0.015,
        hsv_s=0.4,
        hsv_v=0.3,
        plots=True,
        verbose=True,
    )

    save_dir = Path(results.save_dir)
    best_pt = save_dir / "weights" / "best.pt"
    if not best_pt.is_file():
        raise FileNotFoundError(f"Expected best weights at {best_pt}")

    export_pt.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best_pt, export_pt)
    print(f"[DONE] Copied best weights -> {export_pt} (from {best_pt})")


if __name__ == "__main__":
    main()

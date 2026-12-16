#!/usr/bin/env python3
"""Prepare full-image YOLO dataset for Baseline (resize-to-640) comparison.

Strictly reuses the exact motherboard Group Split from Phase 1 (splits_manifest.json),
uses symbolic links to avoid duplicating raw images on disk, and converts Pascal VOC XML
annotations to full-image normalized YOLO format.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

import yaml

CLASS_NAMES: tuple[str, ...] = (
    "missing_hole",
    "mouse_bite",
    "open_circuit",
    "short",
    "spur",
    "spurious_copper",
)
CLASS_TO_ID: dict[str, int] = {name: idx for idx, name in enumerate(CLASS_NAMES)}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build full-image YOLO dataset reusing Phase 1 splits_manifest.json."
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("data/processed/splits_manifest.json"),
        help="Path to Phase 1 splits_manifest.json.",
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=Path("data/raw/PCB_DATASET"),
        help="Path to extracted PCB_DATASET directory.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/processed/full"),
        help="Output directory for full-image symlinks and YOLO labels.",
    )
    parser.add_argument(
        "--yaml-path",
        type=Path,
        default=Path("data/processed/pcb_full.yaml"),
        help="Output YOLO dataset YAML path.",
    )
    return parser.parse_args()


def convert_xml_to_yolo(xml_path: Path) -> tuple[list[str], Counter[str]]:
    root = ET.parse(xml_path).getroot()
    size = root.find("size")
    if size is None:
        raise ValueError(f"Missing <size> in {xml_path}")
    width = float(size.findtext("width", default="0"))
    height = float(size.findtext("height", default="0"))

    lines: list[str] = []
    counts: Counter[str] = Counter()
    for obj in root.findall("object"):
        cls_name = (obj.findtext("name") or "").strip()
        if cls_name not in CLASS_TO_ID:
            raise ValueError(f"Unknown class '{cls_name}' in {xml_path}")
        bnd = obj.find("bndbox")
        if bnd is None:
            raise ValueError(f"Missing <bndbox> in {xml_path}")
        xmin = float(bnd.findtext("xmin", default="0"))
        ymin = float(bnd.findtext("ymin", default="0"))
        xmax = float(bnd.findtext("xmax", default="0"))
        ymax = float(bnd.findtext("ymax", default="0"))

        xc = ((xmin + xmax) * 0.5) / width
        yc = ((ymin + ymax) * 0.5) / height
        nw = (xmax - xmin) / width
        nh = (ymax - ymin) / height
        lines.append(f"{CLASS_TO_ID[cls_name]} {xc:.6f} {yc:.6f} {nw:.6f} {nh:.6f}")
        counts[cls_name] += 1
    return lines, counts


def main() -> None:
    args = parse_args()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))

    # Anti-leakage verification against Phase 1 manifest
    train_boards = set(manifest["train"]["boards"])
    val_boards = set(manifest["val"]["boards"])
    test_boards = set(manifest["test"]["boards"])
    assert not (train_boards & val_boards), "Leakage: train & val share boards"
    assert not (train_boards & test_boards), "Leakage: train & test share boards"
    assert not (val_boards & test_boards), "Leakage: val & test share boards"

    # Index XML files by stem
    xml_map = {p.stem: p for p in (args.raw_dir / "Annotations").rglob("*.xml")}

    # Prepare clean output directories
    for sub in ("images", "labels"):
        sub_dir = args.output_dir / sub
        if sub_dir.exists():
            shutil.rmtree(sub_dir)
        for split in ("train", "val", "test"):
            (sub_dir / split).mkdir(parents=True, exist_ok=True)

    for split in ("train", "val", "test"):
        img_out = args.output_dir / "images" / split
        lbl_out = args.output_dir / "labels" / split
        split_counts: Counter[str] = Counter()
        img_paths = manifest[split]["images"]
        for raw_img_str in img_paths:
            src_img = Path(raw_img_str).resolve()
            if not src_img.is_file():
                raise FileNotFoundError(f"Missing source image: {src_img}")
            stem = src_img.stem
            board_id = stem.split("_")[0]
            assert board_id in set(manifest[split]["boards"]), f"Board mismatch for {stem}"

            dst_img = img_out / src_img.name
            os.symlink(src_img, dst_img)

            xml_path = xml_map[stem]
            lines, counts = convert_xml_to_yolo(xml_path)
            split_counts.update(counts)
            (lbl_out / f"{stem}.txt").write_text(
                ("\n".join(lines) + "\n") if lines else "",
                encoding="utf-8",
            )

        print(
            f"[FULL] {split:5s}: {len(img_paths):3d} images (symlinks), "
            f"{sum(split_counts.values()):4d} bboxes, boards={manifest[split]['boards']}"
        )

    cfg = {
        "path": str(args.output_dir.resolve()),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "nc": len(CLASS_NAMES),
        "names": {idx: name for idx, name in enumerate(CLASS_NAMES)},
    }
    args.yaml_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    print(f"[DONE] Wrote {args.yaml_path}")


if __name__ == "__main__":
    main()

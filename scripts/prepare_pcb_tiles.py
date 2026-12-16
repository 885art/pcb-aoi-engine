#!/usr/bin/env python3
"""Prepare leak-free tiled YOLO dataset and INT8 calibration set for PKU-Market-PCB.

Key guarantees:
1. Strict Group Split by PCB motherboard Template ID (prefix of filename) BEFORE tiling,
   ensuring zero board leakage across train / val / test splits.
2. Sliding-window 640x640 tiling with 20% overlap (stride 512) and edge clamping (no black padding).
3. Visibility-aware bounding box clipping and conversion to normalized YOLO format,
   with 100% original ground-truth defect coverage verification.
4. Controlled stratified background-negative tile sampling per split.
5. Independent INT8 PTQ calibration subset sampled strictly from train tiles only.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import time
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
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


@dataclass(frozen=True)
class BBox:
    cls_id: int
    xmin: float
    ymin: float
    xmax: float
    ymax: float

    @property
    def area(self) -> float:
        return max(0.0, self.xmax - self.xmin) * max(0.0, self.ymax - self.ymin)


@dataclass(frozen=True)
class ImageRecord:
    stem: str
    board_id: str
    image_path: Path
    xml_path: Path
    width: int
    height: int
    boxes: tuple[BBox, ...]


@dataclass(frozen=True)
class TileSpec:
    tile_name: str
    split: str
    board_id: str
    source_stem: str
    tx: int
    ty: int
    tile_size: int
    yolo_labels: tuple[tuple[int, float, float, float, float], ...]

    @property
    def is_positive(self) -> bool:
        return len(self.yolo_labels) > 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Group-split PKU-Market-PCB by motherboard ID and tile into 640x640 YOLO dataset."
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
        default=Path("data/processed"),
        help="Output directory for tiled YOLO dataset and YAML configs.",
    )
    parser.add_argument("--tile-size", type=int, default=640, help="Square tile size in pixels.")
    parser.add_argument(
        "--overlap",
        type=float,
        default=0.20,
        help="Fractional overlap between adjacent tiles (default: 0.20).",
    )
    parser.add_argument(
        "--min-visibility",
        type=float,
        default=0.40,
        help="Minimum visible area ratio of a clipped box to retain in a tile.",
    )
    parser.add_argument(
        "--min-box-px",
        type=float,
        default=4.0,
        help="Minimum width and height (pixels) of a clipped box to retain.",
    )
    parser.add_argument(
        "--val-boards",
        type=str,
        default="09,10",
        help="Comma-separated motherboard IDs assigned to validation split.",
    )
    parser.add_argument(
        "--test-boards",
        type=str,
        default="11,12",
        help="Comma-separated motherboard IDs assigned to test split.",
    )
    parser.add_argument(
        "--train-neg-ratio",
        type=float,
        default=0.15,
        help="Background-only negative tiles retained relative to positive tiles in train.",
    )
    parser.add_argument(
        "--val-neg-ratio",
        type=float,
        default=0.15,
        help="Background-only negative tiles retained relative to positive tiles in val.",
    )
    parser.add_argument(
        "--test-neg-ratio",
        type=float,
        default=0.20,
        help="Background-only negative tiles retained relative to positive tiles in test.",
    )
    parser.add_argument(
        "--calib-size",
        type=int,
        default=256,
        help="Number of tiles sampled strictly from train split for TensorRT INT8 PTQ calibration.",
    )
    parser.add_argument(
        "--jpeg-quality",
        type=int,
        default=95,
        help="JPEG save quality for tiles (1-100).",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed for deterministic sampling.")
    parser.add_argument(
        "--workers",
        type=int,
        default=os.cpu_count() or 4,
        help="Number of worker processes for parallel image tiling.",
    )
    return parser.parse_args()


def parse_board_list(raw: str) -> list[str]:
    boards = [b.strip() for b in raw.split(",") if b.strip()]
    if not boards:
        raise ValueError("Board list cannot be empty.")
    return sorted(set(boards))


def load_dataset_records(raw_dir: Path) -> list[ImageRecord]:
    images_root = raw_dir / "images"
    ann_root = raw_dir / "Annotations"
    if not images_root.is_dir() or not ann_root.is_dir():
        raise FileNotFoundError(f"Expected images/ and Annotations/ under {raw_dir}")

    image_map: dict[str, Path] = {}
    for path in sorted(images_root.rglob("*.jpg")):
        stem = path.stem
        if stem in image_map:
            raise ValueError(f"Duplicate image stem detected: {stem}")
        image_map[stem] = path

    xml_map: dict[str, Path] = {}
    for path in sorted(ann_root.rglob("*.xml")):
        stem = path.stem
        if stem in xml_map:
            raise ValueError(f"Duplicate XML stem detected: {stem}")
        xml_map[stem] = path

    if set(image_map) != set(xml_map):
        only_img = sorted(set(image_map) - set(xml_map))
        only_xml = sorted(set(xml_map) - set(image_map))
        raise ValueError(
            f"Image/XML mismatch: {len(only_img)} only in images, {len(only_xml)} only in XML"
        )

    records: list[ImageRecord] = []
    for stem in sorted(image_map):
        board_id = stem.split("_")[0]
        if not board_id.isdigit():
            raise ValueError(f"Unexpected filename format (cannot parse board ID): {stem}")

        xml_path = xml_map[stem]
        root = ET.parse(xml_path).getroot()
        size_node = root.find("size")
        if size_node is None:
            raise ValueError(f"Missing <size> in {xml_path}")
        width = int(size_node.findtext("width", default="0"))
        height = int(size_node.findtext("height", default="0"))

        boxes: list[BBox] = []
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
            if not (0 <= xmin < xmax <= width and 0 <= ymin < ymax <= height):
                raise ValueError(
                    f"Out-of-bounds bbox {(xmin, ymin, xmax, ymax)} for {(width, height)} in {xml_path}"
                )
            boxes.append(BBox(CLASS_TO_ID[cls_name], xmin, ymin, xmax, ymax))

        records.append(
            ImageRecord(
                stem=stem,
                board_id=board_id,
                image_path=image_map[stem],
                xml_path=xml_path,
                width=width,
                height=height,
                boxes=tuple(boxes),
            )
        )
    return records


def assign_group_splits(
    records: list[ImageRecord],
    val_boards: list[str],
    test_boards: list[str],
) -> tuple[dict[str, list[str]], dict[str, list[ImageRecord]]]:
    all_boards = sorted({rec.board_id for rec in records})
    all_set = set(all_boards)
    val_set = set(val_boards)
    test_set = set(test_boards)

    unknown = (val_set | test_set) - all_set
    if unknown:
        raise ValueError(f"Unknown board IDs requested: {sorted(unknown)}. Available: {all_boards}")
    if val_set & test_set:
        raise ValueError(f"Overlap between val_boards and test_boards: {sorted(val_set & test_set)}")

    train_set = all_set - val_set - test_set
    if not train_set:
        raise ValueError("Train split has no motherboards remaining.")

    # Strict anti-leakage assertions
    assert not (train_set & val_set), "Data leakage: train and val share motherboards!"
    assert not (train_set & test_set), "Data leakage: train and test share motherboards!"
    assert not (val_set & test_set), "Data leakage: val and test share motherboards!"
    assert (train_set | val_set | test_set) == all_set, "Some motherboards were not assigned!"

    board_to_split: dict[str, str] = {}
    for b in train_set:
        board_to_split[b] = "train"
    for b in val_set:
        board_to_split[b] = "val"
    for b in test_set:
        board_to_split[b] = "test"

    split_records: dict[str, list[ImageRecord]] = {"train": [], "val": [], "test": []}
    for rec in records:
        split_records[board_to_split[rec.board_id]].append(rec)

    split_boards = {
        "train": sorted(train_set),
        "val": sorted(val_set),
        "test": sorted(test_set),
    }
    return split_boards, split_records


def compute_tile_coords(dim: int, tile_size: int, stride: int) -> list[int]:
    if dim < tile_size:
        raise ValueError(f"Image dimension {dim} is smaller than tile_size {tile_size}")
    coords = list(range(0, dim - tile_size + 1, stride))
    if coords[-1] != dim - tile_size:
        coords.append(dim - tile_size)
    return coords


def plan_tiles_for_record(
    rec: ImageRecord,
    split: str,
    tile_size: int,
    stride: int,
    min_visibility: float,
    min_box_px: float,
) -> tuple[list[TileSpec], list[TileSpec], int]:
    """Plan all positive and negative tiles for a single image record."""
    xs = compute_tile_coords(rec.width, tile_size, stride)
    ys = compute_tile_coords(rec.height, tile_size, stride)

    # First pass: compute candidate boxes per tile and track best tile per GT box
    tile_entries: list[tuple[int, int, list[tuple[int, float, float, float, float]]]] = []
    covered_gt: set[int] = set()
    best_tile_for_gt: dict[int, tuple[float, int, tuple[int, float, float, float, float]]] = {}

    for ty in ys:
        ty2 = ty + tile_size
        for tx in xs:
            tx2 = tx + tile_size
            labels: list[tuple[int, float, float, float, float]] = []

            for gt_idx, box in enumerate(rec.boxes):
                ix1 = max(box.xmin, float(tx))
                iy1 = max(box.ymin, float(ty))
                ix2 = min(box.xmax, float(tx2))
                iy2 = min(box.ymax, float(ty2))
                iw = ix2 - ix1
                ih = iy2 - iy1
                if iw <= 0.0 or ih <= 0.0:
                    continue

                vis = (iw * ih) / box.area
                xc = ((ix1 + ix2) * 0.5 - tx) / tile_size
                yc = ((iy1 + iy2) * 0.5 - ty) / tile_size
                nw = iw / tile_size
                nh = ih / tile_size
                yolo_box = (
                    box.cls_id,
                    min(max(xc, 0.0), 1.0),
                    min(max(yc, 0.0), 1.0),
                    min(max(nw, 0.0), 1.0),
                    min(max(nh, 0.0), 1.0),
                )

                tile_idx = len(tile_entries)
                if gt_idx not in best_tile_for_gt or vis > best_tile_for_gt[gt_idx][0]:
                    best_tile_for_gt[gt_idx] = (vis, tile_idx, yolo_box)

                if vis >= min_visibility and iw >= min_box_px and ih >= min_box_px:
                    labels.append(yolo_box)
                    covered_gt.add(gt_idx)

            tile_entries.append((tx, ty, labels))

    # Defensive guarantee: ensure 100% of original GT boxes appear in at least one tile
    fallback_added = 0
    for gt_idx in range(len(rec.boxes)):
        if gt_idx not in covered_gt:
            _, best_tile_idx, yolo_box = best_tile_for_gt[gt_idx]
            tile_entries[best_tile_idx][2].append(yolo_box)
            covered_gt.add(gt_idx)
            fallback_added += 1

    pos_tiles: list[TileSpec] = []
    neg_tiles: list[TileSpec] = []
    for tx, ty, labels in tile_entries:
        tile_name = f"{rec.stem}_x{tx:04d}_y{ty:04d}"
        spec = TileSpec(
            tile_name=tile_name,
            split=split,
            board_id=rec.board_id,
            source_stem=rec.stem,
            tx=tx,
            ty=ty,
            tile_size=tile_size,
            yolo_labels=tuple(labels),
        )
        if spec.is_positive:
            pos_tiles.append(spec)
        else:
            neg_tiles.append(spec)

    assert len(covered_gt) == len(rec.boxes), f"Uncovered GT boxes in {rec.stem}"
    return pos_tiles, neg_tiles, fallback_added


def sample_negatives_stratified_by_board(
    neg_tiles: list[TileSpec],
    target_count: int,
    rng: random.Random,
) -> list[TileSpec]:
    """Deterministically sample negative tiles proportionally across motherboards."""
    if target_count <= 0 or not neg_tiles:
        return []
    if target_count >= len(neg_tiles):
        return sorted(neg_tiles, key=lambda t: t.tile_name)

    by_board: dict[str, list[TileSpec]] = defaultdict(list)
    for t in neg_tiles:
        by_board[t.board_id].append(t)

    total_avail = len(neg_tiles)
    quotas: dict[str, int] = {}
    remainders: list[tuple[float, str]] = []
    allocated = 0
    for board_id in sorted(by_board):
        exact = target_count * (len(by_board[board_id]) / total_avail)
        base = min(len(by_board[board_id]), int(exact))
        quotas[board_id] = base
        allocated += base
        remainders.append((exact - base, board_id))

    # Distribute remaining quota to boards with largest fractional remainder
    remaining = target_count - allocated
    for _, board_id in sorted(remainders, key=lambda x: (-x[0], x[1])):
        if remaining <= 0:
            break
        if quotas[board_id] < len(by_board[board_id]):
            quotas[board_id] += 1
            remaining -= 1

    selected: list[TileSpec] = []
    for board_id in sorted(by_board):
        pool = sorted(by_board[board_id], key=lambda t: t.tile_name)
        q = quotas[board_id]
        if q > 0:
            selected.extend(rng.sample(pool, q))

    return sorted(selected, key=lambda t: t.tile_name)


def process_single_image_job(
    image_path_str: str,
    tiles: list[TileSpec],
    images_out_dir_str: str,
    labels_out_dir_str: str,
    jpeg_quality: int,
) -> tuple[int, int]:
    """Worker function: read one full-res image once, crop and write all its selected tiles."""
    img = cv2.imread(image_path_str, cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError(f"Failed to read image: {image_path_str}")

    h, w = img.shape[:2]
    images_out = Path(images_out_dir_str)
    labels_out = Path(labels_out_dir_str)
    encode_params = [int(cv2.IMWRITE_JPEG_QUALITY), jpeg_quality]

    written_tiles = 0
    written_boxes = 0
    for spec in tiles:
        tx, ty, ts = spec.tx, spec.ty, spec.tile_size
        if tx + ts > w or ty + ts > h:
            raise ValueError(
                f"Tile crop ({tx},{ty},{ts}) exceeds image size ({w},{h}) for {image_path_str}"
            )
        crop = img[ty : ty + ts, tx : tx + ts]
        out_img = images_out / f"{spec.tile_name}.jpg"
        ok = cv2.imwrite(str(out_img), crop, encode_params)
        if not ok:
            raise RuntimeError(f"Failed to write tile image: {out_img}")

        out_lbl = labels_out / f"{spec.tile_name}.txt"
        if spec.yolo_labels:
            lines = [
                f"{cls_id} {xc:.6f} {yc:.6f} {nw:.6f} {nh:.6f}"
                for cls_id, xc, yc, nw, nh in spec.yolo_labels
            ]
            out_lbl.write_text("\n".join(lines) + "\n", encoding="utf-8")
            written_boxes += len(spec.yolo_labels)
        else:
            out_lbl.write_text("", encoding="utf-8")
        written_tiles += 1

    return written_tiles, written_boxes


def sample_int8_calib_tiles(
    train_tiles: list[TileSpec],
    calib_size: int,
    rng: random.Random,
) -> list[TileSpec]:
    """Sample a stratified INT8 PTQ calibration subset strictly from train tiles."""
    if calib_size > len(train_tiles):
        raise ValueError(f"calib_size ({calib_size}) exceeds total train tiles ({len(train_tiles)})")

    pos_tiles = sorted([t for t in train_tiles if t.is_positive], key=lambda t: t.tile_name)
    neg_tiles = sorted([t for t in train_tiles if not t.is_positive], key=lambda t: t.tile_name)

    # Mirror train negative proportion (roughly ~13-15% background) while ensuring >=1 if available
    neg_ratio_in_train = len(neg_tiles) / len(train_tiles) if train_tiles else 0.0
    neg_quota = min(len(neg_tiles), round(calib_size * neg_ratio_in_train))
    pos_quota = calib_size - neg_quota

    # Group positive tiles by their contained defect classes (round-robin stratified sampling)
    by_class: dict[int, list[TileSpec]] = defaultdict(list)
    for t in pos_tiles:
        present_classes = sorted({lbl[0] for lbl in t.yolo_labels})
        for cls_id in present_classes:
            by_class[cls_id].append(t)

    for cls_id in by_class:
        rng.shuffle(by_class[cls_id])

    selected_pos: list[TileSpec] = []
    selected_names: set[str] = set()
    class_ids = list(range(len(CLASS_NAMES)))

    # Round-robin across all 6 defect classes to keep calibration class-balanced
    progress = True
    while len(selected_pos) < pos_quota and progress:
        progress = False
        for cls_id in class_ids:
            if len(selected_pos) >= pos_quota:
                break
            pool = by_class[cls_id]
            while pool:
                cand = pool.pop()
                if cand.tile_name not in selected_names:
                    selected_pos.append(cand)
                    selected_names.add(cand.tile_name)
                    progress = True
                    break

    selected_neg = rng.sample(neg_tiles, neg_quota) if neg_quota > 0 else []
    calib_tiles = sorted(selected_pos + selected_neg, key=lambda t: t.tile_name)

    # Strict anti-leakage verification
    assert len(calib_tiles) == calib_size, f"Expected {calib_size} calib tiles, got {len(calib_tiles)}"
    assert all(t.split == "train" for t in calib_tiles), "Calibration set contains non-train tiles!"
    assert len({t.tile_name for t in calib_tiles}) == calib_size, "Duplicate tiles in calibration set!"
    return calib_tiles


def write_yaml_configs(output_dir: Path) -> None:
    resolved_out = output_dir.resolve()
    names_dict = {idx: name for idx, name in enumerate(CLASS_NAMES)}

    tiles_cfg = {
        "path": str(resolved_out),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "nc": len(CLASS_NAMES),
        "names": names_dict,
    }
    (output_dir / "pcb_tiles.yaml").write_text(
        yaml.safe_dump(tiles_cfg, sort_keys=False),
        encoding="utf-8",
    )

    calib_cfg = {
        "path": str(resolved_out),
        "train": "calib.txt",
        "val": "calib.txt",
        "nc": len(CLASS_NAMES),
        "names": names_dict,
    }
    (output_dir / "pcb_calib.yaml").write_text(
        yaml.safe_dump(calib_cfg, sort_keys=False),
        encoding="utf-8",
    )


def print_validation_report(report: dict[str, Any]) -> None:
    sep = "=" * 86
    print(f"\n{sep}")
    print("PCB AOI PHASE 1 DATASET & ANTI-LEAKAGE VERIFICATION REPORT")
    print(sep)

    print("\n[1] Motherboard Group Split (Zero-Leakage Verification)")
    for split in ("train", "val", "test"):
        boards = report["splits"][split]["boards"]
        print(f"  - {split.upper():5s} ({len(boards)} boards): {', '.join(boards)}")
    print(f"  - Pairwise board intersections empty: {report['leakage_checks']['board_intersections_empty']}")

    print("\n[2] Split Statistics (Original Images & 640x640 Tiles)")
    header = (
        f"  {'Split':<7} | {'Orig Imgs':>9} | {'Total Tiles':>11} | "
        f"{'Pos Tiles':>9} | {'Neg Tiles':>9} | {'Neg %':>6} | {'Tiled BBoxes':>12}"
    )
    print(header)
    print("  " + "-" * (len(header) - 2))
    for split in ("train", "val", "test"):
        s = report["splits"][split]
        neg_pct = (100.0 * s["neg_tiles"] / s["total_tiles"]) if s["total_tiles"] else 0.0
        print(
            f"  {split.upper():<7} | {s['orig_images']:>9d} | {s['total_tiles']:>11d} | "
            f"{s['pos_tiles']:>9d} | {s['neg_tiles']:>9d} | {neg_pct:>5.1f}% | {s['tiled_bboxes']:>12d}"
        )

    print("\n[3] 6 Defect Classes Bounding Box Distribution (Original GT -> Tiled YOLO)")
    cls_header = (
        f"  {'ID':<2} | {'Class Name':<16} | {'Train (Orig/Tile)':>18} | "
        f"{'Val (Orig/Tile)':>16} | {'Test (Orig/Tile)':>17} | {'Total Orig':>10}"
    )
    print(cls_header)
    print("  " + "-" * (len(cls_header) - 2))
    for idx, cls_name in enumerate(CLASS_NAMES):
        tr_o = report["splits"]["train"]["orig_class_counts"][cls_name]
        tr_t = report["splits"]["train"]["tiled_class_counts"][cls_name]
        va_o = report["splits"]["val"]["orig_class_counts"][cls_name]
        va_t = report["splits"]["val"]["tiled_class_counts"][cls_name]
        te_o = report["splits"]["test"]["orig_class_counts"][cls_name]
        te_t = report["splits"]["test"]["tiled_class_counts"][cls_name]
        tot_o = tr_o + va_o + te_o
        print(
            f"  {idx:<2d} | {cls_name:<16} | {f'{tr_o} / {tr_t}':>18} | "
            f"{f'{va_o} / {va_t}':>16} | {f'{te_o} / {te_t}':>17} | {tot_o:>10d}"
        )

    calib = report["int8_calib"]
    print("\n[4] TensorRT INT8 PTQ Calibration Set (Strictly Train-Only)")
    print(
        f"  - Total calib tiles: {calib['total_tiles']} "
        f"(Positive: {calib['pos_tiles']}, Background Neg: {calib['neg_tiles']})"
    )
    print(f"  - Source boards: {', '.join(calib['boards'])}")
    print(f"  - Strictly subset of train (0 val/test overlap): {calib['strictly_train_only']}")
    print(f"  - Class box counts in calib: {calib['class_box_counts']}")
    print(f"  - Outputs: {report['artifacts']['tiles_yaml']}, {report['artifacts']['calib_yaml']}")
    print(sep + "\n")


def main() -> None:
    t0 = time.perf_counter()
    args = parse_args()

    if not (0.0 <= args.overlap < 1.0):
        raise ValueError(f"--overlap must be in [0, 1), got {args.overlap}")
    stride = int(round(args.tile_size * (1.0 - args.overlap)))
    if stride <= 0:
        raise ValueError(f"Invalid stride {stride}")

    val_boards = parse_board_list(args.val_boards)
    test_boards = parse_board_list(args.test_boards)
    rng = random.Random(args.seed)

    print(f"[INFO] Loading dataset from {args.raw_dir} ...")
    records = load_dataset_records(args.raw_dir)
    split_boards, split_records = assign_group_splits(records, val_boards, test_boards)

    neg_ratios = {
        "train": args.train_neg_ratio,
        "val": args.val_neg_ratio,
        "test": args.test_neg_ratio,
    }

    # Prepare clean output directories
    output_dir: Path = args.output_dir
    for sub in ("images", "labels"):
        sub_path = output_dir / sub
        if sub_path.exists():
            shutil.rmtree(sub_path)
        for split in ("train", "val", "test"):
            (sub_path / split).mkdir(parents=True, exist_ok=True)

    # Stage 1: Plan all tiles deterministically and subsample background negatives
    selected_tiles_by_split: dict[str, list[TileSpec]] = {}
    fallback_total = 0
    raw_tile_stats: dict[str, dict[str, int]] = {}

    for split in ("train", "val", "test"):
        all_pos: list[TileSpec] = []
        all_neg: list[TileSpec] = []
        for rec in split_records[split]:
            pos, neg, fb = plan_tiles_for_record(
                rec=rec,
                split=split,
                tile_size=args.tile_size,
                stride=stride,
                min_visibility=args.min_visibility,
                min_box_px=args.min_box_px,
            )
            all_pos.extend(pos)
            all_neg.extend(neg)
            fallback_total += fb

        target_neg = round(len(all_pos) * neg_ratios[split])
        sampled_neg = sample_negatives_stratified_by_board(all_neg, target_neg, rng)
        selected_tiles_by_split[split] = sorted(all_pos + sampled_neg, key=lambda t: t.tile_name)
        raw_tile_stats[split] = {
            "candidate_pos_tiles": len(all_pos),
            "candidate_neg_tiles": len(all_neg),
            "kept_neg_tiles": len(sampled_neg),
        }

    # Stage 2: Execute parallel image cropping and label writing grouped by source image
    record_lookup = {rec.stem: rec for rec in records}
    jobs: list[tuple[str, list[TileSpec], str, str, int]] = []
    for split in ("train", "val", "test"):
        tiles_by_src: dict[str, list[TileSpec]] = defaultdict(list)
        for spec in selected_tiles_by_split[split]:
            tiles_by_src[spec.source_stem].append(spec)
        img_out = str(output_dir / "images" / split)
        lbl_out = str(output_dir / "labels" / split)
        for src_stem in sorted(tiles_by_src):
            jobs.append(
                (
                    str(record_lookup[src_stem].image_path),
                    tiles_by_src[src_stem],
                    img_out,
                    lbl_out,
                    args.jpeg_quality,
                )
            )

    print(
        f"[INFO] Slicing {len(jobs)} source images into "
        f"{sum(len(v) for v in selected_tiles_by_split.values())} tiles "
        f"using {args.workers} workers (tile={args.tile_size}, stride={stride}) ..."
    )
    total_written_tiles = 0
    total_written_boxes = 0
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        futures = [executor.submit(process_single_image_job, *job) for job in jobs]
        for fut in as_completed(futures):
            wt, wb = fut.result()
            total_written_tiles += wt
            total_written_boxes += wb

    # Stage 3: Build independent INT8 PTQ calibration list strictly from train split
    calib_tiles = sample_int8_calib_tiles(selected_tiles_by_split["train"], args.calib_size, rng)
    calib_lines = [f"./images/train/{t.tile_name}.jpg" for t in calib_tiles]
    (output_dir / "calib.txt").write_text("\n".join(calib_lines) + "\n", encoding="utf-8")

    # Save full-resolution test image paths for future SAHI end-to-end evaluation
    test_full_lines = [str(rec.image_path.resolve()) for rec in split_records["test"]]
    (output_dir / "test_full_images.txt").write_text(
        "\n".join(test_full_lines) + "\n", encoding="utf-8"
    )

    write_yaml_configs(output_dir)

    # Verify zero leakage across all levels
    train_boards_set = set(split_boards["train"])
    val_boards_set = set(split_boards["val"])
    test_boards_set = set(split_boards["test"])
    board_intersections_empty = (
        len(train_boards_set & val_boards_set) == 0
        and len(train_boards_set & test_boards_set) == 0
        and len(val_boards_set & test_boards_set) == 0
    )
    calib_boards = sorted({t.board_id for t in calib_tiles})
    calib_strictly_train = (
        all(t.split == "train" for t in calib_tiles)
        and set(calib_boards).issubset(train_boards_set)
        and len(set(calib_boards) & (val_boards_set | test_boards_set)) == 0
    )
    assert board_intersections_empty, "Motherboard intersection check failed!"
    assert calib_strictly_train, "INT8 calibration anti-leakage check failed!"

    # Build structured report & manifest
    splits_summary: dict[str, Any] = {}
    splits_manifest: dict[str, Any] = {}
    for split in ("train", "val", "test"):
        orig_cls = Counter()
        for rec in split_records[split]:
            for b in rec.boxes:
                orig_cls[CLASS_NAMES[b.cls_id]] += 1

        tiled_cls = Counter()
        pos_count = 0
        neg_count = 0
        for t in selected_tiles_by_split[split]:
            if t.is_positive:
                pos_count += 1
                for lbl in t.yolo_labels:
                    tiled_cls[CLASS_NAMES[lbl[0]]] += 1
            else:
                neg_count += 1

        splits_summary[split] = {
            "boards": split_boards[split],
            "orig_images": len(split_records[split]),
            "orig_bboxes": sum(orig_cls.values()),
            "total_tiles": pos_count + neg_count,
            "pos_tiles": pos_count,
            "neg_tiles": neg_count,
            "tiled_bboxes": sum(tiled_cls.values()),
            "orig_class_counts": {c: orig_cls[c] for c in CLASS_NAMES},
            "tiled_class_counts": {c: tiled_cls[c] for c in CLASS_NAMES},
            "raw_candidates": raw_tile_stats[split],
        }
        splits_manifest[split] = {
            "boards": split_boards[split],
            "images": [str(rec.image_path) for rec in split_records[split]],
        }

    calib_cls_boxes = Counter()
    for t in calib_tiles:
        for lbl in t.yolo_labels:
            calib_cls_boxes[CLASS_NAMES[lbl[0]]] += 1

    elapsed = time.perf_counter() - t0
    report: dict[str, Any] = {
        "config": {
            "raw_dir": str(args.raw_dir),
            "output_dir": str(output_dir),
            "tile_size": args.tile_size,
            "overlap": args.overlap,
            "stride": stride,
            "min_visibility": args.min_visibility,
            "min_box_px": args.min_box_px,
            "neg_ratios": neg_ratios,
            "calib_size": args.calib_size,
            "seed": args.seed,
            "workers": args.workers,
        },
        "elapsed_seconds": round(elapsed, 2),
        "fallback_boxes_rescued": fallback_total,
        "written_tiles": total_written_tiles,
        "written_boxes": total_written_boxes,
        "leakage_checks": {
            "board_intersections_empty": board_intersections_empty,
            "calib_strictly_train_only": calib_strictly_train,
        },
        "splits": splits_summary,
        "int8_calib": {
            "total_tiles": len(calib_tiles),
            "pos_tiles": sum(1 for t in calib_tiles if t.is_positive),
            "neg_tiles": sum(1 for t in calib_tiles if not t.is_positive),
            "boards": calib_boards,
            "strictly_train_only": calib_strictly_train,
            "class_box_counts": {c: calib_cls_boxes[c] for c in CLASS_NAMES},
        },
        "artifacts": {
            "tiles_yaml": str(output_dir / "pcb_tiles.yaml"),
            "calib_yaml": str(output_dir / "pcb_calib.yaml"),
            "calib_txt": str(output_dir / "calib.txt"),
            "test_full_images": str(output_dir / "test_full_images.txt"),
            "splits_manifest": str(output_dir / "splits_manifest.json"),
            "dataset_report": str(output_dir / "dataset_report.json"),
        },
    }

    (output_dir / "splits_manifest.json").write_text(
        json.dumps(splits_manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    (output_dir / "dataset_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    print_validation_report(report)
    print(f"[DONE] Completed in {elapsed:.2f}s (fallback rescued boxes: {fallback_total}).")


if __name__ == "__main__":
    main()

"""Unit tests for tiling geometry, coordinate back-projection, NMS-IOS, and anti-leakage splits."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from scripts.prepare_pcb_tiles import BBox, ImageRecord, assign_group_splits
from src.inference.tiling import (
    class_aware_nms_ios,
    compute_tile_coords,
    decode_yolo_output,
    generate_tile_grid,
    project_tile_boxes_to_image,
)


def test_compute_tile_coords_full_coverage_and_edge_clamping() -> None:
    coords = compute_tile_coords(dim=2282, tile_size=640, overlap=0.20)
    assert coords[0] == 0
    assert coords[-1] == 2282 - 640
    # Verify consecutive windows overlap by at least 128 px and cover every pixel
    for prev, nxt in zip(coords, coords[1:], strict=False):
        assert (prev + 640) - nxt >= 128


def test_compute_tile_coords_small_image() -> None:
    assert compute_tile_coords(dim=500, tile_size=640, overlap=0.20) == [0]


def test_generate_tile_grid_dimensions() -> None:
    grid = generate_tile_grid(img_width=2282, img_height=2248, tile_size=640, overlap=0.20)
    assert len(grid) == 25  # 5 x 5 tiles for 2282x2248 at stride 512
    assert grid[0] == (0, 0)
    assert grid[-1] == (2282 - 640, 2248 - 640)


def test_decode_and_project_tile_boxes_to_full_image() -> None:
    # Synthetic YOLOv11 output (1, 10, 2): 2 anchors, 6 classes
    raw = np.zeros((1, 10, 2), dtype=np.float32)
    # Anchor 0: centered at (100, 200), size (60, 40), class 2 (open_circuit) score 0.85
    raw[0, 0:4, 0] = [100.0, 200.0, 60.0, 40.0]
    raw[0, 4 + 2, 0] = 0.85
    # Anchor 1: low confidence 0.10 -> should be filtered out
    raw[0, 0:4, 1] = [50.0, 50.0, 20.0, 20.0]
    raw[0, 4 + 0, 1] = 0.10

    xyxy, scores, cls_ids = decode_yolo_output(raw, conf_threshold=0.25)
    assert len(xyxy) == 1
    assert cls_ids[0] == 2
    assert np.isclose(scores[0], 0.85)
    np.testing.assert_allclose(xyxy[0], [70.0, 180.0, 130.0, 220.0])

    # Project from tile origin (tx=512, ty=1024) back to full 2282x2248 image
    proj = project_tile_boxes_to_image(xyxy, tx=512, ty=1024, img_width=2282, img_height=2248)
    np.testing.assert_allclose(proj[0], [582.0, 1204.0, 642.0, 1244.0])


def test_class_aware_nms_ios_suppresses_partial_overlap_duplicate() -> None:
    # Box 0: full defect detected in tile A (score 0.88)
    # Box 1: partial edge-crop sliver of same defect from adjacent tile B (score 0.62, IoU < 0.5, IOS = 1.0)
    # Box 2: distinct defect of same class far away (score 0.75)
    # Box 3: overlapping box of a DIFFERENT class -> must NOT be suppressed
    boxes = np.array(
        [
            [100.0, 100.0, 200.0, 200.0],
            [150.0, 105.0, 198.0, 195.0],
            [500.0, 500.0, 560.0, 560.0],
            [105.0, 105.0, 195.0, 195.0],
        ],
        dtype=np.float32,
    )
    scores = np.array([0.88, 0.62, 0.75, 0.80], dtype=np.float32)
    class_ids = np.array([4, 4, 4, 1], dtype=np.int64)

    kept = class_aware_nms_ios(boxes, scores, class_ids, ios_threshold=0.50, iou_threshold=0.50)
    assert len(kept) == 3
    kept_pairs = [(d.class_id, round(d.confidence, 2)) for d in kept]
    assert kept_pairs == [(4, 0.88), (1, 0.80), (4, 0.75)]


def test_group_split_enforces_zero_motherboard_leakage() -> None:
    dummy_records = [
        ImageRecord(
            stem=f"{bid}_missing_hole_{i:02d}",
            board_id=bid,
            image_path=Path(f"{bid}_{i}.jpg"),
            xml_path=Path(f"{bid}_{i}.xml"),
            width=2500,
            height=2000,
            boxes=(BBox(0, 100.0, 100.0, 160.0, 160.0),),
        )
        for bid in ("01", "04", "05", "06", "07", "08", "09", "10", "11", "12")
        for i in range(3)
    ]

    split_boards, split_records = assign_group_splits(
        dummy_records, val_boards=["09", "10"], test_boards=["11", "12"]
    )
    tr, va, te = set(split_boards["train"]), set(split_boards["val"]), set(split_boards["test"])
    assert tr == {"01", "04", "05", "06", "07", "08"}
    assert va == {"09", "10"}
    assert te == {"11", "12"}
    assert not (tr & va) and not (tr & te) and not (va & te)

    # Every image record inside each split must strictly match its split's boards
    for split_name in ("train", "val", "test"):
        allowed = set(split_boards[split_name])
        assert all(rec.board_id in allowed for rec in split_records[split_name])

    # Overlapping val/test board arguments must raise ValueError
    with pytest.raises(ValueError, match="Overlap"):
        assign_group_splits(dummy_records, val_boards=["09", "11"], test_boards=["11", "12"])

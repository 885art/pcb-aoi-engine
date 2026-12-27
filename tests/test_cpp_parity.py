"""C++ tiling and NMS must behave exactly like the Python reference (no GPU needed)."""

from __future__ import annotations

import numpy as np
import pytest

from src.inference.cpp_engine import load_cpp_module
from src.inference.tiling import class_aware_nms_ios, generate_tile_grid

try:
    cpp = load_cpp_module("pcb_aoi_cpu")
except ImportError:
    pytest.skip("C++ module not built (run cpp/build.sh --cpu-only)", allow_module_level=True)


@pytest.mark.parametrize("overlap", [0.0, 0.1, 0.2, 0.25, 0.5])
@pytest.mark.parametrize(
    ("w", "h"), [(640, 640), (300, 900), (641, 640), (2240, 2016), (2529, 2530), (3056, 2464)]
)
def test_tile_grid_parity(w: int, h: int, overlap: float) -> None:
    assert cpp.tile_grid(w, h, 640, overlap) == generate_tile_grid(w, h, 640, overlap)


@pytest.mark.parametrize("seed", range(20))
def test_nms_parity_on_random_crowded_boxes(seed: int) -> None:
    rng = np.random.default_rng(seed)
    n = int(rng.integers(1, 300))
    xy = rng.uniform(0, 400, (n, 2))
    boxes = np.concatenate([xy, xy + rng.uniform(5, 90, (n, 2))], axis=1).astype(np.float32)
    # Few distinct values on purpose: half-precision scores tie often, and ties must agree too
    scores = (rng.integers(1, 40, n) / 40).astype(np.float32)
    classes = rng.integers(0, 6, n)

    expected = class_aware_nms_ios(boxes, scores, classes, 0.5, 0.5)
    rows = [(int(c), float(s), *map(float, b)) for c, s, b in zip(classes, scores, boxes, strict=True)]
    actual = cpp.nms_ios(rows, 0.5, 0.5)

    assert [(d.class_id, d.confidence, d.x1, d.y1, d.x2, d.y2) for d in expected] == actual


def test_nms_empty_and_zero_area() -> None:
    assert cpp.nms_ios([], 0.5, 0.5) == []
    assert len(cpp.nms_ios([(0, 0.9, 5, 5, 5, 5), (0, 0.8, 5, 5, 5, 5)], 0.5, 0.5)) == 2


def test_invalid_overlap_raises() -> None:
    with pytest.raises(ValueError):
        cpp.tile_grid(1000, 1000, 640, 1.0)

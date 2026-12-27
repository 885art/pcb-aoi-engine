"""Full-image splits by motherboard ID, plus prediction caching for offline analysis."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from collections.abc import Callable
from pathlib import Path

import cv2
import numpy as np

from src.inference.tiling import CLASS_NAMES

RAW_DIR = Path("data/raw/PCB_DATASET")
SPLIT_BOARDS = {"val": ("09", "10"), "test": ("11", "12")}
GroundTruth = dict[str, tuple[np.ndarray, np.ndarray]]


def load_split(split: str, raw_dir: Path = RAW_DIR) -> tuple[list[Path], GroundTruth]:
    boards = SPLIT_BOARDS[split]
    images = sorted(p for p in (raw_dir / "images").rglob("*.jpg") if p.stem[:2] in boards)
    xmls = {p.stem: p for p in (raw_dir / "Annotations").rglob("*.xml")}
    gts: GroundTruth = {}
    for path in images:
        boxes, classes = [], []
        for obj in ET.parse(xmls[path.stem]).getroot().findall("object"):
            box = obj.find("bndbox")
            assert box is not None
            boxes.append([float(box.findtext(k, "0")) for k in ("xmin", "ymin", "xmax", "ymax")])
            classes.append(CLASS_NAMES.index((obj.findtext("name") or "").strip()))
        gts[path.stem] = (
            np.array(boxes, dtype=np.float32).reshape(-1, 4),
            np.array(classes, dtype=np.int64),
        )
    return images, gts


def predict_split(
    predict: Callable[[np.ndarray], np.ndarray], images: list[Path]
) -> dict[str, np.ndarray]:
    """Run `predict(bgr) -> (N, 6)` over images."""
    return {p.stem: predict(cv2.imread(str(p), cv2.IMREAD_COLOR)) for p in images}

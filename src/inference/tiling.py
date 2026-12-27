"""Pure-NumPy tiling coordinate projection and Class-Aware NMS-IOS utilities.

Kept strictly free of CUDA / TensorRT / PyTorch imports so unit tests run cleanly
on CPU-only CI runners (e.g., GitHub Actions).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

CLASS_NAMES: tuple[str, ...] = (
    "missing_hole",
    "mouse_bite",
    "open_circuit",
    "short",
    "spur",
    "spurious_copper",
)


@dataclass(frozen=True)
class Detection:
    """Single defect detection in original full-image pixel coordinates."""

    class_id: int
    class_name: str
    confidence: float
    x1: float
    y1: float
    x2: float
    y2: float

    def to_dict(self) -> dict[str, object]:
        return {
            "class_id": self.class_id,
            "class_name": self.class_name,
            "confidence": round(self.confidence, 4),
            "bbox_xyxy": [
                round(self.x1, 2),
                round(self.y1, 2),
                round(self.x2, 2),
                round(self.y2, 2),
            ],
        }


def compute_tile_coords(dim: int, tile_size: int = 640, overlap: float = 0.20) -> list[int]:
    """Compute sliding-window start coordinates along one axis with edge clamping.

    Guarantees 100% pixel coverage with >= overlap*tile_size overlap and no black padding
    whenever dim >= tile_size. For dim < tile_size, returns [0] (caller zero-pads to tile_size).
    """
    if tile_size <= 0:
        raise ValueError(f"tile_size must be positive, got {tile_size}")
    if not (0.0 <= overlap < 1.0):
        raise ValueError(f"overlap must be in [0, 1), got {overlap}")
    if dim <= tile_size:
        return [0]

    stride = max(1, int(round(tile_size * (1.0 - overlap))))
    coords = list(range(0, dim - tile_size + 1, stride))
    if coords[-1] != dim - tile_size:
        coords.append(dim - tile_size)
    return coords


def generate_tile_grid(
    img_width: int,
    img_height: int,
    tile_size: int = 640,
    overlap: float = 0.20,
) -> list[tuple[int, int]]:
    """Return ordered list of (tx, ty) top-left tile origins covering (img_width, img_height)."""
    xs = compute_tile_coords(img_width, tile_size=tile_size, overlap=overlap)
    ys = compute_tile_coords(img_height, tile_size=tile_size, overlap=overlap)
    return [(tx, ty) for ty in ys for tx in xs]


def decode_yolo_output(
    raw_output: np.ndarray,
    conf_threshold: float = 0.25,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Decode YOLOv11 raw output (1, 4+nc, N) or (4+nc, N) into xyxy, scores, class_ids."""
    arr = raw_output[0] if raw_output.ndim == 3 else raw_output
    if arr.ndim != 2 or arr.shape[0] < 5:
        raise ValueError(f"Unexpected YOLO output shape: {raw_output.shape}")

    # Transpose to (N, 4 + nc)
    preds = arr.T
    cls_scores = preds[:, 4:]
    class_ids = np.argmax(cls_scores, axis=1)
    scores = cls_scores[np.arange(preds.shape[0]), class_ids]

    keep = scores >= conf_threshold
    if not np.any(keep):
        return (
            np.empty((0, 4), dtype=np.float32),
            np.empty((0,), dtype=np.float32),
            np.empty((0,), dtype=np.int64),
        )

    kept_boxes = preds[keep, :4]
    cx, cy, w, h = kept_boxes[:, 0], kept_boxes[:, 1], kept_boxes[:, 2], kept_boxes[:, 3]
    x1 = cx - w * 0.5
    y1 = cy - h * 0.5
    x2 = cx + w * 0.5
    y2 = cy + h * 0.5
    xyxy = np.stack([x1, y1, x2, y2], axis=1).astype(np.float32)
    return xyxy, scores[keep].astype(np.float32), class_ids[keep].astype(np.int64)


def project_tile_boxes_to_image(
    boxes_xyxy: np.ndarray,
    tx: int,
    ty: int,
    img_width: int,
    img_height: int,
) -> np.ndarray:
    """Shift tile-local xyxy boxes back to full-image pixel coordinates and clamp to bounds."""
    if len(boxes_xyxy) == 0:
        return boxes_xyxy.astype(np.float32)
    projected = boxes_xyxy.astype(np.float32).copy()
    projected[:, [0, 2]] += float(tx)
    projected[:, [1, 3]] += float(ty)
    projected[:, [0, 2]] = np.clip(projected[:, [0, 2]], 0.0, float(img_width))
    projected[:, [1, 3]] = np.clip(projected[:, [1, 3]], 0.0, float(img_height))
    return projected


def class_aware_nms_ios(
    boxes_xyxy: np.ndarray,
    scores: np.ndarray,
    class_ids: np.ndarray,
    ios_threshold: float = 0.50,
    iou_threshold: float = 0.50,
    class_names: tuple[str, ...] = CLASS_NAMES,
) -> list[Detection]:
    """Class-aware NMS suppressing duplicates by both IOS (partial-slice overlaps) and IoU."""
    if len(boxes_xyxy) == 0:
        return []

    detections: list[Detection] = []
    unique_classes = np.unique(class_ids)

    for cls_id in unique_classes:
        mask = class_ids == cls_id
        c_boxes = boxes_xyxy[mask]
        c_scores = scores[mask]

        # FP16/INT8 scores tie often; an unstable sort would keep an arbitrary box among equals
        order = np.argsort(-c_scores, kind="stable")
        c_boxes = c_boxes[order]
        c_scores = c_scores[order]

        areas = np.maximum(0.0, c_boxes[:, 2] - c_boxes[:, 0]) * np.maximum(
            0.0, c_boxes[:, 3] - c_boxes[:, 1]
        )

        keep_indices: list[int] = []
        remaining = np.arange(len(c_boxes))

        while remaining.size > 0:
            best = int(remaining[0])
            keep_indices.append(best)
            if remaining.size == 1:
                break

            rest = remaining[1:]
            ix1 = np.maximum(c_boxes[best, 0], c_boxes[rest, 0])
            iy1 = np.maximum(c_boxes[best, 1], c_boxes[rest, 1])
            ix2 = np.minimum(c_boxes[best, 2], c_boxes[rest, 2])
            iy2 = np.minimum(c_boxes[best, 3], c_boxes[rest, 3])
            inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)

            min_area = np.minimum(areas[best], areas[rest])
            union = areas[best] + areas[rest] - inter
            ios = np.where(min_area > 0.0, inter / min_area, 0.0)
            iou = np.where(union > 0.0, inter / union, 0.0)

            survive = (ios < ios_threshold) & (iou < iou_threshold)
            remaining = rest[survive]

        cid_int = int(cls_id)
        cname = class_names[cid_int] if 0 <= cid_int < len(class_names) else f"class_{cid_int}"
        for idx in keep_indices:
            b = c_boxes[idx]
            detections.append(
                Detection(
                    class_id=cid_int,
                    class_name=cname,
                    confidence=float(c_scores[idx]),
                    x1=float(b[0]),
                    y1=float(b[1]),
                    x2=float(b[2]),
                    y2=float(b[3]),
                )
            )

    detections.sort(key=lambda d: -d.confidence)
    return detections

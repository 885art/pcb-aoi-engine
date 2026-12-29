"""Match predictions to ground truth, then explain every FN/FP and slice recall by defect size.

Pure NumPy. Boxes are (x1, y1, x2, y2); predictions are rows of (x1, y1, x2, y2, score, class).
Matching follows scripts/eval_full_image.py: per class, by descending score, best-IoU GT.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

# sqrt(GT area) in pixels. The data has no COCO-small (<32 px) test defect, so the edges are
# relative: roughly the 10th, 33rd and 67th percentile of the Test boards.
SIZE_BUCKETS: tuple[tuple[str, float, float], ...] = (
    ("<52px", 0.0, 52.0),
    ("52-63px", 52.0, 63.0),
    ("63-76px", 63.0, 76.0),
    (">=76px", 76.0, float("inf")),
)


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=np.float32)
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:4], b[None, :, 2:4])
    inter = np.prod(np.clip(rb - lt, 0, None), axis=2)
    area_a = np.prod(a[:, 2:4] - a[:, :2], axis=1)
    area_b = np.prod(b[:, 2:4] - b[:, :2], axis=1)
    return inter / np.maximum(area_a[:, None] + area_b[None] - inter, 1e-9)


def size_bucket(box: np.ndarray) -> str:
    side = float(np.sqrt(max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])))
    return next(name for name, lo, hi in SIZE_BUCKETS if lo <= side < hi)


@dataclass
class ImageErrors:
    """Indices refer to the arrays passed to `match_image`."""

    matches: list[tuple[int, int]] = field(default_factory=list)  # (gt, pred)
    fn: list[dict[str, Any]] = field(default_factory=list)
    fp: list[dict[str, Any]] = field(default_factory=list)


def match_image(
    gt_boxes: np.ndarray,
    gt_cls: np.ndarray,
    preds: np.ndarray,
    conf: float,
    iou_thr: float = 0.5,
) -> ImageErrors:
    """Match one image at `conf`; predictions below `conf` are only used to explain misses."""
    out = ImageErrors()
    ious = iou_matrix(preds, gt_boxes)
    taken = np.zeros(len(gt_boxes), dtype=bool)
    active = [int(i) for i in np.argsort(-preds[:, 4], kind="stable") if preds[i, 4] >= conf]
    for i in active:
        same = np.flatnonzero(gt_cls == preds[i, 5])
        j = int(same[np.argmax(ious[i, same])]) if len(same) else -1
        if j >= 0 and ious[i, j] >= iou_thr and not taken[j]:
            taken[j] = True
            out.matches.append((j, i))
            continue
        any_j = int(np.argmax(ious[i])) if len(gt_boxes) else -1
        if j >= 0 and ious[i, j] >= iou_thr:
            reason = "duplicate"
        elif j >= 0 and ious[i, j] >= 0.1:
            reason = "poor_localization"
        elif any_j >= 0 and ious[i, any_j] >= 0.1:
            reason, j = "wrong_class", any_j
        else:
            reason, j = "background", -1
        out.fp.append(
            {"pred": i, "gt": j, "iou": float(ious[i, j]) if j >= 0 else 0.0, "reason": reason}
        )

    for j in np.flatnonzero(~taken):
        j = int(j)
        near = [int(i) for i in np.flatnonzero(ious[:, j] >= 0.1)]
        same_low = [
            i
            for i in near
            if preds[i, 5] == gt_cls[j] and preds[i, 4] < conf and ious[i, j] >= iou_thr
        ]
        same_on = [i for i in near if preds[i, 5] == gt_cls[j] and preds[i, 4] >= conf]
        other_on = [i for i in near if preds[i, 5] != gt_cls[j] and preds[i, 4] >= conf]
        if same_low:  # the network saw it, the score is just under the threshold
            reason, best = "below_threshold", max(same_low, key=lambda i: preds[i, 4])
        elif same_on:
            reason, best = "poor_localization", max(same_on, key=lambda i: ious[i, j])
        elif other_on:
            reason, best = "wrong_class", max(other_on, key=lambda i: ious[i, j])
        else:
            reason, best = "not_detected", -1
        out.fn.append(
            {"gt": j, "pred": best, "iou": float(ious[best, j]) if best >= 0 else 0.0, "reason": reason}
        )
    return out


def recall_by_size(
    gts: dict[str, tuple[np.ndarray, np.ndarray]],
    preds: dict[str, np.ndarray],
    conf: float,
) -> dict[str, dict[str, float]]:
    total = {name: 0 for name, _, _ in SIZE_BUCKETS}
    hit = dict(total)
    for stem, (boxes, cls) in gts.items():
        matched = {j for j, _ in match_image(boxes, cls, preds[stem], conf).matches}
        for j, box in enumerate(boxes):
            name = size_bucket(box)
            total[name] += 1
            hit[name] += j in matched
    return {
        k: {"gt": total[k], "tp": hit[k], "recall": round(hit[k] / total[k], 4) if total[k] else 0.0}
        for k in total
    }


def recall_precision_curve(
    gts: dict[str, tuple[np.ndarray, np.ndarray]],
    preds: dict[str, np.ndarray],
    confs: np.ndarray,
) -> list[tuple[float, float, float]]:
    """(conf, recall, precision) for every threshold in `confs`."""
    num_gt = sum(len(boxes) for boxes, _ in gts.values())
    rows = []
    for conf in confs:
        tp = fp = 0
        for stem, (boxes, cls) in gts.items():
            errors = match_image(boxes, cls, preds[stem], float(conf))
            tp += len(errors.matches)
            fp += len(errors.fp)
        rows.append((float(conf), tp / num_gt, tp / max(tp + fp, 1)))
    return rows


def threshold_for_recall(
    curve: list[tuple[float, float, float]], target: float
) -> tuple[float, float, float] | None:
    """Highest threshold whose recall reaches `target`, i.e. the fewest false alarms for it."""
    ok = [row for row in curve if row[1] >= target]
    return max(ok) if ok else None

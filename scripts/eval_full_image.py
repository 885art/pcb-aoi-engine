#!/usr/bin/env python3
"""Fair full-image evaluation comparing Baseline (resize 640) vs Tiled YOLOv11s + SAHI.

Evaluates both methods on the exact same 120 unseen-motherboard Test full-resolution images
(boards 11 & 12) against original Pascal VOC ground-truth bounding boxes, reporting overall
and per-class Precision, Recall, F1, mAP@50, and mAP@50-95, plus generating side-by-side
visual comparison figures with zoomed insets for missed tiny defects.
"""

from __future__ import annotations

import argparse
import json
import os
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Any

os.environ.setdefault("YOLO_CONFIG_DIR", "/tmp/Ultralytics")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import cv2
import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
from sahi import AutoDetectionModel
from sahi.predict import get_sliced_prediction
from ultralytics import YOLO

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
class Detection:
    x1: float
    y1: float
    x2: float
    y2: float
    score: float
    cls_id: int


@dataclass(frozen=True)
class GTBox:
    x1: float
    y1: float
    x2: float
    y2: float
    cls_id: int


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate Baseline full-image model vs Tiled + SAHI on 120 unseen Test images."
    )
    parser.add_argument(
        "--test-list",
        type=Path,
        default=Path("data/processed/test_full_images.txt"),
        help="File listing full-resolution test image paths.",
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=Path("data/raw/PCB_DATASET"),
        help="Path to raw PCB_DATASET containing Annotations/.",
    )
    parser.add_argument(
        "--full-weights",
        type=Path,
        default=Path("models/yolo11s_pcb_full.pt"),
        help="Baseline full-image model weights.",
    )
    parser.add_argument(
        "--tiled-weights",
        type=Path,
        default=Path("models/yolo11s_pcb_tiled.pt"),
        help="Tiled model weights for SAHI sliced inference.",
    )
    parser.add_argument("--slice-size", type=int, default=640, help="SAHI slice size.")
    parser.add_argument("--overlap", type=float, default=0.20, help="SAHI slice overlap ratio.")
    parser.add_argument(
        "--map-conf",
        type=float,
        default=0.01,
        help="Low confidence threshold used for PR curve / mAP computation (identical for both).",
    )
    parser.add_argument(
        "--op-conf",
        type=float,
        default=0.25,
        help="Operating-point confidence threshold for Precision / Recall / F1.",
    )
    parser.add_argument("--iou-thr", type=float, default=0.50, help="IoU threshold for TP matching.")
    parser.add_argument("--num-vis", type=int, default=3, help="Number of visual comparison images.")
    parser.add_argument(
        "--assets-dir",
        type=Path,
        default=Path("assets"),
        help="Directory to save visual comparison figures.",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=Path("reports/eval_full_image.json"),
        help="Output JSON report path.",
    )
    return parser.parse_args()


def load_test_ground_truth(
    test_list_path: Path, raw_dir: Path
) -> tuple[list[Path], dict[str, list[GTBox]]]:
    img_paths = [
        Path(line.strip())
        for line in test_list_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    xml_map = {p.stem: p for p in (raw_dir / "Annotations").rglob("*.xml")}

    gt_by_image: dict[str, list[GTBox]] = {}
    for img_path in img_paths:
        xml_path = xml_map[img_path.stem]
        root = ET.parse(xml_path).getroot()
        boxes: list[GTBox] = []
        for obj in root.findall("object"):
            cls_name = (obj.findtext("name") or "").strip()
            bnd = obj.find("bndbox")
            assert bnd is not None
            boxes.append(
                GTBox(
                    x1=float(bnd.findtext("xmin", "0")),
                    y1=float(bnd.findtext("ymin", "0")),
                    x2=float(bnd.findtext("xmax", "0")),
                    y2=float(bnd.findtext("ymax", "0")),
                    cls_id=CLASS_TO_ID[cls_name],
                )
            )
        gt_by_image[img_path.stem] = boxes
    return img_paths, gt_by_image


def box_iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Compute pairwise IoU between boxes a (N, 4) and b (M, 4) in xyxy format."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=np.float32)
    ix1 = np.maximum(a[:, None, 0], b[None, :, 0])
    iy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    ix2 = np.minimum(a[:, None, 2], b[None, :, 2])
    iy2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
    area_a = np.maximum(0.0, a[:, 2] - a[:, 0]) * np.maximum(0.0, a[:, 3] - a[:, 1])
    area_b = np.maximum(0.0, b[:, 2] - b[:, 0]) * np.maximum(0.0, b[:, 3] - b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 0, inter / union, 0.0)


def compute_ap_from_pr(rec: np.ndarray, prec: np.ndarray) -> float:
    """All-point interpolated AP (matches standard Ultralytics / COCO continuous AP)."""
    mrec = np.concatenate(([0.0], rec, [1.0]))
    mpre = np.concatenate(([1.0], prec, [0.0]))
    mpre = np.flip(np.maximum.accumulate(np.flip(mpre)))
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def evaluate_predictions(
    gt_by_image: dict[str, list[GTBox]],
    preds_by_image: dict[str, list[Detection]],
    op_conf: float,
    iou_thr: float,
) -> dict[str, Any]:
    """Compute exact mAP@50, mAP@50-95, and operating-point Precision / Recall / F1."""
    iou_thresholds = [round(0.50 + 0.05 * i, 2) for i in range(10)]
    per_class_ap: dict[str, dict[float, float]] = {c: {} for c in CLASS_NAMES}

    # 1. AP computation across IoU thresholds 0.50..0.95
    for cls_id, cls_name in enumerate(CLASS_NAMES):
        cls_gts: dict[str, np.ndarray] = {}
        total_gt = 0
        for stem, boxes in gt_by_image.items():
            arr = np.array(
                [[b.x1, b.y1, b.x2, b.y2] for b in boxes if b.cls_id == cls_id],
                dtype=np.float32,
            )
            cls_gts[stem] = arr
            total_gt += len(arr)

        cls_preds: list[tuple[float, str, np.ndarray]] = []
        for stem, dets in preds_by_image.items():
            for d in dets:
                if d.cls_id == cls_id:
                    cls_preds.append(
                        (d.score, stem, np.array([d.x1, d.y1, d.x2, d.y2], dtype=np.float32))
                    )
        cls_preds.sort(key=lambda x: -x[0])

        for thr in iou_thresholds:
            if total_gt == 0 or not cls_preds:
                per_class_ap[cls_name][thr] = 0.0
                continue
            matched: dict[str, np.ndarray] = {
                stem: np.zeros(len(arr), dtype=bool) for stem, arr in cls_gts.items()
            }
            tp = np.zeros(len(cls_preds), dtype=np.float32)
            fp = np.zeros(len(cls_preds), dtype=np.float32)

            for i, (_, stem, pbox) in enumerate(cls_preds):
                gboxes = cls_gts[stem]
                if len(gboxes) == 0:
                    fp[i] = 1.0
                    continue
                ious = box_iou_matrix(pbox[None, :], gboxes)[0]
                best_j = int(np.argmax(ious))
                if ious[best_j] >= thr and not matched[stem][best_j]:
                    tp[i] = 1.0
                    matched[stem][best_j] = True
                else:
                    fp[i] = 1.0

            tp_cum = np.cumsum(tp)
            fp_cum = np.cumsum(fp)
            rec = tp_cum / total_gt
            prec = tp_cum / np.maximum(tp_cum + fp_cum, 1e-12)
            per_class_ap[cls_name][thr] = compute_ap_from_pr(rec, prec)

    # 2. Operating-point Precision / Recall / F1 at op_conf & iou_thr
    per_class_op: dict[str, dict[str, Any]] = {}
    per_image_outcome: dict[str, dict[str, Any]] = {}
    tot_tp = tot_fp = tot_fn = 0

    for stem in gt_by_image:
        per_image_outcome[stem] = {"tp": 0, "fp": 0, "fn": 0, "matched_gt": [], "missed_gt": [], "fp_dets": []}

    for cls_id, cls_name in enumerate(CLASS_NAMES):
        c_tp = c_fp = c_fn = 0
        for stem, gt_boxes in gt_by_image.items():
            c_gts = [b for b in gt_boxes if b.cls_id == cls_id]
            c_dets = sorted(
                [d for d in preds_by_image[stem] if d.cls_id == cls_id and d.score >= op_conf],
                key=lambda x: -x.score,
            )
            g_arr = np.array([[b.x1, b.y1, b.x2, b.y2] for b in c_gts], dtype=np.float32)
            matched = np.zeros(len(c_gts), dtype=bool)
            for d in c_dets:
                if len(g_arr) == 0:
                    c_fp += 1
                    per_image_outcome[stem]["fp"] += 1
                    per_image_outcome[stem]["fp_dets"].append(d)
                    continue
                ious = box_iou_matrix(
                    np.array([[d.x1, d.y1, d.x2, d.y2]], dtype=np.float32), g_arr
                )[0]
                best_j = int(np.argmax(ious))
                if ious[best_j] >= iou_thr and not matched[best_j]:
                    matched[best_j] = True
                    c_tp += 1
                    per_image_outcome[stem]["tp"] += 1
                    per_image_outcome[stem]["matched_gt"].append((c_gts[best_j], d))
                else:
                    c_fp += 1
                    per_image_outcome[stem]["fp"] += 1
                    per_image_outcome[stem]["fp_dets"].append(d)

            for j, is_m in enumerate(matched):
                if not is_m:
                    c_fn += 1
                    per_image_outcome[stem]["fn"] += 1
                    per_image_outcome[stem]["missed_gt"].append(c_gts[j])

        p = c_tp / (c_tp + c_fp) if (c_tp + c_fp) > 0 else 0.0
        r = c_tp / (c_tp + c_fn) if (c_tp + c_fn) > 0 else 0.0
        f1 = (2 * p * r / (p + r)) if (p + r) > 0 else 0.0
        per_class_op[cls_name] = {
            "gt": c_tp + c_fn,
            "tp": c_tp,
            "fp": c_fp,
            "fn": c_fn,
            "precision": round(p, 4),
            "recall": round(r, 4),
            "f1": round(f1, 4),
            "ap50": round(per_class_ap[cls_name][0.50], 4),
            "ap50_95": round(float(np.mean(list(per_class_ap[cls_name].values()))), 4),
        }
        tot_tp += c_tp
        tot_fp += c_fp
        tot_fn += c_fn

    overall_p = tot_tp / (tot_tp + tot_fp) if (tot_tp + tot_fp) > 0 else 0.0
    overall_r = tot_tp / (tot_tp + tot_fn) if (tot_tp + tot_fn) > 0 else 0.0
    overall_f1 = (2 * overall_p * overall_r / (overall_p + overall_r)) if (overall_p + overall_r) > 0 else 0.0
    map50 = float(np.mean([per_class_ap[c][0.50] for c in CLASS_NAMES]))
    map50_95 = float(
        np.mean([np.mean(list(per_class_ap[c].values())) for c in CLASS_NAMES])
    )

    return {
        "overall": {
            "total_gt": tot_tp + tot_fn,
            "tp": tot_tp,
            "fp": tot_fp,
            "fn": tot_fn,
            "precision": round(overall_p, 4),
            "recall": round(overall_r, 4),
            "f1": round(overall_f1, 4),
            "map50": round(map50, 4),
            "map50_95": round(map50_95, 4),
        },
        "per_class": per_class_op,
        "per_image_outcome": per_image_outcome,
    }


def run_baseline_inference(
    weights: Path, img_paths: list[Path], map_conf: float
) -> tuple[dict[str, list[Detection]], list[float]]:
    model = YOLO(str(weights))
    # Warmup
    for p in img_paths[:5]:
        model.predict(str(p), imgsz=640, conf=map_conf, iou=0.5, device=0, verbose=False)
    torch.cuda.synchronize()

    preds: dict[str, list[Detection]] = {}
    latencies_ms: list[float] = []
    for p in img_paths:
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        res = model.predict(str(p), imgsz=640, conf=map_conf, iou=0.5, device=0, verbose=False)[0]
        torch.cuda.synchronize()
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        dets: list[Detection] = []
        if res.boxes is not None and len(res.boxes) > 0:
            xyxy = res.boxes.xyxy.cpu().numpy()
            confs = res.boxes.conf.cpu().numpy()
            clss = res.boxes.cls.cpu().numpy().astype(int)
            for box, sc, cid in zip(xyxy, confs, clss, strict=True):
                dets.append(
                    Detection(float(box[0]), float(box[1]), float(box[2]), float(box[3]), float(sc), int(cid))
                )
        preds[p.stem] = dets
    return preds, latencies_ms


def run_sahi_inference(
    weights: Path,
    img_paths: list[Path],
    slice_size: int,
    overlap: float,
    map_conf: float,
) -> tuple[dict[str, list[Detection]], list[float]]:
    sahi_model = AutoDetectionModel.from_pretrained(
        model_type="ultralytics",
        model_path=str(weights),
        confidence_threshold=map_conf,
        device="cuda:0",
    )
    # Warmup
    for p in img_paths[:3]:
        get_sliced_prediction(
            str(p),
            detection_model=sahi_model,
            slice_height=slice_size,
            slice_width=slice_size,
            overlap_height_ratio=overlap,
            overlap_width_ratio=overlap,
            perform_standard_pred=False,
            postprocess_type="NMS",
            postprocess_match_metric="IOS",
            postprocess_match_threshold=0.5,
            verbose=0,
        )
    torch.cuda.synchronize()

    preds: dict[str, list[Detection]] = {}
    latencies_ms: list[float] = []
    for p in img_paths:
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        result = get_sliced_prediction(
            str(p),
            detection_model=sahi_model,
            slice_height=slice_size,
            slice_width=slice_size,
            overlap_height_ratio=overlap,
            overlap_width_ratio=overlap,
            perform_standard_pred=False,
            postprocess_type="NMS",
            postprocess_match_metric="IOS",
            postprocess_match_threshold=0.5,
            verbose=0,
        )
        torch.cuda.synchronize()
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        dets: list[Detection] = []
        for obj in result.object_prediction_list:
            bb = obj.bbox
            dets.append(
                Detection(
                    float(bb.minx),
                    float(bb.miny),
                    float(bb.maxx),
                    float(bb.maxy),
                    float(obj.score.value),
                    int(obj.category.id),
                )
            )
        preds[p.stem] = dets
    return preds, latencies_ms


def save_comparison_visuals(
    img_paths: list[Path],
    base_outcome: dict[str, dict[str, Any]],
    sahi_outcome: dict[str, dict[str, Any]],
    assets_dir: Path,
    num_vis: int,
) -> list[str]:
    assets_dir.mkdir(parents=True, exist_ok=True)
    path_map = {p.stem: p for p in img_paths}

    # Find candidates where Baseline missed >=1 GT defect that SAHI successfully detected
    candidates: list[tuple[int, int, float, str, list[tuple[GTBox, Detection]]]] = []
    for stem, b_res in base_outcome.items():
        s_res = sahi_outcome[stem]
        base_missed_set = set(b_res["missed_gt"])
        rescued: list[tuple[GTBox, Detection]] = [
            (gt, det) for gt, det in s_res["matched_gt"] if gt in base_missed_set
        ]
        if not rescued:
            continue
        # Prefer images with more rescued defects, zero SAHI FN, and smaller defect area
        avg_area = float(np.mean([(g.x2 - g.x1) * (g.y2 - g.y1) for g, _ in rescued]))
        candidates.append((len(rescued), -s_res["fn"], -avg_area, stem, rescued))

    candidates.sort(reverse=True)

    # Pick up to num_vis images favoring diverse defect classes
    chosen: list[tuple[str, list[tuple[GTBox, Detection]]]] = []
    seen_classes: set[int] = set()
    for _, _, _, stem, rescued in candidates:
        primary_cls = rescued[0][0].cls_id
        if primary_cls not in seen_classes:
            chosen.append((stem, rescued))
            seen_classes.add(primary_cls)
            if len(chosen) >= num_vis:
                break
    if len(chosen) < num_vis:
        chosen_stems = {s for s, _ in chosen}
        for _, _, _, stem, rescued in candidates:
            if stem not in chosen_stems:
                chosen.append((stem, rescued))
                chosen_stems.add(stem)
                if len(chosen) >= num_vis:
                    break

    saved_paths: list[str] = []
    for idx, (stem, rescued) in enumerate(chosen, start=1):
        img_bgr = cv2.imread(str(path_map[stem]))
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        h, w = img_rgb.shape[:2]

        b_res = base_outcome[stem]
        s_res = sahi_outcome[stem]

        # Pick smallest rescued GT box for zoomed-in crop panel
        focus_gt, focus_det = min(
            rescued, key=lambda pair: (pair[0].x2 - pair[0].x1) * (pair[0].y2 - pair[0].y1)
        )
        cx = int((focus_gt.x1 + focus_gt.x2) * 0.5)
        cy = int((focus_gt.y1 + focus_gt.y2) * 0.5)
        half = 180
        x1c = max(0, min(w - 2 * half, cx - half))
        y1c = max(0, min(h - 2 * half, cy - half))
        x2c = min(w, x1c + 2 * half)
        y2c = min(h, y1c + 2 * half)

        fig = plt.figure(figsize=(16, 10), dpi=140)
        gs = fig.add_gridspec(2, 2, height_ratios=[2.2, 1.0], hspace=0.22, wspace=0.08)

        def draw_panel(
            ax: Any,
            res: dict[str, Any],
            title: str,
            crop_box: tuple[int, int, int, int] | None = None,
            img: np.ndarray = img_rgb,
            zoom_rect: tuple[int, int, int, int] = (x1c, y1c, x2c, y2c),
        ) -> None:
            if crop_box is None:
                ax.imshow(img)
                ox, oy = 0, 0
            else:
                ax.imshow(img[crop_box[1] : crop_box[3], crop_box[0] : crop_box[2]])
                ox, oy = crop_box[0], crop_box[1]

            lw = 2.2 if crop_box is None else 2.5
            # Draw TP detections (green)
            for _, det in res["matched_gt"]:
                if crop_box and (det.x2 < ox or det.x1 > crop_box[2] or det.y2 < oy or det.y1 > crop_box[3]):
                    continue
                rect = patches.Rectangle(
                    (det.x1 - ox, det.y1 - oy),
                    det.x2 - det.x1,
                    det.y2 - det.y1,
                    linewidth=lw,
                    edgecolor="#00E676",
                    facecolor="none",
                )
                ax.add_patch(rect)
                ax.text(
                    det.x1 - ox,
                    max(0, det.y1 - oy - 6),
                    f"{CLASS_NAMES[det.cls_id]} {det.score:.2f}",
                    color="black",
                    fontsize=8 if crop_box is None else 9,
                    weight="bold",
                    bbox=dict(facecolor="#00E676", alpha=0.85, edgecolor="none", pad=1.5),
                )

            # Draw missed GT defects (dashed red)
            for gt in res["missed_gt"]:
                if crop_box and (gt.x2 < ox or gt.x1 > crop_box[2] or gt.y2 < oy or gt.y1 > crop_box[3]):
                    continue
                rect = patches.Rectangle(
                    (gt.x1 - ox, gt.y1 - oy),
                    gt.x2 - gt.x1,
                    gt.y2 - gt.y1,
                    linewidth=lw,
                    linestyle="--",
                    edgecolor="#FF1744",
                    facecolor="none",
                )
                ax.add_patch(rect)
                ax.text(
                    gt.x1 - ox,
                    max(0, gt.y1 - oy - 6),
                    f"MISSED: {CLASS_NAMES[gt.cls_id]}",
                    color="white",
                    fontsize=8 if crop_box is None else 9,
                    weight="bold",
                    bbox=dict(facecolor="#FF1744", alpha=0.88, edgecolor="none", pad=1.5),
                )

            # Draw FP detections (orange)
            for det in res["fp_dets"]:
                if crop_box and (det.x2 < ox or det.x1 > crop_box[2] or det.y2 < oy or det.y1 > crop_box[3]):
                    continue
                rect = patches.Rectangle(
                    (det.x1 - ox, det.y1 - oy),
                    det.x2 - det.x1,
                    det.y2 - det.y1,
                    linewidth=1.8,
                    linestyle=":",
                    edgecolor="#FF9100",
                    facecolor="none",
                )
                ax.add_patch(rect)

            if crop_box is None:
                # Highlight zoom region in cyan
                zx1, zy1, zx2, zy2 = zoom_rect
                zrect = patches.Rectangle(
                    (zx1, zy1),
                    zx2 - zx1,
                    zy2 - zy1,
                    linewidth=1.8,
                    linestyle="-.",
                    edgecolor="#00E5FF",
                    facecolor="none",
                )
                ax.add_patch(zrect)

            ax.set_title(title, fontsize=11, weight="bold")
            ax.axis("off")

        ax0 = fig.add_subplot(gs[0, 0])
        ax1 = fig.add_subplot(gs[0, 1])
        ax2 = fig.add_subplot(gs[1, 0])
        ax3 = fig.add_subplot(gs[1, 1])

        draw_panel(
            ax0,
            b_res,
            f"Baseline Full-Image (640 resize) | TP={b_res['tp']} FN={b_res['fn']} FP={b_res['fp']}",
        )
        draw_panel(
            ax1,
            s_res,
            f"Tiled YOLOv11s + SAHI (640, ov=0.2) | TP={s_res['tp']} FN={s_res['fn']} FP={s_res['fp']}",
        )
        gt_w = int(round(focus_gt.x2 - focus_gt.x1))
        gt_h = int(round(focus_gt.y2 - focus_gt.y1))
        draw_panel(
            ax2,
            b_res,
            f"Zoom-In (Baseline): {CLASS_NAMES[focus_gt.cls_id]} ({gt_w}x{gt_h} px) MISSED",
            crop_box=(x1c, y1c, x2c, y2c),
        )
        draw_panel(
            ax3,
            s_res,
            f"Zoom-In (SAHI): {CLASS_NAMES[focus_gt.cls_id]} ({gt_w}x{gt_h} px) DETECTED ({focus_det.score:.2f})",
            crop_box=(x1c, y1c, x2c, y2c),
        )

        fig.suptitle(
            f"Unseen Test PCB: {stem} ({w}x{h}) — Baseline Missed Tiny Defect Rescued by SAHI",
            fontsize=13,
            weight="bold",
            y=0.98,
        )
        out_path = assets_dir / f"compare_full_vs_sahi_{idx:02d}_{stem}.png"
        fig.savefig(out_path, bbox_inches="tight")
        plt.close(fig)
        saved_paths.append(str(out_path))
    return saved_paths


def main() -> None:
    args = parse_args()
    img_paths, gt_by_image = load_test_ground_truth(args.test_list, args.raw_dir)
    print(
        f"[EVAL] Loaded {len(img_paths)} unseen Test full-res images "
        f"({sum(len(v) for v in gt_by_image.values())} GT bboxes)."
    )

    print("[EVAL] Running (a) Baseline full-image direct inference (imgsz=640)...")
    base_preds, base_lat = run_baseline_inference(args.full_weights, img_paths, args.map_conf)
    base_metrics = evaluate_predictions(gt_by_image, base_preds, args.op_conf, args.iou_thr)

    print("[EVAL] Running (b) Tiled YOLOv11s + SAHI sliced inference (640x640, overlap=0.2)...")
    sahi_preds, sahi_lat = run_sahi_inference(
        args.tiled_weights, img_paths, args.slice_size, args.overlap, args.map_conf
    )
    sahi_metrics = evaluate_predictions(gt_by_image, sahi_preds, args.op_conf, args.iou_thr)

    vis_paths = save_comparison_visuals(
        img_paths,
        base_metrics["per_image_outcome"],
        sahi_metrics["per_image_outcome"],
        args.assets_dir,
        args.num_vis,
    )

    # Strip non-serializable dataclass lists before saving JSON
    def clean_metrics(m: dict[str, Any], lats: list[float]) -> dict[str, Any]:
        return {
            "overall": m["overall"],
            "per_class": m["per_class"],
            "latency_ms": {
                "mean": round(float(np.mean(lats)), 2),
                "p50": round(float(np.percentile(lats, 50)), 2),
                "p95": round(float(np.percentile(lats, 95)), 2),
            },
        }

    result = {
        "config": {
            "test_images": len(img_paths),
            "total_gt_boxes": sum(len(v) for v in gt_by_image.values()),
            "op_conf": args.op_conf,
            "map_conf": args.map_conf,
            "iou_thr": args.iou_thr,
            "sahi_slice_size": args.slice_size,
            "sahi_overlap": args.overlap,
        },
        "baseline_full_640": clean_metrics(base_metrics, base_lat),
        "tiled_sahi_640": clean_metrics(sahi_metrics, sahi_lat),
        "visualizations": vis_paths,
    }

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # Print formatted comparison table
    print("\n" + "=" * 86)
    print("FULL-IMAGE TEST EVALUATION (120 Unseen Test PCBs, Boards 11 & 12, 606 GT Defects)")
    print("=" * 86)
    b = result["baseline_full_640"]["overall"]
    s = result["tiled_sahi_640"]["overall"]
    print(
        "  Method                  | Precision |  Recall  |    F1    |  mAP@50  | mAP@50-95 | Avg ms/img"
    )
    print("  " + "-" * 84)
    print(
        f"  Baseline Full (640)     | {b['precision']:9.4f} | {b['recall']:8.4f} | {b['f1']:8.4f} | "
        f"{b['map50']:8.4f} | {b['map50_95']:9.4f} | {result['baseline_full_640']['latency_ms']['mean']:10.2f}"
    )
    print(
        f"  Tiled + SAHI (640, 0.2) | {s['precision']:9.4f} | {s['recall']:8.4f} | {s['f1']:8.4f} | "
        f"{s['map50']:8.4f} | {s['map50_95']:9.4f} | {result['tiled_sahi_640']['latency_ms']['mean']:10.2f}"
    )
    print("\nPer-Class Recall & AP@50 Comparison:")
    print(f"  {'Class':<16} | {'GT':>4} | {'Base Rec':>8} | {'SAHI Rec':>8} | {'Delta Rec':>9} | {'Base AP50':>9} | {'SAHI AP50':>9}")
    print("  " + "-" * 74)
    for c in CLASS_NAMES:
        bc = result["baseline_full_640"]["per_class"][c]
        sc = result["tiled_sahi_640"]["per_class"][c]
        dr = sc["recall"] - bc["recall"]
        print(
            f"  {c:<16} | {bc['gt']:>4d} | {bc['recall']:8.4f} | {sc['recall']:8.4f} | {dr:+9.4f} | "
            f"{bc['ap50']:9.4f} | {sc['ap50']:9.4f}"
        )
    print("\nSaved visualizations:", vis_paths)
    print(f"Saved report JSON: {args.output_json}")


if __name__ == "__main__":
    main()

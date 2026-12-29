#!/usr/bin/env python3
"""End-to-end rigor audit:
1. Validate Phase 3 Deploy Engine (TRT FP16 / TRT INT8 / ONNX CUDA) accuracy on all 120 unseen Test PCBs
   (including per-board 11 vs 12 breakdown) using the exact same evaluator as Baseline & SAHI.
2. Run 100% apples-to-apples full-image latency comparison at identical conf=0.25 (pre-decoded in-memory
   array AND from JPEG bytes) across PyTorch+SAHI, Deploy ONNX, Deploy TRT FP16, and Deploy TRT INT8.
3. Perform quantitative + visual error audit of `spur` and `short` FPs and FNs on Test boards 11 & 12.
"""

from __future__ import annotations

import json
import os
import time
from collections import Counter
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

from scripts.eval_full_image import (
    CLASS_NAMES,
    Detection,
    GTBox,
    box_iou_matrix,
    evaluate_predictions,
    load_test_ground_truth,
)
from src.inference.engine import PCBAOIEngine


def evaluate_deploy_engine_on_test(
    precision: str,
    img_paths: list[Path],
    gt_by_image: dict[str, list[GTBox]],
    map_conf: float = 0.01,
    op_conf: float = 0.25,
    iou_thr: float = 0.50,
) -> tuple[dict[str, Any], dict[str, list[Detection]]]:
    engine = PCBAOIEngine(precision=precision, default_conf=op_conf, default_ios=0.50)
    engine.warmup(5)

    preds_by_image: dict[str, list[Detection]] = {}
    for p in img_paths:
        img_bgr = cv2.imread(str(p), cv2.IMREAD_COLOR)
        res = engine.predict_bgr(img_bgr, conf_threshold=map_conf, ios_threshold=0.50)
        preds_by_image[p.stem] = [
            Detection(d.x1, d.y1, d.x2, d.y2, d.confidence, d.class_id) for d in res.detections
        ]

    metrics = evaluate_predictions(gt_by_image, preds_by_image, op_conf=op_conf, iou_thr=iou_thr)

    # Per-board breakdown (Board 11 vs Board 12)
    per_board: dict[str, Any] = {}
    for bid in ("11", "12"):
        sub_gt = {k: v for k, v in gt_by_image.items() if k.startswith(f"{bid}_")}
        sub_pr = {k: v for k, v in preds_by_image.items() if k.startswith(f"{bid}_")}
        sub_m = evaluate_predictions(sub_gt, sub_pr, op_conf=op_conf, iou_thr=iou_thr)
        per_board[f"board_{bid}"] = sub_m["overall"]

    summary = {
        "backend": engine.backend_type,
        "model_path": str(engine.model_path),
        "overall": metrics["overall"],
        "per_class": metrics["per_class"],
        "per_board": per_board,
    }
    return summary, preds_by_image


def benchmark_apples_to_apples_latency(
    img_paths: list[Path],
    op_conf: float = 0.25,
    num_samples: int = 30,
) -> dict[str, Any]:
    """Compare full-image latency under 100% identical conditions (same images, same conf=0.25)."""
    b11 = [p for p in img_paths if p.stem.startswith("11_")][: num_samples // 2]
    b12 = [p for p in img_paths if p.stem.startswith("12_")][: num_samples // 2]
    sample_paths = b11 + b12

    # Pre-load both raw JPEG bytes and pre-decoded BGR/RGB images into memory
    raw_bytes_list = [p.read_bytes() for p in sample_paths]
    bgr_list = [cv2.imdecode(np.frombuffer(b, dtype=np.uint8), cv2.IMREAD_COLOR) for b in raw_bytes_list]
    rgb_list = [cv2.cvtColor(im, cv2.COLOR_BGR2RGB) for im in bgr_list]

    def stats(arr: list[float]) -> dict[str, float]:
        a = np.array(arr, dtype=np.float64)
        return {
            "mean": round(float(np.mean(a)), 2),
            "p50": round(float(np.percentile(a, 50)), 2),
            "p95": round(float(np.percentile(a, 95)), 2),
        }

    results: dict[str, Any] = {
        "num_images": len(sample_paths),
        "boards": {"11": len(b11), "12": len(b12)},
        "conf_threshold": op_conf,
        "tile_size": 640,
        "overlap": 0.20,
        "methods": {},
    }

    # 1. PyTorch FP32 + SAHI at conf=0.25 (NMS+IOS)
    sahi_model = AutoDetectionModel.from_pretrained(
        model_type="ultralytics",
        model_path="models/yolo11s_pcb_tiled.pt",
        confidence_threshold=op_conf,
        device="cuda:0",
    )
    for im_rgb in rgb_list[:5]:
        get_sliced_prediction(
            im_rgb,
            detection_model=sahi_model,
            slice_height=640,
            slice_width=640,
            overlap_height_ratio=0.2,
            overlap_width_ratio=0.2,
            perform_standard_pred=False,
            postprocess_type="NMS",
            postprocess_match_metric="IOS",
            postprocess_match_threshold=0.5,
            verbose=0,
        )
    torch.cuda.synchronize()

    sahi_in_mem: list[float] = []
    for im_rgb in rgb_list:
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        get_sliced_prediction(
            im_rgb,
            detection_model=sahi_model,
            slice_height=640,
            slice_width=640,
            overlap_height_ratio=0.2,
            overlap_width_ratio=0.2,
            perform_standard_pred=False,
            postprocess_type="NMS",
            postprocess_match_metric="IOS",
            postprocess_match_threshold=0.5,
            verbose=0,
        )
        torch.cuda.synchronize()
        sahi_in_mem.append((time.perf_counter() - t0) * 1000.0)

    sahi_from_jpeg: list[float] = []
    for raw_b in raw_bytes_list:
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        im_bgr = cv2.imdecode(np.frombuffer(raw_b, dtype=np.uint8), cv2.IMREAD_COLOR)
        im_rgb = cv2.cvtColor(im_bgr, cv2.COLOR_BGR2RGB)
        get_sliced_prediction(
            im_rgb,
            detection_model=sahi_model,
            slice_height=640,
            slice_width=640,
            overlap_height_ratio=0.2,
            overlap_width_ratio=0.2,
            perform_standard_pred=False,
            postprocess_type="NMS",
            postprocess_match_metric="IOS",
            postprocess_match_threshold=0.5,
            verbose=0,
        )
        torch.cuda.synchronize()
        sahi_from_jpeg.append((time.perf_counter() - t0) * 1000.0)

    results["methods"]["pytorch_sahi"] = {
        "label": "PyTorch FP32 + SAHI (conf=0.25, NMS-IOS)",
        "in_memory_ms": stats(sahi_in_mem),
        "from_jpeg_ms": stats(sahi_from_jpeg),
    }

    del sahi_model
    torch.cuda.empty_cache()

    # 2. Deploy Engine: ONNX CUDA, TensorRT FP16, TensorRT INT8 at identical conf=0.25
    for prec, label in (
        ("onnx", "Deploy Engine ONNX CUDA (conf=0.25, NMS-IOS)"),
        ("fp16", "Deploy Engine TensorRT FP16 (conf=0.25, NMS-IOS)"),
        ("int8", "Deploy Engine TensorRT INT8 (conf=0.25, NMS-IOS)"),
    ):
        eng = PCBAOIEngine(precision=prec, default_conf=op_conf, default_ios=0.50)
        for im_bgr in bgr_list[:5]:
            eng.predict_bgr(im_bgr, conf_threshold=op_conf, ios_threshold=0.50)
        torch.cuda.synchronize()

        in_mem_ms: list[float] = []
        for im_bgr in bgr_list:
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            eng.predict_bgr(im_bgr, conf_threshold=op_conf, ios_threshold=0.50)
            torch.cuda.synchronize()
            in_mem_ms.append((time.perf_counter() - t0) * 1000.0)

        from_jpeg_ms: list[float] = []
        for raw_b in raw_bytes_list:
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            eng.predict_bytes(raw_b, conf_threshold=op_conf, ios_threshold=0.50)
            torch.cuda.synchronize()
            from_jpeg_ms.append((time.perf_counter() - t0) * 1000.0)

        results["methods"][f"deploy_{prec}"] = {
            "label": label,
            "backend": eng.backend_type,
            "in_memory_ms": stats(in_mem_ms),
            "from_jpeg_ms": stats(from_jpeg_ms),
        }
        del eng
        torch.cuda.empty_cache()

    # Compute exact apples-to-apples speedups vs PyTorch+SAHI
    ref_mem = results["methods"]["pytorch_sahi"]["in_memory_ms"]["mean"]
    ref_jpg = results["methods"]["pytorch_sahi"]["from_jpeg_ms"]["mean"]
    for m in results["methods"].values():
        m["speedup_in_memory"] = round(ref_mem / m["in_memory_ms"]["mean"], 2)
        m["speedup_from_jpeg"] = round(ref_jpg / m["from_jpeg_ms"]["mean"], 2)
    return results


def audit_class_errors(
    target_classes: tuple[str, ...],
    img_paths: list[Path],
    gt_by_image: dict[str, list[GTBox]],
    preds_by_image: dict[str, list[Detection]],
    op_conf: float = 0.25,
    iou_thr: float = 0.50,
    vis_dir: Path = Path("assets"),
) -> dict[str, Any]:
    """Categorize every FP and FN for target classes and save visual contact sheets for manual inspection."""
    vis_dir.mkdir(parents=True, exist_ok=True)
    path_map = {p.stem: p for p in img_paths}
    name_to_id = {n: i for i, n in enumerate(CLASS_NAMES)}
    audit_report: dict[str, Any] = {}

    for cls_name in target_classes:
        cid = name_to_id[cls_name]
        fp_reasons: Counter[str] = Counter()
        fn_reasons: Counter[str] = Counter()
        fp_by_board: Counter[str] = Counter()
        fn_by_board: Counter[str] = Counter()
        fp_samples: list[dict[str, Any]] = []
        fn_samples: list[dict[str, Any]] = []

        for stem, all_gts in gt_by_image.items():
            board_id = stem.split("_")[0]
            c_gts = [g for g in all_gts if g.cls_id == cid]
            other_gts = [g for g in all_gts if g.cls_id != cid]
            all_dets_low = preds_by_image[stem]
            c_dets_op = sorted(
                [d for d in all_dets_low if d.cls_id == cid and d.score >= op_conf],
                key=lambda x: -x.score,
            )

            g_arr = np.array([[g.x1, g.y1, g.x2, g.y2] for g in c_gts], dtype=np.float32)
            og_arr = np.array([[g.x1, g.y1, g.x2, g.y2] for g in other_gts], dtype=np.float32)
            matched = np.zeros(len(c_gts), dtype=bool)

            for d in c_dets_op:
                d_arr = np.array([[d.x1, d.y1, d.x2, d.y2]], dtype=np.float32)
                best_iou = 0.0
                best_j = -1
                if len(g_arr) > 0:
                    ious = box_iou_matrix(d_arr, g_arr)[0]
                    best_j = int(np.argmax(ious))
                    best_iou = float(ious[best_j])

                if best_iou >= iou_thr and not matched[best_j]:
                    matched[best_j] = True
                    continue

                # Categorize FP and capture nearest GT for visual overlay
                fp_by_board[board_id] += 1
                reason = "background_false_alarm"
                nearest_gt: list[float] | None = None
                if best_iou >= 0.05:
                    reason = "poor_loc_or_dup_on_same_gt"
                    g_hit = c_gts[best_j]
                    nearest_gt = [g_hit.x1, g_hit.y1, g_hit.x2, g_hit.y2]
                elif len(og_arr) > 0:
                    o_ious = box_iou_matrix(d_arr, og_arr)[0]
                    oi = int(np.argmax(o_ious))
                    if float(o_ious[oi]) >= 0.10:
                        reason = f"confused_with_{CLASS_NAMES[other_gts[oi].cls_id]}"
                        g_hit = other_gts[oi]
                        nearest_gt = [g_hit.x1, g_hit.y1, g_hit.x2, g_hit.y2]
                fp_reasons[reason] += 1
                fp_samples.append(
                    {
                        "stem": stem,
                        "board": board_id,
                        "box": [d.x1, d.y1, d.x2, d.y2],
                        "nearest_gt": nearest_gt,
                        "iou_with_gt": round(best_iou, 2),
                        "score": round(d.score, 3),
                        "reason": reason,
                    }
                )

            # Categorize FN
            for j, is_m in enumerate(matched):
                if is_m:
                    continue
                g = c_gts[j]
                fn_by_board[board_id] += 1
                g_box = np.array([[g.x1, g.y1, g.x2, g.y2]], dtype=np.float32)

                low_same = [d for d in all_dets_low if d.cls_id == cid and d.score < op_conf]
                best_low_score = 0.0
                if low_same:
                    ls_arr = np.array([[d.x1, d.y1, d.x2, d.y2] for d in low_same], dtype=np.float32)
                    ls_ious = box_iou_matrix(g_box, ls_arr)[0]
                    for idx_l, lv in enumerate(ls_ious):
                        if lv >= iou_thr:
                            best_low_score = max(best_low_score, low_same[idx_l].score)

                other_op = [d for d in all_dets_low if d.cls_id != cid and d.score >= op_conf]
                confused_cls = None
                if other_op:
                    op_arr = np.array([[d.x1, d.y1, d.x2, d.y2] for d in other_op], dtype=np.float32)
                    op_ious = box_iou_matrix(g_box, op_arr)[0]
                    oi = int(np.argmax(op_ious))
                    if float(op_ious[oi]) >= iou_thr:
                        confused_cls = CLASS_NAMES[other_op[oi].cls_id]

                near_same = False
                best_near_pred: list[float] | None = None
                best_near_iou = 0.0
                if c_dets_op:
                    cs_arr = np.array([[d.x1, d.y1, d.x2, d.y2] for d in c_dets_op], dtype=np.float32)
                    cs_ious = box_iou_matrix(g_box, cs_arr)[0]
                    ni = int(np.argmax(cs_ious))
                    if float(cs_ious[ni]) >= 0.10:
                        near_same = True
                        best_near_iou = float(cs_ious[ni])
                        p_hit = c_dets_op[ni]
                        best_near_pred = [p_hit.x1, p_hit.y1, p_hit.x2, p_hit.y2]

                if confused_cls is not None:
                    reason = f"misclassified_as_{confused_cls}"
                elif best_low_score > 0.0:
                    reason = "sub_threshold_conf (0.01..0.25)"
                elif near_same:
                    reason = "low_iou_localization (<0.50)"
                else:
                    reason = "completely_missed (<0.01)"

                fn_reasons[reason] += 1
                fn_samples.append(
                    {
                        "stem": stem,
                        "board": board_id,
                        "box": [g.x1, g.y1, g.x2, g.y2],
                        "nearest_pred": best_near_pred,
                        "near_iou": round(best_near_iou, 2),
                        "best_low_conf": round(best_low_score, 3),
                        "reason": reason,
                    }
                )

        # Render visual contact sheet (up to 6 highest-conf FPs + up to 6 FNs)
        top_fps = sorted(fp_samples, key=lambda x: -x["score"])[:6]
        top_fns = fn_samples[:6]
        cols = 6
        fig, axes = plt.subplots(2, cols, figsize=(18, 7.6), dpi=130)
        for row_idx, (items, row_title, color) in enumerate(
            [(top_fps, f"{cls_name} Top FPs", "#FF9100"), (top_fns, f"{cls_name} FNs", "#FF1744")]
        ):
            for col_idx in range(cols):
                ax = axes[row_idx, col_idx]
                if col_idx >= len(items):
                    ax.axis("off")
                    continue
                it = items[col_idx]
                img_rgb = cv2.cvtColor(cv2.imread(str(path_map[it["stem"]])), cv2.COLOR_BGR2RGB)
                h, w = img_rgb.shape[:2]
                x1, y1, x2, y2 = it["box"]
                cx, cy = int((x1 + x2) * 0.5), int((y1 + y2) * 0.5)
                half = 140
                x1c = max(0, min(w - 2 * half, cx - half))
                y1c = max(0, min(h - 2 * half, cy - half))
                ax.imshow(img_rgb[y1c : y1c + 2 * half, x1c : x1c + 2 * half])
                # Overlay nearest GT (cyan dashed) on FP crops or nearest Pred (orange dashed) on FN crops
                if row_idx == 0 and it.get("nearest_gt"):
                    gx1, gy1, gx2, gy2 = it["nearest_gt"]
                    ax.add_patch(
                        patches.Rectangle(
                            (gx1 - x1c, gy1 - y1c),
                            gx2 - gx1,
                            gy2 - gy1,
                            linewidth=1.8,
                            linestyle="--",
                            edgecolor="#00E5FF",
                            facecolor="none",
                        )
                    )
                if row_idx == 1 and it.get("nearest_pred"):
                    px1, py1, px2, py2 = it["nearest_pred"]
                    ax.add_patch(
                        patches.Rectangle(
                            (px1 - x1c, py1 - y1c),
                            px2 - px1,
                            py2 - py1,
                            linewidth=1.8,
                            linestyle="--",
                            edgecolor="#FF9100",
                            facecolor="none",
                        )
                    )
                ax.add_patch(
                    patches.Rectangle(
                        (x1 - x1c, y1 - y1c),
                        x2 - x1,
                        y2 - y1,
                        linewidth=2.0,
                        edgecolor=color,
                        facecolor="none",
                    )
                )
                if row_idx == 0:
                    tag = f"conf={it['score']} IoU={it['iou_with_gt']}"
                else:
                    tag = (
                        f"IoU={it['near_iou']}"
                        if it["near_iou"] > 0
                        else f"low={it['best_low_conf']}"
                    )
                ax.set_title(
                    f"{it['stem']}\n{tag}\n{it['reason'][:26]}",
                    fontsize=7.2,
                )
                ax.axis("off")
            axes[row_idx, 0].set_ylabel(row_title, fontsize=10, weight="bold")
        fig.suptitle(
            f"Deploy TensorRT FP16 Error Audit: {cls_name} (FP={sum(fp_reasons.values())}, FN={sum(fn_reasons.values())}) | Orange=Pred, Red/Cyan=GT",
            fontsize=11.5,
            weight="bold",
        )
        sheet_path = vis_dir / f"error_audit_{cls_name}.png"
        fig.tight_layout(h_pad=2.2, rect=(0.0, 0.0, 1.0, 0.94))
        fig.savefig(sheet_path, bbox_inches="tight")
        plt.close(fig)

        audit_report[cls_name] = {
            "total_fp": sum(fp_reasons.values()),
            "fp_by_board": dict(fp_by_board),
            "fp_reasons": dict(fp_reasons),
            "total_fn": sum(fn_reasons.values()),
            "fn_by_board": dict(fn_by_board),
            "fn_reasons": dict(fn_reasons),
            "contact_sheet": str(sheet_path),
        }
    return audit_report


def main() -> None:
    test_list = Path("data/processed/test_full_images.txt")
    raw_dir = Path("data/raw/PCB_DATASET")
    img_paths, gt_by_image = load_test_ground_truth(test_list, raw_dir)

    print("=== [1/3] Validating Deploy Engine Accuracy on 120 Unseen Test PCBs ===")
    deploy_acc: dict[str, Any] = {}
    fp16_preds: dict[str, list[Detection]] = {}
    for prec in ("fp16", "int8"):
        summary, preds = evaluate_deploy_engine_on_test(prec, img_paths, gt_by_image)
        deploy_acc[prec] = summary
        if prec == "fp16":
            fp16_preds = preds
        ov = summary["overall"]
        b11 = summary["per_board"]["board_11"]
        b12 = summary["per_board"]["board_12"]
        print(
            f"  Deploy {prec.upper():4s} | Overall: P={ov['precision']:.4f} R={ov['recall']:.4f} "
            f"F1={ov['f1']:.4f} mAP50={ov['map50']:.4f} mAP50-95={ov['map50_95']:.4f} "
            f"(TP={ov['tp']} FP={ov['fp']} FN={ov['fn']})"
        )
        print(
            f"              | Board 11: F1={b11['f1']:.4f} mAP50={b11['map50']:.4f} | "
            f"Board 12: F1={b12['f1']:.4f} mAP50={b12['map50']:.4f}"
        )

    print("\n=== [2/3] Apples-to-Apples Latency Benchmark (30 Test PCBs, conf=0.25, NMS-IOS) ===")
    latency_cmp = benchmark_apples_to_apples_latency(img_paths, op_conf=0.25, num_samples=30)
    for m in latency_cmp["methods"].values():
        print(
            f"  {m['label']:<48} | In-Mem mean={m['in_memory_ms']['mean']:6.2f}ms "
            f"(P50={m['in_memory_ms']['p50']:6.2f}ms, {m['speedup_in_memory']:4.2f}x) | "
            f"From-JPEG mean={m['from_jpeg_ms']['mean']:6.2f}ms ({m['speedup_from_jpeg']:4.2f}x)"
        )

    print("\n=== [3/3] Quantitative + Visual Error Audit (spur & short on Deploy FP16) ===")
    err_audit = audit_class_errors(("spur", "short"), img_paths, gt_by_image, fp16_preds)
    for cname, rep in err_audit.items():
        print(f"  [{cname}] FP={rep['total_fp']} by_board={rep['fp_by_board']} reasons={rep['fp_reasons']}")
        print(f"  [{cname}] FN={rep['total_fn']} by_board={rep['fn_by_board']} reasons={rep['fn_reasons']}")
        print(f"  [{cname}] contact sheet -> {rep['contact_sheet']}")

    out_path = Path("reports/deploy_validation_audit.json")
    out_path.write_text(
        json.dumps(
            {
                "deploy_full_image_accuracy": deploy_acc,
                "apples_to_apples_latency": latency_cmp,
                "error_audit": err_audit,
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"\n[DONE] Saved audit report -> {out_path}")


if __name__ == "__main__":
    main()

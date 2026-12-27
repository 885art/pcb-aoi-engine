"""Drift statistics and FN/FP explanation logic."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from src.evaluation.errors import (
    match_image,
    recall_by_size,
    recall_precision_curve,
    size_bucket,
    threshold_for_recall,
)
from src.monitoring.degrade import DEGRADATIONS
from src.monitoring.drift import DriftMonitor, DriftReference, image_quality, psi
from src.quantization.layers import head_guard_precision, head_index, module_index


def test_psi_zero_for_same_shape_and_large_for_shift() -> None:
    ref = np.array([5, 10, 20, 40, 80, 200, 100])
    assert psi(ref, ref) < 0.01
    assert psi(ref, ref * 3) < 0.01
    assert psi(ref * 10, ref / 20) < 0.01  # window size alone must not look like drift
    assert psi(ref, ref[::-1]) > 0.25
    assert np.isfinite(psi(ref, np.array([0, 0, 0, 0, 0, 0, 50])))


def test_image_quality_reacts_to_blur_and_darkening() -> None:
    img = np.random.default_rng(0).integers(0, 256, (1200, 1300, 3), dtype=np.uint8)
    bright, sharp = image_quality(img)
    assert image_quality(cv2.GaussianBlur(img, (0, 0), 1.5))[1] < 0.5 * sharp
    dark_bright, dark_sharp = image_quality((img * 0.6).astype(np.uint8))
    assert dark_bright < 0.7 * bright
    assert dark_sharp == pytest.approx(sharp, rel=0.05)  # dim light must not look like defocus


def _reference() -> DriftReference:
    return DriftReference.build([[0.8, 0.9, 0.7, 0.85]] * 30, [(100.0, 500.0)] * 30)


def test_reference_roundtrip_and_empty_reference(tmp_path: Path) -> None:
    ref = _reference()
    ref.save(tmp_path / "ref.json")
    assert DriftReference.load(tmp_path / "ref.json") == ref
    assert ref.detections_per_image == 4.0
    with pytest.raises(ValueError):
        DriftReference.build([[]], [(1.0, 1.0)])


def test_monitor_waits_for_samples_then_detects_vanishing_defects() -> None:
    monitor = DriftMonitor(_reference(), window=10, min_images=5)
    for _ in range(4):
        assert monitor.update([0.8, 0.9, 0.7, 0.85], 100, 500) is None
    ok = monitor.update([0.8, 0.9, 0.7, 0.85], 100, 500)
    assert ok is not None and ok.confidence_psi < 0.1 and ok.detections_ratio == 1.0
    # Only the strongest defect survives: mean confidence RISES while the yield collapses
    for _ in range(10):
        bad = monitor.update([0.9], 60, 100)
    assert bad is not None
    assert bad.mean_confidence > ok.mean_confidence
    assert bad.detections_ratio == 0.25
    assert bad.confidence_psi > 0.25
    assert bad.brightness_ratio == pytest.approx(0.6)


def test_monitor_with_no_detection_at_all() -> None:
    monitor = DriftMonitor(_reference(), window=5, min_images=1)
    snap = monitor.update([], 100, 500)
    assert snap is not None and snap.detections_ratio == 0.0


GT = np.array([[0, 0, 50, 50], [100, 100, 160, 160], [300, 300, 380, 380], [500, 0, 560, 60]], np.float32)
GT_CLS = np.array([0, 1, 2, 3])


def test_match_image_explains_every_error() -> None:
    preds = np.array(
        [
            [0, 0, 50, 50, 0.9, 0],  # TP
            [1, 1, 50, 50, 0.8, 0],  # duplicate of the TP
            [100, 100, 160, 160, 0.1, 1],  # correct, but below the threshold
            [300, 300, 380, 380, 0.7, 5],  # right place, wrong class
            [500, 0, 560, 25, 0.6, 3],  # right class, IoU 0.42
            [800, 800, 850, 850, 0.5, 4],  # nothing there
        ],
        np.float32,
    )
    e = match_image(GT, GT_CLS, preds, conf=0.25)
    assert e.matches == [(0, 0)]
    assert {f["gt"]: f["reason"] for f in e.fn} == {
        1: "below_threshold",
        2: "wrong_class",
        3: "poor_localization",
    }
    assert {f["pred"]: f["reason"] for f in e.fp} == {
        1: "duplicate",
        3: "wrong_class",
        4: "poor_localization",
        5: "background",
    }


def test_match_image_empty_inputs() -> None:
    none = np.zeros((0, 6), np.float32)
    assert [f["reason"] for f in match_image(GT, GT_CLS, none, 0.25).fn] == ["not_detected"] * 4
    empty = match_image(np.zeros((0, 4), np.float32), np.zeros(0, int), np.array([[0, 0, 9, 9, 0.9, 1]]), 0.25)
    assert empty.fp[0]["reason"] == "background"


def test_size_buckets_and_threshold_selection() -> None:
    assert [size_bucket(b) for b in GT] == ["<52px", "52-63px", ">=76px", "52-63px"]
    gts = {"a": (GT, GT_CLS)}
    preds = {"a": np.c_[GT, [0.9, 0.6, 0.4, 0.2], GT_CLS].astype(np.float32)}
    sizes = recall_by_size(gts, preds, 0.5)
    assert sizes["<52px"]["recall"] == 1.0 and sizes[">=76px"]["recall"] == 0.0
    curve = recall_precision_curve(gts, preds, np.array([0.1, 0.3, 0.5]))
    assert threshold_for_recall(curve, 0.75) == (0.3, 0.75, 1.0)
    assert threshold_for_recall(curve[1:], 1.0) is None


def test_layer_rules_protect_only_the_head() -> None:
    names = ["/model.0/conv/Conv", "/model.23/Sigmoid", "/model.23/cv3.0/cv3.0.2/Conv", "Reshape"]
    head = head_index(names)
    assert head == 23 and module_index("Reshape") is None
    assert head_guard_precision("/model.23/Sigmoid", True, head) == "fp32"
    assert head_guard_precision("/model.23/cv3.0/cv3.0.2/Conv", False, head) == "fp16"
    assert head_guard_precision("/model.23/dfl/conv/Conv", False, head) == "fp16"
    assert head_guard_precision("/model.23/cv2.0/cv2.0.0/conv/Conv", False, head) is None
    assert head_guard_precision("/model.0/act/Sigmoid", True, head) is None
    with pytest.raises(ValueError):
        head_index(["Reshape"])


@pytest.mark.parametrize("kind", sorted(DEGRADATIONS))
def test_degradations_keep_shape_and_change_pixels(kind: str) -> None:
    img = np.random.default_rng(1).integers(0, 256, (700, 700, 3), dtype=np.uint8)
    fn, severities = DEGRADATIONS[kind]
    changes = []
    for severity in severities:
        out = fn(img, severity)
        assert out.shape == img.shape and out.dtype == np.uint8
        changes.append(float(np.abs(out.astype(int) - img).mean()))
    assert changes[0] > 0 and changes == sorted(changes)  # listed from mild to severe

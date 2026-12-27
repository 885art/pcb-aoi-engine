"""Label-free drift signals: confidence PSI, detections per board and input image quality.

Mean confidence alone is not enough: it moves only a little and does not say why. On this model,
degraded images mostly add weak false alarms, so defects per board rise while precision falls
(reports/phase4/drift_offline.json). If weak true detections vanished instead, the mean of the
survivors could even rise. The monitor therefore also tracks the yield per board and simple image
statistics, which point at the cause.
"""

from __future__ import annotations

import json
import threading
from collections import deque
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np

CONF_EDGES = np.array([0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 1.0])


def psi(expected: np.ndarray, actual: np.ndarray, prior_weight: float = 4.0) -> float:
    """Population Stability Index between two histograms (counts over the same bins).

    Common reading: < 0.1 stable, 0.1-0.25 moderate, > 0.25 significant. The window is smoothed
    towards the reference itself (worth `prior_weight` samples), so an empty bin stays finite and a
    small window with the right shape scores 0 instead of raising a false alarm.
    """
    e = np.asarray(expected, dtype=np.float64) + 0.5
    e /= e.sum()
    a = np.asarray(actual, dtype=np.float64)
    a = (a + prior_weight * e) / (a.sum() + prior_weight)
    return float(np.sum((a - e) * np.log(a / e)))


def image_quality(img_bgr: np.ndarray) -> tuple[float, float]:
    """(mean brightness 0-255, brightness-normalized sharpness) on the centre 1024x1024 crop.

    The crop keeps native resolution: downscaling first would hide mild defocus. Laplacian variance
    scales with the square of the light level, so it is divided by it; otherwise a dim lamp would
    look like a defocused lens.
    """
    h, w = img_bgr.shape[:2]
    side = min(1024, h, w)
    y, x = (h - side) // 2, (w - side) // 2
    gray = cv2.cvtColor(img_bgr[y : y + side, x : x + side], cv2.COLOR_BGR2GRAY)
    brightness = float(gray.mean())
    sharpness = float(cv2.Laplacian(gray, cv2.CV_32F).var()) / max(brightness, 1.0) ** 2
    return brightness, sharpness


@dataclass(frozen=True)
class DriftReference:
    """Statistics of a known-good period for the same product and camera."""

    conf_counts: list[int]
    mean_confidence: float
    detections_per_image: float
    brightness: float
    sharpness: float
    num_images: int

    @classmethod
    def build(cls, scores: list[list[float]], quality: list[tuple[float, float]]) -> DriftReference:
        flat = np.array([s for per_image in scores for s in per_image], dtype=np.float64)
        if not len(flat):
            raise ValueError("The reference needs at least one detection.")
        q = np.array(quality, dtype=np.float64)
        return cls(
            conf_counts=np.histogram(flat, CONF_EDGES)[0].tolist(),
            mean_confidence=round(float(flat.mean()), 4),
            detections_per_image=round(len(flat) / len(scores), 4),
            brightness=round(float(q[:, 0].mean()), 2),
            sharpness=round(float(q[:, 1].mean()), 6),
            num_images=len(scores),
        )

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=1) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> DriftReference:
        return cls(**json.loads(path.read_text(encoding="utf-8")))


@dataclass(frozen=True)
class DriftSnapshot:
    confidence_psi: float
    mean_confidence: float
    detections_ratio: float
    brightness_ratio: float
    sharpness_ratio: float
    window_images: int


class DriftMonitor:
    """Rolling window over the last `window` images, compared with a fixed reference."""

    def __init__(self, reference: DriftReference, window: int = 60, min_images: int = 20) -> None:
        self.reference = reference
        self.min_images = min_images
        self._images: deque[tuple[list[float], float, float]] = deque(maxlen=window)
        self._lock = threading.Lock()

    def update(self, scores: list[float], brightness: float, sharpness: float) -> DriftSnapshot | None:
        """Add one image. Returns None until `min_images` are seen, to avoid small-sample alarms."""
        with self._lock:
            self._images.append((scores, brightness, sharpness))
            images = list(self._images)
        if len(images) < self.min_images:
            return None
        ref = self.reference
        flat = np.array([s for scores_, _, _ in images for s in scores_], dtype=np.float64)
        counts = np.histogram(flat, CONF_EDGES)[0]
        return DriftSnapshot(
            # With no detection at all the score distribution is undefined; the ratio carries it
            confidence_psi=psi(np.array(ref.conf_counts), counts) if len(flat) else 0.0,
            mean_confidence=float(flat.mean()) if len(flat) else 0.0,
            detections_ratio=len(flat) / len(images) / ref.detections_per_image,
            brightness_ratio=float(np.mean([b for _, b, _ in images])) / ref.brightness,
            sharpness_ratio=float(np.mean([s for _, _, s in images])) / ref.sharpness,
            window_images=len(images),
        )

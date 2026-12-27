"""Synthetic production-line degradations, applied to 8-bit BGR images."""

from __future__ import annotations

import cv2
import numpy as np


def dim_light(img: np.ndarray, gain: float) -> np.ndarray:
    """Lamp ageing: linear loss of light."""
    return cv2.convertScaleAbs(img, alpha=gain, beta=0)


def defocus(img: np.ndarray, sigma: float) -> np.ndarray:
    """Slight lens defocus, modelled as a Gaussian blur (sigma in pixels)."""
    return cv2.GaussianBlur(img, (0, 0), sigma) if sigma > 0 else img


def sensor_noise(img: np.ndarray, sigma: float, seed: int = 0) -> np.ndarray:
    """Additive Gaussian read noise (sigma in grey levels)."""
    cv2.setRNGSeed(seed + 1)
    noise = cv2.randn(np.empty(img.shape, dtype=np.int16), 0, sigma)
    return cv2.add(img, noise, dtype=cv2.CV_8U)  # saturating


def jpeg_quality(img: np.ndarray, quality: float) -> np.ndarray:
    """Someone lowers the camera's JPEG quality setting."""
    _, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


# kind -> (function, severities from mild to severe)
DEGRADATIONS = {
    "dim_light": (dim_light, (0.85, 0.7, 0.55, 0.4)),
    "defocus": (defocus, (0.8, 1.2, 1.8, 2.5)),
    "noise": (sensor_noise, (6.0, 12.0, 20.0, 30.0)),
    "jpeg": (jpeg_quality, (98, 95, 85, 70)),
}

"""All Prometheus metrics of the service in one place."""

from __future__ import annotations

import logging
from typing import Any

from prometheus_client import Counter, Gauge, Histogram

from src.monitoring.drift import DriftSnapshot

logger = logging.getLogger(__name__)

_LATENCY_BUCKETS = (0.005, 0.01, 0.02, 0.035, 0.05, 0.075, 0.1, 0.15, 0.25, 0.5, 1.0, 2.0, 5.0)

REQUESTS_TOTAL = Counter(
    "pcb_aoi_requests_total",
    "Total HTTP requests handled by PCB AOI API",
    labelnames=("endpoint", "status"),
)
INFERENCE_DURATION_SECONDS = Histogram(
    "pcb_aoi_inference_duration_seconds",
    "Engine time of the batch that served the request, in seconds",
    buckets=_LATENCY_BUCKETS,
)
REQUEST_DURATION_SECONDS = Histogram(
    "pcb_aoi_request_duration_seconds",
    "Server-side /predict duration (decode + queue + inference) in seconds",
    buckets=_LATENCY_BUCKETS,
)
QUEUE_WAIT_SECONDS = Histogram(
    "pcb_aoi_queue_wait_seconds", "Time from decode end to batch start", buckets=_LATENCY_BUCKETS
)
BATCH_SIZE = Histogram(
    "pcb_aoi_batch_size", "Images per GPU micro-batch", buckets=(1, 2, 3, 4, 6, 8, 12, 16)
)
PENDING_REQUESTS = Gauge("pcb_aoi_pending_requests", "Admitted requests that are not finished")
DEFECTS_DETECTED_TOTAL = Counter(
    "pcb_aoi_defects_detected_total",
    "Total number of PCB defects detected by defect class",
    labelnames=("defect_class",),
)
DETECTION_CONFIDENCE = Histogram(
    "pcb_aoi_detection_confidence",
    "Confidence of every reported defect",
    buckets=(0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 0.95, 1.0),
)
GPU_MEMORY_USED = Gauge("pcb_aoi_gpu_memory_used_bytes", "GPU memory used on the whole device")
GPU_MEMORY_TOTAL = Gauge("pcb_aoi_gpu_memory_total_bytes", "GPU memory of the device")
GPU_UTILIZATION = Gauge("pcb_aoi_gpu_utilization_ratio", "GPU utilization from 0 to 1")

DRIFT_PSI = Gauge("pcb_aoi_drift_confidence_psi", "PSI of rolling confidences vs the reference")
DRIFT_MEAN_CONFIDENCE = Gauge("pcb_aoi_drift_mean_confidence", "Rolling mean confidence")
DRIFT_DETECTIONS_RATIO = Gauge(
    "pcb_aoi_drift_detections_ratio", "Rolling defects per image divided by the reference"
)
DRIFT_BRIGHTNESS_RATIO = Gauge(
    "pcb_aoi_drift_brightness_ratio", "Rolling image brightness divided by the reference"
)
DRIFT_SHARPNESS_RATIO = Gauge(
    "pcb_aoi_drift_sharpness_ratio", "Rolling brightness-normalized sharpness divided by the reference"
)
DRIFT_WINDOW_IMAGES = Gauge("pcb_aoi_drift_window_images", "Images in the drift window")


def publish_drift(snapshot: DriftSnapshot) -> None:
    DRIFT_PSI.set(snapshot.confidence_psi)
    DRIFT_MEAN_CONFIDENCE.set(snapshot.mean_confidence)
    DRIFT_DETECTIONS_RATIO.set(snapshot.detections_ratio)
    DRIFT_BRIGHTNESS_RATIO.set(snapshot.brightness_ratio)
    DRIFT_SHARPNESS_RATIO.set(snapshot.sharpness_ratio)
    DRIFT_WINDOW_IMAGES.set(snapshot.window_images)


class GpuSampler:
    """Refresh GPU gauges on each scrape. Silently inactive where NVML is missing (CPU CI)."""

    def __init__(self) -> None:
        self._handle: Any = None
        try:
            import pynvml

            pynvml.nvmlInit()
            self._nvml = pynvml
            self._handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        except Exception as exc:  # NVML raises many types; metrics must never stop the service
            logger.info("GPU metrics disabled: %s", exc)

    def sample(self) -> None:
        if self._handle is None:
            return
        try:
            memory = self._nvml.nvmlDeviceGetMemoryInfo(self._handle)
            GPU_MEMORY_USED.set(memory.used)
            GPU_MEMORY_TOTAL.set(memory.total)
            GPU_UTILIZATION.set(self._nvml.nvmlDeviceGetUtilizationRates(self._handle).gpu / 100.0)
        except Exception as exc:
            logger.warning("GPU sampling failed: %s", exc)

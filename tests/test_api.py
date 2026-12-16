"""CPU-only FastAPI endpoint tests using a Mock inference engine (GitHub Actions CI safe)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np
from fastapi.testclient import TestClient

from src.api.main import create_app
from src.inference.tiling import Detection


@dataclass(frozen=True)
class _MockResult:
    image_width: int
    image_height: int
    num_tiles: int
    backend: str
    detections: list[Detection]
    preprocess_ms: float
    infer_ms: float
    postprocess_ms: float
    total_ms: float


class _MockPCBEngine:
    """Deterministic CPU-only mock engine mimicking PCBAOIEngine for CI tests."""

    def warmup(self, runs: int = 5) -> float:
        return 1.2

    def health_info(self) -> dict[str, Any]:
        return {
            "status": "ok",
            "backend": "mock_tensorrt_int8",
            "model_path": "models/mock.engine",
            "cuda_available": False,
            "gpu_name": "MockGPU",
            "vram_allocated_mb": 0.0,
            "tile_size": 640,
            "overlap": 0.2,
            "warmed_up": True,
        }

    def predict_bytes(
        self,
        image_bytes: bytes,
        conf_threshold: float | None = None,
        ios_threshold: float | None = None,
    ) -> _MockResult:
        arr = np.frombuffer(image_bytes, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError("Invalid or unsupported image file.")
        h, w = img.shape[:2]
        dets = [
            Detection(
                class_id=2,
                class_name="open_circuit",
                confidence=0.92,
                x1=120.0,
                y1=140.0,
                x2=185.0,
                y2=205.0,
            ),
            Detection(
                class_id=1,
                class_name="mouse_bite",
                confidence=0.87,
                x1=420.0,
                y1=310.0,
                x2=478.0,
                y2=365.0,
            ),
        ]
        if conf_threshold is not None:
            dets = [d for d in dets if d.confidence >= conf_threshold]
        return _MockResult(
            image_width=w,
            image_height=h,
            num_tiles=4,
            backend="mock_tensorrt_int8",
            detections=dets,
            preprocess_ms=1.5,
            infer_ms=12.4,
            postprocess_ms=0.3,
            total_ms=14.2,
        )


def _make_png_bytes(width: int = 800, height: int = 800) -> bytes:
    img = np.zeros((height, width, 3), dtype=np.uint8)
    ok, buf = cv2.imencode(".png", img)
    assert ok
    return buf.tobytes()


def test_health_endpoint() -> None:
    app = create_app(engine=_MockPCBEngine())
    with TestClient(app) as client:
        resp = client.get("/health")
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "ok"
        assert body["backend"] == "mock_tensorrt_int8"
        assert body["warmed_up"] is True


def test_predict_endpoint_success_and_metrics() -> None:
    app = create_app(engine=_MockPCBEngine())
    with TestClient(app) as client:
        png_bytes = _make_png_bytes(1024, 900)
        resp = client.post(
            "/predict",
            files={"file": ("test_pcb.png", png_bytes, "image/png")},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["filename"] == "test_pcb.png"
        assert data["image_width"] == 1024
        assert data["image_height"] == 900
        assert data["defect_count"] == 2
        assert len(data["detections"]) == 2
        assert data["detections"][0]["class_name"] == "open_circuit"
        assert len(data["detections"][0]["bbox_xyxy"]) == 4
        assert data["latency"]["total_ms"] == 14.2

        # Verify Prometheus /metrics endpoint exposes custom counters & histogram
        metrics_resp = client.get("/metrics")
        assert metrics_resp.status_code == 200
        metrics_text = metrics_resp.text
        assert "pcb_aoi_requests_total" in metrics_text
        assert "pcb_aoi_inference_duration_seconds" in metrics_text
        assert 'pcb_aoi_defects_detected_total{defect_class="open_circuit"}' in metrics_text


def test_predict_rejects_invalid_image() -> None:
    app = create_app(engine=_MockPCBEngine())
    with TestClient(app) as client:
        resp = client.post(
            "/predict",
            files={"file": ("corrupt.jpg", b"not-an-image", "image/jpeg")},
        )
        assert resp.status_code == 400

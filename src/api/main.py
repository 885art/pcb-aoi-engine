"""FastAPI inference service with GPU warmup and Prometheus observability.

Launch with single worker (`uvicorn src.api.main:app --workers 1`) to avoid creating
multiple competing CUDA contexts and duplicating GPU VRAM usage.
"""

from __future__ import annotations

import logging
import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any, Protocol

from fastapi import FastAPI, File, HTTPException, Query, Request, Response, UploadFile
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest

from src.api.schemas import DetectionItem, HealthResponse, LatencyBreakdown, PredictResponse

logger = logging.getLogger(__name__)

# Prometheus metrics
REQUESTS_TOTAL = Counter(
    "pcb_aoi_requests_total",
    "Total HTTP requests handled by PCB AOI API",
    labelnames=("endpoint", "status"),
)
INFERENCE_DURATION_SECONDS = Histogram(
    "pcb_aoi_inference_duration_seconds",
    "End-to-end full-image PCB AOI inference duration in seconds",
    buckets=(0.005, 0.01, 0.02, 0.035, 0.05, 0.075, 0.1, 0.15, 0.25, 0.5, 1.0),
)
DEFECTS_DETECTED_TOTAL = Counter(
    "pcb_aoi_defects_detected_total",
    "Total number of PCB defects detected by defect class",
    labelnames=("defect_class",),
)


class InferenceEngineProtocol(Protocol):
    def warmup(self, runs: int = 5) -> float: ...
    def predict_bytes(
        self,
        image_bytes: bytes,
        conf_threshold: float | None = None,
        ios_threshold: float | None = None,
    ) -> Any: ...
    def health_info(self) -> dict[str, Any]: ...


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Load TensorRT/ONNX engine and execute warmup on startup unless pre-injected."""
    if getattr(app.state, "engine", None) is None and os.getenv("PCB_AOI_SKIP_LOAD", "0") != "1":
        from src.inference.engine import create_engine_from_env

        engine = create_engine_from_env()
        warmup_runs = int(os.getenv("WARMUP_RUNS", "5"))
        engine.warmup(runs=warmup_runs)
        app.state.engine = engine
    yield


def create_app(engine: InferenceEngineProtocol | None = None) -> FastAPI:
    """Create FastAPI application, optionally accepting an injected/mock engine for tests."""
    application = FastAPI(
        title="PCB AOI High-Performance Inference API",
        description=(
            "GPU-sliced TensorRT / ONNX Runtime AOI defect detection service for "
            "high-resolution PCB inspection with Prometheus observability."
        ),
        version="1.0.0",
        lifespan=lifespan,
    )
    if engine is not None:
        application.state.engine = engine

    @application.get("/health", response_model=HealthResponse, tags=["System"])
    async def health(request: Request) -> HealthResponse:
        eng: InferenceEngineProtocol | None = getattr(request.app.state, "engine", None)
        if eng is None:
            REQUESTS_TOTAL.labels(endpoint="/health", status="503").inc()
            raise HTTPException(status_code=503, detail="Inference engine is not loaded.")
        REQUESTS_TOTAL.labels(endpoint="/health", status="200").inc()
        return HealthResponse(**eng.health_info())

    @application.post("/predict", response_model=PredictResponse, tags=["Inference"])
    async def predict(
        request: Request,
        file: UploadFile = File(..., description="High-resolution PCB image (JPEG/PNG)."),
        conf_threshold: float | None = Query(
            default=None, ge=0.01, le=0.99, description="Optional confidence threshold override."
        ),
        ios_threshold: float | None = Query(
            default=None, ge=0.10, le=0.95, description="Optional NMS-IOS threshold override."
        ),
    ) -> PredictResponse:
        eng: InferenceEngineProtocol | None = getattr(request.app.state, "engine", None)
        if eng is None:
            REQUESTS_TOTAL.labels(endpoint="/predict", status="503").inc()
            raise HTTPException(status_code=503, detail="Inference engine is not loaded.")

        raw_bytes = await file.read()
        if not raw_bytes:
            REQUESTS_TOTAL.labels(endpoint="/predict", status="400").inc()
            raise HTTPException(status_code=400, detail="Uploaded file is empty.")

        try:
            result = eng.predict_bytes(
                raw_bytes,
                conf_threshold=conf_threshold,
                ios_threshold=ios_threshold,
            )
        except ValueError as exc:
            REQUESTS_TOTAL.labels(endpoint="/predict", status="400").inc()
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            logger.exception("Unexpected inference failure")
            REQUESTS_TOTAL.labels(endpoint="/predict", status="500").inc()
            raise HTTPException(status_code=500, detail="Inference failed.") from exc

        INFERENCE_DURATION_SECONDS.observe(result.total_ms / 1000.0)
        for det in result.detections:
            DEFECTS_DETECTED_TOTAL.labels(defect_class=det.class_name).inc()
        REQUESTS_TOTAL.labels(endpoint="/predict", status="200").inc()

        return PredictResponse(
            filename=file.filename or "unknown",
            image_width=result.image_width,
            image_height=result.image_height,
            num_tiles=result.num_tiles,
            backend=result.backend,
            defect_count=len(result.detections),
            detections=[DetectionItem(**d.to_dict()) for d in result.detections],
            latency=LatencyBreakdown(
                preprocess_ms=result.preprocess_ms,
                infer_ms=result.infer_ms,
                postprocess_ms=result.postprocess_ms,
                total_ms=result.total_ms,
            ),
        )

    @application.get("/metrics", tags=["Monitoring"])
    async def metrics() -> Response:
        return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)

    return application


app = create_app()

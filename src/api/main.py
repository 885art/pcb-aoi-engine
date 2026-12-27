"""FastAPI inference service with GPU warmup and Prometheus observability.

Launch with single worker (`uvicorn src.api.main:app --workers 1`) to avoid creating
multiple competing CUDA contexts and duplicating GPU VRAM usage.

SERVING_MODE=batch (default) serves /predict through the async micro-batcher. SERVING_MODE=direct
keeps the Phase 3 behaviour (inference inside the event loop) as a load-test baseline.
"""

from __future__ import annotations

import logging
import os
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Protocol

from fastapi import FastAPI, File, HTTPException, Query, Request, Response, UploadFile
from fastapi.responses import JSONResponse
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from src.api.batcher import (
    BatcherConfig,
    BatcherHooks,
    DeadlineExceededError,
    MicroBatcher,
    QueueFullError,
)
from src.api.schemas import DetectionItem, HealthResponse, LatencyBreakdown, PredictResponse
from src.monitoring import metrics as m
from src.monitoring.drift import DriftMonitor, DriftReference, image_quality

logger = logging.getLogger(__name__)


class InferenceEngineProtocol(Protocol):
    def warmup(self, runs: int = 5) -> float: ...
    def predict_bytes(
        self,
        image_bytes: bytes,
        conf_threshold: float | None = None,
        ios_threshold: float | None = None,
    ) -> Any: ...
    def health_info(self) -> dict[str, Any]: ...


class _MonitoredEngine:
    """Adds image-quality measurement to decoding, so it runs in the decode threads."""

    def __init__(self, engine: Any) -> None:
        self._engine = engine

    def decode(self, image_bytes: bytes) -> tuple[Any, tuple[float, float]]:
        image = self._engine.decode(image_bytes)
        return image, image_quality(image)

    def predict_batch(self, images: list[Any], confs: Any, ioss: Any) -> list[Any]:
        results = self._engine.predict_batch([im for im, _ in images], confs, ioss)
        return [(res, quality) for res, (_, quality) in zip(results, images, strict=True)]


def _load_engine() -> Any:
    if os.getenv("ENGINE_BACKEND", "python") == "cpp":
        from src.inference.cpp_engine import CppPCBAOIEngine

        return CppPCBAOIEngine(
            os.environ["MODEL_PATH"],
            default_conf=float(os.getenv("CONF_THRESHOLD", "0.25")),
            default_ios=float(os.getenv("IOS_THRESHOLD", "0.50")),
        )
    from src.inference.engine import create_engine_from_env

    return create_engine_from_env()


def batcher_config_from_env() -> BatcherConfig:
    d = BatcherConfig()
    return BatcherConfig(
        max_batch=int(os.getenv("BATCH_MAX_SIZE", d.max_batch)),
        max_wait_ms=float(os.getenv("BATCH_MAX_WAIT_MS", d.max_wait_ms)),
        max_pending=int(os.getenv("QUEUE_MAX_PENDING", d.max_pending)),
        timeout_s=float(os.getenv("REQUEST_TIMEOUT_S", d.timeout_s)),
        decode_workers=int(os.getenv("DECODE_WORKERS", d.decode_workers)),
    )


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Load and warm up the engine unless pre-injected, then start the micro-batcher."""
    state = app.state
    if getattr(state, "engine", None) is None and os.getenv("PCB_AOI_SKIP_LOAD", "0") != "1":
        engine = _load_engine()
        engine.warmup(runs=int(os.getenv("WARMUP_RUNS", "5")))
        state.engine = engine

    reference = Path(os.getenv("DRIFT_REFERENCE", "monitoring/drift_reference.json"))
    if state.drift is None and reference.is_file():
        state.drift = DriftMonitor(
            DriftReference.load(reference), window=int(os.getenv("DRIFT_WINDOW", "60"))
        )

    engine = getattr(state, "engine", None)
    state.batcher = None
    # Engines without predict_batch (e.g. a minimal test double) fall back to direct serving
    if os.getenv("SERVING_MODE", "batch") == "batch" and hasattr(engine, "predict_batch"):
        hooks = BatcherHooks(
            on_batch=m.BATCH_SIZE.observe,
            on_queue_wait=m.QUEUE_WAIT_SECONDS.observe,
            on_pending=m.PENDING_REQUESTS.set,
        )
        state.batcher = MicroBatcher(_MonitoredEngine(engine), batcher_config_from_env(), hooks)
        await state.batcher.start()
    yield
    if state.batcher is not None:
        await state.batcher.stop()


def create_app(
    engine: InferenceEngineProtocol | None = None, drift: DriftMonitor | None = None
) -> FastAPI:
    """Create FastAPI application, optionally accepting an injected/mock engine for tests."""
    application = FastAPI(
        title="PCB AOI High-Performance Inference API",
        description=(
            "GPU-sliced TensorRT / ONNX Runtime AOI defect detection service for "
            "high-resolution PCB inspection with Prometheus observability."
        ),
        version="2.0.0",
        lifespan=lifespan,
    )
    if engine is not None:
        application.state.engine = engine
    application.state.drift = drift
    gpu = m.GpuSampler()

    @application.middleware("http")
    async def shed_before_upload(request: Request, call_next: Any) -> Response:
        """Refuse work while the queue is full *before* parsing a multi-megabyte upload.

        Without this, parsing doomed uploads starves the event loop and overload cuts goodput.
        """
        batcher: MicroBatcher | None = getattr(request.app.state, "batcher", None)
        if request.url.path == "/predict" and batcher is not None and batcher.is_full:
            m.REQUESTS_TOTAL.labels(endpoint="/predict", status="503").inc()
            async for _ in request.stream():  # drain, so the keep-alive connection stays usable
                pass
            return JSONResponse(
                {"detail": "Inference queue is full."}, status_code=503, headers={"Retry-After": "1"}
            )
        return await call_next(request)

    @application.get("/health", response_model=HealthResponse, tags=["System"])
    async def health(request: Request) -> HealthResponse:
        eng: InferenceEngineProtocol | None = getattr(request.app.state, "engine", None)
        if eng is None:
            m.REQUESTS_TOTAL.labels(endpoint="/health", status="503").inc()
            raise HTTPException(status_code=503, detail="Inference engine is not loaded.")
        m.REQUESTS_TOTAL.labels(endpoint="/health", status="200").inc()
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
            m.REQUESTS_TOTAL.labels(endpoint="/predict", status="503").inc()
            raise HTTPException(status_code=503, detail="Inference engine is not loaded.")

        raw_bytes = await file.read()
        if not raw_bytes:
            m.REQUESTS_TOTAL.labels(endpoint="/predict", status="400").inc()
            raise HTTPException(status_code=400, detail="Uploaded file is empty.")

        def fail(status: int, detail: str, headers: dict[str, str] | None = None) -> HTTPException:
            m.REQUESTS_TOTAL.labels(endpoint="/predict", status=str(status)).inc()
            return HTTPException(status_code=status, detail=detail, headers=headers)

        started = time.perf_counter()
        batcher: MicroBatcher | None = request.app.state.batcher
        quality: tuple[float, float] | None = None
        try:
            if batcher is not None:
                result, quality = await batcher.submit(raw_bytes, conf_threshold, ios_threshold)
            else:
                result = eng.predict_bytes(
                    raw_bytes, conf_threshold=conf_threshold, ios_threshold=ios_threshold
                )
        except QueueFullError as exc:
            raise fail(503, "Inference queue is full.", {"Retry-After": "1"}) from exc
        except DeadlineExceededError as exc:
            raise fail(504, "Request exceeded its deadline.") from exc
        except ValueError as exc:
            raise fail(400, str(exc)) from exc
        except Exception as exc:
            logger.exception("Unexpected inference failure")
            raise fail(500, "Inference failed.") from exc

        m.REQUEST_DURATION_SECONDS.observe(time.perf_counter() - started)
        m.INFERENCE_DURATION_SECONDS.observe(result.total_ms / 1000.0)
        for det in result.detections:
            m.DEFECTS_DETECTED_TOTAL.labels(defect_class=det.class_name).inc()
            m.DETECTION_CONFIDENCE.observe(det.confidence)
        m.REQUESTS_TOTAL.labels(endpoint="/predict", status="200").inc()

        drift: DriftMonitor | None = request.app.state.drift
        # A caller-supplied threshold changes which scores exist, so it must not count as drift
        if drift is not None and quality is not None and conf_threshold is None:
            snapshot = drift.update([d.confidence for d in result.detections], *quality)
            if snapshot is not None:
                m.publish_drift(snapshot)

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
        gpu.sample()
        return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)

    return application


app = create_app()

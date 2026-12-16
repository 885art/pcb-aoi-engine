"""Pydantic response schemas for the PCB AOI FastAPI service."""

from __future__ import annotations

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str = Field(..., examples=["ok"])
    backend: str = Field(..., examples=["tensorrt_int8"])
    model_path: str = Field(..., examples=["models/yolo11s_pcb_tiled_int8.engine"])
    cuda_available: bool
    gpu_name: str
    vram_allocated_mb: float
    tile_size: int
    overlap: float
    warmed_up: bool


class DetectionItem(BaseModel):
    class_id: int
    class_name: str
    confidence: float
    bbox_xyxy: list[float] = Field(
        ...,
        min_length=4,
        max_length=4,
        description="Bounding box in original full-image pixel coordinates [x1, y1, x2, y2].",
    )


class LatencyBreakdown(BaseModel):
    preprocess_ms: float
    infer_ms: float
    postprocess_ms: float
    total_ms: float


class PredictResponse(BaseModel):
    filename: str
    image_width: int
    image_height: int
    num_tiles: int
    backend: str
    defect_count: int
    detections: list[DetectionItem]
    latency: LatencyBreakdown

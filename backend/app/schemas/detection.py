"""Schemas for YOLOv8 whitefly detection."""

from __future__ import annotations

from pydantic import BaseModel, Field


class BoundingBox(BaseModel):
    """Axis-aligned pixel bounding box in original image coordinates."""

    x1: float
    y1: float
    x2: float
    y2: float


class DetectionItem(BaseModel):
    """Single detected pest instance."""

    class_id: int
    class_name: str
    confidence: float = Field(ge=0.0, le=1.0)
    bbox: BoundingBox


class DetectionSummary(BaseModel):
    """Aggregated detection statistics for downstream advisory context."""

    whitefly_detected: bool
    whitefly_count: int = Field(ge=0)
    max_confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    mean_confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    confidence_threshold: float = Field(ge=0.0, le=1.0)


class DetectionResponse(BaseModel):
    """Response payload for ``POST /api/v1/detection/predict``."""

    filename: str
    image_width: int
    image_height: int
    inference_time_ms: float
    summary: DetectionSummary
    detections: list[DetectionItem]
    annotated_image_path: str | None = None
    annotated_image_base64: str | None = None
    disclaimer: str

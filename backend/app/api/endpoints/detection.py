"""YOLOv8 whitefly detection endpoint."""

from __future__ import annotations

from fastapi import APIRouter, Depends, File, HTTPException, Query, UploadFile, status

from backend.app.api.dependencies import get_yolo_service
from backend.app.core.config import Settings, get_settings
from backend.app.schemas.detection import DetectionResponse
from backend.app.services.yolo_service import InvalidImageError, YOLOService

router = APIRouter(prefix="/api/v1/detection", tags=["Detection"])


@router.post("/predict", response_model=DetectionResponse)
async def predict_whitefly(
    file: UploadFile = File(..., description="Cotton leaf or plant image (JPG, PNG, WEBP)"),
    conf: float | None = Query(default=None, ge=0.01, le=1.0, description="Confidence threshold override"),
    iou: float | None = Query(default=None, ge=0.05, le=1.0, description="NMS IoU threshold override"),
    save_annotated: bool = Query(default=True, description="Save annotated PNG under results/detection"),
    include_base64: bool = Query(default=True, description="Include base64-encoded annotated PNG in response"),
    settings: Settings = Depends(get_settings),
    yolo_service: YOLOService = Depends(get_yolo_service),
) -> DetectionResponse:
    """Detect cotton whiteflies in an uploaded image using the trained YOLOv8n model."""
    if not yolo_service.is_ready:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="YOLO detection model is not loaded.",
        )

    max_bytes = settings.MAX_UPLOAD_SIZE_MB * 1024 * 1024
    payload = await file.read()
    if len(payload) > max_bytes:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"Image exceeds maximum size limit of {settings.MAX_UPLOAD_SIZE_MB} MB.",
        )

    try:
        return yolo_service.predict_bytes(
            image_bytes=payload,
            filename=file.filename or "upload.jpg",
            conf=conf,
            iou=iou,
            save_annotated=save_annotated,
            include_base64=include_base64,
        )
    except InvalidImageError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc

"""YOLOv8n whitefly object detection service."""

from __future__ import annotations

import base64
import io
import re
import time
import uuid
from pathlib import Path

import cv2
from PIL import Image, ImageOps, UnidentifiedImageError
from ultralytics import YOLO

from backend.app.schemas.detection import (
    BoundingBox,
    DetectionItem,
    DetectionResponse,
    DetectionSummary,
)

DETECTION_DISCLAIMER = (
    "YOLO detection reports visual whitefly observations only. "
    "It does not diagnose cotton leaf curl virus, other pests, or plant diseases."
)


class InvalidImageError(ValueError):
    """Raised when an uploaded file cannot be decoded as a valid image."""


class YOLOService:
    """Singleton wrapper around the trained 1-class YOLOv8n whitefly detector."""

    def __init__(
        self,
        model_path: Path,
        default_conf: float = 0.25,
        default_iou: float = 0.70,
        img_size: int = 640,
        output_dir: Path | None = None,
    ) -> None:
        self._model_path = Path(model_path)
        self._default_conf = default_conf
        self._default_iou = default_iou
        self._img_size = img_size
        self._output_dir = Path(output_dir) if output_dir else None
        self._model: YOLO | None = None

    def load(self) -> None:
        """Load YOLOv8 weights from disk into CPU memory."""
        if not self._model_path.exists():
            raise FileNotFoundError(f"YOLO model checkpoint not found: {self._model_path}")
        self._model = YOLO(str(self._model_path))

    @property
    def is_ready(self) -> bool:
        return self._model is not None

    @property
    def class_names(self) -> dict[int, str]:
        if self._model is None or not getattr(self._model, "names", None):
            return {}
        return {int(k): str(v) for k, v in self._model.names.items()}

    def predict_bytes(
        self,
        image_bytes: bytes,
        filename: str = "upload.jpg",
        conf: float | None = None,
        iou: float | None = None,
        save_annotated: bool = True,
        include_base64: bool = True,
    ) -> DetectionResponse:
        """Run CPU inference on raw image bytes and return structured detections."""
        if self._model is None:
            raise RuntimeError("YOLO model is not loaded.")

        if not image_bytes:
            raise InvalidImageError("Uploaded image payload is empty.")

        try:
            with Image.open(io.BytesIO(image_bytes)) as img:
                img = ImageOps.exif_transpose(img).convert("RGB")
                width, height = img.size
        except (UnidentifiedImageError, OSError) as exc:
            raise InvalidImageError("Uploaded file is not a valid image.") from exc

        conf_val = self._default_conf if conf is None else float(conf)
        iou_val = self._default_iou if iou is None else float(iou)

        t0 = time.perf_counter()
        results = self._model.predict(
            source=img,
            conf=conf_val,
            iou=iou_val,
            imgsz=self._img_size,
            device="cpu",
            verbose=False,
        )
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        result = results[0]
        names = self.class_names or {0: "whitefly"}
        detections: list[DetectionItem] = []

        if result.boxes is not None and len(result.boxes) > 0:
            xyxy_list = result.boxes.xyxy.cpu().tolist()
            conf_list = result.boxes.conf.cpu().tolist()
            cls_list = result.boxes.cls.cpu().tolist()
            for coords, score, cls_raw in zip(xyxy_list, conf_list, cls_list):
                cid = int(cls_raw)
                detections.append(
                    DetectionItem(
                        class_id=cid,
                        class_name=names.get(cid, str(cid)),
                        confidence=round(float(score), 4),
                        bbox=BoundingBox(
                            x1=round(float(coords[0]), 2),
                            y1=round(float(coords[1]), 2),
                            x2=round(float(coords[2]), 2),
                            y2=round(float(coords[3]), 2),
                        ),
                    )
                )

        detections.sort(key=lambda d: d.confidence, reverse=True)
        count = len(detections)
        confidences = [d.confidence for d in detections]

        summary = DetectionSummary(
            whitefly_detected=count > 0,
            whitefly_count=count,
            max_confidence=max(confidences) if confidences else None,
            mean_confidence=round(sum(confidences) / count, 4) if confidences else None,
            confidence_threshold=conf_val,
        )

        annotated_path_str: str | None = None
        annotated_b64: str | None = None

        if save_annotated or include_base64:
            plotted_bgr = result.plot()
            ok, encoded = cv2.imencode(".png", plotted_bgr)
            if ok:
                png_bytes = encoded.tobytes()
                if include_base64:
                    annotated_b64 = base64.b64encode(png_bytes).decode("ascii")
                if save_annotated and self._output_dir is not None:
                    self._output_dir.mkdir(parents=True, exist_ok=True)
                    safe_stem = re.sub(r"[^A-Za-z0-9_.-]+", "_", Path(filename).stem)[:40] or "image"
                    out_file = self._output_dir / f"{safe_stem}_{uuid.uuid4().hex[:8]}.png"
                    out_file.write_bytes(png_bytes)
                    annotated_path_str = str(out_file)

        return DetectionResponse(
            filename=filename,
            image_width=width,
            image_height=height,
            inference_time_ms=elapsed_ms,
            summary=summary,
            detections=detections,
            annotated_image_path=annotated_path_str,
            annotated_image_base64=annotated_b64,
            disclaimer=DETECTION_DISCLAIMER,
        )

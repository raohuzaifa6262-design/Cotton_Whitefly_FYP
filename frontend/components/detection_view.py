"""Image Detection section calling POST /api/v1/detection/predict."""

from __future__ import annotations

import base64
import io

import pandas as pd
import streamlit as st
from PIL import Image, UnidentifiedImageError

from frontend.api_client import predict_whitefly


def render_detection_view(backend_url: str) -> None:
    """Render image upload, YOLO inference trigger, and detection results."""
    st.header("Whitefly Image Detection")
    st.caption(
        "Upload a cotton leaf or plant image to detect whiteflies using the trained YOLOv8n model."
    )

    uploaded = st.file_uploader(
        "Upload cotton leaf/plant image",
        type=["jpg", "jpeg", "png"],
        help="Supported formats: JPG, JPEG, PNG.",
    )

    col_cfg1, col_cfg2 = st.columns(2)
    with col_cfg1:
        conf_threshold = st.slider(
            "Confidence threshold",
            min_value=0.05,
            max_value=0.95,
            value=0.25,
            step=0.05,
            help="Minimum confidence required to report a whitefly bounding box.",
        )
    with col_cfg2:
        iou_threshold = st.slider(
            "NMS IoU threshold",
            min_value=0.10,
            max_value=0.95,
            value=0.70,
            step=0.05,
            help="Overlap threshold for Non-Maximum Suppression.",
        )

    if uploaded is None:
        st.info("Select a JPG, JPEG, or PNG image above to begin detection.")
        return

    file_bytes = uploaded.getvalue()
    if not file_bytes:
        st.error("The uploaded file is empty. Please choose a valid image.")
        return

    try:
        with Image.open(io.BytesIO(file_bytes)) as preview_img:
            preview_img.verify()
    except (UnidentifiedImageError, OSError):
        st.error("The uploaded file could not be decoded as a valid image.")
        return

    run_clicked = st.button("Detect Whiteflies", type="primary", width="stretch")

    if run_clicked:
        with st.spinner("Running YOLOv8n whitefly detection on CPU..."):
            result = predict_whitefly(
                base_url=backend_url,
                image_bytes=file_bytes,
                filename=uploaded.name,
                content_type=uploaded.type or "image/jpeg",
                conf=conf_threshold,
                iou=iou_threshold,
                save_annotated=True,
                include_base64=True,
            )

        if not result.ok or not result.data:
            st.error(
                f"Detection failed ({f'HTTP {result.status_code}' if result.status_code else 'Connection Error'}): "
                f"{result.error_message}"
            )
            return

        st.session_state["last_detection_response"] = result.data
        summary = result.data["summary"]
        st.session_state["latest_detection"] = {
            "whitefly_detected": summary["whitefly_detected"],
            "whitefly_count": summary["whitefly_count"],
            "max_confidence": summary.get("max_confidence"),
            "notes": (
                f"Detected on uploaded image '{result.data['filename']}' "
                f"at confidence threshold {summary['confidence_threshold']}."
            ),
        }

    detection_data = st.session_state.get("last_detection_response")
    if not detection_data or detection_data.get("filename") != uploaded.name:
        st.image(file_bytes, caption=f"Uploaded preview: {uploaded.name}", width="stretch")
        return

    summary = detection_data["summary"]
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Whitefly Detected", "Yes" if summary["whitefly_detected"] else "No")
    m2.metric("Detected Count", str(summary["whitefly_count"]))
    m3.metric(
        "Max Confidence",
        f"{summary['max_confidence']:.2%}" if summary.get("max_confidence") is not None else "N/A",
    )
    m4.metric("Inference Time", f"{detection_data['inference_time_ms']:.1f} ms")

    img_col1, img_col2 = st.columns(2)
    with img_col1:
        st.image(
            file_bytes,
            caption=f"Original Image ({detection_data['image_width']}×{detection_data['image_height']})",
            width="stretch",
        )
    with img_col2:
        b64_img = detection_data.get("annotated_image_base64")
        if b64_img:
            annotated_bytes = base64.b64decode(b64_img)
            st.image(
                annotated_bytes,
                caption=f"Annotated Detection ({summary['whitefly_count']} whitefly(s))",
                width="stretch",
            )
        else:
            st.info("No annotated image returned by the backend.")

    detections = detection_data.get("detections", [])
    if detections:
        st.subheader("Detected Bounding Boxes")
        rows = [
            {
                "Class": item["class_name"],
                "Confidence": round(float(item["confidence"]), 4),
                "x1": item["bbox"]["x1"],
                "y1": item["bbox"]["y1"],
                "x2": item["bbox"]["x2"],
                "y2": item["bbox"]["y2"],
            }
            for item in detections
        ]
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
    else:
        st.info(
            f"No whiteflies detected above confidence threshold {summary['confidence_threshold']}."
        )

    if detection_data.get("annotated_image_path"):
        st.caption(f"Annotated output saved at: `{detection_data['annotated_image_path']}`")
    st.warning(detection_data.get("disclaimer", ""))

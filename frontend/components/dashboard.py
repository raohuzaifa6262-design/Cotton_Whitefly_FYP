"""Home / Dashboard section rendering live system status and workflow overview."""

from __future__ import annotations

import streamlit as st

from frontend.api_client import APIResult
from frontend.components.styles import status_pill


def render_dashboard(health: APIResult, backend_url: str) -> None:
    """Render the Home / Dashboard overview."""
    st.markdown(
        """
        <div class="agri-hero">
            <h1>Cotton Whitefly Detection &amp; Agricultural Advisory System</h1>
            <p>
                Evidence-grounded pest scouting and advisory workspace for cotton farmers in
                <strong>Multan, Punjab, Pakistan</strong> — combining <strong>YOLOv8n</strong>
                whitefly detection, <strong>ChromaDB</strong> agricultural literature retrieval,
                and <strong>Gemini LLM</strong> synthesis.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.subheader("Live System Status")
    if not health.ok or not health.data:
        st.error(health.error_message or f"Backend unreachable at {backend_url}.")
        st.info(
            "Start the FastAPI backend first, then click **Refresh API Status** in the sidebar."
        )
    else:
        data = health.data
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            api_state = "ok" if data.get("status") == "ok" else "warn"
            st.markdown(
                f"""
                <div class="agri-card">
                    <h4>Backend API</h4>
                    {status_pill(str(data.get("status", "unknown")).upper(), api_state)}
                    <p style="margin-top:0.5rem;font-size:0.85rem;">
                        Runtime device: <strong>{data.get("device", "unknown")}</strong><br/>
                        Version: <code>{data.get("version", "n/a")}</code>
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with c2:
            yolo_ok = bool(data.get("yolo_ready"))
            classes = data.get("yolo_classes") or {}
            class_txt = ", ".join(str(v) for v in classes.values()) or "unavailable"
            st.markdown(
                f"""
                <div class="agri-card">
                    <h4>YOLOv8n Detector</h4>
                    {status_pill("READY" if yolo_ok else "UNAVAILABLE", "ok" if yolo_ok else "err")}
                    <p style="margin-top:0.5rem;font-size:0.85rem;">
                        Trained class: <strong>{class_txt}</strong><br/>
                        Single-class pest detector
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with c3:
            rag_ok = bool(data.get("chromadb_ready")) and bool(data.get("embedding_model_ready"))
            doc_count = int(data.get("chromadb_document_count", 0))
            coll_name = data.get("chromadb_collection", "cotton_knowledge")
            st.markdown(
                f"""
                <div class="agri-card">
                    <h4>RAG Knowledge Base</h4>
                    {status_pill("READY" if rag_ok else "DEGRADED", "ok" if rag_ok else "err")}
                    <p style="margin-top:0.5rem;font-size:0.85rem;">
                        Collection: <code>{coll_name}</code><br/>
                        Indexed chunks: <strong>{doc_count:,}</strong>
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with c4:
            llm_ok = bool(data.get("llm_configured"))
            st.markdown(
                f"""
                <div class="agri-card">
                    <h4>Gemini LLM</h4>
                    {status_pill("CONFIGURED" if llm_ok else "KEY NOT SET", "ok" if llm_ok else "warn")}
                    <p style="margin-top:0.5rem;font-size:0.85rem;">
                        {"API key detected in backend .env" if llm_ok else "Live generation pending API key"}<br/>
                        Grounded citations enforced
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.subheader("System Workflow")
    w1, w2, w3 = st.columns(3)
    with w1:
        st.markdown(
            """
            <div class="agri-card">
                <h4>1. Image Scouting (YOLOv8n)</h4>
                <p style="font-size:0.9rem;">
                    Upload a cotton leaf or plant image (JPG, JPEG, PNG). The detector locates
                    whiteflies and reports bounding boxes, confidence scores, and count.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with w2:
        st.markdown(
            """
            <div class="agri-card">
                <h4>2. Evidence Retrieval (RAG)</h4>
                <p style="font-size:0.9rem;">
                    Your question is embedded with <code>all-MiniLM-L6-v2</code> (384-D) and
                    matched against 7,286 cotton research and extension chunks in ChromaDB.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with w3:
        st.markdown(
            """
            <div class="agri-card">
                <h4>3. Grounded Advisory (LLM)</h4>
                <p style="font-size:0.9rem;">
                    Optional detection counts inform the prompt while retrieved PDF filenames and
                    page numbers are returned alongside every advisory answer.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    latest = st.session_state.get("latest_detection")
    if latest:
        st.success(
            f"Latest session detection cached: **{latest['whitefly_count']}** whitefly(s) "
            f"(detected={latest['whitefly_detected']}, "
            f"max_confidence={latest.get('max_confidence')}). "
            "You can attach this context in the **Agricultural Advisory** section."
        )

    st.info(
        "**Scope Notice:** Uploaded images provide supporting visual evidence for cotton whitefly "
        "presence only. Disease diagnosis (e.g., CLCuV) is not implemented, and field interventions "
        "should be confirmed with a local agricultural expert."
    )

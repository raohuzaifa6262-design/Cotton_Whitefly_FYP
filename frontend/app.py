"""Streamlit entry point for the Cotton Whitefly Detection & Advisory UI."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

# Ensure project root is on sys.path whether run from root or frontend/
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from frontend.api_client import fetch_health  # noqa: E402
from frontend.components.advisory_view import render_advisory_view  # noqa: E402
from frontend.components.dashboard import render_dashboard  # noqa: E402
from frontend.components.detection_view import render_detection_view  # noqa: E402
from frontend.components.styles import inject_theme, status_pill  # noqa: E402
from frontend.config import get_backend_url  # noqa: E402

st.set_page_config(
    page_title="Cotton Whitefly AI Advisory",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded",
)

inject_theme()

if "backend_url" not in st.session_state:
    st.session_state["backend_url"] = get_backend_url()

with st.sidebar:
    st.markdown("## Cotton Whitefly AI")
    st.caption("Multan Cotton Pest Scouting & Advisory")

    page = st.radio(
        "Navigation",
        options=["Home / Dashboard", "Whitefly Image Detection", "Agricultural Advisory"],
        index=0,
    )

    st.divider()
    st.markdown("### Backend Connection")
    st.session_state["backend_url"] = st.text_input(
        "FastAPI URL",
        value=st.session_state["backend_url"],
        help="Configured via BACKEND_API_URL environment variable.",
    ).strip().rstrip("/")

    if st.button("Refresh API Status", width="stretch"):
        st.rerun()

    health = fetch_health(st.session_state["backend_url"])
    if health.ok and health.data:
        h = health.data
        yolo_ok = bool(h.get("yolo_ready"))
        rag_ok = bool(h.get("chromadb_ready"))
        llm_ok = bool(h.get("llm_configured"))
        doc_count = h.get("chromadb_document_count", 0)
        rag_label = f"RAG: {doc_count:,} docs" if rag_ok else "RAG Off"

        st.markdown(
            f"{status_pill('API Online', 'ok')} "
            f"{status_pill('YOLOv8n Ready' if yolo_ok else 'YOLO Off', 'ok' if yolo_ok else 'err')}",
            unsafe_allow_html=True,
        )
        st.markdown(
            f"{status_pill(rag_label, 'ok' if rag_ok else 'err')} "
            f"{status_pill('LLM Key Set' if llm_ok else 'LLM Key Missing', 'ok' if llm_ok else 'warn')}",
            unsafe_allow_html=True,
        )
        llm_configured_flag: bool | None = llm_ok
    else:
        st.markdown(status_pill("API Offline", "err"), unsafe_allow_html=True)
        st.caption(health.error_message or "Backend unavailable.")
        llm_configured_flag = None

backend_url = st.session_state["backend_url"]

if page == "Home / Dashboard":
    render_dashboard(health=health, backend_url=backend_url)
elif page == "Whitefly Image Detection":
    render_detection_view(backend_url=backend_url)
else:
    render_advisory_view(backend_url=backend_url, llm_configured=llm_configured_flag)

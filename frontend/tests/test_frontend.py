"""Frontend tests against the live local FastAPI backend and Streamlit AppTest."""

from __future__ import annotations

import os
import subprocess
import time
import zipfile
from pathlib import Path

import httpx
import pytest
from streamlit.testing.v1 import AppTest

from frontend.api_client import APIResult, fetch_health, predict_whitefly, request_advisory

PROJECT_ROOT = Path(__file__).resolve().parents[2]
YOLO_BACKUP_ZIP = PROJECT_ROOT / "existing_work" / "YOLO" / "zip_backup" / "project_backup(YOLOv8n).zip"


def _load_sample_whitefly_image_bytes() -> tuple[str, bytes]:
    with zipfile.ZipFile(YOLO_BACKUP_ZIP, "r") as zf:
        names_set = set(zf.namelist())
        for name in sorted(names_set):
            if name.startswith("whitefly_dataset/test/labels/") and name.endswith(".txt"):
                if zf.read(name).decode("utf-8", errors="replace").strip():
                    img_name = (
                        name.replace("whitefly_dataset/test/labels/", "whitefly_dataset/test/images/")
                        .rsplit(".", 1)[0]
                        + ".jpg"
                    )
                    if img_name in names_set:
                        return img_name.split("/")[-1], zf.read(img_name)
    raise FileNotFoundError("No labeled test image found in YOLO backup ZIP.")


@pytest.fixture(scope="module")
def live_backend_url():
    """Start local uvicorn FastAPI backend on port 8001 for frontend integration testing."""
    port = 8001
    base_url = f"http://127.0.0.1:{port}"
    proc = subprocess.Popen(
        [
            str(PROJECT_ROOT / ".venv" / "Scripts" / "python.exe"),
            "-m",
            "uvicorn",
            "backend.app.main:app",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
        ],
        cwd=str(PROJECT_ROOT),
        env={**os.environ, "GEMINI_API_KEY": "", "OPENROUTER_API_KEY": ""},
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    try:
        ready = False
        for _ in range(45):
            if proc.poll() is not None:
                raise RuntimeError(f"Uvicorn exited early with code {proc.returncode}")
            try:
                resp = httpx.get(f"{base_url}/health", timeout=2.0)
                if resp.status_code == 200:
                    ready = True
                    break
            except Exception:
                time.sleep(1.0)
        if not ready:
            raise RuntimeError("Live backend did not become ready within 45s.")
        yield base_url
    finally:
        proc.terminate()
        try:
            proc.communicate(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.communicate()


def test_frontend_client_health_against_live_backend(live_backend_url: str) -> None:
    res = fetch_health(live_backend_url)
    assert res.ok is True
    assert res.status_code == 200
    assert res.data is not None
    assert res.data["yolo_ready"] is True
    assert res.data["chromadb_ready"] is True
    assert res.data["chromadb_document_count"] == 7286


def test_frontend_client_detection_valid_and_invalid(live_backend_url: str) -> None:
    fname, img_bytes = _load_sample_whitefly_image_bytes()
    res = predict_whitefly(
        base_url=live_backend_url,
        image_bytes=img_bytes,
        filename=fname,
        content_type="image/jpeg",
        conf=0.25,
        iou=0.70,
        save_annotated=False,
        include_base64=True,
    )
    assert res.ok is True
    assert res.status_code == 200
    assert res.data is not None
    assert res.data["summary"]["whitefly_detected"] is True
    assert res.data["summary"]["whitefly_count"] >= 1
    assert res.data["detections"][0]["class_name"] == "whitefly"
    assert res.data["annotated_image_base64"] is not None

    bad = predict_whitefly(
        base_url=live_backend_url,
        image_bytes=b"invalid-bytes",
        filename="bad.txt",
        content_type="text/plain",
    )
    assert bad.ok is False
    assert bad.status_code == 400
    assert bad.error_message is not None


def test_frontend_client_advisory_honest_503_when_llm_unavailable(live_backend_url: str) -> None:
    res = request_advisory(
        base_url=live_backend_url,
        question="What are the symptoms and management practices of cotton whitefly?",
        top_k=5,
        location="Multan, Punjab, Pakistan",
        detection_context={"whitefly_detected": True, "whitefly_count": 1, "max_confidence": 0.81},
    )
    assert res.ok is False
    assert res.status_code == 503
    assert res.is_llm_unavailable is True
    assert res.data is None


def test_frontend_client_connection_error_handled() -> None:
    res = fetch_health("http://127.0.0.1:59999")
    assert res.ok is False
    assert res.status_code is None
    assert res.error_message is not None
    assert "cannot connect" in res.error_message.lower()


def test_streamlit_app_renders_all_sections(live_backend_url: str, monkeypatch) -> None:
    monkeypatch.setenv("BACKEND_API_URL", live_backend_url)
    at = AppTest.from_file(str(PROJECT_ROOT / "frontend" / "app.py"), default_timeout=20)
    at.run()
    assert not at.exception

    # Switch to Whitefly Image Detection
    at.sidebar.radio[0].set_value("Whitefly Image Detection").run()
    assert not at.exception
    assert any("Whitefly Image Detection" in h.value for h in at.header)

    # Switch to Agricultural Advisory
    at.sidebar.radio[0].set_value("Agricultural Advisory").run()
    assert not at.exception
    assert any("AI Agricultural Advisory" in h.value for h in at.header)

    # Trigger live backend advisory request while OPENROUTER_API_KEY is unset -> honest unavailable warning
    at.text_area[0].set_value("What are the symptoms and management practices of cotton whitefly?").run()
    get_btn = [b for b in at.button if b.label == "Get Grounded Advisory"][0]
    get_btn.click().run()
    assert not at.exception
    assert any("temporarily unavailable" in w.value.lower() for w in at.warning)


def test_frontend_client_openrouter_quota_502_handled(monkeypatch) -> None:
    def fake_post(url: str, json: dict, timeout: float):
        return httpx.Response(
            status_code=502,
            json={"detail": "All LLM attempts failed (RateLimitError): Rate limit exceeded: free-models-per-day."},
            request=httpx.Request("POST", url),
        )

    monkeypatch.setattr(httpx, "post", fake_post)
    res = request_advisory(
        base_url="http://127.0.0.1:8000",
        question="What are the symptoms of cotton whitefly?",
    )
    assert res.ok is False
    assert res.status_code == 502
    assert res.is_llm_unavailable is True
    assert res.data is None


def test_streamlit_advisory_renders_citations_from_real_rag(live_backend_url: str, monkeypatch) -> None:
    from backend.app.core.config import get_settings
    from backend.app.services.rag_service import RAGService

    cfg = get_settings()
    rag = RAGService(cfg.CHROMA_DB_PATH, cfg.CHROMA_COLLECTION_NAME, cfg.EMBEDDING_MODEL_NAME)
    rag.load()
    chunks, retrieval_ms = rag.retrieve("What are the symptoms and management practices of cotton whitefly?", top_k=2)
    citations = [c.model_dump() for c in rag.to_citations(chunks)]
    first_file = citations[0]["filename"]
    first_page = citations[0]["page"]

    def fake_request_advisory(**kwargs) -> APIResult:
        return APIResult(
            ok=True,
            status_code=200,
            data={
                "question": kwargs["question"],
                "location": kwargs["location"],
                "answer": f"Whitefly feeding causes leaf yellowing and honeydew ({first_file}, p. {first_page}).",
                "citations": citations,
                "cited_sources_verified": [f"{first_file} (p. {first_page})"],
                "detection_context_used": kwargs.get("detection_context"),
                "model_used": "mock/citation-display-check",
                "retrieval_time_ms": retrieval_ms,
                "generation_time_ms": 10.0,
                "warnings": [],
                "disclaimer": "Advisory generated for decision support.",
            },
            error_message=None,
        )

    monkeypatch.setenv("BACKEND_API_URL", live_backend_url)
    monkeypatch.setattr("frontend.components.advisory_view.request_advisory", fake_request_advisory)

    at = AppTest.from_file(str(PROJECT_ROOT / "frontend" / "app.py"), default_timeout=20)
    at.run()
    at.sidebar.radio[0].set_value("Agricultural Advisory").run()
    at.text_area[0].set_value("What are the symptoms and management practices of cotton whitefly?").run()
    get_btn = [b for b in at.button if b.label == "Get Grounded Advisory"][0]
    get_btn.click().run()

    assert not at.exception
    assert any(first_file in s.value for s in at.success)
    markdown_blob = "\n".join(m.value for m in at.markdown)
    assert first_file in markdown_blob
    assert f"Page {first_page}" in markdown_blob

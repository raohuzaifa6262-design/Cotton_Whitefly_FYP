"""Unit and API tests for the Cotton Whitefly FastAPI backend."""

from __future__ import annotations

import zipfile
from pathlib import Path

import chromadb
import pytest
from fastapi.testclient import TestClient

from backend.app.core.config import PROJECT_ROOT, Settings
from backend.app.main import create_app
from backend.app.services.llm_service import LLMConfigurationError, LLMService
from backend.app.services.rag_service import RAGService

YOLO_BACKUP_ZIP = PROJECT_ROOT / "existing_work" / "YOLO" / "zip_backup" / "project_backup(YOLOv8n).zip"


def _load_sample_whitefly_image_bytes() -> bytes:
    """Read a labeled whitefly test image from the preserved YOLO backup ZIP without modifying it."""
    with zipfile.ZipFile(YOLO_BACKUP_ZIP, "r") as zf:
        names_set = set(zf.namelist())
        for name in sorted(names_set):
            if name.startswith("whitefly_dataset/test/labels/") and name.lower().endswith(".txt"):
                if zf.read(name).decode("utf-8", errors="replace").strip():
                    img_name = name.replace("whitefly_dataset/test/labels/", "whitefly_dataset/test/images/").rsplit(".", 1)[0] + ".jpg"
                    if img_name in names_set:
                        return zf.read(img_name)
    raise FileNotFoundError("No labeled whitefly test image found in YOLO backup ZIP.")


@pytest.fixture(scope="module")
def client():
    """Spin up FastAPI app with real restored YOLO checkpoint and ChromaDB (LLM unconfigured)."""
    test_settings = Settings(_env_file=None, GEMINI_API_KEY="", OPENROUTER_API_KEY="")
    app = create_app(settings=test_settings, load_models=True)
    with TestClient(app) as tc:
        yield tc


def test_health_endpoint(client: TestClient) -> None:
    resp = client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert data["yolo_ready"] is True
    assert data["yolo_classes"] == {"0": "whitefly"}
    assert data["embedding_model_ready"] is True
    assert data["chromadb_ready"] is True
    assert data["chromadb_collection"] == "cotton_knowledge"
    assert data["chromadb_document_count"] == 7286
    assert data["llm_configured"] is False
    assert data["device"] == "cpu"


def test_rag_retrieval_symptoms_and_management(client: TestClient) -> None:
    rag_service: RAGService = client.app.state.rag_service
    query = "What are the symptoms and management practices of cotton whitefly?"
    chunks, elapsed_ms = rag_service.retrieve(query, top_k=5)
    assert elapsed_ms >= 0.0
    assert len(chunks) == 5
    for chunk in chunks:
        assert isinstance(chunk["text"], str) and len(chunk["text"].strip()) > 20
        assert isinstance(chunk["filename"], str) and chunk["filename"].lower().endswith(".pdf")
        assert isinstance(chunk["page"], int) and chunk["page"] >= 1
        assert 0.0 <= chunk["distance"] <= 2.0
        assert 0.0 <= chunk["similarity"] <= 1.0


def test_detection_predict_valid_image(client: TestClient) -> None:
    img_bytes = _load_sample_whitefly_image_bytes()
    resp = client.post(
        "/api/v1/detection/predict?conf=0.25&save_annotated=false&include_base64=true",
        files={"file": ("sample_leaf.jpg", img_bytes, "image/jpeg")},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["filename"] == "sample_leaf.jpg"
    assert data["image_width"] > 0 and data["image_height"] > 0
    assert data["inference_time_ms"] > 0
    assert data["summary"]["whitefly_detected"] is True
    assert data["summary"]["whitefly_count"] >= 1
    assert data["summary"]["whitefly_count"] == len(data["detections"])
    first_det = data["detections"][0]
    assert first_det["class_name"] == "whitefly"
    assert 0.25 <= first_det["confidence"] <= 1.0
    assert set(first_det["bbox"].keys()) == {"x1", "y1", "x2", "y2"}
    assert data["annotated_image_base64"] is not None
    assert data["annotated_image_path"] is None


def test_detection_predict_invalid_image(client: TestClient) -> None:
    resp = client.post(
        "/api/v1/detection/predict",
        files={"file": ("not_an_image.txt", b"hello world", "text/plain")},
    )
    assert resp.status_code == 400
    assert "not a valid image" in resp.json()["detail"].lower()


def test_missing_model_and_missing_chromadb_handle_gracefully(tmp_path: Path) -> None:
    empty_chroma_dir = tmp_path / "empty_chroma"
    empty_chroma_dir.mkdir(parents=True, exist_ok=True)
    # Create an unrelated empty ChromaDB so get_collection("cotton_knowledge") fails without creating one
    chromadb.PersistentClient(path=str(empty_chroma_dir))

    broken_settings = Settings(
        _env_file=None,
        YOLO_MODEL_PATH=tmp_path / "nonexistent_best.pt",
        CHROMA_DB_PATH=empty_chroma_dir,
        GEMINI_API_KEY="",
        OPENROUTER_API_KEY="",
    )
    app = create_app(settings=broken_settings, load_models=True)
    with TestClient(app) as tc:
        health = tc.get("/health").json()
        assert health["status"] == "degraded"
        assert health["yolo_ready"] is False
        assert health["chromadb_ready"] is False
        assert health["chromadb_document_count"] == 0

        det_resp = tc.post(
            "/api/v1/detection/predict",
            files={"file": ("test.jpg", b"abc", "image/jpeg")},
        )
        assert det_resp.status_code == 503

        adv_resp = tc.post(
            "/api/v1/advisory",
            json={"question": "What is cotton whitefly?"},
        )
        assert adv_resp.status_code == 503


def test_rag_service_refuses_empty_collection(tmp_path: Path) -> None:
    chroma_dir = tmp_path / "zero_collection"
    client = chromadb.PersistentClient(path=str(chroma_dir))
    client.create_collection(name="cotton_knowledge")

    svc = RAGService(
        chroma_db_path=chroma_dir,
        collection_name="cotton_knowledge",
        embedding_model_name="sentence-transformers/all-MiniLM-L6-v2",
    )
    with pytest.raises(RuntimeError, match="empty"):
        svc.load()
    assert svc.chromadb_ready is False


def test_advisory_missing_api_key_returns_503(client: TestClient) -> None:
    resp = client.post(
        "/api/v1/advisory",
        json={"question": "What are the symptoms of cotton whitefly?", "top_k": 3},
    )
    assert resp.status_code == 503
    assert "API_KEY" in resp.json()["detail"]


def test_advisory_empty_retrieval_returns_insufficient_evidence(client: TestClient, monkeypatch) -> None:
    monkeypatch.setattr(client.app.state.rag_service, "retrieve", lambda question, top_k=5: ([], 1.2))
    resp = client.post(
        "/api/v1/advisory",
        json={"question": "Unrelated empty query test", "top_k": 3},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert "insufficient retrieved evidence" in data["answer"].lower()
    assert data["citations"] == []
    assert data["model_used"] == "none"


def test_advisory_with_mocked_llm_and_real_retrieval(client: TestClient, monkeypatch) -> None:
    rag_service = client.app.state.rag_service
    chunks, _ = rag_service.retrieve("What are the symptoms of cotton whitefly?", top_k=3)
    assert len(chunks) == 3
    first_file = chunks[0]["filename"]
    first_page = chunks[0]["page"]

    def fake_generate(system_prompt: str, user_prompt: str):
        assert "YOLOv8 detected 4 whitefly instance(s)" in user_prompt
        assert "Multan, Punjab, Pakistan" in user_prompt
        return (
            f"Whiteflies suck plant sap and excrete honeydew ({first_file}, page {first_page}).",
            "mock/test-model",
            12.5,
        )

    monkeypatch.setattr(client.app.state.llm_service, "generate", fake_generate)

    resp = client.post(
        "/api/v1/advisory",
        json={
            "question": "What are the symptoms of cotton whitefly?",
            "top_k": 3,
            "location": "Multan, Punjab, Pakistan",
            "detection_context": {
                "whitefly_detected": True,
                "whitefly_count": 4,
                "max_confidence": 0.87,
            },
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["model_used"] == "mock/test-model"
    assert len(data["citations"]) == 3
    assert f"{first_file} (p. {first_page})" in data["cited_sources_verified"]
    assert data["detection_context_used"]["whitefly_count"] == 4


def test_llm_service_rejects_placeholder_key() -> None:
    svc = LLMService(
        api_key="your_openrouter_api_key_here",
        base_url="https://openrouter.ai/api/v1",
        primary_model="openrouter/free",
    )
    assert svc.is_configured is False
    with pytest.raises(LLMConfigurationError):
        svc.generate("sys", "usr")

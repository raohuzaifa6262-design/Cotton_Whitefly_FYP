"""Health check endpoint."""

from __future__ import annotations

import torch
from fastapi import APIRouter, Depends

from backend.app.api.dependencies import get_llm_service, get_rag_service, get_yolo_service
from backend.app.core.config import Settings, get_settings
from backend.app.schemas.health import HealthResponse
from backend.app.services.llm_service import LLMService
from backend.app.services.rag_service import RAGService
from backend.app.services.yolo_service import YOLOService

router = APIRouter(tags=["Health"])


@router.get("/health", response_model=HealthResponse)
def health_check(
    settings: Settings = Depends(get_settings),
    yolo_service: YOLOService = Depends(get_yolo_service),
    rag_service: RAGService = Depends(get_rag_service),
    llm_service: LLMService = Depends(get_llm_service),
) -> HealthResponse:
    """Report readiness of YOLO, ChromaDB, embedding model, and LLM configuration."""
    core_ready = (
        yolo_service.is_ready
        and rag_service.embedding_ready
        and rag_service.chromadb_ready
    )
    status = "ok" if core_ready else "degraded"
    return HealthResponse(
        status=status,
        app_name=settings.APP_NAME,
        version=settings.APP_VERSION,
        yolo_ready=yolo_service.is_ready,
        yolo_classes=yolo_service.class_names,
        embedding_model_ready=rag_service.embedding_ready,
        chromadb_ready=rag_service.chromadb_ready,
        chromadb_collection=settings.CHROMA_COLLECTION_NAME,
        chromadb_document_count=rag_service.document_count,
        llm_configured=llm_service.is_configured,
        device="cuda" if torch.cuda.is_available() else "cpu",
    )

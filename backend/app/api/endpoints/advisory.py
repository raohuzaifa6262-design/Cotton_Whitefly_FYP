"""RAG + LLM agricultural advisory endpoint."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, status

from backend.app.api.dependencies import get_advisory_service, get_rag_service
from backend.app.schemas.advisory import AdvisoryRequest, AdvisoryResponse
from backend.app.services.advisory_service import AdvisoryService
from backend.app.services.llm_service import LLMConfigurationError, LLMGenerationError
from backend.app.services.rag_service import RAGService

router = APIRouter(prefix="/api/v1", tags=["Advisory"])


@router.post("/advisory", response_model=AdvisoryResponse)
def get_agricultural_advisory(
    payload: AdvisoryRequest,
    rag_service: RAGService = Depends(get_rag_service),
    advisory_service: AdvisoryService = Depends(get_advisory_service),
) -> AdvisoryResponse:
    """Retrieve grounded agricultural evidence and generate a detection-aware response."""
    if not (rag_service.embedding_ready and rag_service.chromadb_ready):
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="RAG retrieval service is not initialized.",
        )

    try:
        return advisory_service.advise(payload)
    except LLMConfigurationError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc
    except LLMGenerationError as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=str(exc),
        ) from exc

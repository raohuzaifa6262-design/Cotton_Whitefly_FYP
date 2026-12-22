"""FastAPI request-state service dependencies."""

from __future__ import annotations

from fastapi import Request

from backend.app.services.advisory_service import AdvisoryService
from backend.app.services.llm_service import LLMService
from backend.app.services.rag_service import RAGService
from backend.app.services.yolo_service import YOLOService


def get_yolo_service(request: Request) -> YOLOService:
    return request.app.state.yolo_service


def get_rag_service(request: Request) -> RAGService:
    return request.app.state.rag_service


def get_llm_service(request: Request) -> LLMService:
    return request.app.state.llm_service


def get_advisory_service(request: Request) -> AdvisoryService:
    return request.app.state.advisory_service

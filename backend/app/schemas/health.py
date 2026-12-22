"""Schemas for the health check endpoint."""

from __future__ import annotations

from pydantic import BaseModel


class HealthResponse(BaseModel):
    """Service readiness and runtime metadata."""

    status: str
    app_name: str
    version: str
    yolo_ready: bool
    yolo_classes: dict[int, str]
    embedding_model_ready: bool
    chromadb_ready: bool
    chromadb_collection: str
    chromadb_document_count: int
    llm_configured: bool
    device: str

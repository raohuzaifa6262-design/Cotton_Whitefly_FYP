"""Schemas for RAG retrieval and LLM agricultural advisory."""

from __future__ import annotations

from pydantic import BaseModel, Field


class DetectionContext(BaseModel):
    """Optional whitefly detection evidence forwarded from YOLO output."""

    whitefly_detected: bool
    whitefly_count: int = Field(default=0, ge=0)
    max_confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    notes: str | None = Field(default=None, max_length=500)


class AdvisoryRequest(BaseModel):
    """Request payload for ``POST /api/v1/advisory``."""

    question: str = Field(..., min_length=3, max_length=2000)
    top_k: int = Field(default=5, ge=1, le=15)
    location: str = Field(default="Multan, Punjab, Pakistan", max_length=120)
    detection_context: DetectionContext | None = None


class CitationItem(BaseModel):
    """Retrieved agricultural knowledge chunk and source metadata."""

    source_index: int
    filename: str
    page: int
    distance: float
    similarity: float
    excerpt: str


class AdvisoryResponse(BaseModel):
    """Response payload for ``POST /api/v1/advisory``."""

    question: str
    location: str
    answer: str
    citations: list[CitationItem]
    cited_sources_verified: list[str]
    detection_context_used: DetectionContext | None = None
    model_used: str
    retrieval_time_ms: float
    generation_time_ms: float
    warnings: list[str] = Field(default_factory=list)
    disclaimer: str

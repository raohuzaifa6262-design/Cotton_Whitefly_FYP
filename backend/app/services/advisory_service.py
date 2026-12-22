"""Detection-aware RAG + LLM agricultural advisory orchestrator."""

from __future__ import annotations

from backend.app.schemas.advisory import AdvisoryRequest, AdvisoryResponse, DetectionContext
from backend.app.services.llm_service import LLMService
from backend.app.services.rag_service import RAGService

ADVISORY_DISCLAIMER = (
    "Advisory generated strictly from retrieved agricultural documents for decision support. "
    "Consult a qualified local agronomist (e.g., Punjab Agriculture Extension, Multan) before applying treatments."
)

SYSTEM_PROMPT = (
    "You are a careful agricultural research assistant specialized in cotton farming and whitefly "
    "management. Answer strictly from the provided context. Never fabricate pesticide dosages, "
    "chemical rates, or agricultural facts."
)


def _format_detection_block(detection: DetectionContext | None) -> str:
    if detection is None:
        return "No image detection context was provided."
    if detection.whitefly_detected and detection.whitefly_count > 0:
        conf_txt = (
            f" (max confidence {detection.max_confidence:.2f})"
            if detection.max_confidence is not None
            else ""
        )
        notes_txt = f" Additional note: {detection.notes}" if detection.notes else ""
        return (
            f"YOLOv8 detected {detection.whitefly_count} whitefly instance(s) in the uploaded image"
            f"{conf_txt}.{notes_txt} Note: YOLOv8 detects whiteflies only and does not diagnose "
            "plant diseases or viral infections."
        )
    return (
        "YOLOv8 inspected the uploaded image and detected 0 whiteflies above the confidence threshold. "
        "Do not assume whitefly infestation is confirmed in the image."
    )


def _build_user_prompt(
    question: str,
    location: str,
    chunks: list[dict],
    detection: DetectionContext | None,
) -> str:
    context_blocks = []
    for chunk in chunks:
        context_blocks.append(
            f"SOURCE {chunk['source_index']}\n"
            f"Document: {chunk['filename']}\n"
            f"Page: {chunk['page']}\n"
            f"Content:\n{chunk['text']}\n"
            f"----------------------------"
        )
    joined_context = "\n\n".join(context_blocks)
    detection_block = _format_detection_block(detection)

    return (
        f"Target Region: {location}\n"
        f"Image Detection Observation: {detection_block}\n\n"
        "Instructions:\n"
        "1. Answer using ONLY the retrieved CONTEXT below.\n"
        "2. Give accurate, clear, and practical guidance suitable for cotton farmers.\n"
        "3. NEVER invent agricultural facts, thresholds, or pesticide dosages/rates.\n"
        "4. Explicitly state when requested information is unavailable in the context.\n"
        "5. Cite supporting PDF filenames and page numbers for every claim.\n"
        "6. Note any regional differences if a retrieved guide originates outside Pakistan/Multan.\n\n"
        f"CONTEXT:\n{joined_context}\n\n"
        f"QUESTION:\n{question}\n\n"
        "ANSWER:"
    )


def _verify_cited_sources(answer: str, chunks: list[dict]) -> list[str]:
    """Return unique retrieved ``filename (p. X)`` references mentioned in ``answer``."""
    lowered = answer.lower()
    verified: list[str] = []
    seen: set[str] = set()
    for chunk in chunks:
        fname = chunk["filename"]
        label = f"{fname} (p. {chunk['page']})"
        if fname.lower() in lowered and label not in seen:
            seen.add(label)
            verified.append(label)
    return verified


class AdvisoryService:
    """Combines ChromaDB retrieval, optional YOLO context, and OpenRouter generation."""

    def __init__(self, rag_service: RAGService, llm_service: LLMService) -> None:
        self._rag_service = rag_service
        self._llm_service = llm_service

    def advise(self, request: AdvisoryRequest) -> AdvisoryResponse:
        """Retrieve relevant documents and generate a grounded agricultural response."""
        chunks, retrieval_ms = self._rag_service.retrieve(
            question=request.question,
            top_k=request.top_k,
        )

        warnings: list[str] = []
        if not chunks:
            warnings.append("No documents were retrieved from the knowledge base.")
            return AdvisoryResponse(
                question=request.question,
                location=request.location,
                answer=(
                    "Insufficient retrieved evidence in the local agricultural knowledge base "
                    "to answer this question reliably without speculation."
                ),
                citations=[],
                cited_sources_verified=[],
                detection_context_used=request.detection_context,
                model_used="none",
                retrieval_time_ms=retrieval_ms,
                generation_time_ms=0.0,
                warnings=warnings,
                disclaimer=ADVISORY_DISCLAIMER,
            )

        user_prompt = _build_user_prompt(
            question=request.question,
            location=request.location,
            chunks=chunks,
            detection=request.detection_context,
        )

        answer, model_used, generation_ms = self._llm_service.generate(
            system_prompt=SYSTEM_PROMPT,
            user_prompt=user_prompt,
        )

        citations = self._rag_service.to_citations(chunks)
        verified_sources = _verify_cited_sources(answer, chunks)
        if chunks and not verified_sources:
            warnings.append(
                "The LLM response did not explicitly mention retrieved PDF filenames; review the attached citations."
            )

        return AdvisoryResponse(
            question=request.question,
            location=request.location,
            answer=answer,
            citations=citations,
            cited_sources_verified=verified_sources,
            detection_context_used=request.detection_context,
            model_used=model_used,
            retrieval_time_ms=retrieval_ms,
            generation_time_ms=generation_ms,
            warnings=warnings,
            disclaimer=ADVISORY_DISCLAIMER,
        )

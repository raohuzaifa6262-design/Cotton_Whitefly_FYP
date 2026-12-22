"""FastAPI application entry point with lifespan-managed ML/RAG singletons."""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.app.api.endpoints import advisory, detection, health
from backend.app.core.config import Settings, get_settings
from backend.app.core.logging import configure_logging
from backend.app.services.advisory_service import AdvisoryService
from backend.app.services.llm_service import LLMService
from backend.app.services.rag_service import RAGService
from backend.app.services.yolo_service import YOLOService

logger = configure_logging()


def create_app(settings: Settings | None = None, load_models: bool = True) -> FastAPI:
    """Build and configure the FastAPI application."""
    cfg = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        yolo_service = YOLOService(
            model_path=cfg.YOLO_MODEL_PATH,
            default_conf=cfg.YOLO_CONF_THRESHOLD,
            default_iou=cfg.YOLO_IOU_THRESHOLD,
            img_size=cfg.YOLO_IMG_SIZE,
            output_dir=cfg.RESULTS_DETECTION_DIR,
        )
        rag_service = RAGService(
            chroma_db_path=cfg.CHROMA_DB_PATH,
            collection_name=cfg.CHROMA_COLLECTION_NAME,
            embedding_model_name=cfg.EMBEDDING_MODEL_NAME,
        )
        env_var_name, llm_api_key, llm_base_url, llm_primary_model, llm_fallbacks = cfg.resolve_llm_config()
        llm_service = LLMService(
            api_key=llm_api_key,
            base_url=llm_base_url,
            primary_model=llm_primary_model,
            fallback_models=llm_fallbacks,
            temperature=cfg.LLM_TEMPERATURE,
            max_tokens=cfg.LLM_MAX_TOKENS,
            timeout_seconds=cfg.LLM_TIMEOUT_SECONDS,
            max_retries=cfg.LLM_MAX_RETRIES,
            env_var_name=env_var_name,
        )

        if load_models:
            logger.info("Loading YOLO checkpoint from %s", cfg.YOLO_MODEL_PATH)
            try:
                yolo_service.load()
            except Exception as exc:
                logger.error("Failed to load YOLO model: %s", exc)

            logger.info("Loading RAG embeddings & ChromaDB from %s", cfg.CHROMA_DB_PATH)
            try:
                rag_service.load()
            except Exception as exc:
                logger.error("Failed to load RAG service: %s", exc)

            logger.info(
                "Services status (yolo_ready=%s, chromadb_ready=%s, docs=%d, llm_configured=%s)",
                yolo_service.is_ready,
                rag_service.chromadb_ready,
                rag_service.document_count,
                llm_service.is_configured,
            )

        app.state.yolo_service = yolo_service
        app.state.rag_service = rag_service
        app.state.llm_service = llm_service
        app.state.advisory_service = AdvisoryService(
            rag_service=rag_service,
            llm_service=llm_service,
        )
        yield

    app = FastAPI(
        title=cfg.APP_NAME,
        version=cfg.APP_VERSION,
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["http://localhost:8501", "http://127.0.0.1:8501"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(health.router)
    app.include_router(detection.router)
    app.include_router(advisory.router)
    return app


app = create_app()

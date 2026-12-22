"""Application settings loaded from environment variables and defaults."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[3]


class Settings(BaseSettings):
    """Central configuration for the FastAPI backend."""

    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    APP_NAME: str = "Cotton Whitefly Detection & Agricultural Advisory API"
    APP_VERSION: str = "0.1.0"
    API_HOST: str = "127.0.0.1"
    API_PORT: int = 8000
    TARGET_DISTRICT: str = "Multan, Punjab, Pakistan"

    # YOLOv8 detection settings
    YOLO_MODEL_PATH: Path = PROJECT_ROOT / "models" / "best.pt"
    YOLO_CONF_THRESHOLD: float = 0.25
    YOLO_IOU_THRESHOLD: float = 0.70
    YOLO_IMG_SIZE: int = 640
    MAX_UPLOAD_SIZE_MB: int = 10
    RESULTS_DETECTION_DIR: Path = PROJECT_ROOT / "results" / "detection"

    # RAG / ChromaDB settings
    CHROMA_DB_PATH: Path = PROJECT_ROOT / "rag" / "vector_db_restored"
    CHROMA_COLLECTION_NAME: str = "cotton_knowledge"
    EMBEDDING_MODEL_NAME: str = "sentence-transformers/all-MiniLM-L6-v2"
    RAG_DEFAULT_TOP_K: int = 5

    # LLM provider settings (Gemini primary, OpenRouter optional)
    LLM_PROVIDER: str = "gemini"
    GEMINI_API_KEY: str = ""
    GEMINI_BASE_URL: str = "https://generativelanguage.googleapis.com/v1beta/openai/"
    GEMINI_MODEL: str = "gemini-flash-lite-latest"
    GEMINI_FALLBACK_MODELS: str = "gemini-3-flash-preview,gemini-flash-latest"

    OPENROUTER_API_KEY: str = ""
    OPENROUTER_BASE_URL: str = "https://openrouter.ai/api/v1"
    OPENROUTER_MODEL: str = "openrouter/free"
    OPENROUTER_FALLBACK_MODELS: str = ""

    LLM_TEMPERATURE: float = 0.2
    LLM_MAX_TOKENS: int = 1500
    LLM_TIMEOUT_SECONDS: float = 45.0
    LLM_MAX_RETRIES: int = 2

    @staticmethod
    def _parse_csv(raw: str) -> list[str]:
        if not raw.strip():
            return []
        return [m.strip() for m in raw.split(",") if m.strip()]

    @property
    def fallback_models_list(self) -> list[str]:
        return self._parse_csv(self.OPENROUTER_FALLBACK_MODELS)

    @property
    def gemini_fallback_models_list(self) -> list[str]:
        return self._parse_csv(self.GEMINI_FALLBACK_MODELS)

    def resolve_llm_config(self) -> tuple[str, str, str, str, list[str]]:
        """Return ``(env_var_name, api_key, base_url, primary_model, fallbacks)``."""
        provider = self.LLM_PROVIDER.strip().lower()
        if provider == "openrouter" or (not self.GEMINI_API_KEY.strip() and self.OPENROUTER_API_KEY.strip()):
            return (
                "OPENROUTER_API_KEY",
                self.OPENROUTER_API_KEY,
                self.OPENROUTER_BASE_URL,
                self.OPENROUTER_MODEL,
                self.fallback_models_list,
            )
        return (
            "GEMINI_API_KEY",
            self.GEMINI_API_KEY,
            self.GEMINI_BASE_URL,
            self.GEMINI_MODEL,
            self.gemini_fallback_models_list,
        )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached Settings instance."""
    return Settings()

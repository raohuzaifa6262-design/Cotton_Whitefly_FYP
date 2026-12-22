"""Frontend configuration loaded from environment variables."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env", override=False)

DEFAULT_BACKEND_URL = "http://127.0.0.1:8000"


def get_backend_url() -> str:
    """Return configured FastAPI backend base URL without trailing slash."""
    raw = os.getenv("BACKEND_API_URL", DEFAULT_BACKEND_URL).strip()
    return (raw or DEFAULT_BACKEND_URL).rstrip("/")


HEALTH_TIMEOUT_SECONDS = 5.0
DETECT_TIMEOUT_SECONDS = 45.0
ADVISORY_TIMEOUT_SECONDS = 60.0

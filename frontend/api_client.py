"""HTTP client wrapper aligned with FastAPI backend schemas and endpoints."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import httpx

from frontend.config import (
    ADVISORY_TIMEOUT_SECONDS,
    DETECT_TIMEOUT_SECONDS,
    HEALTH_TIMEOUT_SECONDS,
)


@dataclass(frozen=True)
class APIResult:
    """Normalized response container for Streamlit views."""

    ok: bool
    status_code: int | None
    data: dict[str, Any] | None
    error_message: str | None
    is_llm_unavailable: bool = False


def _extract_error_detail(response: httpx.Response) -> str:
    try:
        payload = response.json()
        if isinstance(payload, dict) and "detail" in payload:
            return str(payload["detail"])
    except Exception:
        pass
    text = response.text.strip()
    return text[:300] if text else f"HTTP {response.status_code}"


def fetch_health(base_url: str) -> APIResult:
    """Call ``GET /health`` on the FastAPI backend."""
    url = f"{base_url.rstrip('/')}/health"
    try:
        resp = httpx.get(url, timeout=HEALTH_TIMEOUT_SECONDS)
        if resp.status_code == 200:
            return APIResult(ok=True, status_code=200, data=resp.json(), error_message=None)
        return APIResult(
            ok=False,
            status_code=resp.status_code,
            data=None,
            error_message=_extract_error_detail(resp),
        )
    except httpx.ConnectError:
        return APIResult(
            ok=False,
            status_code=None,
            data=None,
            error_message=f"Cannot connect to backend at {base_url}. Ensure the FastAPI server is running.",
        )
    except httpx.TimeoutException:
        return APIResult(
            ok=False,
            status_code=None,
            data=None,
            error_message=f"Health check timed out after {HEALTH_TIMEOUT_SECONDS:.0f}s.",
        )
    except httpx.HTTPError as exc:
        return APIResult(ok=False, status_code=None, data=None, error_message=str(exc))


def predict_whitefly(
    base_url: str,
    image_bytes: bytes,
    filename: str,
    content_type: str = "image/jpeg",
    conf: float = 0.25,
    iou: float = 0.70,
    save_annotated: bool = True,
    include_base64: bool = True,
) -> APIResult:
    """Call ``POST /api/v1/detection/predict`` with an uploaded image."""
    url = f"{base_url.rstrip('/')}/api/v1/detection/predict"
    params = {
        "conf": conf,
        "iou": iou,
        "save_annotated": str(save_annotated).lower(),
        "include_base64": str(include_base64).lower(),
    }
    files = {"file": (filename, image_bytes, content_type or "application/octet-stream")}
    try:
        resp = httpx.post(url, params=params, files=files, timeout=DETECT_TIMEOUT_SECONDS)
        if resp.status_code == 200:
            return APIResult(ok=True, status_code=200, data=resp.json(), error_message=None)
        return APIResult(
            ok=False,
            status_code=resp.status_code,
            data=None,
            error_message=_extract_error_detail(resp),
        )
    except httpx.ConnectError:
        return APIResult(
            ok=False,
            status_code=None,
            data=None,
            error_message=f"Cannot reach detection service at {base_url}. Start the FastAPI backend first.",
        )
    except httpx.TimeoutException:
        return APIResult(
            ok=False,
            status_code=None,
            data=None,
            error_message="Detection request timed out while running CPU inference.",
        )
    except httpx.HTTPError as exc:
        return APIResult(ok=False, status_code=None, data=None, error_message=str(exc))


def request_advisory(
    base_url: str,
    question: str,
    top_k: int = 5,
    location: str = "Multan, Punjab, Pakistan",
    detection_context: dict[str, Any] | None = None,
) -> APIResult:
    """Call ``POST /api/v1/advisory`` with question and optional detection context."""
    url = f"{base_url.rstrip('/')}/api/v1/advisory"
    payload: dict[str, Any] = {
        "question": question,
        "top_k": top_k,
        "location": location,
    }
    if detection_context is not None:
        payload["detection_context"] = detection_context

    try:
        resp = httpx.post(url, json=payload, timeout=ADVISORY_TIMEOUT_SECONDS)
        if resp.status_code == 200:
            return APIResult(ok=True, status_code=200, data=resp.json(), error_message=None)
        detail = _extract_error_detail(resp)
        llm_down = resp.status_code in (502, 503) and (
            "gemini" in detail.lower()
            or "openrouter" in detail.lower()
            or "api_key" in detail.lower()
            or "llm" in detail.lower()
            or "rate" in detail.lower()
            or "quota" in detail.lower()
        )
        return APIResult(
            ok=False,
            status_code=resp.status_code,
            data=None,
            error_message=detail,
            is_llm_unavailable=llm_down or resp.status_code == 502,
        )
    except httpx.ConnectError:
        return APIResult(
            ok=False,
            status_code=None,
            data=None,
            error_message=f"Cannot connect to advisory API at {base_url}. Start the FastAPI backend first.",
        )
    except httpx.TimeoutException:
        return APIResult(
            ok=False,
            status_code=None,
            data=None,
            error_message="Advisory request timed out waiting for retrieval/LLM response.",
        )
    except httpx.HTTPError as exc:
        return APIResult(ok=False, status_code=None, data=None, error_message=str(exc))

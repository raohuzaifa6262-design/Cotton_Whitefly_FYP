"""OpenAI-compatible LLM client supporting Google Gemini and OpenRouter."""

from __future__ import annotations

import logging
import time

from openai import APIConnectionError, APIStatusError, APITimeoutError, OpenAI, RateLimitError

logger = logging.getLogger("cotton_whitefly_api.llm")


class LLMConfigurationError(RuntimeError):
    """Raised when the configured LLM API key is missing or still a placeholder."""


class LLMGenerationError(RuntimeError):
    """Raised when the LLM fails to return a valid non-empty completion."""


class LLMService:
    """Wrapper around OpenAI-compatible chat completions with retry and fallback."""

    def __init__(
        self,
        api_key: str,
        base_url: str,
        primary_model: str,
        fallback_models: list[str] | None = None,
        temperature: float = 0.2,
        max_tokens: int = 1500,
        timeout_seconds: float = 45.0,
        max_retries: int = 2,
        env_var_name: str = "GEMINI_API_KEY",
    ) -> None:
        self._api_key = api_key.strip()
        self._base_url = base_url.strip()
        self._primary_model = primary_model.strip()
        self._fallback_models = fallback_models or []
        self._temperature = temperature
        self._max_tokens = max_tokens
        self._timeout_seconds = timeout_seconds
        self._max_retries = max_retries
        self._env_var_name = env_var_name
        self._client: OpenAI | None = None

        if self.is_configured:
            self._client = OpenAI(
                base_url=self._base_url,
                api_key=self._api_key,
                timeout=self._timeout_seconds,
            )

    @property
    def is_configured(self) -> bool:
        lowered = self._api_key.lower()
        placeholders = (
            "your_gemini_api_key",
            "your_openrouter_api_key",
            "your_openai_api_key",
            "replace_with",
            "changeme",
        )
        return bool(self._api_key) and not any(p in lowered for p in placeholders)

    def generate(self, system_prompt: str, user_prompt: str) -> tuple[str, str, float]:
        """Generate completion text, returning ``(content, model_used, latency_ms)``."""
        if not self.is_configured or self._client is None:
            raise LLMConfigurationError(
                f"{self._env_var_name} is not configured. Set it in .env before calling /api/v1/advisory."
            )

        candidate_models = [self._primary_model, *[m for m in self._fallback_models if m != self._primary_model]]
        last_error: Exception | None = None

        t0 = time.perf_counter()
        for model_name in candidate_models:
            for attempt in range(self._max_retries + 1):
                try:
                    response = self._client.chat.completions.create(
                        model=model_name,
                        messages=[
                            {"role": "system", "content": system_prompt},
                            {"role": "user", "content": user_prompt},
                        ],
                        temperature=self._temperature,
                        max_tokens=self._max_tokens,
                    )
                    choice = response.choices[0]
                    content = (choice.message.content or "").strip()
                    if not content:
                        finish_reason = getattr(choice, "finish_reason", "unknown")
                        raise LLMGenerationError(
                            f"Model '{model_name}' returned empty content (finish_reason={finish_reason})."
                        )
                    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                    resolved_model = getattr(response, "model", None) or model_name
                    return content, str(resolved_model), elapsed_ms
                except (RateLimitError, APITimeoutError, APIConnectionError, APIStatusError, LLMGenerationError) as exc:
                    last_error = exc
                    logger.warning(
                        "LLM attempt %d/%d failed for model=%s (%s)",
                        attempt + 1,
                        self._max_retries + 1,
                        model_name,
                        type(exc).__name__,
                    )
                    if attempt < self._max_retries:
                        time.sleep(min(2.0 * (attempt + 1), 5.0))

        raise LLMGenerationError(
            f"All LLM attempts failed ({type(last_error).__name__ if last_error else 'UnknownError'}): {last_error}"
        )

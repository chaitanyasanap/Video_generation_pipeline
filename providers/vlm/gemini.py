"""Gemini implementation of the pipeline's VLM provider.

Features:
- Settings come from config/settings.yaml (GEMINI_MODEL in .env overrides the model).
- Automatic retries with backoff for rate limits (429) and server errors (5xx),
  honouring the retry delay suggested by the API (important on the free tier).
- Minimum spacing between requests to stay under free-tier RPM limits.
- JSON mode for every call type, with truncation detection and a retry
  using a larger output budget.
"""

from __future__ import annotations

import logging
import mimetypes
import os
import re
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from dotenv import load_dotenv
from google import genai
from google.genai import errors, types

from core.config import PROJECT_ROOT, vlm_settings
from utils.json_utils import parse_model_json

logger = logging.getLogger(__name__)

_RETRYABLE_STATUS = {408, 429, 500, 502, 503, 504}
_last_request_time = 0.0
_request_lock = threading.Lock()


class QuotaExhaustedError(RuntimeError):
    """Raised when a daily/project quota is exhausted (retrying will not help)."""


class TruncatedResponseError(RuntimeError):
    """Raised when the model keeps hitting the output token limit."""


@dataclass
class GenerationResult:
    text: str
    finish_reason: str
    truncated: bool
    usage: dict[str, Any]


class GeminiProvider:
    """Gemini implementation of our interchangeable VLM provider."""

    def __init__(
        self,
        model: str | None = None,
        temperature: float | None = None,
        max_output_tokens: int | None = None,
        thinking_level: str | None = None,
    ):
        load_dotenv(PROJECT_ROOT / ".env")
        settings = vlm_settings()

        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise ValueError(
                "GEMINI_API_KEY not found. Add it to the .env file "
                "in the project root (see .env.example)."
            )

        timeout_ms = int(settings.get("request_timeout_seconds", 600) * 1000)

        self.client = genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(timeout=timeout_ms),
        )

        self.model = model or settings.get("model", "gemini-3.5-flash-lite")
        self.temperature = (
            temperature if temperature is not None
            else settings.get("temperature", 0.1)
        )
        self.max_output_tokens = (
            max_output_tokens or settings.get("max_output_tokens", 16384)
        )
        self.max_output_tokens_ceiling = settings.get(
            "max_output_tokens_ceiling", 65536
        )
        self.thinking_level = (
            thinking_level if thinking_level is not None
            else settings.get("thinking_level")
        )
        self.max_retries = settings.get("max_retries", 6)
        self.retry_base_delay = settings.get("retry_base_delay_seconds", 5)
        self.retry_max_delay = settings.get("retry_max_delay_seconds", 90)
        self.min_interval = settings.get("min_seconds_between_requests", 0)

    # ------------------------------------------------------------------
    # Core request
    # ------------------------------------------------------------------

    def generate(
        self,
        prompt: str,
        image_paths: Sequence[str | Path] | None = None,
        response_mime_type: str | None = None,
        max_output_tokens: int | None = None,
        temperature: float | None = None,
        thinking_level: str | None = None,
    ) -> GenerationResult:
        """Send a prompt (optionally with images) and return the result."""

        contents: list[Any] = [prompt]

        for image_path in image_paths or []:
            path = Path(image_path)
            contents.append(f"Image reference: {path.stem}")
            contents.append(self._image_part(path))

        config_kwargs: dict[str, Any] = {
            "temperature": (
                temperature if temperature is not None else self.temperature
            ),
            "max_output_tokens": max_output_tokens or self.max_output_tokens,
        }

        if response_mime_type:
            config_kwargs["response_mime_type"] = response_mime_type

        level = thinking_level or self.thinking_level
        if level:
            config_kwargs["thinking_config"] = types.ThinkingConfig(
                thinking_level=str(level).upper()
            )

        config = types.GenerateContentConfig(**config_kwargs)
        response = self._call_with_retries(contents, config)

        finish_reason = ""
        if response.candidates:
            finish_reason = str(response.candidates[0].finish_reason or "")

        usage = {}
        if response.usage_metadata:
            usage = {
                "prompt_tokens": response.usage_metadata.prompt_token_count,
                "output_tokens": response.usage_metadata.candidates_token_count,
                "thinking_tokens": response.usage_metadata.thoughts_token_count,
                "total_tokens": response.usage_metadata.total_token_count,
            }

        truncated = "MAX_TOKENS" in finish_reason.upper()

        logger.info(
            "Gemini finish=%s truncated=%s usage=%s",
            finish_reason, truncated, usage,
        )

        if not response.text and not truncated:
            feedback = getattr(response, "prompt_feedback", None)
            raise RuntimeError(
                f"Gemini returned no text (finish reason: {finish_reason}, "
                f"prompt feedback: {feedback})."
            )

        return GenerationResult(
            text=response.text or "",
            finish_reason=finish_reason,
            truncated=truncated,
            usage=usage,
        )

    def generate_json(
        self,
        prompt: str,
        image_paths: Sequence[str | Path] | None = None,
        max_output_tokens: int | None = None,
        raw_output_path: str | Path | None = None,
        thinking_level: str | None = None,
    ) -> Any:
        """Request JSON output and parse it.

        If the response is truncated or unparseable, retry with a doubled
        output budget (up to the configured ceiling).
        """

        budget = max_output_tokens or self.max_output_tokens
        last_error: Exception | None = None

        while True:
            result = self.generate(
                prompt,
                image_paths=image_paths,
                response_mime_type="application/json",
                max_output_tokens=budget,
                thinking_level=thinking_level,
            )

            if raw_output_path:
                Path(raw_output_path).write_text(result.text, encoding="utf-8")

            if not result.truncated:
                try:
                    return parse_model_json(result.text)
                except ValueError as error:
                    last_error = error
                    logger.warning("Could not parse JSON: %s", error)
            else:
                last_error = TruncatedResponseError(
                    f"Response truncated at {budget} output tokens."
                )
                logger.warning("%s", last_error)

            if budget >= self.max_output_tokens_ceiling:
                break

            budget = min(budget * 2, self.max_output_tokens_ceiling)
            logger.warning("Retrying with max_output_tokens=%s", budget)

        raise TruncatedResponseError(
            f"Gemini did not return complete valid JSON: {last_error}. "
            f"Inspect {raw_output_path or 'the raw response'}."
        )

    # ------------------------------------------------------------------
    # Backwards-compatible convenience methods
    # ------------------------------------------------------------------

    def generate_text(
        self,
        prompt: str,
        response_mime_type: str | None = None,
    ) -> str:
        return self.generate(prompt, response_mime_type=response_mime_type).text

    def generate_with_image(
        self,
        prompt: str,
        image_path: str,
        response_mime_type: str | None = None,
    ) -> str:
        return self.generate(
            prompt,
            image_paths=[image_path],
            response_mime_type=response_mime_type,
        ).text

    def generate_with_multiple_images(
        self,
        prompt: str,
        image_paths: list[str],
        response_mime_type: str | None = None,
    ) -> str:
        return self.generate(
            prompt,
            image_paths=image_paths,
            response_mime_type=response_mime_type,
        ).text

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    @staticmethod
    def _image_part(path: Path) -> types.Part:
        if not path.exists():
            raise FileNotFoundError(f"Image not found: {path}")

        mime_type, _ = mimetypes.guess_type(str(path))
        if not mime_type or not mime_type.startswith("image/"):
            raise ValueError(f"Unsupported image format: {path}")

        return types.Part.from_bytes(data=path.read_bytes(), mime_type=mime_type)

    def _respect_min_interval(self) -> None:
        global _last_request_time

        with _request_lock:
            wait = self.min_interval - (time.monotonic() - _last_request_time)
            if wait > 0:
                time.sleep(wait)
            _last_request_time = time.monotonic()

    def _call_with_retries(self, contents, config):
        attempt = 0

        while True:
            self._respect_min_interval()

            try:
                return self.client.models.generate_content(
                    model=self.model,
                    contents=contents,
                    config=config,
                )
            except errors.APIError as error:
                status = getattr(error, "code", None)
                message = str(error)

                if status == 429 and _is_daily_quota(message):
                    raise QuotaExhaustedError(
                        "Gemini daily quota exhausted for this API key/model. "
                        "Wait for the quota to reset, or use a paid key. "
                        f"Details: {message[:500]}"
                    ) from error

                if status not in _RETRYABLE_STATUS or attempt >= self.max_retries:
                    raise

                delay = _suggested_delay(message) or min(
                    self.retry_base_delay * (2 ** attempt),
                    self.retry_max_delay,
                )
                attempt += 1
                logger.warning(
                    "Gemini API error %s (attempt %s/%s). Retrying in %.0fs.",
                    status, attempt, self.max_retries, delay,
                )
                time.sleep(delay)
            except (TimeoutError, ConnectionError, OSError) as error:
                if attempt >= self.max_retries:
                    raise
                delay = min(
                    self.retry_base_delay * (2 ** attempt), self.retry_max_delay
                )
                attempt += 1
                logger.warning(
                    "Network error %r (attempt %s/%s). Retrying in %.0fs.",
                    error, attempt, self.max_retries, delay,
                )
                time.sleep(delay)


def _suggested_delay(message: str) -> float | None:
    match = re.search(r"retryDelay['\"]?\s*:\s*['\"]?(\d+(?:\.\d+)?)s", message)
    if not match:
        match = re.search(r"retry in (\d+(?:\.\d+)?)\s*s", message, re.IGNORECASE)
    if match:
        return float(match.group(1)) + 1
    return None


def _is_daily_quota(message: str) -> bool:
    lowered = message.lower()
    return "perday" in lowered or "per_day" in lowered or "per day" in lowered

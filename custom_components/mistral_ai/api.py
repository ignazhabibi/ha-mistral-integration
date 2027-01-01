"""Async client for the Mistral AI API."""

from __future__ import annotations

import base64
import json
import logging
import time
from asyncio import sleep
from collections.abc import AsyncGenerator, AsyncIterator
from dataclasses import dataclass
from typing import Any, cast

import aiohttp
from homeassistant.core import HomeAssistant
from homeassistant.exceptions import (
    ConfigEntryAuthFailed,
    ConfigEntryNotReady,
    HomeAssistantError,
)
from homeassistant.helpers.aiohttp_client import async_get_clientsession

from .const import (
    CHAT_PATH,
    DEFAULT_BASE_URL,
    DEFAULT_TIMEOUT,
    MODELS_CACHE_TTL,
    MODELS_PATH,
    SPEECH_PATH,
    TRANSCRIPTIONS_PATH,
    VOICES_PATH,
)

_LOGGER = logging.getLogger(__name__)

_AUTH_STATUSES = (401, 403)
_RUNTIME_ATTEMPTS = 3
_RETRY_BASE_DELAY = 0.5


class MistralError(HomeAssistantError):
    """Base error for Mistral API failures."""


class MistralAuthError(ConfigEntryAuthFailed):
    """Raised when the Mistral API rejects the API key (HTTP 401/403)."""


class MistralRateLimitError(MistralError):
    """Raised when the Mistral API rate limit is exceeded (HTTP 429)."""

    def __init__(self, retry_after: float | None) -> None:
        """Initialize with the server's Retry-After hint in seconds."""
        super().__init__("Mistral API rate limit exceeded")
        self.retry_after = retry_after


class MistralConnectionError(MistralError):
    """Raised for HTTP 5xx responses, timeouts and network failures."""


@dataclass
class _ModelsCache:
    """Cached GET /v1/models response."""

    models: list[dict[str, Any]]
    fetched_at: float


def _parse_retry_after(value: str | None) -> float | None:
    """Parse a Retry-After header value into seconds, if possible."""
    if value is None:
        return None
    try:
        return float(value)
    except ValueError:
        return None


async def _iter_sse(resp: aiohttp.ClientResponse) -> AsyncIterator[dict[str, Any]]:
    """Yield parsed data dicts from a server-sent event stream."""
    async for raw_line in resp.content:
        line = raw_line.decode("utf-8").strip()
        if not line.startswith("data:"):
            continue
        data = line.removeprefix("data:").strip()
        if data == "[DONE]":
            return
        yield cast(dict[str, Any], json.loads(data))


class MistralClient:
    """Async client for the Mistral AI API.

    Uses Home Assistant's shared aiohttp session. The API key is held only
    in memory and never logged. Responses are parsed as plain dicts so new
    API fields work without a client update.
    """

    def __init__(
        self, hass: HomeAssistant, api_key: str, base_url: str = DEFAULT_BASE_URL
    ) -> None:
        """Initialize the client with an API key and optional base URL."""
        self._session = async_get_clientsession(hass)
        self._api_key = api_key
        self._base_url = base_url.rstrip("/")
        self._timeout = aiohttp.ClientTimeout(total=DEFAULT_TIMEOUT)
        self._models_cache: _ModelsCache | None = None

    async def _handle_response(
        self, resp: aiohttp.ClientResponse, *, setup: bool
    ) -> dict[str, Any]:
        """Translate an HTTP response into data or a typed exception."""
        if resp.status in _AUTH_STATUSES:
            raise MistralAuthError(
                f"Mistral API rejected the API key (HTTP {resp.status})"
            )
        if resp.status == 429:
            retry_after = _parse_retry_after(resp.headers.get("Retry-After"))
            if setup:
                raise ConfigEntryNotReady("Mistral API rate limit exceeded")
            raise MistralRateLimitError(retry_after)
        if resp.status >= 500:
            message = f"Mistral API server error (HTTP {resp.status})"
            if setup:
                raise ConfigEntryNotReady(message)
            raise MistralConnectionError(message)
        if resp.status >= 400:
            message = f"Mistral API request failed (HTTP {resp.status})"
            if setup:
                raise ConfigEntryNotReady(message)
            raise MistralError(message)
        return cast(dict[str, Any], await resp.json())

    async def _request(
        self, method: str, path: str, *, setup: bool = False, **kwargs: Any
    ) -> dict[str, Any]:
        """Perform a JSON request with the error taxonomy from PLAN.md 5.5.

        Auth errors (401/403) always raise MistralAuthError, which triggers
        Home Assistant's reauth flow. Rate limits are not retried here; the
        caller respects Retry-After. Server and connection errors are
        retried with exponential backoff at runtime, but never during setup.
        """
        url = f"{self._base_url}{path}"
        headers = {"Authorization": f"Bearer {self._api_key}"}
        attempts = 1 if setup else _RUNTIME_ATTEMPTS
        for attempt in range(attempts):
            try:
                async with self._session.request(
                    method, url, headers=headers, timeout=self._timeout, **kwargs
                ) as resp:
                    return await self._handle_response(resp, setup=setup)
            except MistralAuthError, MistralRateLimitError, ConfigEntryNotReady:
                raise
            except MistralConnectionError:
                if attempt == attempts - 1:
                    raise
            except (aiohttp.ClientError, TimeoutError) as err:
                if setup:
                    raise ConfigEntryNotReady(
                        f"Error connecting to the Mistral API: {err}"
                    ) from err
                if attempt == attempts - 1:
                    raise MistralConnectionError(
                        f"Error connecting to the Mistral API: {err}"
                    ) from err
            _LOGGER.debug(
                "Mistral API request failed, retrying (attempt %d/%d)",
                attempt + 2,
                attempts,
            )
            await sleep(_RETRY_BASE_DELAY * 2**attempt)
        raise MistralError("Mistral API request failed")  # pragma: no cover

    async def async_get_models(
        self, *, force_refresh: bool = False, setup: bool = False
    ) -> list[dict[str, Any]]:
        """Return the model list, served from the TTL cache when fresh."""
        if not force_refresh and self._models_cache is not None:
            age = time.monotonic() - self._models_cache.fetched_at
            if age < MODELS_CACHE_TTL:
                return self._models_cache.models
        data = await self._request("GET", MODELS_PATH, setup=setup)
        raw_models = data.get("data")
        if not isinstance(raw_models, list):
            raise MistralError("Unexpected /v1/models response structure")
        models = cast(list[dict[str, Any]], raw_models)
        self._models_cache = _ModelsCache(models=models, fetched_at=time.monotonic())
        return models

    def get_cached_models(self) -> list[dict[str, Any]] | None:
        """Return the cached model list without contacting the API."""
        if self._models_cache is None:
            return None
        return self._models_cache.models

    async def async_validate_api_key(self) -> None:
        """Validate the API key by fetching the model list in setup context.

        Raises:
            MistralAuthError: If the API key is rejected.
            ConfigEntryNotReady: If the API is unreachable or rate limiting.
        """
        await self._request("GET", MODELS_PATH, setup=True)

    async def async_chat_completions(
        self, payload: dict[str, Any], *, setup: bool = False
    ) -> dict[str, Any]:
        """Create a non-streaming chat completion."""
        return await self._request("POST", CHAT_PATH, json=payload, setup=setup)

    async def async_stream_chat_completions(
        self, payload: dict[str, Any]
    ) -> AsyncGenerator[dict[str, Any]]:
        """Stream chat completion chunks as parsed SSE data dicts.

        The HTTP connection is closed when the consumer stops iterating or
        the task is cancelled, because the response is held in an async
        context manager inside this async generator.

        Raises:
            MistralAuthError: If the API key is rejected.
            MistralError: For other HTTP errors.
        """
        stream_payload = {**payload, "stream": True}
        url = f"{self._base_url}{CHAT_PATH}"
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Accept": "text/event-stream",
        }
        async with self._session.post(
            url, json=stream_payload, headers=headers, timeout=self._timeout
        ) as resp:
            if resp.status in _AUTH_STATUSES:
                raise MistralAuthError(
                    f"Mistral API rejected the API key (HTTP {resp.status})"
                )
            if resp.status >= 400:
                raise MistralError(f"Mistral API request failed (HTTP {resp.status})")
            async for chunk in _iter_sse(resp):
                yield chunk

    async def async_transcribe(
        self,
        audio: bytes,
        filename: str,
        model: str,
        *,
        language: str | None = None,
        diarize: bool = False,
        setup: bool = False,
    ) -> dict[str, Any]:
        """Transcribe audio bytes via multipart upload."""
        form = aiohttp.FormData()
        form.add_field("model", model)
        form.add_field(
            "file",
            audio,
            filename=filename,
            content_type="application/octet-stream",
        )
        if language is not None:
            form.add_field("language", language)
        if diarize:
            form.add_field("diarize", "true")
        return await self._request("POST", TRANSCRIPTIONS_PATH, data=form, setup=setup)

    async def async_speech(
        self,
        *,
        model: str,
        input_text: str,
        voice_id: str,
        response_format: str = "mp3",
        language: str | None = None,
        setup: bool = False,
    ) -> bytes:
        """Generate speech audio and return the raw audio bytes.

        Raises:
            MistralError: If the response contains no audio data.
        """
        payload: dict[str, Any] = {
            "model": model,
            "input": input_text,
            "voice_id": voice_id,
            "response_format": response_format,
        }
        if language is not None:
            payload["language"] = language
        data = await self._request("POST", SPEECH_PATH, json=payload, setup=setup)
        audio_data = data.get("audio_data")
        if not isinstance(audio_data, str):
            raise MistralError("Unexpected /v1/audio/speech response structure")
        return base64.b64decode(audio_data)

    async def async_get_voices(
        self, *, cursor: str | None = None, setup: bool = False
    ) -> dict[str, Any]:
        """Return one page of the cursor-paginated voices list."""
        params = {"cursor": cursor} if cursor is not None else None
        return await self._request("GET", VOICES_PATH, params=params, setup=setup)

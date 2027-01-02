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
    CHAT_TIMEOUT,
    CONNECT_TIMEOUT,
    CONVERSATIONS_PATH,
    DEFAULT_BASE_URL,
    DEFAULT_TIMEOUT,
    MODELS_CACHE_TTL,
    MODELS_PATH,
    SPEECH_PATH,
    STREAM_CONNECT_TIMEOUT,
    STREAM_SOCK_READ_TIMEOUT,
    TRANSCRIPTIONS_PATH,
    VOICES_PATH,
)

_LOGGER = logging.getLogger(__name__)

_AUTH_STATUSES = (401, 403)
_RUNTIME_ATTEMPTS = 3
_RETRY_BASE_DELAY = 0.5
# Bound for following the voices cursor so a misbehaving endpoint cannot
# loop forever; accounts rarely have more than a few hundred voices.
_MAX_VOICE_PAGES = 10
# Content types for the transcription upload, by file extension.
_AUDIO_CONTENT_TYPES = {
    "wav": "audio/wav",
    "mp3": "audio/mpeg",
    "flac": "audio/flac",
    "ogg": "audio/ogg",
    "webm": "audio/webm",
}


def _audio_content_type(filename: str) -> str:
    """Return the upload content type for an audio filename by extension."""
    extension = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    return _AUDIO_CONTENT_TYPES.get(extension, "application/octet-stream")


class MistralError(HomeAssistantError):
    """Base error for Mistral API failures."""


class MistralAuthError(ConfigEntryAuthFailed):
    """Raised when the Mistral API rejects the API key (HTTP 401/403).

    During setup Home Assistant starts the reauth flow automatically.
    Runtime callers (entities, services) must catch this error and start
    reauth themselves via `entry.async_start_reauth(hass)`.
    """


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
    """Parse a Retry-After delta-seconds value; HTTP-dates yield None."""
    if value is None:
        return None
    try:
        seconds = float(value)
    except ValueError:
        return None
    return seconds if seconds >= 0 else None


async def _iter_sse(resp: aiohttp.ClientResponse) -> AsyncIterator[dict[str, Any]]:
    """Yield parsed data dicts from a server-sent event stream.

    Raises:
        MistralError: For malformed or non-object SSE data frames. Frame
            content is never logged or included in the message.
    """
    async for raw_line in resp.content:
        line = raw_line.decode("utf-8", errors="replace").strip()
        if not line.startswith("data:"):
            continue
        data = line.removeprefix("data:").strip()
        if not data:
            continue
        if data == "[DONE]":
            return
        try:
            parsed = json.loads(data)
        except json.JSONDecodeError as err:
            raise MistralError("Malformed SSE data frame from the Mistral API") from err
        if not isinstance(parsed, dict):
            raise MistralError("Unexpected SSE data frame from the Mistral API")
        yield parsed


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

    async def _error_detail(self, resp: aiohttp.ClientResponse) -> str | None:
        """Extract a short error description from an error response body.

        Mistral error bodies carry a ``message`` field naming the rejected
        parameter, which makes client errors (for example an invalid model
        or language) diagnosable. The text contains no credentials; the API
        key is scrubbed defensively and the text is truncated.
        """
        try:
            raw = await resp.json()
        except ValueError, aiohttp.ClientError:
            return None
        if not isinstance(raw, dict):
            return None
        data = cast(dict[str, Any], raw)
        message = data.get("message")
        if not isinstance(message, str) or not message:
            return None
        if self._api_key and self._api_key in message:
            message = message.replace(self._api_key, "***")
        return message[:300]

    async def _raise_for_status(
        self, resp: aiohttp.ClientResponse, *, setup: bool
    ) -> None:
        """Raise the typed exception for an error status, else return."""
        if resp.status in _AUTH_STATUSES:
            raise MistralAuthError(
                f"Mistral API rejected the API key (HTTP {resp.status})"
            )
        if resp.status == 429:
            retry_after = _parse_retry_after(resp.headers.get("Retry-After"))
            hint = f", retry after {retry_after:g}s" if retry_after is not None else ""
            if setup:
                raise ConfigEntryNotReady(f"Mistral API rate limit exceeded{hint}")
            raise MistralRateLimitError(retry_after)
        if resp.status >= 500:
            message = f"Mistral API server error (HTTP {resp.status})"
            if setup:
                raise ConfigEntryNotReady(message)
            raise MistralConnectionError(message)
        if resp.status >= 400:
            detail = await self._error_detail(resp)
            message = f"Mistral API request failed (HTTP {resp.status})"
            if detail:
                message = f"{message}: {detail}"
            if setup:
                raise ConfigEntryNotReady(message)
            raise MistralError(message)

    async def _handle_response(
        self, resp: aiohttp.ClientResponse, *, setup: bool
    ) -> dict[str, Any]:
        """Translate an HTTP response into data or a typed exception."""
        await self._raise_for_status(resp, setup=setup)
        try:
            return cast(dict[str, Any], await resp.json())
        except (json.JSONDecodeError, aiohttp.ContentTypeError) as err:
            raise MistralError(
                f"Unexpected Mistral API response (HTTP {resp.status})"
            ) from err

    async def _request(
        self,
        method: str,
        path: str,
        *,
        setup: bool = False,
        timeout: aiohttp.ClientTimeout | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Perform a JSON request and translate failures into typed errors.

        Auth errors (401/403) always raise MistralAuthError, which triggers
        Home Assistant's reauth flow. Rate limits are not retried here; the
        caller respects Retry-After. Server and connection errors are
        retried with exponential backoff at runtime, but never during setup.
        A POST that timed out after connecting is not retried: the API may
        still be processing it, and a repetition would be billed again. Other
        retried POSTs can still duplicate a request whose response was lost.
        """
        url = f"{self._base_url}{path}"
        headers = {"Authorization": f"Bearer {self._api_key}"}
        attempts = 1 if setup else _RUNTIME_ATTEMPTS
        for attempt in range(attempts):
            try:
                async with self._session.request(
                    method,
                    url,
                    headers=headers,
                    timeout=timeout or self._timeout,
                    **kwargs,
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
                in_progress = (
                    method == "POST"
                    and isinstance(err, TimeoutError)
                    and not isinstance(err, aiohttp.ConnectionTimeoutError)
                )
                if in_progress:
                    raise MistralConnectionError(
                        "The Mistral API did not answer in time"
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
                return list(self._models_cache.models)
        data = await self._request("GET", MODELS_PATH, setup=setup)
        raw_models = data.get("data")
        if not isinstance(raw_models, list):
            raise MistralError("Unexpected /v1/models response structure")
        models = cast(list[dict[str, Any]], raw_models)
        self._models_cache = _ModelsCache(models=models, fetched_at=time.monotonic())
        return list(models)

    def get_cached_models(self) -> list[dict[str, Any]] | None:
        """Return a copy of the cached model list without contacting the API."""
        if self._models_cache is None:
            return None
        return list(self._models_cache.models)

    async def async_validate_api_key(self) -> None:
        """Validate the API key and fill the models cache (setup context).

        Raises:
            MistralAuthError: If the API key is rejected.
            ConfigEntryNotReady: If the API is unreachable or rate limiting.
        """
        await self.async_get_models(setup=True)

    async def async_chat_completions(
        self, payload: dict[str, Any], *, setup: bool = False
    ) -> dict[str, Any]:
        """Create a non-streaming chat completion."""
        return await self._request(
            "POST",
            CHAT_PATH,
            json=payload,
            setup=setup,
            timeout=aiohttp.ClientTimeout(total=CHAT_TIMEOUT, connect=CONNECT_TIMEOUT),
        )

    async def async_start_conversation(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Start a conversation, which can use Mistral's built-in tools."""
        return await self._request("POST", CONVERSATIONS_PATH, json=payload)

    async def async_stream_chat_completions(
        self, payload: dict[str, Any]
    ) -> AsyncGenerator[dict[str, Any]]:
        """Stream chat completion chunks as parsed SSE data dicts.

        Uses a streaming-specific timeout without a total limit, so long
        LLM streams are bounded per socket read instead of in total. Status
        errors are mapped like in _request (without retries); transport
        errors before the first chunk and mid-stream surface as
        MistralConnectionError. The HTTP connection is closed when the
        consumer stops iterating or the task is cancelled, because the
        response is held in an async context manager inside this async
        generator. Task cancellation propagates as CancelledError and is
        never wrapped.

        Raises:
            MistralAuthError: If the API key is rejected.
            MistralRateLimitError: On HTTP 429, with the Retry-After hint.
            MistralConnectionError: For HTTP 5xx and transport failures.
            MistralError: For other HTTP errors and malformed SSE data.
        """
        stream_payload = {**payload, "stream": True}
        url = f"{self._base_url}{CHAT_PATH}"
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Accept": "text/event-stream",
        }
        timeout = aiohttp.ClientTimeout(
            total=None,
            connect=STREAM_CONNECT_TIMEOUT,
            sock_read=STREAM_SOCK_READ_TIMEOUT,
        )
        try:
            async with self._session.post(
                url, json=stream_payload, headers=headers, timeout=timeout
            ) as resp:
                await self._raise_for_status(resp, setup=False)
                async for chunk in _iter_sse(resp):
                    yield chunk
        except HomeAssistantError:
            raise
        except (aiohttp.ClientError, TimeoutError) as err:
            raise MistralConnectionError(
                f"Error streaming from the Mistral API: {err}"
            ) from err

    async def async_transcribe(
        self,
        audio: bytes,
        filename: str,
        model: str,
        *,
        language: str | None = None,
        setup: bool = False,
    ) -> dict[str, Any]:
        """Transcribe audio bytes via multipart upload."""
        form = aiohttp.FormData()
        form.add_field("model", model)
        form.add_field(
            "file",
            audio,
            filename=filename,
            content_type=_audio_content_type(filename),
        )
        if language is not None:
            form.add_field("language", language)
        return await self._request("POST", TRANSCRIPTIONS_PATH, data=form, setup=setup)

    async def async_speech(
        self,
        *,
        model: str,
        input_text: str,
        voice_id: str,
        response_format: str = "mp3",
        language: str | None = None,
        instruction: str | None = None,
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
        if instruction:
            payload["instruction"] = instruction
        data = await self._request("POST", SPEECH_PATH, json=payload, setup=setup)
        audio_data = data.get("audio_data")
        if not isinstance(audio_data, str):
            raise MistralError("Unexpected /v1/audio/speech response structure")
        try:
            return base64.b64decode(audio_data, validate=True)
        except ValueError as err:
            raise MistralError(
                "Unexpected /v1/audio/speech response structure"
            ) from err

    async def async_get_voices(self, *, setup: bool = False) -> dict[str, Any]:
        """Return all voices of the account as a ``{"data": [...]}`` mapping.

        GET /v2/audio/voices is cursor-paginated: each page carries ``data``
        items and a ``next_page_token`` cursor. Pages are followed until the
        cursor repeats or the page bound is reached. Items are deduplicated
        by their ``id`` (the voice_id used for synthesis) so a misbehaving
        endpoint cannot duplicate entries; repetitions and bound truncation
        are logged. Items keep their ``name``, ``type`` and ``languages``
        fields.
        """
        items: dict[str, dict[str, Any]] = {}
        page_token: str | None = None
        seen_tokens: set[str] = set()
        for _ in range(_MAX_VOICE_PAGES):
            params: dict[str, Any] = {"page_size": 100, "type": "all"}
            if page_token is not None:
                params["page_token"] = page_token
            response = await self._request(
                "GET", VOICES_PATH, params=params, setup=setup
            )
            raw_page = response.get("data")
            if not isinstance(raw_page, list):
                raise MistralError("Unexpected /v2/audio/voices response structure")
            next_token = response.get("next_page_token")
            for item in cast(list[Any], raw_page):
                if isinstance(item, dict):
                    voice = cast(dict[str, Any], item)
                    voice_id = voice.get("id")
                    if isinstance(voice_id, str) and voice_id:
                        items.setdefault(voice_id, voice)
            if isinstance(next_token, str) and next_token and next_token in seen_tokens:
                _LOGGER.warning(
                    "Mistral AI voices endpoint repeated a page cursor; "
                    "the voice list may be incomplete"
                )
                break
            if not isinstance(next_token, str) or not next_token:
                break
            seen_tokens.add(next_token)
            page_token = next_token
        else:
            if page_token is not None:
                _LOGGER.warning(
                    "Mistral AI voices list truncated at %d pages", _MAX_VOICE_PAGES
                )
        return {"data": list(items.values())}

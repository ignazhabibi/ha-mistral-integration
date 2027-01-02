"""Tests for the Mistral AI API client."""

from __future__ import annotations

import asyncio
import base64
import json
import logging
from http import HTTPStatus
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import aiohttp
import pytest
from homeassistant.core import HomeAssistant
from homeassistant.exceptions import ConfigEntryAuthFailed, ConfigEntryNotReady
from pytest_homeassistant.test_util.aiohttp import AiohttpClientMockResponse
from yarl import URL

import custom_components.mistral_connector as integration
from custom_components.mistral_connector.api import (
    MistralAuthError,
    MistralClient,
    MistralConnectionError,
    MistralError,
    MistralRateLimitError,
    _audio_content_type,
)
from custom_components.mistral_connector.const import (
    CHAT_TIMEOUT,
    DEFAULT_BASE_URL,
    DOMAIN,
    MODELS_CACHE_TTL,
)

FIXTURE_PATH = Path(__file__).parent / "fixtures" / "mistral_models.json"
TEST_API_KEY = "test-key"
CHAT_URL = f"{DEFAULT_BASE_URL}/v1/chat/completions"
TRANSCRIBE_URL = f"{DEFAULT_BASE_URL}/v1/audio/transcriptions"
SPEECH_URL = f"{DEFAULT_BASE_URL}/v1/audio/speech"
VOICES_URL = f"{DEFAULT_BASE_URL}/v2/audio/voices"


@pytest.fixture
def models_response() -> dict[str, Any]:
    """Load the verified real GET /v1/models response."""
    return json.loads(FIXTURE_PATH.read_text())


@pytest.fixture
def models_url() -> str:
    """Return the models endpoint URL."""
    return f"{DEFAULT_BASE_URL}/v1/models"


@pytest.fixture
def client(hass: HomeAssistant) -> MistralClient:
    """Return a client with a placeholder API key."""
    return MistralClient(hass, api_key=TEST_API_KEY)


@pytest.fixture
def no_sleep(monkeypatch: pytest.MonkeyPatch) -> None:
    """Patch the client's retry sleep to a no-op."""

    async def fake_sleep(delay: float) -> None:
        """Swallow retry delays."""

    monkeypatch.setattr("custom_components.mistral_connector.api.sleep", fake_sleep)


async def test_get_models_uses_cache(
    aioclient_mock, client: MistralClient, models_response: dict, models_url: str
) -> None:
    """The model list is fetched once and then served from the cache."""
    # Arrange
    aioclient_mock.get(models_url, json=models_response)

    # Act
    models = await client.async_get_models()
    cached = await client.async_get_models()

    # Assert
    assert len(models) == 71
    assert cached == models
    assert aioclient_mock.call_count == 1


async def test_get_models_force_refresh(
    aioclient_mock, client: MistralClient, models_response: dict, models_url: str
) -> None:
    """Force refresh bypasses the cache."""
    # Arrange
    aioclient_mock.get(models_url, json=models_response)
    await client.async_get_models()

    # Act
    await client.async_get_models(force_refresh=True)

    # Assert
    assert aioclient_mock.call_count == 2


async def test_get_models_cache_expired(
    aioclient_mock, client: MistralClient, models_response: dict, models_url: str
) -> None:
    """An expired cache entry triggers a refetch."""
    # Arrange
    aioclient_mock.get(models_url, json=models_response)
    await client.async_get_models()
    assert client._models_cache is not None
    client._models_cache.fetched_at -= MODELS_CACHE_TTL + 1

    # Act
    await client.async_get_models()

    # Assert
    assert aioclient_mock.call_count == 2


async def test_get_models_invalid_structure(
    aioclient_mock, client: MistralClient, models_url: str
) -> None:
    """An unexpected response structure raises MistralError."""
    # Arrange
    aioclient_mock.get(models_url, json={"unexpected": True})

    # Act and assert
    with pytest.raises(MistralError, match="Unexpected"):
        await client.async_get_models()


async def test_get_cached_models_empty(aioclient_mock, client: MistralClient) -> None:
    """Without a fetch, the cache accessor returns None."""
    assert client.get_cached_models() is None


async def test_get_cached_models_filled(
    aioclient_mock, client: MistralClient, models_response: dict, models_url: str
) -> None:
    """After a fetch, the cache accessor returns the model list."""
    # Arrange
    aioclient_mock.get(models_url, json=models_response)
    await client.async_get_models()

    # Act
    cached = client.get_cached_models()

    # Assert
    assert cached is not None
    assert len(cached) == 71


@pytest.mark.parametrize("status", [401, 403])
async def test_auth_error(
    aioclient_mock, client: MistralClient, models_url: str, status: int
) -> None:
    """Auth errors raise ConfigEntryAuthFailed and never leak the API key."""
    # Arrange
    aioclient_mock.get(models_url, status=status)

    # Act and assert
    with pytest.raises(ConfigEntryAuthFailed) as exc_info:
        await client.async_get_models()
    assert isinstance(exc_info.value, MistralAuthError)
    assert TEST_API_KEY not in str(exc_info.value)


async def test_rate_limit_runtime_with_retry_after(
    aioclient_mock, client: MistralClient, models_url: str
) -> None:
    """A runtime 429 raises MistralRateLimitError with the parsed hint."""
    # Arrange
    aioclient_mock.get(models_url, status=429, headers={"Retry-After": "120"})

    # Act and assert
    with pytest.raises(MistralRateLimitError) as exc_info:
        await client.async_get_models()
    assert exc_info.value.retry_after == 120.0
    assert aioclient_mock.call_count == 1


async def test_rate_limit_runtime_without_header(
    aioclient_mock, client: MistralClient, models_url: str
) -> None:
    """A 429 without Retry-After header yields a None hint."""
    # Arrange
    aioclient_mock.get(models_url, status=429)

    # Act and assert
    with pytest.raises(MistralRateLimitError) as exc_info:
        await client.async_get_models()
    assert exc_info.value.retry_after is None


async def test_rate_limit_runtime_invalid_header(
    aioclient_mock, client: MistralClient, models_url: str
) -> None:
    """An unparseable Retry-After header yields a None hint."""
    # Arrange
    aioclient_mock.get(models_url, status=429, headers={"Retry-After": "soon"})

    # Act and assert
    with pytest.raises(MistralRateLimitError) as exc_info:
        await client.async_get_models()
    assert exc_info.value.retry_after is None


async def test_rate_limit_setup(
    aioclient_mock, client: MistralClient, models_url: str
) -> None:
    """During setup a 429 raises ConfigEntryNotReady without retries."""
    # Arrange
    aioclient_mock.get(models_url, status=429)

    # Act and assert
    with pytest.raises(ConfigEntryNotReady):
        await client.async_get_models(setup=True)
    assert aioclient_mock.call_count == 1


async def test_server_error_retries_then_succeeds(
    aioclient_mock,
    client: MistralClient,
    models_response: dict,
    models_url: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Runtime 5xx responses are retried with backoff until success."""
    # Arrange
    calls = 0

    async def flaky(method: str, url: URL, data: Any) -> AiohttpClientMockResponse:
        nonlocal calls
        calls += 1
        if calls == 1:
            return AiohttpClientMockResponse(
                method=method, url=url, status=HTTPStatus.INTERNAL_SERVER_ERROR
            )
        return AiohttpClientMockResponse(method=method, url=url, json=models_response)

    aioclient_mock.get(models_url, side_effect=flaky)
    sleeps: list[float] = []

    async def fake_sleep(delay: float) -> None:
        sleeps.append(delay)

    monkeypatch.setattr("custom_components.mistral_connector.api.sleep", fake_sleep)

    # Act
    models = await client.async_get_models()

    # Assert
    assert len(models) == 71
    assert calls == 2
    assert sleeps == [0.5]


async def test_server_error_exhausts_retries(
    aioclient_mock, client: MistralClient, models_url: str, no_sleep: None
) -> None:
    """Persistent 5xx responses raise MistralConnectionError after 3 attempts."""
    # Arrange
    aioclient_mock.get(models_url, status=500)

    # Act and assert
    with pytest.raises(MistralConnectionError, match="HTTP 500"):
        await client.async_get_models()
    assert aioclient_mock.call_count == 3


async def test_server_error_setup_no_retry(
    aioclient_mock, client: MistralClient, models_url: str
) -> None:
    """During setup a 5xx raises ConfigEntryNotReady without retries."""
    # Arrange
    aioclient_mock.get(models_url, status=500)

    # Act and assert
    with pytest.raises(ConfigEntryNotReady):
        await client.async_get_models(setup=True)
    assert aioclient_mock.call_count == 1


async def test_timeout_runtime_exhausts_retries(
    aioclient_mock, client: MistralClient, models_url: str, no_sleep: None
) -> None:
    """Runtime timeouts are retried and then raise MistralConnectionError."""
    # Arrange
    aioclient_mock.get(models_url, exc=TimeoutError())

    # Act and assert
    with pytest.raises(MistralConnectionError):
        await client.async_get_models()
    assert aioclient_mock.call_count == 3


async def test_timeout_setup(
    aioclient_mock, client: MistralClient, models_url: str
) -> None:
    """During setup a timeout raises ConfigEntryNotReady without retries."""
    # Arrange
    aioclient_mock.get(models_url, exc=TimeoutError())

    # Act and assert
    with pytest.raises(ConfigEntryNotReady):
        await client.async_get_models(setup=True)
    assert aioclient_mock.call_count == 1


async def test_connection_error_runtime(
    aioclient_mock, client: MistralClient, models_url: str, no_sleep: None
) -> None:
    """Network errors are retried and then raise MistralConnectionError."""
    # Arrange
    aioclient_mock.get(models_url, exc=aiohttp.ClientConnectionError())

    # Act and assert
    with pytest.raises(MistralConnectionError):
        await client.async_get_models()
    assert aioclient_mock.call_count == 3


async def test_client_error_runtime_not_retried(
    aioclient_mock, client: MistralClient, models_url: str
) -> None:
    """A runtime 4xx raises MistralError immediately, without retries."""
    # Arrange
    aioclient_mock.get(models_url, status=400)

    # Act and assert
    with pytest.raises(MistralError, match="HTTP 400"):
        await client.async_get_models()
    assert aioclient_mock.call_count == 1


async def test_client_error_setup(
    aioclient_mock, client: MistralClient, models_url: str
) -> None:
    """During setup a 4xx raises ConfigEntryNotReady."""
    # Arrange
    aioclient_mock.get(models_url, status=400)

    # Act and assert
    with pytest.raises(ConfigEntryNotReady):
        await client.async_get_models(setup=True)


async def test_chat_completions(aioclient_mock, client: MistralClient) -> None:
    """A chat completion returns the parsed response and sends the auth header."""
    # Arrange
    payload = {
        "model": "mistral-small-latest",
        "messages": [{"role": "user", "content": "Hi"}],
    }
    aioclient_mock.post(CHAT_URL, json={"id": "cmpl-1", "choices": []})

    # Act
    result = await client.async_chat_completions(payload)

    # Assert
    assert result["id"] == "cmpl-1"
    _, _, _, headers = aioclient_mock.mock_calls[0]
    assert headers["Authorization"] == f"Bearer {TEST_API_KEY}"


async def test_stream_chat_completions(aioclient_mock, client: MistralClient) -> None:
    """SSE chunks are parsed, non-data lines skipped, stream stops at [DONE]."""
    # Arrange
    sse = (
        'data: {"choices": [{"delta": {"content": "Hal"}}]}\n\n'
        ": keep-alive comment\n"
        "\n"
        'data: {"choices": [{"delta": {"content": "lo"}}]}\n\n'
        "data: [DONE]\n\n"
        'data: {"ignored": true}\n\n'
    )
    aioclient_mock.post(CHAT_URL, text=sse)

    # Act
    chunks = [
        chunk
        async for chunk in client.async_stream_chat_completions(
            {"model": "m", "messages": []}
        )
    ]

    # Assert
    assert chunks == [
        {"choices": [{"delta": {"content": "Hal"}}]},
        {"choices": [{"delta": {"content": "lo"}}]},
    ]
    _, _, data, _ = aioclient_mock.mock_calls[0]
    assert data["stream"] is True


@pytest.mark.parametrize("status", [401, 403])
async def test_stream_auth_error(
    aioclient_mock, client: MistralClient, status: int
) -> None:
    """A streaming request with a rejected key raises MistralAuthError."""
    # Arrange
    aioclient_mock.post(CHAT_URL, status=status)

    # Act and assert
    with pytest.raises(MistralAuthError):
        async for _ in client.async_stream_chat_completions({}):
            pass  # pragma: no cover


async def test_stream_server_error(aioclient_mock, client: MistralClient) -> None:
    """A streaming request with a server error raises MistralConnectionError."""
    # Arrange
    aioclient_mock.post(CHAT_URL, status=500)

    # Act and assert
    with pytest.raises(MistralConnectionError, match="HTTP 500"):
        async for _ in client.async_stream_chat_completions({}):
            pass  # pragma: no cover


async def test_stream_cancellation_closes_cleanly(
    aioclient_mock, client: MistralClient
) -> None:
    """Stopping iteration early closes the stream without errors."""
    # Arrange
    aioclient_mock.post(CHAT_URL, text='data: {"a": 1}\n\ndata: {"b": 2}\n\n')
    stream = client.async_stream_chat_completions({})

    # Act
    first = await anext(stream)
    await stream.aclose()

    # Assert
    assert first == {"a": 1}


async def test_transcribe_full_options(aioclient_mock, client: MistralClient) -> None:
    """Transcription sends a multipart form with the language field."""
    # Arrange
    aioclient_mock.post(TRANSCRIBE_URL, json={"text": "hallo welt"})

    # Act
    result = await client.async_transcribe(
        b"audio-bytes",
        "audio.wav",
        "voxtral-mini-latest",
        language="de",
    )

    # Assert
    assert result["text"] == "hallo welt"
    _, _, data, _ = aioclient_mock.mock_calls[0]
    assert isinstance(data, aiohttp.FormData)


async def test_transcribe_minimal(aioclient_mock, client: MistralClient) -> None:
    """Transcription without optional fields omits them from the form."""
    # Arrange
    aioclient_mock.post(TRANSCRIBE_URL, json={"text": "hi"})

    # Act
    result = await client.async_transcribe(b"x", "a.wav", "voxtral-mini-latest")

    # Assert
    assert result["text"] == "hi"


async def test_speech_with_language(aioclient_mock, client: MistralClient) -> None:
    """Speech generation decodes the base64 audio data."""
    # Arrange
    encoded = base64.b64encode(b"mp3-bytes").decode()
    aioclient_mock.post(SPEECH_URL, json={"audio_data": encoded})

    # Act
    result = await client.async_speech(
        model="voxtral-mini-tts-3-1",
        input_text="Hallo",
        voice_id="gb_jane_neutral",
        language="de",
    )

    # Assert
    assert result == b"mp3-bytes"
    _, _, data, _ = aioclient_mock.mock_calls[0]
    assert data["language"] == "de"
    assert data["response_format"] == "mp3"


async def test_speech_defaults(aioclient_mock, client: MistralClient) -> None:
    """Speech generation without language omits it from the payload."""
    # Arrange
    encoded = base64.b64encode(b"x").decode()
    aioclient_mock.post(SPEECH_URL, json={"audio_data": encoded})

    # Act
    result = await client.async_speech(
        model="m", input_text="x", voice_id="v", response_format="wav"
    )

    # Assert
    assert result == b"x"
    _, _, data, _ = aioclient_mock.mock_calls[0]
    assert "language" not in data
    assert data["response_format"] == "wav"


async def test_speech_missing_audio_data(aioclient_mock, client: MistralClient) -> None:
    """A speech response without audio_data raises MistralError."""
    # Arrange
    aioclient_mock.post(SPEECH_URL, json={"unexpected": True})

    # Act and assert
    with pytest.raises(MistralError, match="Unexpected"):
        await client.async_speech(model="m", input_text="x", voice_id="v")


async def test_get_voices(aioclient_mock, client: MistralClient) -> None:
    """A single voices page is returned as a data mapping."""
    # Arrange
    aioclient_mock.get(VOICES_URL, json={"data": [{"id": "v1", "name": "Voice"}]})

    # Act
    result = await client.async_get_voices()

    # Assert
    assert result["data"] == [{"id": "v1", "name": "Voice"}]


async def test_get_voices_follows_next_page_token(
    aioclient_mock, client: MistralClient
) -> None:
    """Cursor pages are followed and aggregated into one list."""
    # Arrange: the specific page-2 mock must be registered first; the mock
    # matcher checks registrations in order and a plain URL matches any query
    aioclient_mock.get(
        f"{VOICES_URL}?page_size=100&type=all&page_token=abc",
        json={"data": [{"id": "v2"}]},
    )
    aioclient_mock.get(
        VOICES_URL,
        json={"data": [{"id": "v1"}], "next_page_token": "abc"},
    )

    # Act
    result = await client.async_get_voices()

    # Assert
    assert result["data"] == [{"id": "v1"}, {"id": "v2"}]


async def test_get_voices_stops_on_repeated_token(
    aioclient_mock, client: MistralClient, caplog: pytest.LogCaptureFixture
) -> None:
    """A repeating cursor stops pagination instead of looping forever."""
    # Arrange
    aioclient_mock.get(
        VOICES_URL,
        json={"data": [{"id": "v1"}], "next_page_token": "abc"},
    )

    # Act
    with caplog.at_level(logging.WARNING):
        result = await client.async_get_voices()

    # Assert: the second page repeats the token and is deduplicated away
    assert result["data"] == [{"id": "v1"}]
    assert len(aioclient_mock.mock_calls) == 2
    assert "repeated a page cursor" in caplog.text


async def test_get_voices_keeps_new_data_on_repeated_token(
    aioclient_mock, client: MistralClient, caplog: pytest.LogCaptureFixture
) -> None:
    """New data on a repeated cursor is kept (deduplicated by voice id)."""
    # Arrange: the specific page-2 mock must be registered first; the mock
    # matcher checks registrations in order and a plain URL matches any query
    aioclient_mock.get(
        f"{VOICES_URL}?page_size=100&type=all&page_token=abc",
        json={"data": [{"id": "v2"}], "next_page_token": "abc"},
    )
    aioclient_mock.get(
        VOICES_URL,
        json={"data": [{"id": "v1"}], "next_page_token": "abc"},
    )

    # Act
    with caplog.at_level(logging.WARNING):
        result = await client.async_get_voices()

    # Assert: page 2 data is kept, the repeated cursor stops pagination
    assert result["data"] == [{"id": "v1"}, {"id": "v2"}]
    assert "repeated a page cursor" in caplog.text


async def test_get_voices_bound_warning(
    aioclient_mock, client: MistralClient, caplog: pytest.LogCaptureFixture
) -> None:
    """Hitting the page bound logs a truncation warning."""
    # Arrange: ten pages with distinct cursors exhaust the page bound
    calls = 0

    async def _pages(method: str, url: URL, data: Any) -> AiohttpClientMockResponse:
        nonlocal calls
        calls += 1
        return AiohttpClientMockResponse(
            method,
            url,
            json={
                "data": [{"id": f"v{calls}"}],
                "next_page_token": f"t{calls}",
            },
        )

    aioclient_mock.get(VOICES_URL, side_effect=_pages)

    # Act
    with caplog.at_level(logging.WARNING):
        result = await client.async_get_voices()

    # Assert: ten pages read, truncation logged
    assert calls == 10
    assert len(result["data"]) == 10
    assert "truncated" in caplog.text


async def test_client_error_message_truncated(
    aioclient_mock, client: MistralClient
) -> None:
    """The API error message is capped at 300 characters."""
    # Arrange
    aioclient_mock.post(TRANSCRIBE_URL, status=400, json={"message": "x" * 500})

    # Act and assert
    with pytest.raises(MistralError) as exc_info:
        await client.async_transcribe(b"x", "a.wav", "m")
    prefix = "Mistral API request failed (HTTP 400): "
    assert str(exc_info.value) == prefix + "x" * 300


async def test_get_voices_invalid_structure(
    aioclient_mock, client: MistralClient
) -> None:
    """A voices response without a data list raises a MistralError."""
    # Arrange
    aioclient_mock.get(VOICES_URL, json={"items": []})

    # Act and assert
    with pytest.raises(MistralError, match="Unexpected"):
        await client.async_get_voices()


def test_audio_content_type() -> None:
    """Audio uploads get a content type matching the file extension."""
    assert _audio_content_type("audio.wav") == "audio/wav"
    assert _audio_content_type("A.WAV") == "audio/wav"
    assert _audio_content_type("clip.mp3") == "audio/mpeg"
    assert _audio_content_type("clip.flac") == "audio/flac"
    assert _audio_content_type("noextension") == "application/octet-stream"


async def test_client_error_includes_api_message(
    aioclient_mock, client: MistralClient
) -> None:
    """A 4xx response surfaces the API error message for diagnosability."""
    # Arrange
    aioclient_mock.post(
        TRANSCRIBE_URL,
        status=400,
        json={"message": "Invalid model: voxtral-small-transcribe-3-1"},
    )

    # Act and assert
    with pytest.raises(MistralError, match="Invalid model"):
        await client.async_transcribe(b"x", "a.wav", "voxtral-small-transcribe-3-1")


async def test_client_error_without_json_body(
    aioclient_mock, client: MistralClient
) -> None:
    """A 4xx with a non-JSON body raises the plain status message."""
    # Arrange
    aioclient_mock.post(TRANSCRIBE_URL, status=400, text="not json")

    # Act and assert
    with pytest.raises(MistralError) as exc_info:
        await client.async_transcribe(b"x", "a.wav", "m")
    assert str(exc_info.value) == "Mistral API request failed (HTTP 400)"


async def test_client_error_with_non_dict_body(
    aioclient_mock, client: MistralClient
) -> None:
    """A 4xx with a non-dict JSON body raises the plain status message."""
    # Arrange
    aioclient_mock.post(TRANSCRIBE_URL, status=400, json=["not", "a", "dict"])

    # Act and assert
    with pytest.raises(MistralError) as exc_info:
        await client.async_transcribe(b"x", "a.wav", "m")
    assert str(exc_info.value) == "Mistral API request failed (HTTP 400)"


async def test_client_error_without_message_field(
    aioclient_mock, client: MistralClient
) -> None:
    """A 4xx body without a message field raises the plain status message."""
    # Arrange
    aioclient_mock.post(TRANSCRIBE_URL, status=400, json={"error": "bad"})

    # Act and assert
    with pytest.raises(MistralError) as exc_info:
        await client.async_transcribe(b"x", "a.wav", "m")
    assert str(exc_info.value) == "Mistral API request failed (HTTP 400)"


async def test_client_error_scrubs_api_key(
    aioclient_mock, client: MistralClient
) -> None:
    """An API error message never leaks the API key."""
    # Arrange
    aioclient_mock.post(
        TRANSCRIBE_URL,
        status=400,
        json={"message": f"Bad request for key {TEST_API_KEY}"},
    )

    # Act and assert
    with pytest.raises(MistralError) as exc_info:
        await client.async_transcribe(b"x", "a.wav", "m")
    assert TEST_API_KEY not in str(exc_info.value)
    assert "***" in str(exc_info.value)


async def test_validate_api_key_ok(
    aioclient_mock, client: MistralClient, models_response: dict, models_url: str
) -> None:
    """A valid key passes validation without raising."""
    # Arrange
    aioclient_mock.get(models_url, json=models_response)

    # Act and assert
    await client.async_validate_api_key()
    assert client.get_cached_models() is not None


async def test_validate_api_key_rejected(
    aioclient_mock, client: MistralClient, models_url: str
) -> None:
    """A rejected key raises ConfigEntryAuthFailed during validation."""
    # Arrange
    aioclient_mock.get(models_url, status=401)

    # Act and assert
    with pytest.raises(ConfigEntryAuthFailed):
        await client.async_validate_api_key()


def test_package_import() -> None:
    """The package, its constants and the typed config entry alias import."""
    # Assert
    assert DOMAIN == "mistral_connector"
    assert integration.MistralConfigEntry is not None


async def test_stream_rate_limit(aioclient_mock, client: MistralClient) -> None:
    """A streaming 429 raises MistralRateLimitError with the parsed hint."""
    # Arrange
    aioclient_mock.post(CHAT_URL, status=429, headers={"Retry-After": "30"})

    # Act and assert
    with pytest.raises(MistralRateLimitError) as exc_info:
        async for _ in client.async_stream_chat_completions({}):
            pass  # pragma: no cover
    assert exc_info.value.retry_after == 30.0


@pytest.mark.parametrize("exc", [aiohttp.ClientConnectionError(), TimeoutError()])
async def test_stream_transport_error(
    aioclient_mock, client: MistralClient, exc: Exception
) -> None:
    """Transport failures in the stream surface as MistralConnectionError."""
    # Arrange
    aioclient_mock.post(CHAT_URL, exc=exc)

    # Act and assert
    with pytest.raises(MistralConnectionError):
        async for _ in client.async_stream_chat_completions({}):
            pass  # pragma: no cover


async def test_stream_malformed_sse(aioclient_mock, client: MistralClient) -> None:
    """A malformed SSE data frame raises MistralError without frame content."""
    # Arrange
    aioclient_mock.post(CHAT_URL, text="data: {broken\n\n")

    # Act and assert
    with pytest.raises(MistralError, match="Malformed SSE"):
        async for _ in client.async_stream_chat_completions({}):
            pass  # pragma: no cover


async def test_stream_cancellation_not_wrapped(
    aioclient_mock, client: MistralClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Task cancellation propagates as CancelledError and is never wrapped."""
    # Arrange
    aioclient_mock.post(CHAT_URL, text='data: {"a": 1}\n\n')

    async def cancelled_iter(resp: aiohttp.ClientResponse) -> Any:
        raise asyncio.CancelledError
        yield  # pragma: no cover

    monkeypatch.setattr(
        "custom_components.mistral_connector.api._iter_sse", cancelled_iter
    )

    # Act and assert
    with pytest.raises(asyncio.CancelledError):
        async for _ in client.async_stream_chat_completions({}):
            pass  # pragma: no cover


async def test_bad_json_response_not_retried(
    aioclient_mock, client: MistralClient, models_url: str
) -> None:
    """An unparseable 200 response raises MistralError without retries."""
    # Arrange
    aioclient_mock.get(models_url, text="this is not json")

    # Act and assert
    with pytest.raises(MistralError, match="Unexpected Mistral API response"):
        await client.async_get_models()
    assert aioclient_mock.call_count == 1


async def test_negative_retry_after(
    aioclient_mock, client: MistralClient, models_url: str
) -> None:
    """A negative Retry-After value is treated as absent."""
    # Arrange
    aioclient_mock.get(models_url, status=429, headers={"Retry-After": "-5"})

    # Act and assert
    with pytest.raises(MistralRateLimitError) as exc_info:
        await client.async_get_models()
    assert exc_info.value.retry_after is None


async def test_rate_limit_setup_includes_hint(
    aioclient_mock, client: MistralClient, models_url: str
) -> None:
    """During setup the 429 message carries the Retry-After hint."""
    # Arrange
    aioclient_mock.get(models_url, status=429, headers={"Retry-After": "60"})

    # Act and assert
    with pytest.raises(ConfigEntryNotReady, match="retry after 60s"):
        await client.async_get_models(setup=True)


async def test_backoff_progression(
    aioclient_mock,
    client: MistralClient,
    models_url: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Retries back off exponentially: 0.5s, then 1.0s."""
    # Arrange
    aioclient_mock.get(models_url, status=500)
    sleeps: list[float] = []

    async def fake_sleep(delay: float) -> None:
        sleeps.append(delay)

    monkeypatch.setattr("custom_components.mistral_connector.api.sleep", fake_sleep)

    # Act and assert
    with pytest.raises(MistralConnectionError):
        await client.async_get_models()
    assert sleeps == [0.5, 1.0]


async def test_speech_invalid_base64(aioclient_mock, client: MistralClient) -> None:
    """Invalid base64 audio data raises MistralError."""
    # Arrange
    aioclient_mock.post(SPEECH_URL, json={"audio_data": "!!!invalid!!!"})

    # Act and assert
    with pytest.raises(MistralError, match="Unexpected"):
        await client.async_speech(model="m", input_text="x", voice_id="v")


async def test_cached_models_returns_copy(
    aioclient_mock, client: MistralClient, models_response: dict, models_url: str
) -> None:
    """Mutating a returned list does not corrupt the cache."""
    # Arrange
    aioclient_mock.get(models_url, json=models_response)
    await client.async_get_models()
    cached = client.get_cached_models()
    assert cached is not None

    # Act
    cached.clear()

    # Assert
    remaining = client.get_cached_models()
    assert remaining is not None
    assert len(remaining) == 71


async def test_stream_empty_data_frame_skipped(
    aioclient_mock, client: MistralClient
) -> None:
    """An empty `data:` frame is skipped without error."""
    # Arrange
    aioclient_mock.post(CHAT_URL, text='data: {"a": 1}\n\ndata:\n\ndata: [DONE]\n\n')

    # Act
    chunks = [chunk async for chunk in client.async_stream_chat_completions({})]

    # Assert
    assert chunks == [{"a": 1}]


async def test_stream_non_dict_frame(aioclient_mock, client: MistralClient) -> None:
    """A non-object JSON data frame raises MistralError."""
    # Arrange
    aioclient_mock.post(CHAT_URL, text="data: 42\n\n")

    # Act and assert
    with pytest.raises(MistralError, match="Unexpected SSE"):
        async for _ in client.async_stream_chat_completions({}):
            pass  # pragma: no cover


async def test_speech_with_instruction(aioclient_mock, client: MistralClient) -> None:
    """Speech generation includes the optional style instruction."""
    # Arrange
    encoded = base64.b64encode(b"mp3-bytes").decode()
    aioclient_mock.post(SPEECH_URL, json={"audio_data": encoded})

    # Act
    result = await client.async_speech(
        model="voxtral-mini-tts-3-1",
        input_text="Hallo",
        voice_id="gb_jane_neutral",
        instruction="Speak cheerfully",
    )

    # Assert
    assert result == b"mp3-bytes"
    _, _, data, _ = aioclient_mock.mock_calls[0]
    assert data["instruction"] == "Speak cheerfully"


@pytest.mark.parametrize(
    ("exc", "attempts"),
    [
        (TimeoutError(), 1),
        (aiohttp.SocketTimeoutError(), 1),
        (aiohttp.ConnectionTimeoutError(), 3),
        (aiohttp.ClientConnectionError(), 3),
    ],
)
async def test_chat_retries_only_unprocessed_requests(
    aioclient_mock,
    client: MistralClient,
    no_sleep: None,
    exc: Exception,
    attempts: int,
) -> None:
    """A chat request that the API may still process is not sent again."""
    # Arrange
    aioclient_mock.post(CHAT_URL, exc=exc)

    # Act and assert
    with pytest.raises(MistralConnectionError):
        await client.async_chat_completions({"model": "m", "messages": []})
    assert aioclient_mock.call_count == attempts


@pytest.mark.usefixtures("aioclient_mock")
async def test_chat_has_a_longer_timeout(
    client: MistralClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Chat completions wait longer than other requests."""
    # Arrange
    request = MagicMock(side_effect=TimeoutError())
    monkeypatch.setattr(client, "_session", MagicMock(request=request))

    # Act
    with pytest.raises(MistralConnectionError, match="did not answer in time"):
        await client.async_chat_completions({"model": "m", "messages": []})

    # Assert
    assert request.call_args.kwargs["timeout"].total == CHAT_TIMEOUT

"""Tests for the Mistral AI speech-to-text entity."""

from __future__ import annotations

import io
import json
import wave
from collections.abc import AsyncGenerator
from pathlib import Path
from typing import Any

import pytest
from homeassistant.components.stt import (
    AudioBitRates,
    AudioChannels,
    AudioCodecs,
    AudioFormats,
    AudioSampleRates,
    SpeechMetadata,
    SpeechResultState,
)
from homeassistant.const import CONF_API_KEY
from homeassistant.helpers import entity_registry as er
from homeassistant.setup import async_setup_component
from pytest_homeassistant.common import MockConfigEntry

from custom_components.mistral_ai.const import (
    CONF_API_REGION,
    CONF_DIARIZE,
    CONF_MODEL,
    DOMAIN,
    SUBENTRY_TYPE_STT,
)
from custom_components.mistral_ai.stt import MistralSTTEntity, _ensure_wav_container

FIXTURE_PATH = Path(__file__).parent / "fixtures" / "mistral_models.json"
MODELS_URL = "https://api.mistral.ai/v1/models"
TRANSCRIBE_URL = "https://api.mistral.ai/v1/audio/transcriptions"


@pytest.fixture
def models_response() -> dict[str, Any]:
    """Load the verified real GET /v1/models response."""
    return json.loads(FIXTURE_PATH.read_text())


def _entry(subentry_data: dict[str, Any]) -> MockConfigEntry:
    """Build a config entry with one STT subentry."""
    return MockConfigEntry(
        domain=DOMAIN,
        data={CONF_API_KEY: "test-key", CONF_API_REGION: "global"},
        unique_id="test-unique-id",
        subentries_data=[
            {
                "data": subentry_data,
                "subentry_type": SUBENTRY_TYPE_STT,
                "title": "Dictation",
                "unique_id": "stt:dictation",
            }
        ],
    )


async def _setup(
    hass, aioclient_mock, models_response: dict, entry: MockConfigEntry
) -> MockConfigEntry:
    """Add and set up the entry with a mocked models endpoint."""
    assert await async_setup_component(hass, "homeassistant", {})
    entry.add_to_hass(hass)
    aioclient_mock.get(MODELS_URL, json=models_response)
    assert await hass.config_entries.async_setup(entry.entry_id)
    await hass.async_block_till_done()
    return entry


def _entity(entry: MockConfigEntry, hass) -> MistralSTTEntity:
    """Build the STT entity for the entry's first subentry."""
    subentry = next(iter(entry.subentries.values()))
    entity = MistralSTTEntity(entry, subentry)
    entity.hass = hass
    entity.entity_id = "stt.dictation"
    return entity


def _metadata(language: str = "en") -> SpeechMetadata:
    """Build speech metadata in the Assist pipeline standard format."""
    return SpeechMetadata(
        language=language,
        format=AudioFormats.WAV,
        codec=AudioCodecs.PCM,
        bit_rate=AudioBitRates.BITRATE_16,
        sample_rate=AudioSampleRates.SAMPLERATE_16000,
        channel=AudioChannels.CHANNEL_MONO,
    )


async def _audio_stream() -> AsyncGenerator[bytes]:
    """Yield one audio chunk."""
    yield b"wav-bytes"


async def test_stt_entity_created(hass, aioclient_mock, models_response: dict) -> None:
    """Setting up an entry with an STT subentry creates the entity."""
    # Arrange
    entry = _entry({CONF_MODEL: "voxtral-mini-transcribe-3-1"})
    await _setup(hass, aioclient_mock, models_response, entry)
    subentry_id = next(iter(entry.subentries))

    # Act
    entity_id = er.async_get(hass).async_get_entity_id("stt", DOMAIN, subentry_id)

    # Assert
    assert entity_id is not None
    assert hass.states.get(entity_id) is not None


async def test_supported_audio_properties(
    hass, aioclient_mock, models_response: dict
) -> None:
    """The entity declares the Assist pipeline standard audio format."""
    # Arrange
    entry = _entry({CONF_MODEL: "voxtral-mini-transcribe-3-1"})
    await _setup(hass, aioclient_mock, models_response, entry)
    entity = _entity(entry, hass)

    # Act & Assert
    assert entity.supported_formats == [AudioFormats.WAV]
    assert entity.supported_codecs == [AudioCodecs.PCM]
    assert entity.supported_bit_rates == [AudioBitRates.BITRATE_16]
    assert entity.supported_sample_rates == [AudioSampleRates.SAMPLERATE_16000]
    assert entity.supported_channels == [AudioChannels.CHANNEL_MONO]
    assert "de" in entity.supported_languages


def test_ensure_wav_container_wraps_raw_pcm() -> None:
    """Raw PCM samples are wrapped in a WAV container built from metadata."""
    # Arrange: 4 samples of 16-bit mono PCM
    pcm = b"\x01\x00\x02\x00\x03\x00\x04\x00"

    # Act
    wav_bytes = _ensure_wav_container(pcm, _metadata())

    # Assert: a readable WAV container with the metadata parameters
    assert wav_bytes[:4] == b"RIFF"
    with wave.open(io.BytesIO(wav_bytes), "rb") as wav:
        assert wav.getnchannels() == 1
        assert wav.getsampwidth() == 2
        assert wav.getframerate() == 16000
        assert wav.readframes(4) == pcm


def test_ensure_wav_container_passes_through_wav() -> None:
    """Audio that already is a WAV container is passed through unchanged."""
    # Arrange: build a real WAV container
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(16000)
        wav.writeframes(b"\x01\x00")
    wav_bytes = buffer.getvalue()

    # Act & Assert
    assert _ensure_wav_container(wav_bytes, _metadata()) is wav_bytes


async def test_process_audio_stream_success(
    hass, aioclient_mock, models_response: dict
) -> None:
    """Audio is transcribed and the text returned."""
    # Arrange
    entry = _entry({CONF_MODEL: "voxtral-mini-transcribe-3-1"})
    await _setup(hass, aioclient_mock, models_response, entry)
    entity = _entity(entry, hass)
    aioclient_mock.post(TRANSCRIBE_URL, json={"text": "hello world"})

    # Act
    result = await entity.async_process_audio_stream(_metadata(), _audio_stream())

    # Assert
    assert result.text == "hello world"
    assert result.result is SpeechResultState.SUCCESS


async def test_process_audio_stream_language_mapping(
    hass, aioclient_mock, models_response: dict
) -> None:
    """The pipeline metadata language is mapped to ISO 639-1."""
    # Arrange: a stored language must be ignored; the pipeline metadata
    # language always wins (pins the removal of the overriding field)
    entry = _entry(
        {
            CONF_MODEL: "voxtral-mini-transcribe-3-1",
            CONF_DIARIZE: True,
            "language": "de",
        }
    )
    await _setup(hass, aioclient_mock, models_response, entry)
    entity = _entity(entry, hass)
    aioclient_mock.post(TRANSCRIBE_URL, json={"text": "hello"})

    # Act
    result = await entity.async_process_audio_stream(
        _metadata(language="en-US"), _audio_stream()
    )

    # Assert
    assert result.text == "hello"
    assert result.result is SpeechResultState.SUCCESS
    _, _, data, _ = aioclient_mock.mock_calls[-1]
    fields = {headers["name"]: value for headers, _, value in data._fields}
    assert fields["language"] == "en"


async def test_process_audio_stream_api_error(
    hass, aioclient_mock, models_response: dict
) -> None:
    """A Mistral API error results in an error speech result."""
    # Arrange
    entry = _entry({CONF_MODEL: "voxtral-mini-transcribe-3-1"})
    await _setup(hass, aioclient_mock, models_response, entry)
    entity = _entity(entry, hass)
    aioclient_mock.post(TRANSCRIBE_URL, status=500)

    # Act
    result = await entity.async_process_audio_stream(_metadata(), _audio_stream())

    # Assert
    assert result.text is None
    assert result.result is SpeechResultState.ERROR


async def test_process_audio_stream_bad_response(
    hass, aioclient_mock, models_response: dict
) -> None:
    """A response without text results in an error speech result."""
    # Arrange
    entry = _entry({CONF_MODEL: "voxtral-mini-transcribe-3-1"})
    await _setup(hass, aioclient_mock, models_response, entry)
    entity = _entity(entry, hass)
    aioclient_mock.post(TRANSCRIBE_URL, json={"unexpected": True})

    # Act
    result = await entity.async_process_audio_stream(_metadata(), _audio_stream())

    # Assert
    assert result.text is None
    assert result.result is SpeechResultState.ERROR


async def test_process_audio_stream_auth_error_starts_reauth(
    hass, aioclient_mock, models_response: dict
) -> None:
    """A runtime 401 starts the reauth flow and returns an error result."""
    # Arrange
    entry = _entry({CONF_MODEL: "voxtral-mini-transcribe-3-1"})
    await _setup(hass, aioclient_mock, models_response, entry)
    entity = _entity(entry, hass)
    aioclient_mock.post(TRANSCRIBE_URL, status=401)

    # Act
    result = await entity.async_process_audio_stream(_metadata(), _audio_stream())

    # Assert
    assert result.result is SpeechResultState.ERROR
    flows = hass.config_entries.flow.async_progress()
    assert any(flow["context"]["source"] == "reauth" for flow in flows)

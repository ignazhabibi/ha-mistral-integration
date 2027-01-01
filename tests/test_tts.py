"""Tests for the Mistral AI text-to-speech entity."""

from __future__ import annotations

import base64
import json
import logging
from pathlib import Path
from typing import Any

import pytest
from homeassistant.const import CONF_API_KEY
from homeassistant.exceptions import HomeAssistantError
from homeassistant.helpers import entity_registry as er
from homeassistant.setup import async_setup_component
from pytest_homeassistant.common import MockConfigEntry

from custom_components.mistral_ai.const import (
    CONF_API_REGION,
    CONF_MODEL,
    CONF_RESPONSE_FORMAT,
    CONF_VOICE,
    DOMAIN,
    SUBENTRY_TYPE_TTS,
)
from custom_components.mistral_ai.tts import MistralTTSEntity

FIXTURE_PATH = Path(__file__).parent / "fixtures" / "mistral_models.json"
MODELS_URL = "https://api.mistral.ai/v1/models"
VOICES_URL = "https://api.mistral.ai/v2/audio/voices"
SPEECH_URL = "https://api.mistral.ai/v1/audio/speech"


@pytest.fixture
def models_response() -> dict[str, Any]:
    """Load the verified real GET /v1/models response."""
    return json.loads(FIXTURE_PATH.read_text())


def _entry(subentry_data: dict[str, Any]) -> MockConfigEntry:
    """Build a config entry with one TTS subentry."""
    return MockConfigEntry(
        domain=DOMAIN,
        data={CONF_API_KEY: "test-key", CONF_API_REGION: "global"},
        unique_id="test-unique-id",
        subentries_data=[
            {
                "data": subentry_data,
                "subentry_type": SUBENTRY_TYPE_TTS,
                "title": "Speaker",
                "unique_id": "tts:speaker",
            }
        ],
    )


async def _setup(
    hass, aioclient_mock, models_response: dict, entry: MockConfigEntry
) -> MockConfigEntry:
    """Add and set up the entry with mocked models and voices endpoints."""
    assert await async_setup_component(hass, "homeassistant", {})
    entry.add_to_hass(hass)
    aioclient_mock.get(MODELS_URL, json=models_response)
    aioclient_mock.get(
        VOICES_URL,
        json={"data": [{"id": "voice-1", "name": "Voice One"}]},
    )
    assert await hass.config_entries.async_setup(entry.entry_id)
    await hass.async_block_till_done()
    return entry


def _entity(entry: MockConfigEntry, hass) -> MistralTTSEntity:
    """Build the TTS entity for the entry's first subentry."""
    subentry = next(iter(entry.subentries.values()))
    entity = MistralTTSEntity(entry, subentry)
    entity.hass = hass
    entity.entity_id = "tts.speaker"
    return entity


async def test_tts_entity_created(hass, aioclient_mock, models_response: dict) -> None:
    """Setting up an entry with a TTS subentry creates the entity."""
    # Arrange
    entry = _entry(
        {
            CONF_MODEL: "voxtral-mini-tts-3-1",
            CONF_VOICE: "voice-1",
            CONF_RESPONSE_FORMAT: "mp3",
        }
    )
    await _setup(hass, aioclient_mock, models_response, entry)
    subentry_id = next(iter(entry.subentries))

    # Act
    entity_id = er.async_get(hass).async_get_entity_id("tts", DOMAIN, subentry_id)

    # Assert
    assert entity_id is not None
    assert hass.states.get(entity_id) is not None


async def test_supported_languages_from_model(
    hass, aioclient_mock, models_response: dict
) -> None:
    """The entity exposes the languages of the configured model."""
    # Arrange
    entry = _entry({CONF_MODEL: "voxtral-mini-tts-3-1", CONF_VOICE: "voice-1"})
    await _setup(hass, aioclient_mock, models_response, entry)
    entity = _entity(entry, hass)

    # Act & Assert
    assert "de" in entity.supported_languages
    assert "en" in entity.supported_languages


async def test_supported_voices_cached(
    hass, aioclient_mock, models_response: dict
) -> None:
    """Voices are fetched from the API and cached on the entity."""
    # Arrange
    entry = _entry({CONF_MODEL: "voxtral-mini-tts-3-1", CONF_VOICE: "voice-1"})
    await _setup(hass, aioclient_mock, models_response, entry)
    entity = _entity(entry, hass)
    await entity._async_load_voices()

    # Act
    voices = entity.async_get_supported_voices("en")

    # Assert
    assert voices is not None
    assert [voice.voice_id for voice in voices] == ["voice-1"]
    assert voices[0].name == "Voice One"


async def test_supported_voices_fetch_error(
    hass, aioclient_mock, models_response: dict
) -> None:
    """A failing voices endpoint results in no voice list."""
    # Arrange
    entry = _entry({CONF_MODEL: "voxtral-mini-tts-3-1", CONF_VOICE: "voice-1"})
    await _setup(hass, aioclient_mock, models_response, entry)
    entity = _entity(entry, hass)
    aioclient_mock.clear_requests()
    aioclient_mock.get(VOICES_URL, status=500)

    # Act
    await entity._async_load_voices()
    voices = entity.async_get_supported_voices("en")

    # Assert
    assert voices is None


async def test_supported_voices_empty_list_warns(
    hass, aioclient_mock, models_response: dict, caplog: pytest.LogCaptureFixture
) -> None:
    """An empty voices list is logged so a silent picker stays visible."""
    # Arrange
    entry = _entry({CONF_MODEL: "voxtral-mini-tts-3-1", CONF_VOICE: "voice-1"})
    await _setup(hass, aioclient_mock, models_response, entry)
    entity = _entity(entry, hass)
    aioclient_mock.clear_requests()
    aioclient_mock.get(VOICES_URL, json={"data": []})

    # Act
    with caplog.at_level(logging.WARNING):
        await entity._async_load_voices()

    # Assert
    assert entity.async_get_supported_voices("en") is None
    assert "no usable voices" in caplog.text


async def test_supported_voices_auth_error_starts_reauth(
    hass, aioclient_mock, models_response: dict
) -> None:
    """A 401 during the voices fetch starts reauth instead of breaking setup."""
    # Arrange
    entry = _entry({CONF_MODEL: "voxtral-mini-tts-3-1", CONF_VOICE: "voice-1"})
    await _setup(hass, aioclient_mock, models_response, entry)
    entity = _entity(entry, hass)
    aioclient_mock.clear_requests()
    aioclient_mock.get(VOICES_URL, status=401)

    # Act
    await entity._async_load_voices()

    # Assert: no voice list, but a reauth flow was started
    assert entity.async_get_supported_voices("en") is None
    flows = hass.config_entries.flow.async_progress()
    assert any(flow["context"]["source"] == "reauth" for flow in flows)


async def test_get_tts_audio(hass, aioclient_mock, models_response: dict) -> None:
    """Speech audio is generated and returned with its format."""
    # Arrange
    entry = _entry(
        {
            CONF_MODEL: "voxtral-mini-tts-3-1",
            CONF_VOICE: "voice-1",
            CONF_RESPONSE_FORMAT: "wav",
        }
    )
    await _setup(hass, aioclient_mock, models_response, entry)
    entity = _entity(entry, hass)
    encoded = base64.b64encode(b"wav-bytes").decode()
    aioclient_mock.post(SPEECH_URL, json={"audio_data": encoded})

    # Act
    extension, audio = await entity.async_get_tts_audio("Hallo", "de-DE", {})

    # Assert
    assert extension == "wav"
    assert audio == b"wav-bytes"
    _, _, data, _ = aioclient_mock.mock_calls[-1]
    assert data["voice_id"] == "voice-1"
    assert data["response_format"] == "wav"
    # HA region subtags are mapped to ISO 639-1
    assert data["language"] == "de"


async def test_supported_options_and_default_options(
    hass, aioclient_mock, models_response: dict
) -> None:
    """The entity declares the voice option and pre-fills the configured voice."""
    # Arrange
    entry = _entry({CONF_MODEL: "voxtral-mini-tts-3-1", CONF_VOICE: "voice-1"})
    await _setup(hass, aioclient_mock, models_response, entry)
    entity = _entity(entry, hass)

    # Act & Assert
    assert entity.supported_options == ["voice"]
    assert entity.default_options == {"voice": "voice-1"}


async def test_default_options_without_voice(
    hass, aioclient_mock, models_response: dict
) -> None:
    """Without a configured voice no default options are pre-filled."""
    # Arrange
    entry = _entry({CONF_MODEL: "voxtral-mini-tts-3-1"})
    await _setup(hass, aioclient_mock, models_response, entry)
    entity = _entity(entry, hass)

    # Act & Assert
    assert entity.default_options is None


async def test_get_tts_audio_options_voice_override(
    hass, aioclient_mock, models_response: dict
) -> None:
    """A voice passed in the call options overrides the configured voice."""
    # Arrange
    entry = _entry({CONF_MODEL: "voxtral-mini-tts-3-1", CONF_VOICE: "voice-1"})
    await _setup(hass, aioclient_mock, models_response, entry)
    entity = _entity(entry, hass)
    encoded = base64.b64encode(b"wav-bytes").decode()
    aioclient_mock.post(SPEECH_URL, json={"audio_data": encoded})

    # Act
    await entity.async_get_tts_audio("Hallo", "de", {"voice": "other-voice"})

    # Assert: the per-call voice wins over the configured default
    _, _, data, _ = aioclient_mock.mock_calls[-1]
    assert data["voice_id"] == "other-voice"


async def test_supported_voices_language_sorting(
    hass, aioclient_mock, models_response: dict
) -> None:
    """Voices matching the requested language are sorted to the top."""
    # Arrange
    entry = _entry({CONF_MODEL: "voxtral-mini-tts-3-1", CONF_VOICE: "voice-1"})
    await _setup(hass, aioclient_mock, models_response, entry)
    entity = _entity(entry, hass)
    aioclient_mock.clear_requests()
    aioclient_mock.get(
        VOICES_URL,
        json={
            "data": [
                {"id": "voice-en", "name": "Marc", "languages": ["en"]},
                {"id": "voice-de", "name": "Lars", "languages": ["de"]},
                {"id": "voice-none", "name": "Ohne"},
            ]
        },
    )
    await entity._async_load_voices()

    # Act & Assert: German pipeline leads with the German voice, stable order
    german = entity.async_get_supported_voices("de")
    assert german is not None
    assert [voice.voice_id for voice in german] == [
        "voice-de",
        "voice-en",
        "voice-none",
    ]
    english = entity.async_get_supported_voices("en-US")
    assert english is not None
    assert [voice.voice_id for voice in english] == [
        "voice-en",
        "voice-de",
        "voice-none",
    ]


async def test_get_tts_audio_error(hass, aioclient_mock, models_response: dict) -> None:
    """A Mistral API error surfaces as a HomeAssistantError."""
    # Arrange
    entry = _entry({CONF_MODEL: "voxtral-mini-tts-3-1", CONF_VOICE: "voice-1"})
    await _setup(hass, aioclient_mock, models_response, entry)
    entity = _entity(entry, hass)
    aioclient_mock.post(SPEECH_URL, status=500)

    # Act & Assert
    with pytest.raises(HomeAssistantError):
        await entity.async_get_tts_audio("Hallo", "de", {})


async def test_get_tts_audio_without_voice(
    hass, aioclient_mock, models_response: dict
) -> None:
    """An empty voice configuration raises a speakable error."""
    # Arrange
    entry = _entry({CONF_MODEL: "voxtral-mini-tts-3-1", CONF_VOICE: ""})
    await _setup(hass, aioclient_mock, models_response, entry)
    entity = _entity(entry, hass)

    # Act & Assert
    with pytest.raises(HomeAssistantError, match="No voice"):
        await entity.async_get_tts_audio("Hallo", "de", {})


async def test_get_tts_audio_auth_error_starts_reauth(
    hass, aioclient_mock, models_response: dict
) -> None:
    """A runtime 401 starts the reauth flow and raises a speakable error."""
    # Arrange
    entry = _entry({CONF_MODEL: "voxtral-mini-tts-3-1", CONF_VOICE: "voice-1"})
    await _setup(hass, aioclient_mock, models_response, entry)
    entity = _entity(entry, hass)
    aioclient_mock.post(SPEECH_URL, status=401)

    # Act & Assert
    with pytest.raises(HomeAssistantError, match="reauthentication"):
        await entity.async_get_tts_audio("Hallo", "de", {})
    flows = hass.config_entries.flow.async_progress()
    assert any(flow["context"]["source"] == "reauth" for flow in flows)

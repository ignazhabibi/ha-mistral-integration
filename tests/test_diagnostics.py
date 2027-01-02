"""Tests for the diagnostics of the Connector for Mistral AI integration."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from homeassistant.config_entries import ConfigEntryState
from homeassistant.const import CONF_API_KEY
from homeassistant.setup import async_setup_component
from pytest_homeassistant.common import MockConfigEntry

from custom_components.mistral_connector.const import (
    CONF_API_REGION,
    CONF_INSTRUCTION,
    CONF_MODEL,
    CONF_PROMPT,
    DOMAIN,
    SUBENTRY_TYPE_CONVERSATION,
    SUBENTRY_TYPE_TTS,
)
from custom_components.mistral_connector.diagnostics import (
    async_get_config_entry_diagnostics,
)

FIXTURE_PATH = Path(__file__).parent / "fixtures" / "mistral_models.json"
MODELS_URL = "https://api.mistral.ai/v1/models"
VOICES_URL = "https://api.mistral.ai/v2/audio/voices"
REDACTED = "**REDACTED**"


@pytest.fixture
def models_response() -> dict[str, Any]:
    """Load the verified real GET /v1/models response."""
    return json.loads(FIXTURE_PATH.read_text())


async def test_diagnostics_redact_sensitive_data(
    hass, aioclient_mock, models_response: dict
) -> None:
    """Diagnostics redact the API key and prompts but keep safe data."""
    # Arrange
    entry = MockConfigEntry(
        domain=DOMAIN,
        data={CONF_API_KEY: "secret-key", CONF_API_REGION: "global"},
        unique_id="test-unique-id",
        subentries_data=[
            {
                "data": {
                    CONF_MODEL: "mistral-5-0-flash",
                    CONF_PROMPT: "You are a pirate",
                },
                "subentry_type": SUBENTRY_TYPE_CONVERSATION,
                "title": "Assist",
                "unique_id": "conversation:assist",
            },
            {
                "data": {
                    CONF_MODEL: "voxtral-mini-tts-3-1",
                    CONF_INSTRUCTION: "Speak like a pirate",
                },
                "subentry_type": SUBENTRY_TYPE_TTS,
                "title": "Voice",
                "unique_id": "tts:voice",
            },
        ],
    )
    entry.add_to_hass(hass)
    aioclient_mock.get(MODELS_URL, json=models_response)
    aioclient_mock.get(VOICES_URL, json={"data": []})
    assert await async_setup_component(hass, "homeassistant", {})
    assert await hass.config_entries.async_setup(entry.entry_id)
    await hass.async_block_till_done()

    # Act
    diagnostics = await async_get_config_entry_diagnostics(hass, entry)

    # Assert
    assert diagnostics["entry"]["data"][CONF_API_KEY] == REDACTED
    assert diagnostics["entry"]["data"][CONF_API_REGION] == "global"
    subentry = diagnostics["subentries"][0]
    assert subentry["title"] == "Assist"
    assert subentry["subentry_type"] == SUBENTRY_TYPE_CONVERSATION
    assert subentry["data"][CONF_MODEL] == "mistral-5-0-flash"
    assert subentry["data"][CONF_PROMPT] == REDACTED
    tts_subentry = diagnostics["subentries"][1]
    assert tts_subentry["subentry_type"] == SUBENTRY_TYPE_TTS
    assert tts_subentry["data"][CONF_INSTRUCTION] == REDACTED
    assert diagnostics["client"]["cached_models"] == len(models_response["data"])
    # The raw secrets must not appear anywhere in the output
    serialized = json.dumps(diagnostics)
    assert "secret-key" not in serialized
    assert "pirate" not in serialized


async def test_diagnostics_for_not_loaded_entry(
    hass, aioclient_mock, models_response: dict
) -> None:
    """Diagnostics work for an entry that failed setup (no client yet)."""
    # Arrange: the models endpoint fails, so the entry stays in setup retry
    entry = MockConfigEntry(
        domain=DOMAIN,
        data={CONF_API_KEY: "secret-key", CONF_API_REGION: "global"},
        unique_id="test-unique-id",
        subentries_data=[
            {
                "data": {CONF_MODEL: "mistral-5-0-flash"},
                "subentry_type": SUBENTRY_TYPE_CONVERSATION,
                "title": "Assist",
                "unique_id": "conversation:assist",
            }
        ],
    )
    entry.add_to_hass(hass)
    aioclient_mock.get(MODELS_URL, status=500)
    assert await async_setup_component(hass, "homeassistant", {})
    await hass.config_entries.async_setup(entry.entry_id)
    await hass.async_block_till_done()
    assert entry.state is ConfigEntryState.SETUP_RETRY

    # Act: diagnostics must not raise even though no client exists
    diagnostics = await async_get_config_entry_diagnostics(hass, entry)

    # Assert: entry data is redacted and the client section is omitted
    assert diagnostics["entry"]["data"][CONF_API_KEY] == REDACTED
    assert "client" not in diagnostics
    serialized = json.dumps(diagnostics)
    assert "secret-key" not in serialized

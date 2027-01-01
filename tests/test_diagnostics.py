"""Tests for the diagnostics of the Mistral AI integration."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from homeassistant.const import CONF_API_KEY
from homeassistant.setup import async_setup_component
from pytest_homeassistant.common import MockConfigEntry

from custom_components.mistral_ai.const import (
    CONF_API_REGION,
    CONF_MODEL,
    CONF_PROMPT,
    DOMAIN,
    SUBENTRY_TYPE_CONVERSATION,
)
from custom_components.mistral_ai.diagnostics import (
    async_get_config_entry_diagnostics,
)

FIXTURE_PATH = Path(__file__).parent / "fixtures" / "mistral_models.json"
MODELS_URL = "https://api.mistral.ai/v1/models"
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
            }
        ],
    )
    entry.add_to_hass(hass)
    aioclient_mock.get(MODELS_URL, json=models_response)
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
    assert diagnostics["client"]["cached_models"] == len(models_response["data"])
    # The raw secrets must not appear anywhere in the output
    serialized = json.dumps(diagnostics)
    assert "secret-key" not in serialized
    assert "pirate" not in serialized

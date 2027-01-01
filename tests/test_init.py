"""Tests for the Mistral AI integration setup."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from homeassistant.config_entries import ConfigEntryState
from homeassistant.const import CONF_API_KEY
from pytest_homeassistant.common import MockConfigEntry

from custom_components.mistral_ai.api import MistralClient
from custom_components.mistral_ai.const import CONF_API_REGION, DOMAIN

FIXTURE_PATH = Path(__file__).parent / "fixtures" / "mistral_models.json"
MODELS_URL = "https://api.mistral.ai/v1/models"
EU_MODELS_URL = "https://api.eu.mistral.ai/v1/models"


@pytest.fixture
def models_response() -> dict[str, Any]:
    """Load the verified real GET /v1/models response."""
    return json.loads(FIXTURE_PATH.read_text())


def _mock_entry(region: str = "global") -> MockConfigEntry:
    """Build a config entry for setup tests."""
    return MockConfigEntry(
        domain=DOMAIN,
        data={CONF_API_KEY: "test-key", CONF_API_REGION: region},
        unique_id="test-unique-id",
    )


async def test_setup_and_unload_entry(
    hass, aioclient_mock, models_response: dict
) -> None:
    """Setup stores the client in runtime_data; unload succeeds."""
    # Arrange
    entry = _mock_entry()
    entry.add_to_hass(hass)
    aioclient_mock.get(MODELS_URL, json=models_response)

    # Act
    assert await hass.config_entries.async_setup(entry.entry_id)
    await hass.async_block_till_done()

    # Assert
    assert entry.state is ConfigEntryState.LOADED
    assert isinstance(entry.runtime_data, MistralClient)

    # Act
    assert await hass.config_entries.async_unload(entry.entry_id)
    await hass.async_block_till_done()

    # Assert
    assert entry.state is ConfigEntryState.NOT_LOADED


async def test_setup_entry_eu_region(
    hass, aioclient_mock, models_response: dict
) -> None:
    """Setup uses the regional API host from the entry data."""
    # Arrange
    entry = _mock_entry(region="eu")
    entry.add_to_hass(hass)
    aioclient_mock.get(EU_MODELS_URL, json=models_response)

    # Act
    assert await hass.config_entries.async_setup(entry.entry_id)
    await hass.async_block_till_done()

    # Assert
    assert entry.state is ConfigEntryState.LOADED


async def test_setup_entry_auth_error(hass, aioclient_mock) -> None:
    """A rejected key puts the entry into setup error and starts reauth."""
    # Arrange
    entry = _mock_entry()
    entry.add_to_hass(hass)
    aioclient_mock.get(MODELS_URL, status=401)

    # Act
    await hass.config_entries.async_setup(entry.entry_id)
    await hass.async_block_till_done()

    # Assert
    assert entry.state is ConfigEntryState.SETUP_ERROR
    flows = hass.config_entries.flow.async_progress()
    assert any(flow["context"]["source"] == "reauth" for flow in flows)


async def test_setup_entry_server_error_retries(hass, aioclient_mock) -> None:
    """A server error during setup puts the entry into setup retry."""
    # Arrange
    entry = _mock_entry()
    entry.add_to_hass(hass)
    aioclient_mock.get(MODELS_URL, status=500)

    # Act
    await hass.config_entries.async_setup(entry.entry_id)
    await hass.async_block_till_done()

    # Assert
    assert entry.state is ConfigEntryState.SETUP_RETRY


async def test_setup_entry_bad_response_retries(hass, aioclient_mock) -> None:
    """An unparseable response is wrapped as ConfigEntryNotReady."""
    # Arrange
    entry = _mock_entry()
    entry.add_to_hass(hass)
    aioclient_mock.get(MODELS_URL, text="this is not json")

    # Act
    await hass.config_entries.async_setup(entry.entry_id)
    await hass.async_block_till_done()

    # Assert
    assert entry.state is ConfigEntryState.SETUP_RETRY

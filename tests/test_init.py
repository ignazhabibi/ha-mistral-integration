"""Tests for the Connector for Mistral AI integration setup."""

from __future__ import annotations

import json
from pathlib import Path
from types import MappingProxyType
from typing import Any

import pytest
from homeassistant.config_entries import ConfigEntryState, ConfigSubentry
from homeassistant.const import CONF_API_KEY
from homeassistant.helpers import entity_registry as er
from homeassistant.setup import async_setup_component
from pytest_homeassistant.common import MockConfigEntry

from custom_components.mistral_connector.api import MistralClient
from custom_components.mistral_connector.const import (
    CONF_API_REGION,
    CONF_MODEL,
    DOMAIN,
    SUBENTRY_TYPE_AI_TASK,
    SUBENTRY_TYPE_CONVERSATION,
    SUBENTRY_TYPE_STT,
    SUBENTRY_TYPE_TTS,
)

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


async def test_setup_with_subentries_forwards_platforms(
    hass, aioclient_mock, models_response: dict
) -> None:
    """Subentries cause their platforms to be forwarded and entities created."""
    # Arrange
    assert await async_setup_component(hass, "homeassistant", {})
    entry = MockConfigEntry(
        domain=DOMAIN,
        data={CONF_API_KEY: "test-key", CONF_API_REGION: "global"},
        unique_id="test-unique-id",
        subentries_data=[
            {
                "data": {CONF_MODEL: "mistral-5-0-flash"},
                "subentry_type": SUBENTRY_TYPE_CONVERSATION,
                "title": "Assist",
                "unique_id": "conversation:assist",
            },
            {
                "data": {CONF_MODEL: "voxtral-mini-transcribe-3-1"},
                "subentry_type": SUBENTRY_TYPE_STT,
                "title": "Dictation",
                "unique_id": "stt:dictation",
            },
            {
                "data": {CONF_MODEL: "mistral-5-0-flash"},
                "subentry_type": SUBENTRY_TYPE_AI_TASK,
                "title": "Structuring",
                "unique_id": "ai_task:structuring",
            },
            {
                "data": {
                    CONF_MODEL: "voxtral-mini-tts-3-1",
                    "voice": "voice-1",
                },
                "subentry_type": SUBENTRY_TYPE_TTS,
                "title": "Speaker",
                "unique_id": "tts:speaker",
            },
        ],
    )
    entry.add_to_hass(hass)
    aioclient_mock.get(MODELS_URL, json=models_response)

    # Act
    assert await hass.config_entries.async_setup(entry.entry_id)
    await hass.async_block_till_done()

    # Assert
    assert entry.state is ConfigEntryState.LOADED
    registry = er.async_get(hass)
    subentry_ids = list(entry.subentries)
    assert (
        registry.async_get_entity_id("conversation", DOMAIN, subentry_ids[0])
        is not None
    )
    assert registry.async_get_entity_id("stt", DOMAIN, subentry_ids[1]) is not None
    assert registry.async_get_entity_id("ai_task", DOMAIN, subentry_ids[2]) is not None
    assert registry.async_get_entity_id("tts", DOMAIN, subentry_ids[3]) is not None

    # Act: unload removes the platform entities from the state machine
    entity_id = registry.async_get_entity_id("conversation", DOMAIN, subentry_ids[0])
    assert entity_id is not None
    assert await hass.config_entries.async_unload(entry.entry_id)
    await hass.async_block_till_done()

    # Assert
    assert entry.state is ConfigEntryState.NOT_LOADED
    # RestoreEntity keeps an unavailable restored state after unload
    state = hass.states.get(entity_id)
    assert state is not None
    assert state.state == "unavailable"


async def test_subentry_change_reloads_entry(
    hass, aioclient_mock, models_response: dict
) -> None:
    """Adding a subentry triggers a reload via the update listener."""
    # Arrange
    assert await async_setup_component(hass, "homeassistant", {})
    entry = MockConfigEntry(
        domain=DOMAIN,
        data={CONF_API_KEY: "test-key", CONF_API_REGION: "global"},
        unique_id="test-unique-id",
    )
    entry.add_to_hass(hass)
    aioclient_mock.get(MODELS_URL, json=models_response)
    assert await hass.config_entries.async_setup(entry.entry_id)
    await hass.async_block_till_done()
    assert entry.state is ConfigEntryState.LOADED

    # Act: add a subentry after setup
    hass.config_entries.async_add_subentry(
        entry,
        ConfigSubentry(
            data=MappingProxyType({CONF_MODEL: "mistral-5-0-flash"}),
            subentry_type=SUBENTRY_TYPE_CONVERSATION,
            title="Assist",
            unique_id="conversation:assist",
        ),
    )
    await hass.async_block_till_done()

    # Assert: the reload created the entity for the new subentry
    assert entry.state is ConfigEntryState.LOADED
    subentry_id = next(iter(entry.subentries))
    assert (
        er.async_get(hass).async_get_entity_id("conversation", DOMAIN, subentry_id)
        is not None
    )


async def test_subentry_removal_removes_entity(
    hass, aioclient_mock, models_response: dict
) -> None:
    """Deleting the last subentry of a type removes its entity."""
    # Arrange
    entry = MockConfigEntry(
        domain=DOMAIN,
        data={CONF_API_KEY: "test-key", CONF_API_REGION: "global"},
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
    aioclient_mock.get(MODELS_URL, json=models_response)
    assert await async_setup_component(hass, "homeassistant", {})
    assert await hass.config_entries.async_setup(entry.entry_id)
    await hass.async_block_till_done()
    subentry_id = next(iter(entry.subentries))
    entity_id = er.async_get(hass).async_get_entity_id(
        "conversation", DOMAIN, subentry_id
    )
    assert entity_id is not None
    assert hass.states.get(entity_id) is not None

    # Act: delete the only conversation subentry
    hass.config_entries.async_remove_subentry(entry, subentry_id)
    await hass.async_block_till_done()

    # Assert: the reload unloaded the platform and removed the entity state
    assert entry.state is ConfigEntryState.LOADED
    state = hass.states.get(entity_id)
    assert state is None or state.state == "unavailable"

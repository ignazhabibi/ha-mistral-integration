"""Tests for the repairs issues of the Connector for Mistral AI integration."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from homeassistant.const import CONF_API_KEY
from homeassistant.helpers import issue_registry as ir
from homeassistant.setup import async_setup_component
from pytest_homeassistant.common import MockConfigEntry

from custom_components.mistral_connector.const import (
    CONF_API_REGION,
    CONF_MODEL,
    DOMAIN,
    SUBENTRY_TYPE_CONVERSATION,
    SUBENTRY_TYPE_STT,
)
from custom_components.mistral_connector.repairs import async_check_subentry_models

FIXTURE_PATH = Path(__file__).parent / "fixtures" / "mistral_models.json"
MODELS_URL = "https://api.mistral.ai/v1/models"


@pytest.fixture
def models_response() -> dict[str, Any]:
    """Load the verified real GET /v1/models response."""
    return json.loads(FIXTURE_PATH.read_text())


def _entry(
    model_id: str, subentry_type: str = SUBENTRY_TYPE_CONVERSATION
) -> MockConfigEntry:
    """Build a config entry with one subentry using the given model."""
    return MockConfigEntry(
        domain=DOMAIN,
        data={CONF_API_KEY: "test-key", CONF_API_REGION: "global"},
        unique_id="test-unique-id",
        subentries_data=[
            {
                "data": {CONF_MODEL: model_id},
                "subentry_type": subentry_type,
                "title": "Assist",
                "unique_id": f"{subentry_type}:assist",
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


def _issue(hass, issue_id: str) -> ir.IssueEntry | None:
    """Return the issue entry for an issue ID."""
    return ir.async_get(hass).async_get_issue(DOMAIN, issue_id)


async def test_no_issue_for_available_model(
    hass, aioclient_mock, models_response: dict
) -> None:
    """An available, non-deprecated model creates no issue."""
    # Arrange
    entry = _entry("mistral-5-0-flash")
    await _setup(hass, aioclient_mock, models_response, entry)
    subentry_id = next(iter(entry.subentries))

    # Act & Assert
    assert _issue(hass, f"model_gone_{subentry_id}") is None
    assert _issue(hass, f"model_deprecated_{subentry_id}") is None


async def test_issue_for_disappeared_model(
    hass, aioclient_mock, models_response: dict
) -> None:
    """A model that is not in the API list creates a model_gone issue."""
    # Arrange
    entry = _entry("gone-model")
    await _setup(hass, aioclient_mock, models_response, entry)
    subentry_id = next(iter(entry.subentries))

    # Act
    issue = _issue(hass, f"model_gone_{subentry_id}")

    # Assert
    assert issue is not None
    assert issue.severity is ir.IssueSeverity.WARNING
    assert issue.translation_key == "model_gone"
    assert issue.translation_placeholders == {
        "model": "gone-model",
        "name": "Assist",
    }
    assert issue.config_subentry_id == subentry_id
    assert _issue(hass, f"model_deprecated_{subentry_id}") is None


async def test_issue_for_deprecated_model(
    hass, aioclient_mock, models_response: dict
) -> None:
    """A deprecated model creates a model_deprecated issue with successor."""
    # Arrange: voxtral-mini-2602 is deprecated with a replacement in the fixture
    entry = _entry("voxtral-mini-2602", SUBENTRY_TYPE_STT)
    await _setup(hass, aioclient_mock, models_response, entry)
    subentry_id = next(iter(entry.subentries))

    # Act
    issue = _issue(hass, f"model_deprecated_{subentry_id}")

    # Assert
    assert issue is not None
    assert issue.translation_key == "model_deprecated_replacement"
    assert issue.translation_placeholders == {
        "model": "voxtral-mini-2602",
        "name": "Assist",
        "replacement": "voxtral-mini-transcribe-3",
    }
    assert _issue(hass, f"model_gone_{subentry_id}") is None


async def test_issue_for_deprecated_model_without_replacement(
    hass, aioclient_mock, models_response: dict
) -> None:
    """A deprecated model without successor uses the plain deprecated issue."""
    # Arrange: deprecation without a replacement model
    no_replacement = json.loads(json.dumps(models_response))
    for model in no_replacement["data"]:
        if model["id"] == "voxtral-mini-2602":
            model["deprecation_replacement_model"] = None
    entry = _entry("voxtral-mini-2602", SUBENTRY_TYPE_STT)
    await _setup(hass, aioclient_mock, no_replacement, entry)
    subentry_id = next(iter(entry.subentries))

    # Act
    issue = _issue(hass, f"model_deprecated_{subentry_id}")

    # Assert
    assert issue is not None
    assert issue.translation_key == "model_deprecated"
    assert issue.translation_placeholders == {
        "model": "voxtral-mini-2602",
        "name": "Assist",
    }


async def test_issue_cleared_when_model_available_again(
    hass, aioclient_mock, models_response: dict
) -> None:
    """A model_gone issue is cleared when the model reappears on reload."""
    # Arrange: set up with a model list that does not contain the model
    reduced = {
        "object": "list",
        "data": [
            model
            for model in models_response["data"]
            if model["id"] != "mistral-5-0-flash"
        ],
    }
    entry = _entry("mistral-5-0-flash")
    await _setup(hass, aioclient_mock, reduced, entry)
    subentry_id = next(iter(entry.subentries))
    assert _issue(hass, f"model_gone_{subentry_id}") is not None

    # Act: reload with the full model list
    aioclient_mock.clear_requests()
    aioclient_mock.get(MODELS_URL, json=models_response)
    await hass.config_entries.async_reload(entry.entry_id)
    await hass.async_block_till_done()

    # Assert
    assert _issue(hass, f"model_gone_{subentry_id}") is None


async def test_deprecated_issue_cleared_when_deprecation_lifted(
    hass, aioclient_mock, models_response: dict
) -> None:
    """A model_deprecated issue is cleared when the model is not deprecated."""
    # Arrange: set up with a deprecated model
    entry = _entry("voxtral-mini-2602", SUBENTRY_TYPE_STT)
    await _setup(hass, aioclient_mock, models_response, entry)
    subentry_id = next(iter(entry.subentries))
    assert _issue(hass, f"model_deprecated_{subentry_id}") is not None

    # Act: reload with a model list where the model is not deprecated
    lifted = json.loads(json.dumps(models_response))
    for model in lifted["data"]:
        if model["id"] == "voxtral-mini-2602":
            model["deprecation"] = None
            model["deprecation_replacement_model"] = None
    aioclient_mock.clear_requests()
    aioclient_mock.get(MODELS_URL, json=lifted)
    await hass.config_entries.async_reload(entry.entry_id)
    await hass.async_block_till_done()

    # Assert
    assert _issue(hass, f"model_deprecated_{subentry_id}") is None


async def test_subentry_without_model_is_skipped(hass, models_response: dict) -> None:
    """A subentry without a model key is skipped without creating issues."""
    # Arrange: an entry that is not set up, with a subentry lacking a model
    entry = MockConfigEntry(
        domain=DOMAIN,
        data={CONF_API_KEY: "test-key", CONF_API_REGION: "global"},
        unique_id="test-unique-id",
        subentries_data=[
            {
                "data": {},
                "subentry_type": SUBENTRY_TYPE_CONVERSATION,
                "title": "Broken",
                "unique_id": "conversation:broken",
            }
        ],
    )
    entry.add_to_hass(hass)
    models = models_response["data"]

    # Act: run the check directly (no setup needed for this defensive path)
    async_check_subentry_models(hass, entry, models)

    # Assert: no issue was created for the broken subentry
    subentry_id = next(iter(entry.subentries))
    assert _issue(hass, f"model_gone_{subentry_id}") is None
    assert _issue(hass, f"model_deprecated_{subentry_id}") is None

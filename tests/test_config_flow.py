"""Tests for the Mistral AI config flow."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
from homeassistant.const import CONF_API_KEY
from homeassistant.data_entry_flow import FlowResultType
from pytest_homeassistant.common import MockConfigEntry

from custom_components.mistral_connector.config_flow import _unique_id_for_key
from custom_components.mistral_connector.const import CONF_API_REGION, DOMAIN

FIXTURE_PATH = Path(__file__).parent / "fixtures" / "mistral_models.json"
MODELS_URL = "https://api.mistral.ai/v1/models"
EU_MODELS_URL = "https://api.eu.mistral.ai/v1/models"


@pytest.fixture
def models_response() -> dict[str, Any]:
    """Load the verified real GET /v1/models response."""
    return json.loads(FIXTURE_PATH.read_text())


async def test_user_flow_form(hass) -> None:
    """The user step shows the API key and region form."""
    # Act
    result = await hass.config_entries.flow.async_init(
        DOMAIN, context={"source": "user"}
    )

    # Assert
    assert result["type"] is FlowResultType.FORM
    assert result["step_id"] == "user"
    assert result["errors"] == {}
    fields = {str(key) for key in result["data_schema"].schema}
    assert fields == {CONF_API_KEY, CONF_API_REGION}


async def test_user_flow_success(hass, aioclient_mock, models_response: dict) -> None:
    """A valid key creates the entry; a missing region defaults to global."""
    # Arrange
    aioclient_mock.get(MODELS_URL, json=models_response)
    result = await hass.config_entries.flow.async_init(
        DOMAIN, context={"source": "user"}
    )

    # Act
    result = await hass.config_entries.flow.async_configure(
        result["flow_id"], {CONF_API_KEY: "test-key"}
    )

    # Assert
    assert result["type"] is FlowResultType.CREATE_ENTRY
    assert result["data"] == {CONF_API_KEY: "test-key", CONF_API_REGION: "global"}
    assert result["title"] == "Connector for Mistral AI"


async def test_user_flow_success_eu_region(
    hass, aioclient_mock, models_response: dict
) -> None:
    """The selected region determines the API host used for validation."""
    # Arrange
    aioclient_mock.get(EU_MODELS_URL, json=models_response)
    result = await hass.config_entries.flow.async_init(
        DOMAIN, context={"source": "user"}
    )

    # Act
    result = await hass.config_entries.flow.async_configure(
        result["flow_id"], {CONF_API_KEY: "test-key", CONF_API_REGION: "eu"}
    )

    # Assert
    assert result["type"] is FlowResultType.CREATE_ENTRY
    assert result["data"][CONF_API_REGION] == "eu"


async def test_user_flow_invalid_auth(hass, aioclient_mock) -> None:
    """A rejected key shows the invalid_auth error on the key field."""
    # Arrange
    aioclient_mock.get(MODELS_URL, status=401)
    result = await hass.config_entries.flow.async_init(
        DOMAIN, context={"source": "user"}
    )

    # Act
    result = await hass.config_entries.flow.async_configure(
        result["flow_id"], {CONF_API_KEY: "bad-key"}
    )

    # Assert
    assert result["type"] is FlowResultType.FORM
    assert result["errors"] == {CONF_API_KEY: "invalid_auth"}


async def test_user_flow_cannot_connect(hass, aioclient_mock) -> None:
    """An unreachable API shows the cannot_connect error on the base."""
    # Arrange
    aioclient_mock.get(MODELS_URL, status=500)
    result = await hass.config_entries.flow.async_init(
        DOMAIN, context={"source": "user"}
    )

    # Act
    result = await hass.config_entries.flow.async_configure(
        result["flow_id"], {CONF_API_KEY: "test-key"}
    )

    # Assert
    assert result["type"] is FlowResultType.FORM
    assert result["errors"] == {"base": "cannot_connect"}


async def test_user_flow_duplicate_key(
    hass, aioclient_mock, models_response: dict
) -> None:
    """The same API key cannot be configured twice."""
    # Arrange
    aioclient_mock.get(MODELS_URL, json=models_response)
    result = await hass.config_entries.flow.async_init(
        DOMAIN, context={"source": "user"}
    )
    await hass.config_entries.flow.async_configure(
        result["flow_id"], {CONF_API_KEY: "test-key"}
    )
    result = await hass.config_entries.flow.async_init(
        DOMAIN, context={"source": "user"}
    )

    # Act
    result = await hass.config_entries.flow.async_configure(
        result["flow_id"], {CONF_API_KEY: "test-key"}
    )

    # Assert
    assert result["type"] is FlowResultType.ABORT
    assert result["reason"] == "already_configured"


async def test_reauth_flow_success(hass, aioclient_mock, models_response: dict) -> None:
    """Reauth updates the API key of the existing entry."""
    # Arrange
    entry = MockConfigEntry(
        domain=DOMAIN,
        data={CONF_API_KEY: "old-key", CONF_API_REGION: "global"},
        unique_id=_unique_id_for_key("old-key"),
    )
    entry.add_to_hass(hass)
    aioclient_mock.get(MODELS_URL, json=models_response)
    result = await hass.config_entries.flow.async_init(
        DOMAIN,
        context={"source": "reauth", "entry_id": entry.entry_id},
        data=entry.data,
    )
    assert result["type"] is FlowResultType.FORM
    assert result["step_id"] == "reauth_confirm"

    # Act
    result = await hass.config_entries.flow.async_configure(
        result["flow_id"], {CONF_API_KEY: "new-key"}
    )

    # Assert
    assert result["type"] is FlowResultType.ABORT
    assert result["reason"] == "reauth_successful"
    assert entry.data[CONF_API_KEY] == "new-key"
    assert entry.unique_id == _unique_id_for_key("new-key")


async def test_reauth_flow_invalid_auth(hass, aioclient_mock) -> None:
    """Reauth with a rejected key shows the invalid_auth error."""
    # Arrange
    entry = MockConfigEntry(
        domain=DOMAIN,
        data={CONF_API_KEY: "old-key", CONF_API_REGION: "global"},
        unique_id=_unique_id_for_key("old-key"),
    )
    entry.add_to_hass(hass)
    aioclient_mock.get(MODELS_URL, status=401)
    result = await hass.config_entries.flow.async_init(
        DOMAIN,
        context={"source": "reauth", "entry_id": entry.entry_id},
        data=entry.data,
    )

    # Act
    result = await hass.config_entries.flow.async_configure(
        result["flow_id"], {CONF_API_KEY: "bad-key"}
    )

    # Assert
    assert result["type"] is FlowResultType.FORM
    assert result["errors"] == {CONF_API_KEY: "invalid_auth"}


async def test_reauth_flow_cannot_connect(hass, aioclient_mock) -> None:
    """Reauth against an unreachable API shows the cannot_connect error."""
    # Arrange
    entry = MockConfigEntry(
        domain=DOMAIN,
        data={CONF_API_KEY: "old-key", CONF_API_REGION: "global"},
        unique_id=_unique_id_for_key("old-key"),
    )
    entry.add_to_hass(hass)
    aioclient_mock.get(MODELS_URL, status=500)
    result = await hass.config_entries.flow.async_init(
        DOMAIN,
        context={"source": "reauth", "entry_id": entry.entry_id},
        data=entry.data,
    )

    # Act
    result = await hass.config_entries.flow.async_configure(
        result["flow_id"], {CONF_API_KEY: "new-key"}
    )

    # Assert
    assert result["type"] is FlowResultType.FORM
    assert result["errors"] == {"base": "cannot_connect"}


def test_unique_id_is_key_hash() -> None:
    """The unique ID is a hash of the key, never the key itself."""
    # Act
    unique_id = _unique_id_for_key("secret-key")

    # Assert
    assert unique_id == hashlib.sha256(b"secret-key").hexdigest()
    assert "secret-key" not in unique_id


def _reauth_entry(key: str = "old-key") -> MockConfigEntry:
    """Build a config entry for reauth tests."""
    return MockConfigEntry(
        domain=DOMAIN,
        data={CONF_API_KEY: key, CONF_API_REGION: "global"},
        unique_id=_unique_id_for_key(key),
    )


async def _start_reauth(hass, entry: MockConfigEntry) -> dict[str, Any]:
    """Start a reauth flow for an entry and return the first result."""
    return await hass.config_entries.flow.async_init(
        DOMAIN,
        context={"source": "reauth", "entry_id": entry.entry_id},
        data=entry.data,
    )


async def test_reauth_flow_same_key(
    hass, aioclient_mock, models_response: dict
) -> None:
    """Reauth with the same key succeeds instead of aborting."""
    # Arrange
    entry = _reauth_entry("same-key")
    entry.add_to_hass(hass)
    aioclient_mock.get(MODELS_URL, json=models_response)
    result = await _start_reauth(hass, entry)

    # Act
    result = await hass.config_entries.flow.async_configure(
        result["flow_id"], {CONF_API_KEY: "same-key"}
    )

    # Assert
    assert result["type"] is FlowResultType.ABORT
    assert result["reason"] == "reauth_successful"
    assert entry.data[CONF_API_KEY] == "same-key"


async def test_reauth_flow_key_of_other_entry(
    hass, aioclient_mock, models_response: dict
) -> None:
    """Reauth with another entry's key shows a form error, entry unchanged."""
    # Arrange
    other = _reauth_entry("other-key")
    other.add_to_hass(hass)
    entry = _reauth_entry("old-key")
    entry.add_to_hass(hass)
    result = await _start_reauth(hass, entry)

    # Act
    result = await hass.config_entries.flow.async_configure(
        result["flow_id"], {CONF_API_KEY: "other-key"}
    )

    # Assert
    assert result["type"] is FlowResultType.FORM
    assert result["errors"] == {"base": "already_configured"}
    assert entry.data[CONF_API_KEY] == "old-key"
    assert entry.unique_id == _unique_id_for_key("old-key")
    assert aioclient_mock.call_count == 0


async def test_reauth_flow_region_change(
    hass, aioclient_mock, models_response: dict
) -> None:
    """Reauth validates against the submitted region and stores it."""
    # Arrange
    entry = _reauth_entry("old-key")
    entry.add_to_hass(hass)
    aioclient_mock.get(EU_MODELS_URL, json=models_response)
    result = await _start_reauth(hass, entry)

    # Act
    result = await hass.config_entries.flow.async_configure(
        result["flow_id"], {CONF_API_KEY: "new-key", CONF_API_REGION: "eu"}
    )

    # Assert
    assert result["type"] is FlowResultType.ABORT
    assert result["reason"] == "reauth_successful"
    assert entry.data[CONF_API_REGION] == "eu"
    assert entry.data[CONF_API_KEY] == "new-key"


async def test_user_flow_empty_key(hass, aioclient_mock) -> None:
    """An empty key is rejected without calling the API."""
    # Arrange
    result = await hass.config_entries.flow.async_init(
        DOMAIN, context={"source": "user"}
    )

    # Act
    result = await hass.config_entries.flow.async_configure(
        result["flow_id"], {CONF_API_KEY: "   "}
    )

    # Assert
    assert result["type"] is FlowResultType.FORM
    assert result["errors"] == {CONF_API_KEY: "invalid_auth"}
    assert aioclient_mock.call_count == 0


async def test_user_flow_error_keeps_region(
    hass, aioclient_mock, models_response: dict
) -> None:
    """A validation error re-shows the form with the chosen region."""
    # Arrange
    aioclient_mock.get(EU_MODELS_URL, status=401)
    result = await hass.config_entries.flow.async_init(
        DOMAIN, context={"source": "user"}
    )

    # Act
    result = await hass.config_entries.flow.async_configure(
        result["flow_id"], {CONF_API_KEY: "bad-key", CONF_API_REGION: "eu"}
    )

    # Assert
    assert result["type"] is FlowResultType.FORM
    assert result["errors"] == {CONF_API_KEY: "invalid_auth"}
    region_field = {
        str(key): key.default()
        for key in result["data_schema"].schema
        if str(key) == CONF_API_REGION
    }
    assert region_field[CONF_API_REGION] == "eu"


async def test_user_flow_form_snapshot(hass, snapshot) -> None:
    """The user form matches the snapshot."""
    # Act
    result = await hass.config_entries.flow.async_init(
        DOMAIN, context={"source": "user"}
    )

    # Assert
    assert result["type"] is FlowResultType.FORM
    assert {
        "step_id": result["step_id"],
        "errors": result["errors"],
        "fields": sorted(str(key) for key in result["data_schema"].schema),
    } == snapshot


async def test_reconfigure_flow_success(
    hass, aioclient_mock, models_response: dict
) -> None:
    """Reconfigure updates key, region and unique_id of the entry."""
    # Arrange
    entry = MockConfigEntry(
        domain=DOMAIN,
        data={CONF_API_KEY: "old-key", CONF_API_REGION: "global"},
        unique_id=_unique_id_for_key("old-key"),
    )
    entry.add_to_hass(hass)
    aioclient_mock.get(MODELS_URL, json=models_response)
    aioclient_mock.get(EU_MODELS_URL, json=models_response)
    result = await hass.config_entries.flow.async_init(
        DOMAIN,
        context={"source": "reconfigure", "entry_id": entry.entry_id},
    )
    assert result["type"] is FlowResultType.FORM
    assert result["step_id"] == "reconfigure"

    # Act
    result = await hass.config_entries.flow.async_configure(
        result["flow_id"], {CONF_API_KEY: "new-key", CONF_API_REGION: "eu"}
    )

    # Assert
    assert result["type"] is FlowResultType.ABORT
    assert result["reason"] == "reconfigure_successful"
    assert entry.data[CONF_API_KEY] == "new-key"
    assert entry.data[CONF_API_REGION] == "eu"
    assert entry.unique_id == _unique_id_for_key("new-key")


async def test_reconfigure_flow_key_of_other_entry(
    hass, aioclient_mock, models_response: dict
) -> None:
    """Reconfigure with another entry's key shows a form error."""
    # Arrange
    other = MockConfigEntry(
        domain=DOMAIN,
        data={CONF_API_KEY: "other-key", CONF_API_REGION: "global"},
        unique_id=_unique_id_for_key("other-key"),
    )
    other.add_to_hass(hass)
    entry = MockConfigEntry(
        domain=DOMAIN,
        data={CONF_API_KEY: "old-key", CONF_API_REGION: "global"},
        unique_id=_unique_id_for_key("old-key"),
    )
    entry.add_to_hass(hass)
    aioclient_mock.get(MODELS_URL, json=models_response)
    result = await hass.config_entries.flow.async_init(
        DOMAIN,
        context={"source": "reconfigure", "entry_id": entry.entry_id},
    )

    # Act
    result = await hass.config_entries.flow.async_configure(
        result["flow_id"], {CONF_API_KEY: "other-key"}
    )

    # Assert
    assert result["type"] is FlowResultType.FORM
    assert result["errors"] == {"base": "already_configured"}
    assert entry.data[CONF_API_KEY] == "old-key"


async def test_reconfigure_flow_invalid_auth(hass, aioclient_mock) -> None:
    """Reconfigure with a rejected key shows the invalid_auth error."""
    # Arrange
    entry = MockConfigEntry(
        domain=DOMAIN,
        data={CONF_API_KEY: "old-key", CONF_API_REGION: "global"},
        unique_id=_unique_id_for_key("old-key"),
    )
    entry.add_to_hass(hass)
    aioclient_mock.get(MODELS_URL, status=401)
    result = await hass.config_entries.flow.async_init(
        DOMAIN,
        context={"source": "reconfigure", "entry_id": entry.entry_id},
    )

    # Act
    result = await hass.config_entries.flow.async_configure(
        result["flow_id"], {CONF_API_KEY: "bad-key"}
    )

    # Assert
    assert result["type"] is FlowResultType.FORM
    assert result["errors"] == {CONF_API_KEY: "invalid_auth"}
    assert entry.data[CONF_API_KEY] == "old-key"


@pytest.mark.parametrize("source", ["reauth", "reconfigure"])
@pytest.mark.parametrize("loaded", [True, False])
async def test_new_credentials_reload_once(
    hass,
    aioclient_mock,
    models_response: dict,
    caplog: pytest.LogCaptureFixture,
    *,
    source: str,
    loaded: bool,
) -> None:
    """New credentials set the entry up exactly once, loaded or not."""
    # Arrange
    entry = _reauth_entry()
    entry.add_to_hass(hass)
    if loaded:
        aioclient_mock.get(MODELS_URL, json=models_response)
        assert await hass.config_entries.async_setup(entry.entry_id)
        await hass.async_block_till_done()
    else:
        aioclient_mock.get(MODELS_URL, status=500)
        assert not await hass.config_entries.async_setup(entry.entry_id)
        aioclient_mock.clear_requests()
        aioclient_mock.get(MODELS_URL, json=models_response)
    result = await hass.config_entries.flow.async_init(
        DOMAIN,
        context={"source": source, "entry_id": entry.entry_id},
        data=dict(entry.data) if source == "reauth" else None,
    )

    # Act
    with patch(
        "custom_components.mistral_connector.async_setup_entry", return_value=True
    ) as setup_entry:
        result = await hass.config_entries.flow.async_configure(
            result["flow_id"], {CONF_API_KEY: "new-key", CONF_API_REGION: "global"}
        )
        await hass.async_block_till_done()

    # Assert
    assert result["reason"] == f"{source}_successful"
    assert entry.data[CONF_API_KEY] == "new-key"
    assert setup_entry.call_count == 1
    assert "has an update listener" not in caplog.text

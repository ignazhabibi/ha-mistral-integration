"""Tests for the Mistral AI AI task entity."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import probatio
import pytest
from homeassistant.components.ai_task import GenDataTask
from homeassistant.components.conversation import ChatLog, UserContent
from homeassistant.const import CONF_API_KEY
from homeassistant.exceptions import HomeAssistantError
from homeassistant.helpers import entity_registry as er, selector
from homeassistant.setup import async_setup_component
from pytest_homeassistant.common import MockConfigEntry

from custom_components.mistral_connector.ai_task import MistralAITaskEntity
from custom_components.mistral_connector.const import (
    CONF_API_REGION,
    CONF_MODEL,
    DOMAIN,
    SUBENTRY_TYPE_AI_TASK,
)

FIXTURE_PATH = Path(__file__).parent / "fixtures" / "mistral_models.json"
MODELS_URL = "https://api.mistral.ai/v1/models"
CHAT_URL = "https://api.mistral.ai/v1/chat/completions"


@pytest.fixture
def models_response() -> dict[str, Any]:
    """Load the verified real GET /v1/models response."""
    return json.loads(FIXTURE_PATH.read_text())


def _entry(subentry_data: dict[str, Any]) -> MockConfigEntry:
    """Build a config entry with one AI task subentry."""
    return MockConfigEntry(
        domain=DOMAIN,
        data={CONF_API_KEY: "test-key", CONF_API_REGION: "global"},
        unique_id="test-unique-id",
        subentries_data=[
            {
                "data": subentry_data,
                "subentry_type": SUBENTRY_TYPE_AI_TASK,
                "title": "Structuring",
                "unique_id": "ai_task:structuring",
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


def _entity(entry: MockConfigEntry, hass) -> MistralAITaskEntity:
    """Build the AI task entity for the entry's first subentry."""
    subentry = next(iter(entry.subentries.values()))
    entity = MistralAITaskEntity(entry, subentry)
    entity.hass = hass
    entity.entity_id = "ai_task.structuring"
    return entity


def _chat_log(hass, text: str = "Generate data") -> ChatLog:
    """Build a chat log with one user message."""
    chat_log = ChatLog(hass=hass, conversation_id="test-conversation")
    chat_log.content.append(UserContent(content=text))
    return chat_log


async def test_ai_task_entity_created(
    hass, aioclient_mock, models_response: dict
) -> None:
    """Setting up an entry with an AI task subentry creates the entity."""
    # Arrange
    entry = _entry({CONF_MODEL: "mistral-5-0-flash"})
    await _setup(hass, aioclient_mock, models_response, entry)
    subentry_id = next(iter(entry.subentries))

    # Act
    entity_id = er.async_get(hass).async_get_entity_id("ai_task", DOMAIN, subentry_id)

    # Assert
    assert entity_id is not None
    assert hass.states.get(entity_id) is not None


async def test_generate_data_plain_text(
    hass, aioclient_mock, models_response: dict
) -> None:
    """Without a structure the raw text is returned as data."""
    # Arrange
    entry = _entry({CONF_MODEL: "mistral-5-0-flash"})
    await _setup(hass, aioclient_mock, models_response, entry)
    entity = _entity(entry, hass)
    aioclient_mock.post(
        CHAT_URL,
        json={"choices": [{"message": {"role": "assistant", "content": "free text"}}]},
    )
    task = GenDataTask(name="test", instructions="Generate data")

    # Act
    result = await entity._async_generate_data(task, _chat_log(hass))

    # Assert
    assert result.conversation_id == "test-conversation"
    assert result.data == "free text"
    _, _, data, _ = aioclient_mock.mock_calls[-1]
    assert "response_format" not in data


async def test_generate_data_content_blocks(
    hass, aioclient_mock, models_response: dict
) -> None:
    """Block-list content is reduced to its text blocks for the result."""
    # Arrange
    entry = _entry({CONF_MODEL: "mistral-5-0-flash"})
    await _setup(hass, aioclient_mock, models_response, entry)
    entity = _entity(entry, hass)
    aioclient_mock.post(
        CHAT_URL,
        json={
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": [
                            {
                                "type": "thinking",
                                "thinking": [{"type": "text", "text": "Let me think"}],
                            },
                            {"type": "text", "text": "free text"},
                        ],
                    }
                }
            ]
        },
    )
    task = GenDataTask(name="test", instructions="Generate data")

    # Act
    result = await entity._async_generate_data(task, _chat_log(hass))

    # Assert
    assert result.data == "free text"


async def test_generate_data_with_structure(
    hass, aioclient_mock, models_response: dict
) -> None:
    """A structure is sent as JSON schema and the answer is parsed."""
    # Arrange
    entry = _entry({CONF_MODEL: "mistral-5-0-flash"})
    await _setup(hass, aioclient_mock, models_response, entry)
    entity = _entity(entry, hass)
    aioclient_mock.post(
        CHAT_URL,
        json={
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": '{"name": "Kitchen", "on": true}',
                    }
                }
            ]
        },
    )
    task = GenDataTask(
        name="Light state",
        instructions="Generate data",
        structure=probatio.Schema(
            {
                probatio.Required("name"): str,
                probatio.Required("on"): bool,
            }
        ),
    )

    # Act
    result = await entity._async_generate_data(task, _chat_log(hass))

    # Assert
    assert result.data == {"name": "Kitchen", "on": True}
    _, _, data, _ = aioclient_mock.mock_calls[-1]
    assert data["response_format"]["type"] == "json_schema"
    assert data["response_format"]["json_schema"]["name"] == "Light_state"
    schema = data["response_format"]["json_schema"]["schema"]
    assert set(schema["properties"]) == {"name", "on"}


async def test_generate_data_with_selector_structure(
    hass, aioclient_mock, models_response: dict
) -> None:
    """Selector-valued structure fields convert via the fallback serializer.

    The AI task service wraps every structure field in a selector instance.
    Without a serializer the schema conversion raises a TypeError on the
    unhashable selector and the whole task fails.
    """
    # Arrange
    entry = _entry({CONF_MODEL: "mistral-5-0-flash"})
    await _setup(hass, aioclient_mock, models_response, entry)
    entity = _entity(entry, hass)
    aioclient_mock.post(
        CHAT_URL,
        json={
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": '{"name": "Kitchen", "domain": "light"}',
                    }
                }
            ]
        },
    )
    task = GenDataTask(
        name="Light state",
        instructions="Generate data",
        structure=probatio.Schema(
            {
                probatio.Required("name"): selector.TextSelector(),
                probatio.Required("domain"): selector.SelectSelector(
                    selector.SelectSelectorConfig(options=["light", "switch"])
                ),
            }
        ),
    )

    # Act
    result = await entity._async_generate_data(task, _chat_log(hass))

    # Assert: the task completes and the selectors converted to JSON schema
    assert result.data == {"name": "Kitchen", "domain": "light"}
    _, _, data, _ = aioclient_mock.mock_calls[-1]
    schema = data["response_format"]["json_schema"]["schema"]
    assert schema["properties"]["name"]["type"] == "string"
    assert schema["properties"]["domain"] == {
        "type": "string",
        "enum": ["light", "switch"],
    }


async def test_generate_data_invalid_json(
    hass, aioclient_mock, models_response: dict
) -> None:
    """Invalid JSON for a structured task raises a speakable error."""
    # Arrange
    entry = _entry({CONF_MODEL: "mistral-5-0-flash"})
    await _setup(hass, aioclient_mock, models_response, entry)
    entity = _entity(entry, hass)
    aioclient_mock.post(
        CHAT_URL,
        json={"choices": [{"message": {"role": "assistant", "content": "not json"}}]},
    )
    task = GenDataTask(
        name="test",
        instructions="Generate data",
        structure=probatio.Schema({probatio.Required("name"): str}),
    )

    # Act & Assert
    with pytest.raises(HomeAssistantError, match="invalid JSON"):
        await entity._async_generate_data(task, _chat_log(hass))


async def test_generate_data_api_error(
    hass, aioclient_mock, models_response: dict
) -> None:
    """A Mistral API error surfaces as a HomeAssistantError."""
    # Arrange
    entry = _entry({CONF_MODEL: "mistral-5-0-flash"})
    await _setup(hass, aioclient_mock, models_response, entry)
    entity = _entity(entry, hass)
    aioclient_mock.post(CHAT_URL, status=500)
    task = GenDataTask(name="test", instructions="Generate data")

    # Act & Assert
    with pytest.raises(HomeAssistantError):
        await entity._async_generate_data(task, _chat_log(hass))


async def test_generate_data_model_gone(
    hass,
    aioclient_mock,
    models_response: dict,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A vanished model raises a speakable error."""
    # Arrange
    entry = _entry({CONF_MODEL: "mistral-5-0-flash"})
    await _setup(hass, aioclient_mock, models_response, entry)
    entity = _entity(entry, hass)
    monkeypatch.setattr(entry.runtime_data, "get_cached_models", lambda: [])
    task = GenDataTask(name="test", instructions="Generate data")

    # Act & Assert
    with pytest.raises(HomeAssistantError, match="no longer available"):
        await entity._async_generate_data(task, _chat_log(hass))


async def test_generate_data_bad_response_structure(
    hass, aioclient_mock, models_response: dict
) -> None:
    """A malformed chat completion response raises a speakable error."""
    # Arrange
    entry = _entry({CONF_MODEL: "mistral-5-0-flash"})
    await _setup(hass, aioclient_mock, models_response, entry)
    entity = _entity(entry, hass)
    aioclient_mock.post(CHAT_URL, json={"unexpected": True})
    task = GenDataTask(name="test", instructions="Generate data")

    # Act & Assert
    with pytest.raises(HomeAssistantError, match="response structure"):
        await entity._async_generate_data(task, _chat_log(hass))


async def test_generate_data_strips_code_fences(
    hass, aioclient_mock, models_response: dict
) -> None:
    """Markdown code fences around the JSON answer are stripped."""
    # Arrange
    entry = _entry({CONF_MODEL: "mistral-5-0-flash"})
    await _setup(hass, aioclient_mock, models_response, entry)
    entity = _entity(entry, hass)
    aioclient_mock.post(
        CHAT_URL,
        json={
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": '```json\n{"name": "Kitchen"}\n```',
                    }
                }
            ]
        },
    )
    task = GenDataTask(
        name="test",
        instructions="Generate data",
        structure=probatio.Schema({probatio.Required("name"): str}),
    )

    # Act
    result = await entity._async_generate_data(task, _chat_log(hass))

    # Assert
    assert result.data == {"name": "Kitchen"}


async def test_generate_data_auth_error_starts_reauth(
    hass, aioclient_mock, models_response: dict
) -> None:
    """A runtime 401 starts the reauth flow and raises a speakable error."""
    # Arrange
    entry = _entry({CONF_MODEL: "mistral-5-0-flash"})
    await _setup(hass, aioclient_mock, models_response, entry)
    entity = _entity(entry, hass)
    aioclient_mock.post(CHAT_URL, status=401)
    task = GenDataTask(name="test", instructions="Generate data")

    # Act & Assert
    with pytest.raises(HomeAssistantError, match="reauthentication"):
        await entity._async_generate_data(task, _chat_log(hass))
    flows = hass.config_entries.flow.async_progress()
    assert any(flow["context"]["source"] == "reauth" for flow in flows)


@pytest.mark.parametrize(
    "structure", [None, probatio.Schema({probatio.Required("name"): str})]
)
async def test_generate_data_truncated(
    hass, aioclient_mock, models_response: dict, structure: probatio.Schema | None
) -> None:
    """A truncated answer fails the task and names the token limit."""
    # Arrange
    entry = _entry({CONF_MODEL: "mistral-5-0-flash"})
    await _setup(hass, aioclient_mock, models_response, entry)
    aioclient_mock.post(
        CHAT_URL,
        json={
            "choices": [
                {
                    "message": {"role": "assistant", "content": '{"name": "li'},
                    "finish_reason": "length",
                }
            ]
        },
    )
    task = GenDataTask(name="test", instructions="Generate data", structure=structure)

    # Act & Assert
    with pytest.raises(HomeAssistantError, match="maximum response tokens"):
        await _entity(entry, hass)._async_generate_data(task, _chat_log(hass))

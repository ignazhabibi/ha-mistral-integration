"""Tests for the Mistral AI conversation entity."""

from __future__ import annotations

import json
from collections.abc import AsyncGenerator
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import probatio
import pytest
from homeassistant.components.conversation import (
    ConversationEntityFeature,
    ConversationInput,
)
from homeassistant.const import CONF_API_KEY, CONF_LLM_HASS_API
from homeassistant.core import Context
from homeassistant.exceptions import HomeAssistantError
from homeassistant.helpers import entity_registry as er, llm, selector
from homeassistant.setup import async_setup_component
from pytest_homeassistant.common import MockConfigEntry
from pytest_homeassistant.test_util.aiohttp import AiohttpClientMockResponse

from custom_components.mistral_connector.const import (
    CONF_API_REGION,
    CONF_MODEL,
    CONF_STREAMING,
    DOMAIN,
    SUBENTRY_TYPE_CONVERSATION,
)
from custom_components.mistral_connector.conversation import MistralConversationEntity

FIXTURE_PATH = Path(__file__).parent / "fixtures" / "mistral_models.json"
MODELS_URL = "https://api.mistral.ai/v1/models"
CHAT_URL = "https://api.mistral.ai/v1/chat/completions"


@pytest.fixture
def models_response() -> dict[str, Any]:
    """Load the verified real GET /v1/models response."""
    return json.loads(FIXTURE_PATH.read_text())


def _entry(subentry_data: dict[str, Any]) -> MockConfigEntry:
    """Build a config entry with one conversation subentry."""
    return MockConfigEntry(
        domain=DOMAIN,
        data={CONF_API_KEY: "test-key", CONF_API_REGION: "global"},
        unique_id="test-unique-id",
        subentries_data=[
            {
                "data": subentry_data,
                "subentry_type": SUBENTRY_TYPE_CONVERSATION,
                "title": "Assist",
                "unique_id": "conversation:assist",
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


def _entity(entry: MockConfigEntry, hass) -> MistralConversationEntity:
    """Build the conversation entity for the entry's first subentry."""
    subentry = next(iter(entry.subentries.values()))
    entity = MistralConversationEntity(entry, subentry)
    entity.hass = hass
    entity.entity_id = "conversation.assist"
    return entity


def _user_input(text: str = "Hi") -> ConversationInput:
    """Build a conversation input."""
    return ConversationInput(
        text=text,
        context=Context(),
        conversation_id=None,
        device_id=None,
        satellite_id=None,
        language="en",
        agent_id="conversation.assist",
    )


async def test_conversation_entity_created(
    hass, aioclient_mock, models_response: dict
) -> None:
    """Setting up an entry with a conversation subentry creates the entity."""
    # Arrange
    entry = _entry({CONF_MODEL: "mistral-5-0-flash"})
    await _setup(hass, aioclient_mock, models_response, entry)
    subentry_id = next(iter(entry.subentries))

    # Act
    entity_id = er.async_get(hass).async_get_entity_id(
        "conversation", DOMAIN, subentry_id
    )

    # Assert
    assert entity_id is not None
    state = hass.states.get(entity_id)
    assert state is not None
    assert state.name == "Assist"


async def test_handle_message_non_streaming(
    hass, aioclient_mock, models_response: dict
) -> None:
    """A non-streaming turn returns the assistant text as speech."""
    # Arrange
    entry = _entry({CONF_MODEL: "mistral-5-0-flash", CONF_STREAMING: False})
    await _setup(hass, aioclient_mock, models_response, entry)
    entity = _entity(entry, hass)
    aioclient_mock.post(
        CHAT_URL,
        json={
            "choices": [{"message": {"role": "assistant", "content": "Hello there"}}]
        },
    )

    # Act
    result = await entity.internal_async_process(_user_input())

    # Assert
    assert result.response.speech["plain"]["speech"] == "Hello there"
    _, _, data, _ = aioclient_mock.mock_calls[-1]
    assert data["model"] == "mistral-5-0-flash"
    assert data["messages"][0]["role"] == "system"
    assert data["messages"][-1] == {"role": "user", "content": "Hi"}
    assert "tools" not in data


async def test_handle_message_streaming(
    hass, aioclient_mock, models_response: dict
) -> None:
    """A streaming turn concatenates the content deltas."""
    # Arrange
    entry = _entry({CONF_MODEL: "mistral-5-0-flash", CONF_STREAMING: True})
    await _setup(hass, aioclient_mock, models_response, entry)
    entity = _entity(entry, hass)
    sse = (
        'data: {"choices": [{"delta": {"content": "Hello"}}]}\n\n'
        'data: {"choices": [{"delta": {"content": " there"}}]}\n\n'
        'data: {"choices": [{"delta": {}, "finish_reason": "stop"}]}\n\n'
        "data: [DONE]\n\n"
    )
    aioclient_mock.post(CHAT_URL, text=sse)

    # Act
    result = await entity.internal_async_process(_user_input())

    # Assert
    assert result.response.speech["plain"]["speech"] == "Hello there"


async def test_handle_message_non_streaming_content_blocks(
    hass, aioclient_mock, models_response: dict
) -> None:
    """Block-list content yields only its text blocks as speech."""
    # Arrange
    entry = _entry({CONF_MODEL: "mistral-5-0-flash", CONF_STREAMING: False})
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
                                "thinking": [
                                    {"type": "text", "text": "I need to respond"}
                                ],
                            },
                            {"type": "text", "text": "Hallo! Mir geht's gut."},
                        ],
                    }
                }
            ]
        },
    )

    # Act
    result = await entity.internal_async_process(_user_input())

    # Assert: no thinking repr in the spoken answer
    assert result.response.speech["plain"]["speech"] == "Hallo! Mir geht's gut."


async def test_handle_message_streaming_content_blocks(
    hass, aioclient_mock, models_response: dict
) -> None:
    """Streaming deltas with block-list content never leak thinking reprs."""
    # Arrange
    entry = _entry({CONF_MODEL: "mistral-5-0-flash", CONF_STREAMING: True})
    await _setup(hass, aioclient_mock, models_response, entry)
    entity = _entity(entry, hass)
    blocks = [
        {
            "type": "thinking",
            "thinking": [{"type": "text", "text": "I need to respond"}],
        },
        {"type": "text", "text": "Hallo! Mir"},
    ]
    followup = json.dumps({"choices": [{"delta": {"content": " geht's gut"}}]})
    sse = (
        f"data: {json.dumps({'choices': [{'delta': {'content': blocks}}]})}\n\n"
        f"data: {followup}\n\n"
        'data: {"choices": [{"delta": {}, "finish_reason": "stop"}]}\n\n'
        "data: [DONE]\n\n"
    )
    aioclient_mock.post(CHAT_URL, text=sse)

    # Act
    result = await entity.internal_async_process(_user_input())

    # Assert
    speech = result.response.speech["plain"]["speech"]
    assert speech == "Hallo! Mir geht's gut"
    assert "thinking" not in speech


async def test_handle_message_tool_call_loop(
    hass, aioclient_mock, models_response: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Tool calls are executed by Home Assistant and fed back to Mistral."""
    # Arrange: a fake LLM API whose tool call returns a fixed result
    fake_api = SimpleNamespace(
        api_prompt="",
        tools=[
            SimpleNamespace(
                name="HassTurnOn",
                description="Turn on a device",
                parameters=probatio.Schema({}),
            )
        ],
        async_call_tool=AsyncMock(return_value=llm.ToolResult(data={"state": "on"})),
        custom_serializer=None,
    )
    monkeypatch.setattr(llm, "async_get_api", AsyncMock(return_value=fake_api))
    entry = _entry(
        {
            CONF_MODEL: "mistral-5-0-flash",
            CONF_STREAMING: False,
            CONF_LLM_HASS_API: "assist",
        }
    )
    await _setup(hass, aioclient_mock, models_response, entry)
    entity = _entity(entry, hass)

    calls = 0

    async def _responses(method: str, url: Any, data: Any) -> Any:
        """Return the tool call first, then the final answer."""
        nonlocal calls
        calls += 1
        if calls == 1:
            return AiohttpClientMockResponse(
                method,
                url,
                json={
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": None,
                                "tool_calls": [
                                    {
                                        "id": "call-1",
                                        "type": "function",
                                        "function": {
                                            "name": "HassTurnOn",
                                            "arguments": '{"name": "light"}',
                                        },
                                    }
                                ],
                            }
                        }
                    ]
                },
            )
        return AiohttpClientMockResponse(
            method,
            url,
            json={
                "choices": [
                    {"message": {"role": "assistant", "content": "Light is on"}}
                ]
            },
        )

    aioclient_mock.post(CHAT_URL, side_effect=_responses)

    # Act
    result = await entity.internal_async_process(_user_input("Turn on the light"))

    # Assert
    assert result.response.speech["plain"]["speech"] == "Light is on"
    assert fake_api.async_call_tool.call_count == 1
    # Models GET + two chat completions (tool call round, final answer)
    assert len(aioclient_mock.mock_calls) == 3
    _, _, second_payload, _ = aioclient_mock.mock_calls[2]
    tool_messages = [m for m in second_payload["messages"] if m["role"] == "tool"]
    assert tool_messages[0]["tool_call_id"] == "call-1"
    assert json.loads(tool_messages[0]["content"]) == {"state": "on"}
    assert second_payload["tools"][0]["function"]["name"] == "HassTurnOn"


async def test_handle_message_tool_call_loop_replays_thinking(
    hass, aioclient_mock, models_response: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Thinking blocks are captured and replayed in the next round."""
    # Arrange: a fake LLM API whose tool call returns a fixed result
    fake_api = SimpleNamespace(
        api_prompt="",
        tools=[
            SimpleNamespace(
                name="HassTurnOn",
                description="Turn on a device",
                parameters=probatio.Schema({}),
            )
        ],
        async_call_tool=AsyncMock(return_value=llm.ToolResult(data={"state": "on"})),
        custom_serializer=None,
    )
    monkeypatch.setattr(llm, "async_get_api", AsyncMock(return_value=fake_api))
    entry = _entry(
        {
            CONF_MODEL: "mistral-5-0-flash",
            CONF_STREAMING: False,
            CONF_LLM_HASS_API: "assist",
        }
    )
    await _setup(hass, aioclient_mock, models_response, entry)
    entity = _entity(entry, hass)

    calls = 0

    async def _responses(method: str, url: Any, data: Any) -> Any:
        """Return thinking + tool call first, then the final answer."""
        nonlocal calls
        calls += 1
        if calls == 1:
            return AiohttpClientMockResponse(
                method,
                url,
                json={
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": [
                                    {
                                        "type": "thinking",
                                        "thinking": [
                                            {
                                                "type": "text",
                                                "text": "I should turn on the light",
                                            }
                                        ],
                                    },
                                    {"type": "text", "text": "I'll turn it on"},
                                ],
                                "tool_calls": [
                                    {
                                        "id": "call-1",
                                        "type": "function",
                                        "function": {
                                            "name": "HassTurnOn",
                                            "arguments": '{"name": "light"}',
                                        },
                                    }
                                ],
                            }
                        }
                    ]
                },
            )
        return AiohttpClientMockResponse(
            method,
            url,
            json={
                "choices": [
                    {"message": {"role": "assistant", "content": "Light is on"}}
                ]
            },
        )

    aioclient_mock.post(CHAT_URL, side_effect=_responses)

    # Act
    result = await entity.internal_async_process(_user_input("Turn on the light"))

    # Assert: the spoken answer is clean text only
    assert result.response.speech["plain"]["speech"] == "Light is on"
    # The second request replays the assistant message with exactly one
    # leading ThinkChunk followed by the text block (Mistral docs)
    _, _, second_payload, _ = aioclient_mock.mock_calls[2]
    assistant = [m for m in second_payload["messages"] if m["role"] == "assistant"]
    assert assistant[0]["content"] == [
        {
            "type": "thinking",
            "thinking": [{"type": "text", "text": "I should turn on the light"}],
        },
        {"type": "text", "text": "I'll turn it on"},
    ]


async def test_translate_stream_thinking_blocks(
    hass, aioclient_mock, models_response: dict
) -> None:
    """Streaming deltas split block content into text and thinking."""
    # Arrange
    entry = _entry({CONF_MODEL: "mistral-5-0-flash"})
    await _setup(hass, aioclient_mock, models_response, entry)
    entity = _entity(entry, hass)

    async def _chunks() -> AsyncGenerator[dict[str, Any]]:
        yield {
            "choices": [
                {
                    "delta": {
                        "content": [
                            {
                                "type": "thinking",
                                "thinking": [{"type": "text", "text": "let me think"}],
                            },
                            {"type": "text", "text": "Hello"},
                        ]
                    }
                }
            ]
        }
        yield {"choices": [{"delta": {"content": " there"}}]}

    # Act
    deltas = [delta async for delta in entity._translate_stream(_chunks())]

    # Assert: text and thinking travel in separate fields
    assert deltas == [
        {"role": "assistant"},
        {"content": "Hello", "thinking_content": "let me think"},
        {"content": " there"},
    ]


async def test_tool_call_loop_with_selector_parameters(
    hass, aioclient_mock, models_response: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Tools with selector parameters convert via the API custom serializer.

    Integration-defined tools can carry selector instances in their parameter
    schemas. Without passing the LLM API's custom serializer to the schema
    conversion, probatio raises a TypeError on the unhashable selector and the
    whole conversation fails.
    """
    # Arrange: a fake LLM API whose tool parameters contain a SelectSelector
    fake_api = SimpleNamespace(
        api_prompt="",
        tools=[
            SimpleNamespace(
                name="HassTurnOn",
                description="Turn on a device",
                parameters=probatio.Schema(
                    {
                        probatio.Required("domain"): selector.SelectSelector(
                            selector.SelectSelectorConfig(
                                options=["light", "switch"],
                                mode=selector.SelectSelectorMode.DROPDOWN,
                            )
                        ),
                    }
                ),
            )
        ],
        async_call_tool=AsyncMock(return_value=llm.ToolResult(data={"state": "on"})),
        custom_serializer=llm.selector_serializer,
    )
    monkeypatch.setattr(llm, "async_get_api", AsyncMock(return_value=fake_api))
    entry = _entry(
        {
            CONF_MODEL: "mistral-5-0-flash",
            CONF_STREAMING: False,
            CONF_LLM_HASS_API: "assist",
        }
    )
    await _setup(hass, aioclient_mock, models_response, entry)
    entity = _entity(entry, hass)

    calls = 0

    async def _responses(method: str, url: Any, data: Any) -> Any:
        """Return the tool call first, then the final answer."""
        nonlocal calls
        calls += 1
        if calls == 1:
            return AiohttpClientMockResponse(
                method,
                url,
                json={
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": None,
                                "tool_calls": [
                                    {
                                        "id": "call-1",
                                        "type": "function",
                                        "function": {
                                            "name": "HassTurnOn",
                                            "arguments": '{"domain": "light"}',
                                        },
                                    }
                                ],
                            }
                        }
                    ]
                },
            )
        return AiohttpClientMockResponse(
            method,
            url,
            json={
                "choices": [
                    {"message": {"role": "assistant", "content": "Light is on"}}
                ]
            },
        )

    aioclient_mock.post(CHAT_URL, side_effect=_responses)

    # Act
    result = await entity.internal_async_process(_user_input("Turn on the light"))

    # Assert: the conversation completes and the selector converted to an enum
    assert result.response.speech["plain"]["speech"] == "Light is on"
    _, _, first_payload, _ = aioclient_mock.mock_calls[1]
    assert first_payload["tools"][0]["function"]["parameters"]["properties"][
        "domain"
    ] == {"type": "string", "enum": ["light", "switch"]}


async def test_handle_message_api_error(
    hass, aioclient_mock, models_response: dict
) -> None:
    """A Mistral API error surfaces as a HomeAssistantError."""
    # Arrange
    entry = _entry({CONF_MODEL: "mistral-5-0-flash", CONF_STREAMING: False})
    await _setup(hass, aioclient_mock, models_response, entry)
    entity = _entity(entry, hass)
    aioclient_mock.post(CHAT_URL, status=500)

    # Act & Assert
    with pytest.raises(HomeAssistantError):
        await entity.internal_async_process(_user_input())


async def test_handle_message_model_gone(
    hass,
    aioclient_mock,
    models_response: dict,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A vanished model raises a speakable error."""
    # Arrange
    entry = _entry({CONF_MODEL: "mistral-5-0-flash", CONF_STREAMING: False})
    await _setup(hass, aioclient_mock, models_response, entry)
    entity = _entity(entry, hass)
    monkeypatch.setattr(entry.runtime_data, "get_cached_models", lambda: [])

    # Act & Assert
    with pytest.raises(HomeAssistantError, match="no longer available"):
        await entity.internal_async_process(_user_input())


async def test_handle_message_empty_response(
    hass, aioclient_mock, models_response: dict
) -> None:
    """An empty assistant response raises a speakable error."""
    # Arrange
    entry = _entry({CONF_MODEL: "mistral-5-0-flash", CONF_STREAMING: False})
    await _setup(hass, aioclient_mock, models_response, entry)
    entity = _entity(entry, hass)
    aioclient_mock.post(
        CHAT_URL,
        json={"choices": [{"message": {"role": "assistant", "content": ""}}]},
    )

    # Act & Assert
    with pytest.raises(HomeAssistantError, match="empty response"):
        await entity.internal_async_process(_user_input())


async def test_translate_stream_deltas(
    hass, aioclient_mock, models_response: dict
) -> None:
    """Stream translation maps content, thinking and tool call fragments."""
    # Arrange
    entry = _entry({CONF_MODEL: "mistral-5-0-flash"})
    await _setup(hass, aioclient_mock, models_response, entry)
    entity = _entity(entry, hass)

    async def _chunks() -> AsyncGenerator[dict[str, Any]]:
        yield {"choices": [{"delta": {"content": "Hi", "reasoning_content": "think"}}]}
        yield {
            "choices": [
                {
                    "delta": {
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": "call-1",
                                "function": {
                                    "name": "HassTurnOn",
                                    "arguments": '{"name":',
                                },
                            }
                        ]
                    }
                }
            ]
        }
        yield {
            "choices": [
                {
                    "delta": {
                        "tool_calls": [
                            {"index": 0, "function": {"arguments": ' "light"}'}}
                        ]
                    }
                }
            ]
        }
        yield {"choices": [{"delta": {}, "finish_reason": "tool_calls"}]}

    # Act
    deltas = [delta async for delta in entity._translate_stream(_chunks())]

    # Assert
    assert deltas[0] == {"role": "assistant"}
    assert deltas[1].get("content") == "Hi"
    assert deltas[1].get("thinking_content") == "think"
    tool_calls = deltas[-1].get("tool_calls")
    assert tool_calls is not None
    assert tool_calls[0].tool_name == "HassTurnOn"
    assert tool_calls[0].tool_args == {"name": "light"}
    assert tool_calls[0].id == "call-1"


async def test_translate_stream_skips_empty_chunks(
    hass, aioclient_mock, models_response: dict
) -> None:
    """Chunks without choices or delta produce no deltas."""
    # Arrange
    entry = _entry({CONF_MODEL: "mistral-5-0-flash"})
    await _setup(hass, aioclient_mock, models_response, entry)
    entity = _entity(entry, hass)

    async def _chunks() -> AsyncGenerator[dict[str, Any]]:
        yield {"id": "chunk-without-choices"}
        yield {"choices": []}
        yield {"choices": [{"delta": {}}]}

    # Act
    deltas = [delta async for delta in entity._translate_stream(_chunks())]

    # Assert
    assert deltas == []


async def test_supported_languages(hass, aioclient_mock, models_response: dict) -> None:
    """The entity supports all languages."""
    # Arrange
    entry = _entry({CONF_MODEL: "mistral-5-0-flash"})
    await _setup(hass, aioclient_mock, models_response, entry)
    entity = _entity(entry, hass)

    # Act & Assert
    assert entity.supported_languages == "*"


async def test_too_many_tool_call_rounds(
    hass,
    aioclient_mock,
    models_response: dict,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Endless tool calls abort with a speakable error."""
    # Arrange: a single allowed round that always requests another tool call
    monkeypatch.setattr(
        "custom_components.mistral_connector.conversation.MAX_TOOL_CALL_ROUNDS", 1
    )
    fake_api = SimpleNamespace(
        api_prompt="",
        tools=[],
        async_call_tool=AsyncMock(return_value=llm.ToolResult(data={})),
        custom_serializer=None,
    )
    monkeypatch.setattr(llm, "async_get_api", AsyncMock(return_value=fake_api))
    entry = _entry(
        {
            CONF_MODEL: "mistral-5-0-flash",
            CONF_STREAMING: False,
            CONF_LLM_HASS_API: "assist",
        }
    )
    await _setup(hass, aioclient_mock, models_response, entry)
    entity = _entity(entry, hass)
    aioclient_mock.post(
        CHAT_URL,
        json={
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "call-1",
                                "type": "function",
                                "function": {"name": "T", "arguments": "{}"},
                            }
                        ],
                    }
                }
            ]
        },
    )

    # Act & Assert
    with pytest.raises(HomeAssistantError, match="Too many tool call rounds"):
        await entity.internal_async_process(_user_input())


async def test_translate_stream_defensive_branches(
    hass, aioclient_mock, models_response: dict
) -> None:
    """Malformed stream chunks are skipped or raise speakable errors."""
    # Arrange
    entry = _entry({CONF_MODEL: "mistral-5-0-flash"})
    await _setup(hass, aioclient_mock, models_response, entry)
    entity = _entity(entry, hass)

    async def _chunks() -> AsyncGenerator[dict[str, Any]]:
        # Non-dict choice and non-dict tool call are skipped
        yield {"choices": ["not-a-dict"]}
        yield {
            "choices": [
                {"delta": {"tool_calls": ["not-a-dict", {"function": {"name": "T"}}]}}
            ]
        }
        # Tool call without index defaults to index 0
        yield {"choices": [{"delta": {}, "finish_reason": "tool_calls"}]}

    # Act
    deltas = [delta async for delta in entity._translate_stream(_chunks())]

    # Assert: the role and one delta with the accumulated tool call
    assert len(deltas) == 2
    assert deltas[0] == {"role": "assistant"}
    tool_calls = deltas[1].get("tool_calls")
    assert tool_calls is not None
    assert tool_calls[0].tool_name == "T"
    assert tool_calls[0].tool_args == {}


async def test_translate_stream_invalid_tool_arguments(
    hass, aioclient_mock, models_response: dict
) -> None:
    """Invalid streamed tool arguments raise a speakable error."""
    # Arrange
    entry = _entry({CONF_MODEL: "mistral-5-0-flash"})
    await _setup(hass, aioclient_mock, models_response, entry)
    entity = _entity(entry, hass)

    async def _chunks() -> AsyncGenerator[dict[str, Any]]:
        yield {
            "choices": [
                {
                    "delta": {
                        "tool_calls": [
                            {"index": 0, "function": {"name": "T", "arguments": "x"}}
                        ]
                    },
                    "finish_reason": "tool_calls",
                }
            ]
        }

    # Act & Assert
    with pytest.raises(HomeAssistantError, match="tool call arguments"):
        _ = [delta async for delta in entity._translate_stream(_chunks())]


async def test_translate_stream_non_dict_tool_arguments(
    hass, aioclient_mock, models_response: dict
) -> None:
    """Non-object streamed tool arguments raise a speakable error."""
    # Arrange
    entry = _entry({CONF_MODEL: "mistral-5-0-flash"})
    await _setup(hass, aioclient_mock, models_response, entry)
    entity = _entity(entry, hass)

    async def _chunks() -> AsyncGenerator[dict[str, Any]]:
        yield {
            "choices": [
                {
                    "delta": {
                        "tool_calls": [
                            {
                                "index": 0,
                                "function": {"name": "T", "arguments": '"text"'},
                            }
                        ]
                    },
                    "finish_reason": "tool_calls",
                }
            ]
        }

    # Act & Assert
    with pytest.raises(HomeAssistantError, match="tool call arguments"):
        _ = [delta async for delta in entity._translate_stream(_chunks())]


async def test_handle_message_streaming_tool_call_loop(
    hass, aioclient_mock, models_response: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A streaming turn executes tool calls and feeds results back."""
    # Arrange
    fake_api = SimpleNamespace(
        api_prompt="",
        tools=[
            SimpleNamespace(
                name="HassTurnOn",
                description="Turn on a device",
                parameters=probatio.Schema({}),
            )
        ],
        async_call_tool=AsyncMock(return_value=llm.ToolResult(data={"state": "on"})),
        custom_serializer=None,
    )
    monkeypatch.setattr(llm, "async_get_api", AsyncMock(return_value=fake_api))
    entry = _entry(
        {
            CONF_MODEL: "mistral-5-0-flash",
            CONF_STREAMING: True,
            CONF_LLM_HASS_API: "assist",
        }
    )
    await _setup(hass, aioclient_mock, models_response, entry)
    entity = _entity(entry, hass)

    tool_call_sse = (
        'data: {"choices": [{"delta": {"tool_calls": [{"index": 0, "id": "call-1", '
        '"function": {"name": "HassTurnOn", "arguments": "{\\"name\\": \\"light\\"}"}}]}}]}\n\n'
        'data: {"choices": [{"delta": {}, "finish_reason": "tool_calls"}]}\n\n'
        "data: [DONE]\n\n"
    )
    final_sse = (
        'data: {"choices": [{"delta": {"content": "Light is on"}}]}\n\n'
        'data: {"choices": [{"delta": {}, "finish_reason": "stop"}]}\n\n'
        "data: [DONE]\n\n"
    )
    calls = 0

    async def _responses(method: str, url: Any, data: Any) -> Any:
        nonlocal calls
        calls += 1
        return AiohttpClientMockResponse(
            method, url, text=tool_call_sse if calls == 1 else final_sse
        )

    aioclient_mock.post(CHAT_URL, side_effect=_responses)

    # Act
    result = await entity.internal_async_process(_user_input("Turn on the light"))

    # Assert
    assert result.response.speech["plain"]["speech"] == "Light is on"
    assert fake_api.async_call_tool.call_count == 1
    assert calls == 2


async def test_no_stale_answer_on_empty_followup_turn(
    hass, aioclient_mock, models_response: dict
) -> None:
    """An empty answer in a later turn must not repeat a previous answer."""
    # Arrange
    entry = _entry({CONF_MODEL: "mistral-5-0-flash", CONF_STREAMING: False})
    await _setup(hass, aioclient_mock, models_response, entry)
    entity = _entity(entry, hass)
    calls = 0

    async def _responses(method: str, url: Any, data: Any) -> Any:
        nonlocal calls
        calls += 1
        content = "Old answer" if calls == 1 else ""
        return AiohttpClientMockResponse(
            method,
            url,
            json={"choices": [{"message": {"role": "assistant", "content": content}}]},
        )

    aioclient_mock.post(CHAT_URL, side_effect=_responses)

    # Act: first turn answers normally
    first = _user_input("First question")
    first.conversation_id = "persistent-conversation"
    result = await entity.internal_async_process(first)
    assert result.response.speech["plain"]["speech"] == "Old answer"

    # Act: second turn in the same conversation returns empty content
    second = _user_input("Second question")
    second.conversation_id = "persistent-conversation"

    # Assert: speakable error instead of the stale first answer
    with pytest.raises(HomeAssistantError, match="empty response"):
        await entity.internal_async_process(second)


async def test_control_feature_only_with_llm_api(
    hass, aioclient_mock, models_response: dict
) -> None:
    """CONTROL is advertised only when a LLM API is configured."""
    # Arrange
    with_api = _entry({CONF_MODEL: "mistral-5-0-flash", CONF_LLM_HASS_API: "assist"})
    await _setup(hass, aioclient_mock, models_response, with_api)
    entity_with_api = _entity(with_api, hass)

    without_api = _entry({CONF_MODEL: "mistral-5-0-flash"})
    without_api.add_to_hass(hass)
    entity_without_api = _entity(without_api, hass)

    # Act & Assert
    assert entity_with_api.supported_features == ConversationEntityFeature.CONTROL
    assert entity_without_api.supported_features == ConversationEntityFeature(0)


async def test_runtime_auth_error_starts_reauth(
    hass, aioclient_mock, models_response: dict
) -> None:
    """A runtime 401 starts the reauth flow and raises a speakable error."""
    # Arrange
    entry = _entry({CONF_MODEL: "mistral-5-0-flash", CONF_STREAMING: False})
    await _setup(hass, aioclient_mock, models_response, entry)
    entity = _entity(entry, hass)
    aioclient_mock.post(CHAT_URL, status=401)

    # Act & Assert
    with pytest.raises(HomeAssistantError, match="reauthentication"):
        await entity.internal_async_process(_user_input())
    flows = hass.config_entries.flow.async_progress()
    assert any(flow["context"]["source"] == "reauth" for flow in flows)


async def test_tool_calls_without_llm_api_speakable_error(
    hass, aioclient_mock, models_response: dict
) -> None:
    """Tool calls without a configured LLM API raise a speakable error."""
    # Arrange: opt-out agent (no LLM API) whose model still requests tools
    entry = _entry({CONF_MODEL: "mistral-5-0-flash", CONF_STREAMING: False})
    await _setup(hass, aioclient_mock, models_response, entry)
    entity = _entity(entry, hass)
    aioclient_mock.post(
        CHAT_URL,
        json={
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "call-1",
                                "type": "function",
                                "function": {"name": "T", "arguments": "{}"},
                            }
                        ],
                    }
                }
            ]
        },
    )

    # Act & Assert
    with pytest.raises(HomeAssistantError, match="no Home Assistant LLM API"):
        await entity.internal_async_process(_user_input())


async def test_translate_stream_flushes_pending_tool_calls(
    hass, aioclient_mock, models_response: dict
) -> None:
    """Tool calls are flushed at stream end even without a finish reason."""
    # Arrange
    entry = _entry({CONF_MODEL: "mistral-5-0-flash"})
    await _setup(hass, aioclient_mock, models_response, entry)
    entity = _entity(entry, hass)

    async def _chunks() -> AsyncGenerator[dict[str, Any]]:
        yield {
            "choices": [
                {
                    "delta": {
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": "call-1",
                                "function": {"name": "T", "arguments": "{}"},
                            }
                        ]
                    }
                }
            ]
        }
        # Stream ends without a finish_reason chunk

    # Act
    deltas = [delta async for delta in entity._translate_stream(_chunks())]

    # Assert: the pending tool call is flushed as a final delta
    assert len(deltas) == 2
    assert deltas[0] == {"role": "assistant"}
    tool_calls = deltas[1].get("tool_calls")
    assert tool_calls is not None
    assert tool_calls[0].tool_name == "T"


async def test_entity_linked_to_config_subentry(
    hass, aioclient_mock, models_response: dict
) -> None:
    """Registry entries carry the config_subentry_id of their subentry."""
    # Arrange
    entry = _entry({CONF_MODEL: "mistral-5-0-flash"})
    await _setup(hass, aioclient_mock, models_response, entry)
    subentry_id = next(iter(entry.subentries))
    entity_id = er.async_get(hass).async_get_entity_id(
        "conversation", DOMAIN, subentry_id
    )
    assert entity_id is not None

    # Act
    registry_entry = er.async_get(hass).async_get(entity_id)

    # Assert
    assert registry_entry is not None
    assert registry_entry.config_subentry_id == subentry_id


async def test_streaming_tool_calls_without_llm_api_speakable_error(
    hass, aioclient_mock, models_response: dict
) -> None:
    """Streaming tool calls without a LLM API raise a speakable error."""
    # Arrange: opt-out agent (no LLM API) in streaming mode
    entry = _entry({CONF_MODEL: "mistral-5-0-flash", CONF_STREAMING: True})
    await _setup(hass, aioclient_mock, models_response, entry)
    entity = _entity(entry, hass)
    sse = (
        'data: {"choices": [{"delta": {"tool_calls": [{"index": 0, "id": "call-1", '
        '"function": {"name": "T", "arguments": "{}"}}]}}]}\n\n'
        'data: {"choices": [{"delta": {}, "finish_reason": "tool_calls"}]}\n\n'
        "data: [DONE]\n\n"
    )
    aioclient_mock.post(CHAT_URL, text=sse)

    # Act & Assert
    with pytest.raises(HomeAssistantError, match="no Home Assistant LLM API"):
        await entity.internal_async_process(_user_input())


def _mock_answer(
    aioclient_mock, message: dict[str, Any], finish_reason: str, *, streaming: bool
) -> None:
    """Mock one chat answer in the streaming or non-streaming format."""
    if streaming:
        chunks = [
            {"choices": [{"delta": message}]},
            {"choices": [{"delta": {}, "finish_reason": finish_reason}]},
        ]
        frames = [f"data: {json.dumps(chunk)}\n\n" for chunk in chunks]
        aioclient_mock.post(CHAT_URL, text="".join([*frames, "data: [DONE]\n\n"]))
        return
    aioclient_mock.post(
        CHAT_URL,
        json={"choices": [{"message": message, "finish_reason": finish_reason}]},
    )


@pytest.mark.parametrize("streaming", [True, False])
@pytest.mark.parametrize(
    ("answer", "continues"), [("Which room?", True), ("Done.", False)]
)
async def test_result_continues_conversation(
    hass,
    aioclient_mock,
    models_response: dict,
    *,
    streaming: bool,
    answer: str,
    continues: bool,
) -> None:
    """The result has a conversation ID and keeps listening after a question."""
    # Arrange: the caller passes no conversation ID
    entry = _entry({CONF_MODEL: "mistral-5-0-flash", CONF_STREAMING: streaming})
    await _setup(hass, aioclient_mock, models_response, entry)
    _mock_answer(aioclient_mock, {"content": answer}, "stop", streaming=streaming)

    # Act
    result = await _entity(entry, hass).internal_async_process(_user_input())

    # Assert
    assert result.conversation_id
    assert result.continue_conversation is continues
    assert result.response.speech["plain"]["speech"] == answer


@pytest.mark.parametrize("streaming", [True, False])
async def test_truncated_answer_keeps_text(
    hass,
    aioclient_mock,
    models_response: dict,
    caplog: pytest.LogCaptureFixture,
    streaming: bool,
) -> None:
    """Partial text is returned, and the log names the cause but not the text."""
    # Arrange
    entry = _entry({CONF_MODEL: "mistral-5-0-flash", CONF_STREAMING: streaming})
    await _setup(hass, aioclient_mock, models_response, entry)
    _mock_answer(
        aioclient_mock, {"content": "Partial text"}, "length", streaming=streaming
    )

    # Act
    result = await _entity(entry, hass).internal_async_process(_user_input())

    # Assert
    assert result.response.speech["plain"]["speech"] == "Partial text"
    warnings = [
        record.getMessage()
        for record in caplog.records
        if record.name == "custom_components.mistral_connector.conversation"
    ]
    assert len(warnings) == 1
    assert "maximum response tokens" in warnings[0]
    assert "Partial text" not in warnings[0]


@pytest.mark.parametrize("streaming", [True, False])
@pytest.mark.parametrize(
    "message",
    [
        {
            "content": [
                {"type": "thinking", "thinking": [{"type": "text", "text": "x"}]}
            ]
        },
        {
            "tool_calls": [
                {
                    "index": 0,
                    "id": "call-1",
                    "function": {"name": "HassTurnOn", "arguments": '{"name": "li'},
                }
            ]
        },
    ],
    ids=["only-thinking", "incomplete-tool-call"],
)
async def test_truncated_answer_without_text(
    hass,
    aioclient_mock,
    models_response: dict,
    streaming: bool,
    message: dict[str, Any],
) -> None:
    """An unusable truncated answer names the token limit as the cause."""
    # Arrange
    entry = _entry({CONF_MODEL: "mistral-5-0-flash", CONF_STREAMING: streaming})
    await _setup(hass, aioclient_mock, models_response, entry)
    _mock_answer(aioclient_mock, message, "length", streaming=streaming)

    # Act & Assert
    with pytest.raises(HomeAssistantError, match="maximum response tokens"):
        await _entity(entry, hass).internal_async_process(_user_input())

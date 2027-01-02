"""Tests for the chat content conversion helpers."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import probatio
import pytest
from homeassistant.components.conversation import (
    AssistantContent,
    Attachment,
    SystemContent,
    ToolResultContent,
    UserContent,
)
from homeassistant.exceptions import HomeAssistantError
from homeassistant.helpers import llm, selector

from custom_components.mistral_connector.chat import (
    build_chat_payload,
    content_to_messages,
    extract_content_parts,
    extract_content_text,
    extract_message,
    is_truncated,
    parse_tool_calls,
    tools_to_mistral,
)
from custom_components.mistral_connector.const import (
    CONF_MAX_TOKENS,
    CONF_MODEL,
    CONF_REASONING_EFFORT,
    CONF_TEMPERATURE,
)

VISION_MODEL: dict[str, Any] = {"capabilities": {"vision": True}}
TEXT_MODEL: dict[str, Any] = {"capabilities": {"vision": False}}
REASONING_MODEL: dict[str, Any] = {
    "capabilities": {"vision": False, "reasoning": True},
    "reasoning_efforts": ["low", "high"],
}


async def test_content_to_messages_roles(hass) -> None:
    """System, user, assistant and tool result content map to messages."""
    # Arrange
    content = [
        SystemContent(content="Be nice"),
        SystemContent(content=""),
        UserContent(content="Hi"),
        AssistantContent(agent_id="agent", content="Hello"),
        AssistantContent(agent_id="agent"),
        ToolResultContent(
            agent_id="agent",
            tool_call_id="call-1",
            tool_name="HassTurnOn",
            result=llm.ToolResult(data={"state": "on"}),
        ),
    ]

    # Act
    messages = await content_to_messages(hass, content, TEXT_MODEL)

    # Assert
    assert messages == [
        {"role": "system", "content": "Be nice"},
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": "Hello"},
        {
            "role": "tool",
            "tool_call_id": "call-1",
            "content": '{"state":"on"}',
        },
    ]


async def test_content_to_messages_assistant_tool_calls(hass) -> None:
    """Assistant tool calls are converted to Mistral tool call messages."""
    # Arrange
    content = [
        AssistantContent(
            agent_id="agent",
            tool_calls=[
                llm.ToolInput(
                    tool_name="HassTurnOn",
                    tool_args={"name": "light"},
                    id="call-1",
                )
            ],
        )
    ]

    # Act
    messages = await content_to_messages(hass, content, TEXT_MODEL)

    # Assert
    assert messages[0]["role"] == "assistant"
    assert messages[0]["tool_calls"][0]["id"] == "call-1"
    assert messages[0]["tool_calls"][0]["function"]["name"] == "HassTurnOn"
    assert messages[0]["tool_calls"][0]["function"]["arguments"] == '{"name":"light"}'


async def test_content_to_messages_with_vision_attachment(hass, tmp_path: Path) -> None:
    """Attachments are inlined as base64 image parts for vision models."""
    # Arrange
    image = tmp_path / "image.png"
    image.write_bytes(b"png-bytes")
    content = [
        UserContent(
            content="What is this?",
            attachments=[
                Attachment(
                    media_content_id="media-source://local/image.png",
                    mime_type="image/png",
                    path=image,
                )
            ],
        )
    ]

    # Act
    messages = await content_to_messages(hass, content, VISION_MODEL)

    # Assert
    parts = messages[0]["content"]
    assert parts[0] == {"type": "text", "text": "What is this?"}
    assert parts[1]["type"] == "image_url"
    assert parts[1]["image_url"]["url"].startswith("data:image/png;base64,")


async def test_content_to_messages_attachment_without_vision(
    hass, tmp_path: Path
) -> None:
    """Attachments without a vision model raise a speakable error."""
    # Arrange
    image = tmp_path / "image.png"
    image.write_bytes(b"png-bytes")
    content = [
        UserContent(
            content="What is this?",
            attachments=[
                Attachment(
                    media_content_id="media-source://local/image.png",
                    mime_type="image/png",
                    path=image,
                )
            ],
        )
    ]

    # Act & Assert
    with pytest.raises(HomeAssistantError, match="vision"):
        await content_to_messages(hass, content, TEXT_MODEL)


def test_build_chat_payload_options() -> None:
    """Optional generation parameters are included when configured."""
    # Act
    payload = build_chat_payload(
        {
            CONF_MODEL: "m",
            CONF_TEMPERATURE: 0.5,
            CONF_MAX_TOKENS: 128,
            CONF_REASONING_EFFORT: "high",
        },
        [{"role": "user", "content": "Hi"}],
        tools=[{"type": "function", "function": {"name": "T"}}],
    )

    # Assert
    assert payload["temperature"] == 0.5
    assert payload["max_tokens"] == 128
    assert payload["reasoning_effort"] == "high"
    assert payload["tools"] == [{"type": "function", "function": {"name": "T"}}]
    assert payload["tool_choice"] == "auto"


def test_build_chat_payload_clamps_stored_temperature() -> None:
    """Stored temperatures above the cap are clamped at send time."""
    # Act
    payload = build_chat_payload(
        {CONF_MODEL: "m", CONF_TEMPERATURE: 1.5},
        [{"role": "user", "content": "Hi"}],
    )

    # Assert
    assert payload["temperature"] == 1.0


def test_build_chat_payload_minimal() -> None:
    """Without options only model and messages are sent."""
    # Act
    payload = build_chat_payload({CONF_MODEL: "m"}, [])

    # Assert
    assert payload == {"model": "m", "messages": []}


class _FakeTool(llm.Tool):
    """A minimal tool for conversion tests."""

    name = "HassTurnOn"
    description = "Turn on"
    parameters = probatio.Schema({probatio.Required("name"): str})

    async def async_call(self, hass, tool_input, llm_context):
        """Return a fixed result."""
        return llm.ToolResult(data={})


def test_tools_to_mistral() -> None:
    """HA tools are converted to Mistral function definitions."""
    # Arrange
    tool = _FakeTool()

    # Act
    tools = tools_to_mistral([tool])

    # Assert
    assert tools[0]["type"] == "function"
    assert tools[0]["function"]["name"] == "HassTurnOn"
    assert tools[0]["function"]["description"] == "Turn on"
    assert "name" in tools[0]["function"]["parameters"]["properties"]


class _SelectorTool(llm.Tool):
    """A tool whose parameters contain a selector, like integration tools do."""

    name = "HassSetDomain"
    description = "Set a domain"
    parameters = probatio.Schema(
        {
            probatio.Required("domain"): selector.SelectSelector(
                selector.SelectSelectorConfig(
                    options=["light", "switch"],
                    mode=selector.SelectSelectorMode.DROPDOWN,
                )
            ),
        }
    )

    async def async_call(self, hass, tool_input, llm_context):
        """Return a fixed result."""
        return llm.ToolResult(data={})


def test_tools_to_mistral_with_selector_parameters() -> None:
    """Selector instances in tool parameters convert with the API serializer.

    Without the serializer of the providing LLM API, probatio raises a
    TypeError on the unhashable selector and the whole conversation fails.
    """
    # Arrange
    tool = _SelectorTool()

    # Act & Assert: without a serializer the unhashable selector raises
    with pytest.raises(TypeError, match="unhashable"):
        tools_to_mistral([tool])

    # Act
    tools = tools_to_mistral([tool], custom_serializer=llm.selector_serializer)

    # Assert
    parameters = tools[0]["function"]["parameters"]
    assert parameters["properties"]["domain"] == {
        "type": "string",
        "enum": ["light", "switch"],
    }
    assert parameters["required"] == ["domain"]


def test_extract_message_errors() -> None:
    """Malformed chat completion responses raise speakable errors."""
    # Act & Assert
    with pytest.raises(HomeAssistantError, match="response structure"):
        extract_message({"choices": "nope"})
    with pytest.raises(HomeAssistantError, match="response structure"):
        extract_message({"choices": []})
    with pytest.raises(HomeAssistantError, match="response structure"):
        extract_message({"choices": ["not-a-dict"]})
    with pytest.raises(HomeAssistantError, match="response structure"):
        extract_message({"choices": [{"no_message": True}]})


def test_extract_message_success() -> None:
    """A valid response yields the first choice message."""
    # Act
    message = extract_message({"choices": [{"message": {"content": "Hi"}}]})

    # Assert
    assert message == {"content": "Hi"}


def test_parse_tool_calls_empty() -> None:
    """A message without tool calls yields an empty list."""
    # Act & Assert
    assert parse_tool_calls({"content": "Hi"}) == []
    assert parse_tool_calls({"tool_calls": None}) == []


def test_parse_tool_calls_errors() -> None:
    """Malformed tool calls raise speakable errors."""
    # Act & Assert
    with pytest.raises(HomeAssistantError, match="tool call structure"):
        parse_tool_calls({"tool_calls": "nope"})
    with pytest.raises(HomeAssistantError, match="tool call structure"):
        parse_tool_calls({"tool_calls": ["not-a-dict"]})
    with pytest.raises(HomeAssistantError, match="tool call structure"):
        parse_tool_calls({"tool_calls": [{"function": "nope"}]})
    with pytest.raises(HomeAssistantError, match="tool call arguments"):
        parse_tool_calls(
            {"tool_calls": [{"function": {"name": "T", "arguments": "not json"}}]}
        )
    with pytest.raises(HomeAssistantError, match="tool call arguments"):
        parse_tool_calls(
            {"tool_calls": [{"function": {"name": "T", "arguments": '"text"'}}]}
        )


def test_parse_tool_calls_success() -> None:
    """Valid tool calls are parsed into ToolInputs."""
    # Act
    tool_calls = parse_tool_calls(
        {
            "tool_calls": [
                {
                    "id": "call-1",
                    "function": {
                        "name": "HassTurnOn",
                        "arguments": '{"name": "light"}',
                    },
                }
            ]
        }
    )

    # Assert
    assert len(tool_calls) == 1
    assert tool_calls[0].tool_name == "HassTurnOn"
    assert tool_calls[0].tool_args == {"name": "light"}
    assert tool_calls[0].id == "call-1"


async def test_content_to_messages_non_image_attachment(hass, tmp_path: Path) -> None:
    """Non-image attachments are rejected with a speakable error."""
    # Arrange
    document = tmp_path / "doc.pdf"
    document.write_bytes(b"pdf-bytes")
    content = [
        UserContent(
            content="Summarize this",
            attachments=[
                Attachment(
                    media_content_id="media-source://local/doc.pdf",
                    mime_type="application/pdf",
                    path=document,
                )
            ],
        )
    ]

    # Act & Assert
    with pytest.raises(HomeAssistantError, match="only images"):
        await content_to_messages(hass, content, VISION_MODEL)


def test_extract_content_text_plain_string() -> None:
    """Plain string content passes through; empty values yield None."""
    # Arrange/Act/Assert
    assert extract_content_text("Hello") == "Hello"
    assert extract_content_text("") is None
    assert extract_content_text(None) is None
    assert extract_content_text(42) is None


def test_extract_content_text_blocks() -> None:
    """Only the text blocks of a block-list content are extracted."""
    # Arrange
    content = [
        {
            "type": "thinking",
            "thinking": [{"type": "text", "text": "I need to respond"}],
        },
        {"type": "text", "text": "Hallo! Mir"},
        {"type": "text", "text": " geht's gut."},
    ]

    # Act/Assert: thinking blocks never leak into the spoken text
    assert extract_content_text(content) == "Hallo! Mir geht's gut."


def test_extract_content_text_blocks_defensive() -> None:
    """Malformed blocks are skipped; thinking-only content yields None."""
    # Arrange/Act/Assert
    assert extract_content_text([{"type": "thinking", "thinking": []}]) is None
    assert extract_content_text([{"type": "text"}]) is None
    assert extract_content_text([{"type": "text", "text": 42}]) is None
    assert extract_content_text(["not-a-dict", {"type": "text", "text": "hi"}]) == "hi"


def test_extract_content_parts_string() -> None:
    """Plain string content passes through as text with no thinking."""
    # Arrange/Act/Assert
    assert extract_content_parts("Hello") == ("Hello", None)
    assert extract_content_parts("") == (None, None)
    assert extract_content_parts(None) == (None, None)
    assert extract_content_parts(42) == (None, None)


def test_extract_content_parts_blocks() -> None:
    """Text and thinking blocks are split into separate outputs."""
    # Arrange
    content = [
        {
            "type": "thinking",
            "thinking": [{"type": "text", "text": "I need to respond"}],
        },
        {"type": "text", "text": "Hallo! Mir"},
        {"type": "text", "text": " geht's gut."},
    ]

    # Act
    text, thinking = extract_content_parts(content)

    # Assert: thinking never leaks into the spoken text
    assert text == "Hallo! Mir geht's gut."
    assert thinking == "I need to respond"


def test_extract_content_parts_thinking_only() -> None:
    """Thinking-only content yields no text but keeps the trace."""
    # Arrange
    content = [{"type": "thinking", "thinking": [{"type": "text", "text": "hmm"}]}]

    # Act/Assert
    assert extract_content_parts(content) == (None, "hmm")


def test_extract_content_parts_defensive() -> None:
    """Malformed blocks are skipped; thinking accepts strings and lists."""
    # Arrange/Act/Assert
    assert extract_content_parts([{"type": "thinking", "thinking": "plain"}]) == (
        None,
        "plain",
    )
    assert extract_content_parts(
        [{"type": "thinking", "thinking": ["a", {"type": "text", "text": "b"}]}]
    ) == (None, "ab")
    assert extract_content_parts([{"type": "thinking"}]) == (None, None)
    assert extract_content_parts(
        [{"type": "thinking", "thinking": {"type": "text", "text": "dict"}}]
    ) == (None, "dict")
    assert extract_content_parts(["not-a-dict", {"type": "text", "text": "hi"}]) == (
        "hi",
        None,
    )
    assert extract_content_parts([{"type": "text", "text": 42}]) == (None, None)


async def test_content_to_messages_replays_thinking(hass) -> None:
    """Assistant thinking is replayed as one leading ThinkChunk block."""
    # Arrange
    content = [
        AssistantContent(
            agent_id="agent", content="Hello", thinking_content="let me think"
        ),
        AssistantContent(agent_id="agent", content="Plain"),
    ]

    # Act
    messages = await content_to_messages(hass, content, REASONING_MODEL)

    # Assert: exactly one leading ThinkChunk, then the text block
    assert messages[0] == {
        "role": "assistant",
        "content": [
            {
                "type": "thinking",
                "thinking": [{"type": "text", "text": "let me think"}],
            },
            {"type": "text", "text": "Hello"},
        ],
    }
    # Without thinking the plain string form is kept
    assert messages[1] == {"role": "assistant", "content": "Plain"}


async def test_content_to_messages_skips_thinking_for_non_reasoning_model(
    hass,
) -> None:
    """ThinkChunks are not replayed to models without reasoning capability."""
    # Arrange
    content = [
        AssistantContent(
            agent_id="agent", content="Hello", thinking_content="let me think"
        ),
    ]

    # Act
    messages = await content_to_messages(hass, content, TEXT_MODEL)

    # Assert: plain text only, no ThinkChunk
    assert messages == [{"role": "assistant", "content": "Hello"}]


async def test_content_to_messages_serializes_dates(hass) -> None:
    """Tool results may contain values that plain JSON cannot represent."""
    # Arrange: Home Assistant passes such values on despite the JSON type
    data: dict[str, Any] = {"start": datetime(2027, 1, 2, 8, 30, tzinfo=UTC)}
    content = [
        ToolResultContent(
            agent_id="agent",
            tool_call_id="call-1",
            tool_name="GetEvents",
            result=llm.ToolResult(data=data),
        )
    ]

    # Act
    messages = await content_to_messages(hass, content, TEXT_MODEL)

    # Assert
    assert json.loads(messages[0]["content"]) == {"start": "2027-01-02T08:30:00+00:00"}


def test_build_chat_payload_sends_integer_max_tokens() -> None:
    """The float of a number selector is sent as an integer."""
    # Act
    payload = build_chat_payload({CONF_MODEL: "m", CONF_MAX_TOKENS: 77.0}, [])

    # Assert
    assert isinstance(payload["max_tokens"], int)
    assert payload["max_tokens"] == 77


@pytest.mark.parametrize(
    ("data", "expected"),
    [
        ({"choices": [{"finish_reason": "length"}]}, True),
        ({"choices": [{"finish_reason": "model_length"}]}, True),
        ({"choices": [{"finish_reason": "stop"}]}, False),
        ({"choices": ["not-a-dict"]}, False),
        ({"choices": []}, False),
        ({}, False),
    ],
)
def test_is_truncated(data: dict[str, Any], expected: bool) -> None:
    """Only the finish reasons of a token limit count as truncated."""
    assert is_truncated(data) is expected

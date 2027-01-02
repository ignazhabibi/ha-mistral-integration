"""Helpers to convert Home Assistant chat content to Mistral API payloads."""

from __future__ import annotations

import base64
import json
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, cast

import probatio
from homeassistant.components.conversation import (
    AssistantContent,
    Content,
    SystemContent,
    UserContent,
)
from homeassistant.core import HomeAssistant
from homeassistant.exceptions import HomeAssistantError
from homeassistant.helpers import llm
from homeassistant.util.ulid import ulid_now

from .const import (
    CONF_MAX_TOKENS,
    CONF_MODEL,
    CONF_REASONING_EFFORT,
    CONF_TEMPERATURE,
)
from .models import Model, capability_flag


def _user_message(
    item: UserContent, vision: bool, attachments: list[tuple[str, bytes]]
) -> dict[str, Any]:
    """Build one user message, including image parts when attached."""
    if not item.attachments:
        return {"role": "user", "content": item.content}
    if not vision:
        raise HomeAssistantError(
            "Attachments were provided, but the configured model does not "
            "support vision input"
        )
    parts: list[dict[str, Any]] = [{"type": "text", "text": item.content}]
    for mime_type, data in attachments:
        if not mime_type.startswith("image/"):
            raise HomeAssistantError(
                f"Unsupported attachment type {mime_type}; only images can be sent"
            )
        encoded = base64.b64encode(data).decode()
        parts.append(
            {
                "type": "image_url",
                "image_url": {"url": f"data:{mime_type};base64,{encoded}"},
            }
        )
    return {"role": "user", "content": parts}


async def content_to_messages(
    hass: HomeAssistant, content: Sequence[Content], model: Model
) -> list[dict[str, Any]]:
    """Convert chat log content to Mistral chat messages.

    System, user, assistant (with tool calls) and tool result content are
    mapped to their Mistral chat message equivalents. User attachments are
    inlined as base64 image parts when the model supports vision.
    """
    vision = capability_flag(model, "vision")
    messages: list[dict[str, Any]] = []
    for item in content:
        if isinstance(item, SystemContent):
            if item.content:
                messages.append({"role": "system", "content": item.content})
        elif isinstance(item, UserContent):
            attachments: list[tuple[str, bytes]] = []
            for attachment in item.attachments or []:
                data = await hass.async_add_executor_job(
                    Path(attachment.path).read_bytes
                )
                attachments.append((attachment.mime_type, data))
            messages.append(_user_message(item, vision, attachments))
        elif isinstance(item, AssistantContent):
            message: dict[str, Any] = {"role": "assistant"}
            if item.content:
                message["content"] = item.content
            if item.tool_calls:
                message["tool_calls"] = [
                    {
                        "id": call.id,
                        "type": "function",
                        "function": {
                            "name": call.tool_name,
                            "arguments": json.dumps(call.tool_args),
                        },
                    }
                    for call in item.tool_calls
                ]
            if len(message) > 1:
                messages.append(message)
        else:
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": item.tool_call_id,
                    "content": json.dumps(item.result.data),
                }
            )
    return messages


def tools_to_mistral(
    tools: list[llm.Tool], custom_serializer: Callable[[Any], Any] | None = None
) -> list[dict[str, Any]]:
    """Convert Home Assistant LLM tools to Mistral tool definitions.

    ``custom_serializer`` is the serializer of the providing LLM API. Parameter
    schemas of integration-defined tools can contain selector instances, which
    only convert to JSON schema when that serializer is passed through.
    """
    return [
        {
            "type": "function",
            "function": {
                "name": tool.name,
                "description": tool.description or "",
                "parameters": probatio.to_json_schema(
                    tool.parameters, custom_serializer=custom_serializer
                ),
            },
        }
        for tool in tools
    ]


def build_chat_payload(
    data: Mapping[str, Any],
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Build a chat completions payload from subentry data and messages."""
    payload: dict[str, Any] = {
        "model": data[CONF_MODEL],
        "messages": messages,
    }
    if CONF_TEMPERATURE in data:
        payload["temperature"] = data[CONF_TEMPERATURE]
    if CONF_MAX_TOKENS in data:
        payload["max_tokens"] = data[CONF_MAX_TOKENS]
    if CONF_REASONING_EFFORT in data:
        payload["reasoning_effort"] = data[CONF_REASONING_EFFORT]
    if tools:
        payload["tools"] = tools
        payload["tool_choice"] = "auto"
    return payload


def extract_message(data: dict[str, Any]) -> dict[str, Any]:
    """Extract the first choice message from a chat completion response."""
    choices = data.get("choices")
    if not isinstance(choices, list) or not choices:
        raise HomeAssistantError("Unexpected chat completion response structure")
    first = cast(list[Any], choices)[0]
    if not isinstance(first, dict):
        raise HomeAssistantError("Unexpected chat completion response structure")
    message = cast(dict[str, Any], first).get("message")
    if not isinstance(message, dict):
        raise HomeAssistantError("Unexpected chat completion response structure")
    return cast(dict[str, Any], message)


def extract_content_text(value: Any) -> str | None:
    """Return the spoken text of a Mistral message content value.

    Reasoning models return ``content`` as a list of typed blocks instead
    of a plain string: ``text`` blocks carry the answer, ``thinking``
    blocks carry the reasoning trace. Only text blocks are spoken output;
    thinking blocks must never leak into the response text, where they
    would be rendered and read aloud as a Python repr. Plain string
    content passes through unchanged.
    """
    if isinstance(value, str):
        return value or None
    if not isinstance(value, list):
        return None
    parts: list[str] = []
    for block in cast(list[Any], value):
        if not isinstance(block, dict):
            continue
        block_dict = cast(dict[str, Any], block)
        if block_dict.get("type") != "text":
            continue
        text = block_dict.get("text")
        if isinstance(text, str):
            parts.append(text)
    return "".join(parts) or None


def parse_tool_calls(message: dict[str, Any]) -> list[llm.ToolInput]:
    """Parse Mistral tool calls from an assistant message into ToolInputs."""
    tool_calls: list[llm.ToolInput] = []
    raw_calls = message.get("tool_calls")
    if raw_calls is None:
        return tool_calls
    if not isinstance(raw_calls, list):
        raise HomeAssistantError(
            "Unexpected tool call structure in chat completion response"
        )
    for raw in cast(list[Any], raw_calls):
        if not isinstance(raw, dict):
            raise HomeAssistantError(
                "Unexpected tool call structure in chat completion response"
            )
        call = cast(dict[str, Any], raw)
        function = call.get("function")
        if not isinstance(function, dict):
            raise HomeAssistantError(
                "Unexpected tool call structure in chat completion response"
            )
        func = cast(dict[str, Any], function)
        arguments = func.get("arguments") or "{}"
        try:
            tool_args = json.loads(arguments)
        except ValueError as err:
            raise HomeAssistantError(
                "Unexpected tool call arguments in chat completion response"
            ) from err
        if not isinstance(tool_args, dict):
            raise HomeAssistantError(
                "Unexpected tool call arguments in chat completion response"
            )
        raw_id = call.get("id")
        tool_calls.append(
            llm.ToolInput(
                tool_name=str(func.get("name") or ""),
                tool_args=cast(dict[str, Any], tool_args),
                id=str(raw_id) if raw_id else ulid_now(),
            )
        )
    return tool_calls

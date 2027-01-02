"""Tests for the web search of conversation agents."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, override

import probatio
import pytest
from homeassistant.components.conversation import (
    ConversationEntityFeature,
    ConversationInput,
)
from homeassistant.const import CONF_API_KEY, CONF_LLM_HASS_API
from homeassistant.core import Context, HomeAssistant
from homeassistant.exceptions import HomeAssistantError
from homeassistant.helpers import llm
from homeassistant.setup import async_setup_component
from pytest_homeassistant.common import MockConfigEntry
from pytest_homeassistant.test_util.aiohttp import AiohttpClientMockResponse

from custom_components.mistral_connector.api import MistralClient
from custom_components.mistral_connector.const import (
    CONF_API_REGION,
    CONF_MODEL,
    CONF_REASONING_EFFORT,
    CONF_STREAMING,
    CONF_WEB_SEARCH,
    DOMAIN,
    SUBENTRY_TYPE_CONVERSATION,
)
from custom_components.mistral_connector.conversation import MistralConversationEntity
from custom_components.mistral_connector.web_search import (
    WebSearchAPI,
    WebSearchTool,
    _parse_response,
    add_web_search,
)

FIXTURE_PATH = Path(__file__).parent / "fixtures" / "mistral_models.json"
MODELS_URL = "https://api.mistral.ai/v1/models"
CHAT_URL = "https://api.mistral.ai/v1/chat/completions"
CONVERSATIONS_URL = "https://api.mistral.ai/v1/conversations"

SEARCH_RESPONSE: dict[str, Any] = {
    "object": "conversation.response",
    "conversation_id": "conv_1",
    "outputs": [
        {"type": "tool.execution", "name": "web_search", "arguments": "{}"},
        {
            "type": "message.output",
            "content": [
                {"type": "text", "text": "It will rain"},
                {
                    "type": "tool_reference",
                    "tool": "web_search",
                    "title": "Forecast",
                    "url": "https://example.com/forecast",
                },
                {"type": "text", "text": "."},
            ],
        },
    ],
    "usage": {"connectors": {"web_search": 1}},
}


class _LightTool(llm.Tool):
    """A device tool that records its calls."""

    name = "HassTurnOn"
    description = "Turn on a device"
    parameters = probatio.Schema({probatio.Required("name"): str})
    integration = "test"

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    @override
    async def async_call(
        self,
        hass: HomeAssistant,
        tool_input: llm.ToolInput,
        llm_context: llm.LLMContext,
    ) -> llm.ToolResult:
        self.calls.append(tool_input.tool_args)
        return llm.ToolResult(data={"state": "on"})


class _HomeAPI(llm.API):
    """An LLM API that controls devices."""

    def __init__(self, hass: HomeAssistant, tool: llm.Tool) -> None:
        super().__init__(hass=hass, id="home", name="Home")
        self._tool = tool

    @override
    async def async_get_api_instance(
        self, llm_context: llm.LLMContext
    ) -> llm.APIInstance:
        return llm.APIInstance(
            api=self, api_prompt="", llm_context=llm_context, tools=[self._tool]
        )


@pytest.fixture
def light_tool(hass: HomeAssistant) -> _LightTool:
    """Register an LLM API with one device tool."""
    tool = _LightTool()
    llm.async_register_api(hass, _HomeAPI(hass, tool))
    return tool


async def _setup(hass, aioclient_mock, **data: Any) -> MockConfigEntry:
    """Set up an account with one conversation agent."""
    entry = MockConfigEntry(
        domain=DOMAIN,
        data={CONF_API_KEY: "test-key", CONF_API_REGION: "global"},
        unique_id="test-unique-id",
        subentries_data=[
            {
                "data": {
                    CONF_MODEL: "mistral-5-0-flash",
                    CONF_STREAMING: False,
                    CONF_WEB_SEARCH: True,
                    **data,
                },
                "subentry_type": SUBENTRY_TYPE_CONVERSATION,
                "title": "Assist",
                "unique_id": "conversation:assist",
            }
        ],
    )
    assert await async_setup_component(hass, "homeassistant", {})
    entry.add_to_hass(hass)
    aioclient_mock.get(MODELS_URL, json=json.loads(FIXTURE_PATH.read_text()))
    assert await hass.config_entries.async_setup(entry.entry_id)
    await hass.async_block_till_done()
    return entry


def _entity(entry: MockConfigEntry, hass) -> MistralConversationEntity:
    """Build the conversation entity of the entry."""
    entity = MistralConversationEntity(entry, next(iter(entry.subentries.values())))
    entity.hass = hass
    entity.entity_id = "conversation.assist"
    return entity


def _user_input() -> ConversationInput:
    """Build a conversation input."""
    return ConversationInput(
        text="Turn on the lamp if it rains tomorrow",
        context=Context(),
        conversation_id=None,
        device_id=None,
        satellite_id=None,
        language="en",
        agent_id="conversation.assist",
    )


def _tool_call(name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    """Build an assistant message with one tool call."""
    function = {"name": name, "arguments": json.dumps(arguments)}
    return {"tool_calls": [{"index": 0, "id": f"call-{name}", "function": function}]}


def _mock_chat(
    aioclient_mock, messages: list[dict[str, Any]], *, streaming: bool = False
) -> list[dict[str, Any]]:
    """Answer chat requests with the messages in order; return the requests."""
    requests: list[dict[str, Any]] = []

    async def _respond(method: str, url: Any, data: Any) -> AiohttpClientMockResponse:
        message = messages[len(requests)]
        requests.append(data)
        reason = "tool_calls" if "tool_calls" in message else "stop"
        if not streaming:
            choice = {"message": message, "finish_reason": reason}
            return AiohttpClientMockResponse(method, url, json={"choices": [choice]})
        chunks = [{"delta": message}, {"delta": {}, "finish_reason": reason}]
        frames = [f"data: {json.dumps({'choices': [chunk]})}\n\n" for chunk in chunks]
        text = "".join([*frames, "data: [DONE]\n\n"])
        return AiohttpClientMockResponse(method, url, text=text)

    aioclient_mock.post(CHAT_URL, side_effect=_respond)
    return requests


def _tool_names(request: dict[str, Any]) -> list[str]:
    """Return the names of the tools offered in a chat request."""
    return [tool["function"]["name"] for tool in request.get("tools", [])]


def _tool_result(request: dict[str, Any]) -> dict[str, Any]:
    """Return the last tool result sent in a chat request."""
    assert request["messages"][-1]["role"] == "tool"
    return json.loads(request["messages"][-1]["content"])


@pytest.mark.parametrize("streaming", [True, False])
async def test_search_and_device_control_in_one_turn(
    hass, aioclient_mock, light_tool: _LightTool, streaming: bool
) -> None:
    """One turn searches the web and then controls a device."""
    # Arrange
    entry = await _setup(
        hass,
        aioclient_mock,
        **{CONF_LLM_HASS_API: ["home"], CONF_STREAMING: streaming},
    )
    requests = _mock_chat(
        aioclient_mock,
        [
            _tool_call("web_search", {"query": "Will it rain in Berlin tomorrow?"}),
            _tool_call("HassTurnOn", {"name": "Lamp"}),
            {"content": "It will rain, so the lamp is on."},
        ],
        streaming=streaming,
    )
    aioclient_mock.post(CONVERSATIONS_URL, json=SEARCH_RESPONSE)

    # Act
    result = await _entity(entry, hass).internal_async_process(_user_input())

    # Assert
    speech = result.response.speech["plain"]["speech"]
    assert speech == "It will rain, so the lamp is on."
    assert _tool_names(requests[0]) == ["HassTurnOn", "web_search"]
    assert _tool_result(requests[1]) == {
        "answer": "It will rain.",
        "sources": [{"title": "Forecast", "url": "https://example.com/forecast"}],
    }
    assert light_tool.calls == [{"name": "Lamp"}]


async def test_search_request_contains_only_the_query(hass, aioclient_mock) -> None:
    """The search is stateless and gets neither the user's text nor the prompt."""
    # Arrange
    entry = await _setup(hass, aioclient_mock, **{CONF_REASONING_EFFORT: "low"})
    requests = _mock_chat(
        aioclient_mock,
        [_tool_call("web_search", {"query": "Rain in Berlin?"}), {"content": "Yes."}],
    )
    aioclient_mock.post(CONVERSATIONS_URL, json=SEARCH_RESPONSE)
    entity = _entity(entry, hass)

    # Act
    await entity.internal_async_process(_user_input())

    # Assert
    payload = next(
        call[2]
        for call in aioclient_mock.mock_calls
        if str(call[1]) == CONVERSATIONS_URL
    )
    instructions = payload.pop("instructions")
    assert payload == {
        "model": "mistral-5-0-flash",
        "inputs": "Rain in Berlin?",
        "tools": [{"type": "web_search"}],
        "store": False,
        "stream": False,
        "completion_args": {"reasoning_effort": "low"},
    }
    assert "lamp" not in instructions

    # Assert: the search alone does not make the agent control the home
    assert _tool_names(requests[0]) == ["web_search"]
    assert entity.supported_features == ConversationEntityFeature(0)


async def test_failed_search_is_reported_to_the_model(hass, aioclient_mock) -> None:
    """A rejected search does not end the turn."""
    # Arrange
    entry = await _setup(hass, aioclient_mock)
    requests = _mock_chat(
        aioclient_mock,
        [_tool_call("web_search", {"query": "Rain?"}), {"content": "I cannot search."}],
    )
    aioclient_mock.post(
        CONVERSATIONS_URL, status=400, json={"message": "Model not supported"}
    )

    # Act
    result = await _entity(entry, hass).internal_async_process(_user_input())

    # Assert
    assert result.response.speech["plain"]["speech"] == "I cannot search."
    assert "Model not supported" in _tool_result(requests[1])["error_text"]


async def test_no_search_tool_when_disabled(
    hass, aioclient_mock, light_tool: _LightTool
) -> None:
    """Without the option the agent only gets the selected tools."""
    # Arrange
    entry = await _setup(
        hass, aioclient_mock, **{CONF_LLM_HASS_API: "home", CONF_WEB_SEARCH: False}
    )
    requests = _mock_chat(aioclient_mock, [{"content": "Hello"}])

    # Act
    await _entity(entry, hass).internal_async_process(_user_input())

    # Assert
    assert _tool_names(requests[0]) == ["HassTurnOn"]


async def test_tool_uses_current_client_and_options(
    hass, aioclient_mock, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A tool kept by a chat log follows a reload of the config entry."""
    # Arrange
    entry = await _setup(hass, aioclient_mock)
    subentry = next(iter(entry.subentries.values()))
    tool = WebSearchTool(entry, subentry.subentry_id)
    hass.config_entries.async_update_subentry(
        entry, subentry, data={**subentry.data, CONF_MODEL: "codestral-2508"}
    )
    await hass.async_block_till_done()
    client = MistralClient(hass, api_key="new-key")
    monkeypatch.setattr(entry, "runtime_data", client)
    aioclient_mock.post(CONVERSATIONS_URL, json=SEARCH_RESPONSE)
    context = llm.LLMContext(
        platform=DOMAIN, context=None, language="en", assistant="x", device_id=None
    )

    # Act
    await tool.async_call(hass, llm.ToolInput("web_search", {"query": "x"}), context)

    # Assert
    _, _, payload, headers = aioclient_mock.mock_calls[-1]
    assert payload["model"] == "codestral-2508"
    assert headers["Authorization"] == "Bearer new-key"


async def test_add_web_search_keeps_missing_api(hass, aioclient_mock) -> None:
    """A missing API is left to the chat log, which reports it to the user."""
    # Arrange
    entry = await _setup(hass, aioclient_mock)
    web_search = WebSearchAPI(hass, entry, next(iter(entry.subentries)))

    # Act & Assert
    assert add_web_search(hass, ["gone"], web_search) == ["gone"]
    assert add_web_search(hass, "gone", web_search) == ["gone"]


def test_parse_response_without_search() -> None:
    """An answer from memory is marked for the model."""
    result = _parse_response(
        {"outputs": [{"type": "message.output", "content": "Probably."}]}
    )

    assert result["answer"] == "Probably."
    assert result["sources"] == []
    assert "No search was run" in result["warning"]


@pytest.mark.parametrize(
    "response",
    [
        {},
        {"outputs": "text"},
        {"outputs": ["text", {"type": "tool.execution", "name": "web_search"}]},
        {"outputs": [{"type": "message.output", "content": ["text"]}]},
    ],
)
def test_parse_response_without_answer(response: dict[str, Any]) -> None:
    """A response without answer text raises an error."""
    with pytest.raises(HomeAssistantError, match="no answer"):
        _parse_response(response)

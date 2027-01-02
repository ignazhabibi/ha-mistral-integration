"""Conversation entity for the Connector for Mistral AI integration."""

from __future__ import annotations

import json
import logging
from collections.abc import AsyncGenerator, AsyncIterable
from typing import Any, Literal, cast

from homeassistant.components.conversation import (
    AssistantContent,
    AssistantContentDeltaDict,
    ChatLog,
    Content,
    ConversationEntity,
    ConversationEntityFeature,
    ConversationInput,
    ConversationResult,
    async_get_result_from_chat_log,
)
from homeassistant.config_entries import ConfigSubentry
from homeassistant.const import CONF_LLM_HASS_API, MATCH_ALL
from homeassistant.core import HomeAssistant
from homeassistant.exceptions import HomeAssistantError
from homeassistant.helpers import llm
from homeassistant.helpers.entity_platform import AddConfigEntryEntitiesCallback
from homeassistant.util.ulid import ulid_now

from . import MistralConfigEntry
from .api import MistralAuthError, MistralClient, MistralError
from .chat import (
    build_chat_payload,
    content_to_messages,
    extract_content_parts,
    extract_message,
    is_truncated,
    parse_tool_calls,
    tools_to_mistral,
    truncated_error,
)
from .const import (
    CONF_MODEL,
    CONF_PROMPT,
    CONF_STREAMING,
    CONF_WEB_SEARCH,
    DEFAULT_PROMPT,
    DOMAIN,
    MAX_TOOL_CALL_ROUNDS,
    SUBENTRY_TYPE_CONVERSATION,
)
from .models import Model, get_model
from .web_search import WebSearchAPI, add_web_search

_LOGGER = logging.getLogger(__name__)


async def async_setup_entry(
    hass: HomeAssistant,
    entry: MistralConfigEntry,
    async_add_entities: AddConfigEntryEntitiesCallback,
) -> None:
    """Set up one conversation entity per conversation subentry."""
    for subentry in entry.subentries.values():
        if subentry.subentry_type != SUBENTRY_TYPE_CONVERSATION:
            continue
        async_add_entities(
            [MistralConversationEntity(entry, subentry)],
            config_subentry_id=subentry.subentry_id,
        )


class MistralConversationEntity(ConversationEntity):
    """A Mistral AI conversation agent backed by one subentry."""

    _attr_has_entity_name = True

    def __init__(self, entry: MistralConfigEntry, subentry: ConfigSubentry) -> None:
        """Initialize the entity from its subentry configuration."""
        self._entry = entry
        self._subentry = subentry
        self._attr_unique_id = subentry.subentry_id
        self._attr_name = subentry.title
        self._attr_supports_streaming = bool(subentry.data.get(CONF_STREAMING, True))
        self._model_id = str(subentry.data[CONF_MODEL])
        # An empty or missing selection opts out of Home Assistant tools.
        self._llm_hass_api = subentry.data.get(CONF_LLM_HASS_API) or None
        # Control of Home Assistant is only advertised when a LLM API is
        # configured; otherwise the agent must not claim tool support.
        self._attr_supported_features = (
            ConversationEntityFeature.CONTROL
            if self._llm_hass_api
            else ConversationEntityFeature(0)
        )

    @property
    def supported_languages(self) -> list[str] | Literal["*"]:
        """Return all languages; Mistral chat models are multilingual."""
        return MATCH_ALL

    @property
    def _client(self) -> MistralClient:
        """Return the shared API client of the parent entry."""
        return self._entry.runtime_data

    def _model(self) -> Model:
        """Return the configured model entry or raise if it is gone."""
        model = get_model(self._client.get_cached_models() or [], self._model_id)
        if model is None:
            raise HomeAssistantError(
                f"The configured model {self._model_id} is no longer available"
            )
        return model

    def _llm_apis(self) -> str | list[str] | llm.API | None:
        """Return the selected LLM APIs, including the web search if enabled."""
        if not self._subentry.data.get(CONF_WEB_SEARCH):
            return self._llm_hass_api
        web_search = WebSearchAPI(self.hass, self._entry, self._subentry.subentry_id)
        return add_web_search(self.hass, self._llm_hass_api, web_search)

    async def _async_handle_message(
        self, user_input: ConversationInput, chat_log: ChatLog
    ) -> ConversationResult:
        """Handle one conversation turn against the chat completions API."""
        await chat_log.async_provide_llm_data(
            user_input.as_llm_context(DOMAIN),
            user_llm_hass_api=self._llm_apis(),
            user_llm_prompt=str(self._subentry.data.get(CONF_PROMPT) or DEFAULT_PROMPT),
            user_extra_system_prompt=user_input.extra_system_prompt,
        )
        try:
            text = await self._async_run_turns(user_input, chat_log)
        except MistralAuthError as err:
            # Runtime auth failures must start the reauth flow; the entry
            # handler cannot rely on setup-time handling for this.
            self._entry.async_start_reauth(self.hass)
            raise HomeAssistantError(
                "Mistral AI rejected the API key; reauthentication is required"
            ) from err
        except MistralError as err:
            raise HomeAssistantError(f"Error talking to Mistral AI: {err}") from err
        # The chat log supplies the conversation ID, which is new when the
        # caller passed none, and whether the answer is a question that the
        # voice satellite should keep listening for.
        result = async_get_result_from_chat_log(user_input, chat_log)
        result.response.async_set_speech(text)
        return result

    async def _async_run_turns(
        self, user_input: ConversationInput, chat_log: ChatLog
    ) -> str:
        """Run chat rounds until a final text answer exists.

        Each round sends the current chat log content to Mistral. When the
        model requests tool calls, Home Assistant executes them and the
        results are fed back in the next round.
        """
        model = self._model()
        # Content added from here on belongs to this turn; earlier content
        # (previous turns of a persistent conversation) must not leak into
        # the final answer of this turn.
        turn_start = len(chat_log.content)
        for _ in range(MAX_TOOL_CALL_ROUNDS):
            messages = await content_to_messages(self.hass, chat_log.content, model)
            tools = (
                tools_to_mistral(
                    chat_log.llm_api.tools,
                    chat_log.llm_api.custom_serializer or llm.selector_serializer,
                )
                if chat_log.llm_api
                else None
            )
            payload = build_chat_payload(self._subentry.data, messages, tools)
            if self._attr_supports_streaming:
                made_tool_calls = await self._async_stream_round(
                    user_input.agent_id, chat_log, payload
                )
            else:
                made_tool_calls = await self._async_complete_round(
                    user_input.agent_id, chat_log, payload
                )
            if not made_tool_calls:
                return self._final_text(chat_log.content[turn_start:])
        raise HomeAssistantError("Too many tool call rounds without a final answer")

    def _final_text(self, content: list[Content]) -> str:
        """Return the text of the last assistant message of this turn."""
        for item in reversed(content):
            if isinstance(item, AssistantContent) and item.content:
                return item.content
        raise HomeAssistantError("The model returned an empty response")

    async def _async_complete_round(
        self, agent_id: str, chat_log: ChatLog, payload: dict[str, Any]
    ) -> bool:
        """Run one non-streaming round; return True when tools were called."""
        data = await self._client.async_chat_completions(payload)
        message = extract_message(data)
        text, thinking = extract_content_parts(message.get("content"))
        if is_truncated(data):
            _handle_truncation(
                has_text=text is not None,
                has_tool_calls=bool(message.get("tool_calls")),
            )
        tool_calls = parse_tool_calls(message)
        if tool_calls and chat_log.llm_api is None:
            raise HomeAssistantError(
                "The model requested tool calls, but no Home Assistant LLM API "
                "is configured for this agent"
            )
        content = AssistantContent(
            agent_id=agent_id,
            content=text,
            # Block-format thinking wins; the string fields are kept as a
            # fallback for models that deliver reasoning that way.
            thinking_content=thinking
            or _text_or_none(
                message.get("reasoning_content") or message.get("reasoning")
            ),
            tool_calls=tool_calls or None,
        )
        async for _tool_result in chat_log.async_add_assistant_content(  # pyright: ignore[reportUnknownMemberType]
            content
        ):
            pass
        return bool(tool_calls)

    async def _async_stream_round(
        self, agent_id: str, chat_log: ChatLog, payload: dict[str, Any]
    ) -> bool:
        """Run one streaming round; return True when tools were called."""
        stream = self._client.async_stream_chat_completions(payload)
        made_tool_calls = False
        try:
            async for content in chat_log.async_add_delta_content_stream(
                agent_id, self._translate_stream(stream)
            ):
                if isinstance(content, AssistantContent) and content.tool_calls:
                    made_tool_calls = True
        except ValueError as err:
            # The chat log raises a plain ValueError when tool calls arrive
            # without a configured LLM API; make it a speakable error.
            raise HomeAssistantError(
                "The model requested tool calls, but no Home Assistant LLM API "
                "is configured for this agent"
            ) from err
        return made_tool_calls

    async def _translate_stream(
        self, stream: AsyncIterable[dict[str, Any]]
    ) -> AsyncGenerator[AssistantContentDeltaDict]:
        """Translate Mistral SSE chunks to chat log content deltas.

        Tool call fragments are accumulated per index and emitted as one
        complete tool call list when the finish reason signals completion.
        The first delta carries the assistant role, without which Home
        Assistant does not forward the text to a streaming speech engine.
        """
        pending: dict[int, dict[str, str]] = {}
        role_sent = False
        has_text = False
        truncated = False
        async for chunk in stream:
            choices = chunk.get("choices")
            if not isinstance(choices, list) or not choices:
                continue
            truncated = truncated or is_truncated(chunk)
            first = cast(list[Any], choices)[0]
            if out := _choice_delta(first, pending):
                if not role_sent:
                    role_sent = True
                    yield {"role": "assistant"}
                has_text = has_text or bool(out.get("content"))
                yield out
        if truncated:
            _handle_truncation(has_text=has_text, has_tool_calls=bool(pending))
        # Defensive flush: if the stream ends without a tool_calls finish
        # reason, emit the accumulated tool calls anyway instead of
        # silently dropping them.
        if pending:
            if not role_sent:
                yield {"role": "assistant"}
            yield {"tool_calls": [_build_tool_input(acc) for acc in pending.values()]}


def _handle_truncation(*, has_text: bool, has_tool_calls: bool) -> None:
    """Handle an answer that ended at the token limit.

    Partial text is still useful to the user and is kept.

    Raises:
        HomeAssistantError: If there is no text, or a tool call is incomplete.
    """
    if has_tool_calls or not has_text:
        raise truncated_error()
    _LOGGER.warning(
        "The answer was cut off because it reached the maximum response tokens"
    )


def _text_or_none(value: Any) -> str | None:
    """Return a string value or None for empty and non-string values."""
    return str(value) if isinstance(value, str) and value else None


def _accumulate_tool_call(pending: dict[int, dict[str, str]], raw_call: Any) -> None:
    """Accumulate one streamed tool call fragment by index."""
    if not isinstance(raw_call, dict):
        return
    call = cast(dict[str, Any], raw_call)
    index = call.get("index")
    if not isinstance(index, int):
        index = 0
    acc = pending.setdefault(index, {"id": "", "name": "", "arguments": ""})
    if call.get("id"):
        acc["id"] = str(call["id"])
    function = call.get("function")
    if isinstance(function, dict):
        func = cast(dict[str, Any], function)
        if func.get("name"):
            acc["name"] += str(func["name"])
        if func.get("arguments"):
            acc["arguments"] += str(func["arguments"])


def _choice_delta(
    choice: Any, pending: dict[int, dict[str, str]]
) -> AssistantContentDeltaDict:
    """Translate one SSE choice into a chat log content delta.

    Tool call fragments are accumulated in ``pending`` and emitted as one
    complete tool call list when the finish reason signals completion.
    """
    out: AssistantContentDeltaDict = {}
    if not isinstance(choice, dict):
        return out
    choice_dict = cast(dict[str, Any], choice)
    delta = choice_dict.get("delta")
    if isinstance(delta, dict):
        delta_dict = cast(dict[str, Any], delta)
        text, block_thinking = extract_content_parts(delta_dict.get("content"))
        if text:
            out["content"] = text
        if block_thinking:
            out["thinking_content"] = block_thinking
        else:
            # String-field fallback for models that deliver reasoning as
            # reasoning_content/reasoning instead of content blocks.
            thinking = delta_dict.get("reasoning_content") or delta_dict.get(
                "reasoning"
            )
            if isinstance(thinking, str) and thinking:
                out["thinking_content"] = thinking
        raw_calls = delta_dict.get("tool_calls")
        if isinstance(raw_calls, list):
            for raw_call in cast(list[Any], raw_calls):
                _accumulate_tool_call(pending, raw_call)
    if choice_dict.get("finish_reason") == "tool_calls" and pending:
        out["tool_calls"] = [_build_tool_input(acc) for acc in pending.values()]
        pending.clear()
    return out


def _build_tool_input(acc: dict[str, str]) -> llm.ToolInput:
    """Build a ToolInput from accumulated tool call fragments."""
    try:
        tool_args = json.loads(acc["arguments"] or "{}")
    except ValueError as err:
        raise HomeAssistantError(
            "Unexpected tool call arguments in the streaming response"
        ) from err
    if not isinstance(tool_args, dict):
        raise HomeAssistantError(
            "Unexpected tool call arguments in the streaming response"
        )
    return llm.ToolInput(
        tool_name=acc["name"],
        tool_args=cast(dict[str, Any], tool_args),
        id=acc["id"] or ulid_now(),
    )

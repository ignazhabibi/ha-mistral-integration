"""AI task entity for the Connector for Mistral AI integration."""

from __future__ import annotations

import json
import re
from typing import Any

import probatio
from homeassistant.components.ai_task import (
    AITaskEntity,
    AITaskEntityFeature,
    GenDataTask,
    GenDataTaskResult,
)
from homeassistant.components.conversation import ChatLog
from homeassistant.config_entries import ConfigSubentry
from homeassistant.core import HomeAssistant
from homeassistant.exceptions import HomeAssistantError
from homeassistant.helpers import llm
from homeassistant.helpers.entity_platform import AddConfigEntryEntitiesCallback

from . import MistralConfigEntry
from .api import MistralAuthError, MistralError
from .chat import (
    build_chat_payload,
    content_to_messages,
    extract_content_text,
    extract_message,
    is_truncated,
    truncated_error,
)
from .const import CONF_MODEL, SUBENTRY_TYPE_AI_TASK
from .models import get_model


def _strip_code_fences(text: str) -> str:
    """Strip optional markdown code fences from a model answer."""
    stripped = text.strip()
    if not stripped.startswith("```"):
        return text
    lines = stripped.splitlines()
    # Drop the opening fence (``` or ```json) and a closing fence.
    lines = lines[1:]
    if lines and lines[-1].strip() == "```":
        lines = lines[:-1]
    return "\n".join(lines).strip()


async def async_setup_entry(
    hass: HomeAssistant,
    entry: MistralConfigEntry,
    async_add_entities: AddConfigEntryEntitiesCallback,
) -> None:
    """Set up one AI task entity per AI task subentry."""
    for subentry in entry.subentries.values():
        if subentry.subentry_type != SUBENTRY_TYPE_AI_TASK:
            continue
        async_add_entities(
            [MistralAITaskEntity(entry, subentry)],
            config_subentry_id=subentry.subentry_id,
        )


class MistralAITaskEntity(AITaskEntity):
    """A Mistral AI task entity backed by one subentry."""

    _attr_has_entity_name = True
    _attr_supported_features = AITaskEntityFeature.GENERATE_DATA

    def __init__(self, entry: MistralConfigEntry, subentry: ConfigSubentry) -> None:
        """Initialize the entity from its subentry configuration."""
        self._entry = entry
        self._subentry = subentry
        self._attr_unique_id = subentry.subentry_id
        self._attr_name = subentry.title
        self._model_id = str(subentry.data[CONF_MODEL])

    async def _async_generate_data(
        self, task: GenDataTask, chat_log: ChatLog
    ) -> GenDataTaskResult:
        """Generate data with the Mistral chat completions API."""
        client = self._entry.runtime_data
        model = get_model(client.get_cached_models() or [], self._model_id)
        if model is None:
            raise HomeAssistantError(
                f"The configured model {self._model_id} is no longer available"
            )
        try:
            messages = await content_to_messages(self.hass, chat_log.content, model)
            payload = build_chat_payload(self._subentry.data, messages)
            if task.structure is not None:
                # Structure fields arrive as selector instances (the AI task
                # service wraps every field in one); they only convert to JSON
                # schema with a serializer. Prefer the one of the LLM API on
                # the chat log and fall back to Home Assistant's own selector
                # serializer, which AI task chat logs do not carry.
                serializer = (
                    chat_log.llm_api.custom_serializer if chat_log.llm_api else None
                ) or llm.selector_serializer
                payload["response_format"] = {
                    "type": "json_schema",
                    "json_schema": {
                        "name": re.sub(r"[^a-zA-Z0-9_-]", "_", task.name),
                        "schema": probatio.to_json_schema(
                            task.structure, custom_serializer=serializer
                        ),
                    },
                }
            data = await client.async_chat_completions(payload)
        except MistralAuthError as err:
            self._entry.async_start_reauth(self.hass)
            raise HomeAssistantError(
                "Mistral AI rejected the API key; reauthentication is required"
            ) from err
        except MistralError as err:
            raise HomeAssistantError(f"Error talking to Mistral AI: {err}") from err
        message = extract_message(data)
        if is_truncated(data):
            # Automations must not continue with incomplete data.
            raise truncated_error()
        text = extract_content_text(message.get("content")) or ""
        result_data: Any = text
        if task.structure is not None:
            try:
                result_data = json.loads(_strip_code_fences(text))
            except ValueError as err:
                raise HomeAssistantError(
                    "The model returned invalid JSON for the requested structure"
                ) from err
        return GenDataTaskResult(
            conversation_id=chat_log.conversation_id, data=result_data
        )

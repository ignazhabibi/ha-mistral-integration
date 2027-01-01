"""AI task entity for the Mistral AI integration."""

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
from homeassistant.helpers.entity_platform import AddEntitiesCallback

from . import MistralConfigEntry
from .api import MistralError
from .chat import build_chat_payload, content_to_messages, extract_message
from .const import CONF_MODEL, SUBENTRY_TYPE_AI_TASK
from .models import get_model


async def async_setup_entry(
    hass: HomeAssistant,
    entry: MistralConfigEntry,
    async_add_entities: AddEntitiesCallback,
) -> None:
    """Set up one AI task entity per AI task subentry."""
    async_add_entities(
        MistralAITaskEntity(entry, subentry)
        for subentry in entry.subentries.values()
        if subentry.subentry_type == SUBENTRY_TYPE_AI_TASK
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
                payload["response_format"] = {
                    "type": "json_schema",
                    "json_schema": {
                        "name": re.sub(r"[^a-zA-Z0-9_-]", "_", task.name),
                        "schema": probatio.to_json_schema(task.structure),
                    },
                }
            data = await client.async_chat_completions(payload)
        except MistralError as err:
            raise HomeAssistantError(f"Error talking to Mistral AI: {err}") from err
        message = extract_message(data)
        raw_content = message.get("content")
        text = raw_content if isinstance(raw_content, str) else ""
        result_data: Any = text
        if task.structure is not None:
            try:
                result_data = json.loads(text)
            except ValueError as err:
                raise HomeAssistantError(
                    "The model returned invalid JSON for the requested structure"
                ) from err
        return GenDataTaskResult(
            conversation_id=chat_log.conversation_id, data=result_data
        )

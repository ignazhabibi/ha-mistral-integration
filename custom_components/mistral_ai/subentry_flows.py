"""Config subentry flows for the Mistral AI integration.

Each flow follows a two-step pattern: step one collects name and model,
step two shows a capability-driven options form built from the selected
model's ``GET /v1/models`` data. Fields a model does not support are never
shown and never stored (project fallback rule).
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, cast

import probatio as vol
from homeassistant.config_entries import (
    SOURCE_RECONFIGURE,
    ConfigSubentryFlow,
    SubentryFlowResult,
)
from homeassistant.const import CONF_LLM_HASS_API, CONF_NAME
from homeassistant.exceptions import HomeAssistantError
from homeassistant.helpers import llm, selector
from homeassistant.helpers.selector import SelectOptionDict

from . import MistralConfigEntry
from .api import MistralClient
from .const import (
    CONF_DIARIZE,
    CONF_INSTRUCTION,
    CONF_LANGUAGE,
    CONF_MAX_TOKENS,
    CONF_MODEL,
    CONF_PROMPT,
    CONF_REASONING_EFFORT,
    CONF_RESPONSE_FORMAT,
    CONF_STREAMING,
    CONF_TEMPERATURE,
    CONF_VOICE,
    DEFAULT_MAX_TOKENS,
    DEFAULT_PROMPT,
    SUBENTRY_TYPE_AI_TASK,
    SUBENTRY_TYPE_CONVERSATION,
    SUBENTRY_TYPE_STT,
    SUBENTRY_TYPE_TTS,
)
from .models import (
    Model,
    capability_flag,
    default_temperature,
    get_model,
    model_options,
    reasoning_efforts,
    stt_languages,
    stt_supports_diarization,
    stt_timestamp_granularities,
    supports_temperature,
    tts_languages,
    tts_offline_capable,
    tts_response_formats,
    tts_supports_instruction,
    voice_options,
)


def _unique_id(subentry_type: str, name: str) -> str:
    """Return a subentry unique ID, unique within the parent entry."""
    return f"{subentry_type}:{name.strip().lower()}"


def _select_options(values: list[str]) -> list[SelectOptionDict]:
    """Build selector options from plain string values."""
    return [{"value": value, "label": value} for value in values]


class MistralSubentryFlow(ConfigSubentryFlow):
    """Base class for the Mistral AI subentry flows."""

    subentry_type: str
    capability: str

    @property
    def entry(self) -> MistralConfigEntry:
        """Return the parent config entry, typed."""
        return cast(MistralConfigEntry, self._get_entry())

    @property
    def client(self) -> MistralClient:
        """Return the shared API client of the parent entry."""
        return self.entry.runtime_data

    def models(self) -> list[Model]:
        """Return the cached model list."""
        return self.client.get_cached_models() or []

    def model(self, model_id: str) -> Model | None:
        """Return one model entry by ID."""
        return get_model(self.models(), model_id)

    async def _async_ensure_models(self) -> SubentryFlowResult | None:
        """Ensure the model cache is filled; abort with an error on failure."""
        try:
            await self.client.async_get_models()
        except HomeAssistantError:
            return self.async_abort(reason="cannot_connect")
        return None

    def _unique_id_taken(
        self, unique_id: str, exclude_subentry_id: str | None = None
    ) -> bool:
        """Return True if another subentry already uses this unique_id."""
        return any(
            subentry.unique_id == unique_id
            and subentry.subentry_id != exclude_subentry_id
            for subentry in self._get_entry().subentries.values()
        )

    def _user_schema(self, suggested: Mapping[str, Any] | None = None) -> vol.Schema:
        """Build the name and model step schema."""
        suggested = suggested or {}
        options: list[SelectOptionDict] = [
            {"value": option["value"], "label": option["label"]}
            for option in model_options(self.models(), self.capability)
        ]
        return vol.Schema(
            {
                vol.Required(
                    CONF_NAME, default=str(suggested.get(CONF_NAME, ""))
                ): selector.TextSelector(),  # pyright: ignore[reportUnknownMemberType]
                vol.Required(
                    CONF_MODEL, default=suggested.get(CONF_MODEL)
                ): selector.SelectSelector(  # pyright: ignore[reportUnknownMemberType]
                    selector.SelectSelectorConfig(
                        options=options,
                        mode=selector.SelectSelectorMode.DROPDOWN,
                    )
                ),
            }
        )

    async def _async_options_schema(
        self, model: Model, suggested: Mapping[str, Any] | None
    ) -> vol.Schema:
        """Build the capability-driven options schema. Overridden per type."""
        raise NotImplementedError

    def _suggested(
        self, key: str, suggested: Mapping[str, Any] | None, default: Any
    ) -> Any:
        """Return the suggested value for a key, falling back to a default."""
        if suggested is not None and key in suggested:
            return suggested[key]
        return default

    def _select_field(
        self,
        key: str,
        values: list[str],
        suggested: Mapping[str, Any] | None,
    ) -> dict[Any, Any]:
        """Build a dropdown field from string values with a suggested default."""
        default = self._suggested(key, suggested, values[0])
        if default not in values:
            # A suggested value from a previous model may not exist in the
            # new model's option list; fall back to the first option.
            default = values[0]
        return {
            vol.Optional(key, default=default): selector.SelectSelector(  # pyright: ignore[reportUnknownMemberType]
                selector.SelectSelectorConfig(
                    options=_select_options(values),
                    mode=selector.SelectSelectorMode.DROPDOWN,
                )
            )
        }

    async def async_step_user(
        self, user_input: dict[str, Any] | None = None
    ) -> SubentryFlowResult:
        """Step one: name and model."""
        if abort := await self._async_ensure_models():
            return abort
        if user_input is not None:
            self._name = str(user_input[CONF_NAME]).strip()
            self._model_id = str(user_input[CONF_MODEL])
            if self._unique_id_taken(_unique_id(self.subentry_type, self._name)):
                return self.async_show_form(
                    step_id="user",
                    data_schema=self._user_schema(suggested=user_input),
                    errors={CONF_NAME: "already_configured"},
                )
            return await self.async_step_options()
        return self.async_show_form(step_id="user", data_schema=self._user_schema())

    async def async_step_reconfigure(
        self, user_input: dict[str, Any] | None = None
    ) -> SubentryFlowResult:
        """Reconfigure: name and model, prefilled from the subentry."""
        if abort := await self._async_ensure_models():
            return abort
        subentry = self._get_reconfigure_subentry()
        if user_input is not None:
            self._name = str(user_input[CONF_NAME]).strip()
            self._model_id = str(user_input[CONF_MODEL])
            if self._unique_id_taken(
                _unique_id(self.subentry_type, self._name),
                exclude_subentry_id=subentry.subentry_id,
            ):
                return self.async_show_form(
                    step_id="reconfigure",
                    data_schema=self._user_schema(suggested=user_input),
                    errors={CONF_NAME: "already_configured"},
                )
            return await self.async_step_options()
        suggested = {CONF_NAME: subentry.title, **subentry.data}
        return self.async_show_form(
            step_id="reconfigure",
            data_schema=self._user_schema(suggested),
        )

    async def async_step_options(
        self, user_input: dict[str, Any] | None = None
    ) -> SubentryFlowResult:
        """Step two: capability-driven options for the chosen model."""
        if abort := await self._async_ensure_models():
            return abort
        model = self.model(self._model_id)
        if model is None:
            return self.async_abort(reason="model_not_found")
        suggested = (
            self._get_reconfigure_subentry().data
            if self.source == SOURCE_RECONFIGURE
            else None
        )
        if user_input is not None:
            if errors := self._options_errors(user_input):
                return self.async_show_form(
                    step_id="options",
                    data_schema=await self._async_options_schema(model, user_input),
                    errors=errors,
                )
            data = {CONF_MODEL: self._model_id, **user_input}
            if self.source == SOURCE_RECONFIGURE:
                # Full replace: keys unsupported by a newly chosen model must
                # not linger from the previous configuration. The entry's
                # update listener reloads the entry after the update, so this
                # aborts without scheduling a reload itself.
                return self.async_update_and_abort(  # pyright: ignore[reportUnknownMemberType]
                    self.entry,
                    self._get_reconfigure_subentry(),
                    unique_id=_unique_id(self.subentry_type, self._name),
                    title=self._name,
                    data=data,
                )
            return self.async_create_entry(
                title=self._name,
                data=data,
                unique_id=_unique_id(self.subentry_type, self._name),
            )
        return self.async_show_form(
            step_id="options",
            data_schema=await self._async_options_schema(model, suggested),
        )

    def _options_errors(self, user_input: dict[str, Any]) -> dict[str, str]:
        """Return form errors for submitted options; empty means valid."""
        return {}


def _temperature_field(
    model: Model, suggested: Mapping[str, Any] | None
) -> dict[Any, Any]:
    """Build the temperature field when the model supports it."""
    if not supports_temperature(model):
        return {}
    default: Any = default_temperature(model)
    if suggested is not None and CONF_TEMPERATURE in suggested:
        default = suggested[CONF_TEMPERATURE]
    return {
        vol.Optional(CONF_TEMPERATURE, default=default): selector.NumberSelector(  # pyright: ignore[reportUnknownMemberType]
            selector.NumberSelectorConfig(
                min=0, max=1.5, step=0.05, mode=selector.NumberSelectorMode.SLIDER
            )
        )
    }


def _max_tokens_field(suggested: Mapping[str, Any] | None) -> dict[Any, Any]:
    """Build the max tokens field."""
    default: Any = DEFAULT_MAX_TOKENS
    if suggested is not None and CONF_MAX_TOKENS in suggested:
        default = suggested[CONF_MAX_TOKENS]
    return {
        vol.Optional(CONF_MAX_TOKENS, default=default): selector.NumberSelector(  # pyright: ignore[reportUnknownMemberType]
            selector.NumberSelectorConfig(
                min=1, max=256000, mode=selector.NumberSelectorMode.BOX
            )
        )
    }


class ConversationSubentryFlow(MistralSubentryFlow):
    """Add and change a conversation agent."""

    subentry_type = SUBENTRY_TYPE_CONVERSATION
    capability = "completion_chat"

    async def _async_options_schema(
        self, model: Model, suggested: Mapping[str, Any] | None
    ) -> vol.Schema:
        """Build the conversation options schema from model capabilities."""
        schema: dict[Any, Any] = {
            vol.Optional(
                CONF_PROMPT,
                default=self._suggested(CONF_PROMPT, suggested, DEFAULT_PROMPT),
            ): selector.TextSelector(  # pyright: ignore[reportUnknownMemberType]
                selector.TextSelectorConfig(multiline=True)
            ),
            **_temperature_field(model, suggested),
            **_max_tokens_field(suggested),
        }
        efforts = reasoning_efforts(model)
        if efforts:
            schema.update(self._select_field(CONF_REASONING_EFFORT, efforts, suggested))
        if capability_flag(model, "function_calling"):
            # Tool control is only possible when the model supports function
            # calling; the empty value opts out of Home Assistant tools.
            api_options: list[SelectOptionDict] = [
                {"value": "", "label": "None (no Home Assistant tools)"},
                *[
                    {"value": api.id, "label": api.name}
                    for api in llm.async_get_apis(self.hass)
                ],
            ]
            default_api = self._suggested(
                CONF_LLM_HASS_API, suggested, llm.LLM_API_ASSIST
            )
            if default_api not in {option["value"] for option in api_options}:
                default_api = ""
            schema[vol.Optional(CONF_LLM_HASS_API, default=default_api)] = (
                selector.SelectSelector(  # pyright: ignore[reportUnknownMemberType]
                    selector.SelectSelectorConfig(
                        options=api_options,
                        mode=selector.SelectSelectorMode.DROPDOWN,
                    )
                )
            )
        schema[
            vol.Optional(
                CONF_STREAMING,
                default=self._suggested(CONF_STREAMING, suggested, True),
            )
        ] = selector.BooleanSelector()  # pyright: ignore[reportUnknownMemberType]
        return vol.Schema(schema)


class AITaskSubentryFlow(MistralSubentryFlow):
    """Add and change an AI task entity configuration."""

    subentry_type = SUBENTRY_TYPE_AI_TASK
    capability = "completion_chat"

    async def _async_options_schema(
        self, model: Model, suggested: Mapping[str, Any] | None
    ) -> vol.Schema:
        """Build the AI task options schema from model capabilities."""
        return vol.Schema(
            {
                **_temperature_field(model, suggested),
                **_max_tokens_field(suggested),
            }
        )


class TTSSubentryFlow(MistralSubentryFlow):
    """Add and change a text-to-speech configuration."""

    subentry_type = SUBENTRY_TYPE_TTS
    capability = "audio_speech"

    def _options_errors(self, user_input: dict[str, Any]) -> dict[str, str]:
        """Reject an empty voice; speech synthesis requires a voice ID."""
        voice = user_input.get(CONF_VOICE)
        if not isinstance(voice, str) or not voice.strip():
            return {CONF_VOICE: "voice_required"}
        return {}

    def models(self) -> list[Model]:
        """Return cached models, filtered to offline-capable TTS models."""
        return [
            model
            for model in super().models()
            if capability_flag(model, self.capability) and tts_offline_capable(model)
        ]

    async def _async_options_schema(
        self, model: Model, suggested: Mapping[str, Any] | None
    ) -> vol.Schema:
        """Build the TTS options schema, including voice selection."""
        schema: dict[Any, Any] = {}
        try:
            voices_response = await self.client.async_get_voices()
        except HomeAssistantError:
            # A failing voices endpoint must not break the flow; fall back
            # to the free-text voice field below.
            voices_response = {}
        voices = voice_options(voices_response)
        if voices:
            default_voice = self._suggested(CONF_VOICE, suggested, voices[0]["value"])
            if default_voice not in {option["value"] for option in voices}:
                default_voice = voices[0]["value"]
            schema[vol.Optional(CONF_VOICE, default=default_voice)] = (
                selector.SelectSelector(  # pyright: ignore[reportUnknownMemberType]
                    selector.SelectSelectorConfig(
                        options=voices,
                        mode=selector.SelectSelectorMode.DROPDOWN,
                    )
                )
            )
        else:
            # Voice list unavailable or unparseable: fall back to free text.
            schema[
                vol.Optional(
                    CONF_VOICE, default=self._suggested(CONF_VOICE, suggested, "")
                )
            ] = selector.TextSelector()  # pyright: ignore[reportUnknownMemberType]
        if tts_supports_instruction(model):
            schema[
                vol.Optional(
                    CONF_INSTRUCTION,
                    default=self._suggested(CONF_INSTRUCTION, suggested, ""),
                )
            ] = selector.TextSelector()  # pyright: ignore[reportUnknownMemberType]
        languages = tts_languages(model)
        if languages:
            schema.update(self._select_field(CONF_LANGUAGE, languages, suggested))
        formats = tts_response_formats(model)
        if formats:
            schema.update(self._select_field(CONF_RESPONSE_FORMAT, formats, suggested))
        return vol.Schema(schema)


class STTSubentryFlow(MistralSubentryFlow):
    """Add and change a speech-to-text configuration."""

    subentry_type = SUBENTRY_TYPE_STT
    capability = "audio_transcription"

    async def _async_options_schema(
        self, model: Model, suggested: Mapping[str, Any] | None
    ) -> vol.Schema:
        """Build the STT options schema from model capabilities."""
        schema: dict[Any, Any] = {}
        languages = stt_languages(model)
        if languages:
            schema.update(self._select_field(CONF_LANGUAGE, languages, suggested))
        # Diarization requires segment timestamps per the Mistral API docs.
        if stt_supports_diarization(model) and "segment" in stt_timestamp_granularities(
            model
        ):
            schema[
                vol.Optional(
                    CONF_DIARIZE,
                    default=self._suggested(CONF_DIARIZE, suggested, False),
                )
            ] = selector.BooleanSelector()  # pyright: ignore[reportUnknownMemberType]
        return vol.Schema(schema)

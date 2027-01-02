"""Tests for the Mistral AI config subentry flows."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest
from homeassistant.config_entries import SOURCE_USER, SubentryFlowContext
from homeassistant.const import CONF_API_KEY, CONF_LLM_HASS_API, CONF_NAME
from homeassistant.data_entry_flow import FlowResultType
from homeassistant.helpers import llm
from pytest_homeassistant.common import MockConfigEntry

from custom_components.mistral_connector.api import MistralError
from custom_components.mistral_connector.config_flow import MistralConfigFlow
from custom_components.mistral_connector.const import (
    CONF_API_REGION,
    CONF_INSTRUCTION,
    CONF_MAX_TOKENS,
    CONF_MODEL,
    CONF_PROMPT,
    CONF_REASONING_EFFORT,
    CONF_STREAMING,
    CONF_TEMPERATURE,
    CONF_VOICE,
    CONF_WEB_SEARCH,
    DOMAIN,
    SUBENTRY_TYPE_AI_TASK,
    SUBENTRY_TYPE_CONVERSATION,
    SUBENTRY_TYPE_STT,
    SUBENTRY_TYPE_TTS,
)
from custom_components.mistral_connector.models import (
    get_model,
    model_options,
    voice_languages,
    voice_options,
)

FIXTURE_PATH = Path(__file__).parent / "fixtures" / "mistral_models.json"
MODELS_URL = "https://api.mistral.ai/v1/models"
VOICES_URL = "https://api.mistral.ai/v2/audio/voices"


@pytest.fixture
def models_response() -> dict[str, Any]:
    """Load the verified real GET /v1/models response."""
    return json.loads(FIXTURE_PATH.read_text())


@pytest.fixture
def llm_apis(monkeypatch: pytest.MonkeyPatch) -> None:
    """Provide a fake LLM API list for the conversation options step."""
    monkeypatch.setattr(
        llm,
        "async_get_apis",
        lambda hass: [SimpleNamespace(id="assist", name="Home Assistant")],
    )


async def _setup_entry(
    hass, aioclient_mock, models_response: dict[str, Any], **kwargs: Any
) -> MockConfigEntry:
    """Create a loaded config entry whose client holds the model cache."""
    entry = MockConfigEntry(
        domain=DOMAIN,
        data={CONF_API_KEY: "test-key", CONF_API_REGION: "global"},
        unique_id="test-unique-id",
        **kwargs,
    )
    entry.add_to_hass(hass)
    aioclient_mock.get(MODELS_URL, json=models_response)
    assert await hass.config_entries.async_setup(entry.entry_id)
    await hass.async_block_till_done()
    return entry


async def _start_flow(
    hass, entry: MockConfigEntry, subentry_type: str
) -> dict[str, Any]:
    """Start a subentry create flow and return the first form result."""
    return await hass.config_entries.subentries.async_init(
        (entry.entry_id, subentry_type),
        context=SubentryFlowContext(source=SOURCE_USER),
    )


async def _start_reconfigure(
    hass, entry: MockConfigEntry, subentry_id: str
) -> dict[str, Any]:
    """Start a subentry reconfigure flow and return the first form result."""
    return cast(
        dict[str, Any],
        await entry.start_subentry_reconfigure_flow(hass, subentry_id),
    )


def _field_names(result: dict[str, Any]) -> set[str]:
    """Return the schema field names of a form result."""
    return {str(key) for key in result["data_schema"].schema}


def _suggested_llm_apis(result: dict[str, Any]) -> list[str]:
    """Return the suggested LLM APIs of a conversation options form."""
    return next(
        key.description["suggested_value"]
        for key in result["data_schema"].schema
        if str(key) == CONF_LLM_HASS_API
    )


def _conversation_input(**overrides: Any) -> dict[str, Any]:
    """Return a valid conversation options submission."""
    user_input = {
        CONF_PROMPT: "Be nice",
        CONF_TEMPERATURE: 0.5,
        CONF_MAX_TOKENS: 512,
        CONF_REASONING_EFFORT: "high",
        CONF_LLM_HASS_API: ["assist"],
        CONF_STREAMING: True,
    }
    user_input.update(overrides)
    return user_input


async def test_supported_subentry_types(hass) -> None:
    """All four subentry types are registered on the config flow."""
    # Arrange
    entry = MockConfigEntry(domain=DOMAIN, data={CONF_API_KEY: "test-key"})
    entry.add_to_hass(hass)

    # Act
    types = MistralConfigFlow.async_get_supported_subentry_types(entry)

    # Assert
    assert set(types) == {
        SUBENTRY_TYPE_CONVERSATION,
        SUBENTRY_TYPE_AI_TASK,
        SUBENTRY_TYPE_TTS,
        SUBENTRY_TYPE_STT,
    }


async def test_conversation_flow_create(
    hass, aioclient_mock, models_response: dict, llm_apis: None
) -> None:
    """A conversation agent is created in two capability-driven steps."""
    # Arrange
    entry = await _setup_entry(hass, aioclient_mock, models_response)
    result = await _start_flow(hass, entry, SUBENTRY_TYPE_CONVERSATION)
    assert result["type"] is FlowResultType.FORM
    assert result["step_id"] == "user"
    assert _field_names(result) == {CONF_NAME, CONF_MODEL}

    # Act: choose name and model
    result = await hass.config_entries.subentries.async_configure(
        result["flow_id"], {CONF_NAME: "Assist", CONF_MODEL: "mistral-5-0-flash"}
    )

    # Assert: options are driven by the model capabilities
    assert result["type"] is FlowResultType.FORM
    assert result["step_id"] == "options"
    assert _field_names(result) == {
        CONF_PROMPT,
        CONF_TEMPERATURE,
        CONF_MAX_TOKENS,
        CONF_REASONING_EFFORT,
        CONF_LLM_HASS_API,
        CONF_WEB_SEARCH,
        CONF_STREAMING,
    }

    # Act: submit options
    result = await hass.config_entries.subentries.async_configure(
        result["flow_id"], _conversation_input()
    )

    # Assert
    assert result["type"] is FlowResultType.CREATE_ENTRY
    assert result["title"] == "Assist"
    assert result["unique_id"] == "conversation:assist"
    assert result["data"][CONF_MODEL] == "mistral-5-0-flash"
    assert result["data"][CONF_TEMPERATURE] == 0.5
    assert result["data"][CONF_WEB_SEARCH] is False
    assert result["data"][CONF_REASONING_EFFORT] == "high"
    subentries = list(entry.subentries.values())
    assert len(subentries) == 1
    assert subentries[0].data[CONF_MODEL] == "mistral-5-0-flash"
    assert subentries[0].title == "Assist"


async def test_conversation_temperature_slider_capped(
    hass, aioclient_mock, models_response: dict
) -> None:
    """The temperature slider is capped at 1.0 (model defaults range 0-1)."""
    # Arrange
    entry = await _setup_entry(hass, aioclient_mock, models_response)
    result = await _start_flow(hass, entry, SUBENTRY_TYPE_CONVERSATION)

    # Act
    result = await hass.config_entries.subentries.async_configure(
        result["flow_id"], {CONF_NAME: "Assist", CONF_MODEL: "mistral-5-0-flash"}
    )

    # Assert: the number selector caps the slider at 1.0
    assert result["step_id"] == "options"
    selector = next(
        value
        for key, value in result["data_schema"].schema.items()
        if str(key) == CONF_TEMPERATURE
    )
    assert selector.config["max"] == 1.0
    assert selector.config["min"] == 0


async def test_conversation_options_without_temperature(
    hass,
    aioclient_mock,
    models_response: dict,
    llm_apis: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Models without temperature or reasoning hide those option fields."""
    # Arrange: a synthetic chat model without temperature and reasoning
    base = next(
        model for model in models_response["data"] if model["id"] == "codestral-2508"
    )
    synthetic = {
        **base,
        "id": "mini-model",
        "name": "Mini Model",
        "billing_model_name": "mini-model",
        "aliases": [],
        "default_model_temperature": None,
        "reasoning_efforts": None,
    }
    entry = await _setup_entry(hass, aioclient_mock, models_response)
    monkeypatch.setattr(entry.runtime_data, "get_cached_models", lambda: [synthetic])
    result = await _start_flow(hass, entry, SUBENTRY_TYPE_CONVERSATION)

    # Act
    result = await hass.config_entries.subentries.async_configure(
        result["flow_id"], {CONF_NAME: "Mini", CONF_MODEL: "mini-model"}
    )

    # Assert: no temperature, no reasoning effort
    assert result["step_id"] == "options"
    assert _field_names(result) == {
        CONF_PROMPT,
        CONF_MAX_TOKENS,
        CONF_LLM_HASS_API,
        CONF_WEB_SEARCH,
        CONF_STREAMING,
    }

    # Act: submit without the hidden fields
    result = await hass.config_entries.subentries.async_configure(
        result["flow_id"],
        {
            CONF_PROMPT: "Be nice",
            CONF_MAX_TOKENS: 128,
            CONF_LLM_HASS_API: ["assist"],
            CONF_STREAMING: False,
        },
    )

    # Assert
    assert result["type"] is FlowResultType.CREATE_ENTRY
    assert CONF_TEMPERATURE not in result["data"]
    assert CONF_REASONING_EFFORT not in result["data"]
    assert result["data"][CONF_STREAMING] is False


async def test_ai_task_flow_create(hass, aioclient_mock, models_response: dict) -> None:
    """An AI task configuration is created with temperature and max tokens."""
    # Arrange
    entry = await _setup_entry(hass, aioclient_mock, models_response)
    result = await _start_flow(hass, entry, SUBENTRY_TYPE_AI_TASK)
    assert result["step_id"] == "user"

    # Act
    result = await hass.config_entries.subentries.async_configure(
        result["flow_id"], {CONF_NAME: "Structuring", CONF_MODEL: "mistral-5-0-flash"}
    )

    # Assert
    assert result["step_id"] == "options"
    assert _field_names(result) == {CONF_TEMPERATURE, CONF_MAX_TOKENS}

    # Act
    result = await hass.config_entries.subentries.async_configure(
        result["flow_id"], {CONF_TEMPERATURE: 0.7, CONF_MAX_TOKENS: 256}
    )

    # Assert
    assert result["type"] is FlowResultType.CREATE_ENTRY
    assert result["unique_id"] == "ai_task:structuring"
    assert result["data"] == {
        CONF_MODEL: "mistral-5-0-flash",
        CONF_TEMPERATURE: 0.7,
        CONF_MAX_TOKENS: 256,
    }


async def test_tts_flow_create(hass, aioclient_mock, models_response: dict) -> None:
    """A TTS configuration is created with voice, language and format."""
    # Arrange
    aioclient_mock.get(
        VOICES_URL,
        json={
            "data": [
                {"id": "voice-1", "name": "Voice One"},
                {"id": "voice-2", "name": "Voice Two"},
            ]
        },
    )
    entry = await _setup_entry(hass, aioclient_mock, models_response)
    result = await _start_flow(hass, entry, SUBENTRY_TYPE_TTS)
    assert result["step_id"] == "user"

    # Act: voxtral-mini-tts-3-1
    result = await hass.config_entries.subentries.async_configure(
        result["flow_id"],
        {CONF_NAME: "Speaker", CONF_MODEL: "voxtral-mini-tts-3-1"},
    )

    # Assert: only the voice is configured; language and format follow
    # the voice / the per-call HA options, not separate config fields
    assert result["step_id"] == "options"
    assert _field_names(result) == {CONF_VOICE}

    # Act
    result = await hass.config_entries.subentries.async_configure(
        result["flow_id"],
        {CONF_VOICE: "voice-2"},
    )

    # Assert
    assert result["type"] is FlowResultType.CREATE_ENTRY
    assert result["data"][CONF_VOICE] == "voice-2"


async def test_tts_flow_voice_fallback(
    hass, aioclient_mock, models_response: dict
) -> None:
    """An unparseable voices response falls back to a free-text voice field."""
    # Arrange
    aioclient_mock.get(VOICES_URL, json={"unexpected": True})
    entry = await _setup_entry(hass, aioclient_mock, models_response)
    result = await _start_flow(hass, entry, SUBENTRY_TYPE_TTS)

    # Act
    result = await hass.config_entries.subentries.async_configure(
        result["flow_id"],
        {CONF_NAME: "Speaker", CONF_MODEL: "voxtral-mini-tts-2603"},
    )

    # Assert: free-text voice, no languages for this model
    assert result["step_id"] == "options"
    assert _field_names(result) == {CONF_VOICE}

    # Act
    result = await hass.config_entries.subentries.async_configure(
        result["flow_id"], {CONF_VOICE: "my-custom-voice"}
    )

    # Assert
    assert result["type"] is FlowResultType.CREATE_ENTRY
    assert result["data"][CONF_VOICE] == "my-custom-voice"


async def test_tts_flow_empty_voice_rejected(
    hass, aioclient_mock, models_response: dict
) -> None:
    """An empty free-text voice is rejected instead of saving a broken config."""
    # Arrange: unparseable voices response forces the free-text voice field
    aioclient_mock.get(VOICES_URL, json={"unexpected": True})
    entry = await _setup_entry(hass, aioclient_mock, models_response)
    result = await _start_flow(hass, entry, SUBENTRY_TYPE_TTS)
    result = await hass.config_entries.subentries.async_configure(
        result["flow_id"],
        {CONF_NAME: "Speaker", CONF_MODEL: "voxtral-mini-tts-2603"},
    )
    assert result["step_id"] == "options"

    # Act: submit an empty voice
    result = await hass.config_entries.subentries.async_configure(
        result["flow_id"], {CONF_VOICE: "   "}
    )

    # Assert: the form is shown again with a field error, no entry created
    assert result["type"] is FlowResultType.FORM
    assert result["step_id"] == "options"
    assert result["errors"] == {CONF_VOICE: "voice_required"}


async def test_stt_flow_create(hass, aioclient_mock, models_response: dict) -> None:
    """An STT configuration is created without an options step."""
    # Arrange
    entry = await _setup_entry(hass, aioclient_mock, models_response)
    result = await _start_flow(hass, entry, SUBENTRY_TYPE_STT)
    assert result["step_id"] == "user"

    # Act: STT has no configurable options, so the flow finishes directly
    # after the model selection instead of showing an empty options form
    result = await hass.config_entries.subentries.async_configure(
        result["flow_id"],
        {CONF_NAME: "Dictation", CONF_MODEL: "voxtral-mini-transcribe-3-1"},
    )

    # Assert
    assert result["type"] is FlowResultType.CREATE_ENTRY
    assert result["data"] == {CONF_MODEL: "voxtral-mini-transcribe-3-1"}


async def test_subentry_flow_model_not_found(
    hass,
    aioclient_mock,
    models_response: dict,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A model that vanished between steps aborts the flow."""
    # Arrange
    entry = await _setup_entry(hass, aioclient_mock, models_response)
    monkeypatch.setattr(
        "custom_components.mistral_connector.subentry_flows.get_model",
        lambda models, model_id: None,
    )
    result = await _start_flow(hass, entry, SUBENTRY_TYPE_CONVERSATION)

    # Act
    result = await hass.config_entries.subentries.async_configure(
        result["flow_id"], {CONF_NAME: "Assist", CONF_MODEL: "mistral-5-0-flash"}
    )

    # Assert
    assert result["type"] is FlowResultType.ABORT
    assert result["reason"] == "model_not_found"


async def test_subentry_flow_cannot_connect(
    hass,
    aioclient_mock,
    models_response: dict,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A failing model fetch aborts the flow with cannot_connect."""
    # Arrange
    entry = await _setup_entry(hass, aioclient_mock, models_response)

    async def _raise() -> list:
        raise MistralError("boom")

    monkeypatch.setattr(entry.runtime_data, "async_get_models", _raise)

    # Act
    result = await _start_flow(hass, entry, SUBENTRY_TYPE_CONVERSATION)

    # Assert
    assert result["type"] is FlowResultType.ABORT
    assert result["reason"] == "cannot_connect"


async def test_subentry_reconfigure_cannot_connect(
    hass,
    aioclient_mock,
    models_response: dict,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A failing model fetch aborts a reconfigure flow with cannot_connect."""
    # Arrange
    entry = await _setup_entry(
        hass,
        aioclient_mock,
        models_response,
        subentries_data=[
            {
                "data": {CONF_MODEL: "mistral-5-0-flash"},
                "subentry_type": SUBENTRY_TYPE_CONVERSATION,
                "title": "Assist",
                "unique_id": "conversation:assist",
            }
        ],
    )
    subentry_id = next(iter(entry.subentries))

    async def _raise() -> list:
        raise MistralError("boom")

    monkeypatch.setattr(entry.runtime_data, "async_get_models", _raise)

    # Act
    result = await _start_reconfigure(hass, entry, subentry_id)

    # Assert
    assert result["type"] is FlowResultType.ABORT
    assert result["reason"] == "cannot_connect"


async def test_subentry_options_cannot_connect(
    hass,
    aioclient_mock,
    models_response: dict,
    llm_apis: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A model fetch failing between steps aborts with cannot_connect."""
    # Arrange: the third fetch (options step) fails, earlier ones succeed
    entry = await _setup_entry(hass, aioclient_mock, models_response)
    real_get_models = entry.runtime_data.async_get_models
    calls = 0

    async def _flaky() -> list:
        nonlocal calls
        calls += 1
        if calls >= 3:
            raise MistralError("boom")
        return await real_get_models()

    monkeypatch.setattr(entry.runtime_data, "async_get_models", _flaky)
    result = await _start_flow(hass, entry, SUBENTRY_TYPE_CONVERSATION)

    # Act: the user step succeeds, the options step aborts
    result = await hass.config_entries.subentries.async_configure(
        result["flow_id"], {CONF_NAME: "Assist", CONF_MODEL: "mistral-5-0-flash"}
    )

    # Assert
    assert result["type"] is FlowResultType.ABORT
    assert result["reason"] == "cannot_connect"


async def test_subentry_flow_duplicate_name(
    hass, aioclient_mock, models_response: dict, llm_apis: None
) -> None:
    """A name that collides with an existing subentry shows a form error."""
    # Arrange: an entry that already has a conversation subentry named Assist
    entry = await _setup_entry(
        hass,
        aioclient_mock,
        models_response,
        subentries_data=[
            {
                "data": {CONF_MODEL: "mistral-5-0-flash"},
                "subentry_type": SUBENTRY_TYPE_CONVERSATION,
                "title": "Assist",
                "unique_id": "conversation:assist",
            }
        ],
    )
    result = await _start_flow(hass, entry, SUBENTRY_TYPE_CONVERSATION)

    # Act
    result = await hass.config_entries.subentries.async_configure(
        result["flow_id"], {CONF_NAME: "Assist", CONF_MODEL: "mistral-5-0-flash"}
    )

    # Assert
    assert result["type"] is FlowResultType.FORM
    assert result["step_id"] == "user"
    assert result["errors"] == {CONF_NAME: "already_configured"}


async def test_subentry_reconfigure(
    hass, aioclient_mock, models_response: dict, llm_apis: None
) -> None:
    """Reconfigure prefills values and fully replaces the subentry data."""
    # Arrange: an entry with one conversation subentry using a reasoning model
    entry = await _setup_entry(
        hass,
        aioclient_mock,
        models_response,
        subentries_data=[
            {
                "data": {
                    CONF_MODEL: "mistral-5-0-flash",
                    CONF_PROMPT: "Old prompt",
                    CONF_TEMPERATURE: 0.5,
                    CONF_MAX_TOKENS: 512,
                    CONF_REASONING_EFFORT: "high",
                    CONF_LLM_HASS_API: "assist",
                    CONF_STREAMING: True,
                },
                "subentry_type": SUBENTRY_TYPE_CONVERSATION,
                "title": "Assist",
                "unique_id": "conversation:assist",
            }
        ],
    )
    subentry_id = next(iter(entry.subentries))

    # Act: start the reconfigure flow
    result = await _start_reconfigure(hass, entry, subentry_id)

    # Assert: prefilled name and model form
    assert result["type"] is FlowResultType.FORM
    assert result["step_id"] == "reconfigure"
    assert _field_names(result) == {CONF_NAME, CONF_MODEL}

    # Act: switch to a model without reasoning support
    result = await hass.config_entries.subentries.async_configure(
        result["flow_id"], {CONF_NAME: "Assist", CONF_MODEL: "codestral-2508"}
    )

    # Assert: options for the new model, without reasoning effort
    assert result["step_id"] == "options"
    assert _field_names(result) == {
        CONF_PROMPT,
        CONF_TEMPERATURE,
        CONF_MAX_TOKENS,
        CONF_LLM_HASS_API,
        CONF_WEB_SEARCH,
        CONF_STREAMING,
    }

    # Act: submit new options
    result = await hass.config_entries.subentries.async_configure(
        result["flow_id"],
        {
            CONF_PROMPT: "New prompt",
            CONF_TEMPERATURE: 0.2,
            CONF_MAX_TOKENS: 256,
            CONF_LLM_HASS_API: ["assist"],
            CONF_STREAMING: False,
        },
    )
    await hass.async_block_till_done()

    # Assert: abort with success and fully replaced data (no lingering keys)
    assert result["type"] is FlowResultType.ABORT
    assert result["reason"] == "reconfigure_successful"
    subentry = entry.subentries[subentry_id]
    assert subentry.data[CONF_MODEL] == "codestral-2508"
    assert subentry.data[CONF_PROMPT] == "New prompt"
    assert CONF_REASONING_EFFORT not in subentry.data


async def test_subentry_reconfigure_stt(
    hass, aioclient_mock, models_response: dict
) -> None:
    """STT reconfigure finishes directly and drops legacy option keys."""
    # Arrange: legacy subentry with keys that are no longer read
    entry = await _setup_entry(
        hass,
        aioclient_mock,
        models_response,
        subentries_data=[
            {
                "data": {
                    CONF_MODEL: "voxtral-mini-transcribe-3-1",
                    "diarize": True,
                    "language": "de",
                },
                "subentry_type": SUBENTRY_TYPE_STT,
                "title": "Dictation",
                "unique_id": "stt:dictation",
            }
        ],
    )
    subentry_id = next(iter(entry.subentries))
    result = await _start_reconfigure(hass, entry, subentry_id)
    assert result["step_id"] == "reconfigure"

    # Act: keep name and model; no options form is shown for STT
    result = await hass.config_entries.subentries.async_configure(
        result["flow_id"],
        {CONF_NAME: "Dictation", CONF_MODEL: "voxtral-mini-transcribe-3-1"},
    )
    await hass.async_block_till_done()

    # Assert: success with fully replaced data (legacy keys dropped)
    assert result["type"] is FlowResultType.ABORT
    assert result["reason"] == "reconfigure_successful"
    subentry = entry.subentries[subentry_id]
    assert subentry.data == {CONF_MODEL: "voxtral-mini-transcribe-3-1"}


async def test_subentry_reconfigure_duplicate_name(
    hass, aioclient_mock, models_response: dict, llm_apis: None
) -> None:
    """Reconfiguring to another subentry's name shows a form error."""
    # Arrange: two conversation subentries
    entry = await _setup_entry(
        hass,
        aioclient_mock,
        models_response,
        subentries_data=[
            {
                "data": {CONF_MODEL: "mistral-5-0-flash"},
                "subentry_type": SUBENTRY_TYPE_CONVERSATION,
                "title": "Assist",
                "unique_id": "conversation:assist",
            },
            {
                "data": {CONF_MODEL: "mistral-5-0-flash"},
                "subentry_type": SUBENTRY_TYPE_CONVERSATION,
                "title": "Second",
                "unique_id": "conversation:second",
            },
        ],
    )
    subentry_id = next(
        key
        for key, subentry in entry.subentries.items()
        if subentry.unique_id == "conversation:second"
    )
    result = await _start_reconfigure(hass, entry, subentry_id)

    # Act: rename to the other subentry's name
    result = await hass.config_entries.subentries.async_configure(
        result["flow_id"], {CONF_NAME: "Assist", CONF_MODEL: "mistral-5-0-flash"}
    )

    # Assert
    assert result["type"] is FlowResultType.FORM
    assert result["step_id"] == "reconfigure"
    assert result["errors"] == {CONF_NAME: "already_configured"}


def test_voice_options_parsing() -> None:
    """Voice options are parsed defensively from the voices response."""
    # Assert
    assert voice_options({}) == []
    assert voice_options({"data": "nope"}) == []
    assert voice_options(
        {
            "data": [
                {"no_id": 1},
                "string",
                {"id": "v1", "name": "Voice"},
                {"id": "v2"},
            ]
        }
    ) == [{"value": "v1", "label": "Voice"}, {"value": "v2", "label": "v2"}]


def test_voice_options_language_labels() -> None:
    """Voice labels carry their language codes for language-aware picking."""
    # Act
    options = voice_options(
        {
            "data": [
                {"id": "lars", "name": "Lars", "languages": ["de"]},
                {"id": "marc", "name": "Marc", "languages": ["en-US", "en"]},
                {"id": "no-lang", "name": "Ohne"},
                {"id": "regional", "languages": ["de-DE", "de_at"]},
            ]
        }
    )

    # Assert: primary codes, upper-cased, deduplicated; no languages = plain
    assert options == [
        {"value": "lars", "label": "Lars (DE)"},
        {"value": "marc", "label": "Marc (EN)"},
        {"value": "no-lang", "label": "Ohne"},
        {"value": "regional", "label": "regional (DE)"},
    ]


def test_voice_languages_mapping() -> None:
    """Voice languages are mapped by voice id for picker ordering."""
    # Act & Assert
    assert voice_languages({}) == {}
    assert voice_languages({"data": "nope"}) == {}
    assert voice_languages(
        {
            "data": [
                {"id": "lars", "languages": ["de"]},
                {"id": "marc", "languages": ["en-US"]},
                {"no_id": True},
                "string",
            ]
        }
    ) == {"lars": ["DE"], "marc": ["EN"]}


def test_model_options_dedup() -> None:
    """The model selector shows one representative per billing group."""
    # Arrange
    models = json.loads(FIXTURE_PATH.read_text())["data"]

    # Act
    options = model_options(models, "audio_speech")

    # Assert: 5 TTS models collapse to 3 billing groups, no -latest values
    assert len(options) == 3
    values = {option["value"] for option in options}
    assert not any(value.endswith("-latest") for value in values)


async def test_subentry_reconfigure_rename_updates_unique_id(
    hass, aioclient_mock, models_response: dict, llm_apis: None
) -> None:
    """Renaming in reconfigure updates the derived unique_id."""
    # Arrange
    entry = await _setup_entry(
        hass,
        aioclient_mock,
        models_response,
        subentries_data=[
            {
                "data": {
                    CONF_MODEL: "mistral-5-0-flash",
                    CONF_PROMPT: "Be nice",
                    CONF_TEMPERATURE: 0.5,
                    CONF_MAX_TOKENS: 512,
                    CONF_REASONING_EFFORT: "high",
                    CONF_LLM_HASS_API: "assist",
                    CONF_STREAMING: True,
                },
                "subentry_type": SUBENTRY_TYPE_CONVERSATION,
                "title": "Assist",
                "unique_id": "conversation:assist",
            }
        ],
    )
    subentry_id = next(iter(entry.subentries))
    result = await _start_reconfigure(hass, entry, subentry_id)

    # Act: rename to "Second"
    result = await hass.config_entries.subentries.async_configure(
        result["flow_id"], {CONF_NAME: "Second", CONF_MODEL: "mistral-5-0-flash"}
    )
    assert result["step_id"] == "options"
    result = await hass.config_entries.subentries.async_configure(
        result["flow_id"], _conversation_input()
    )
    await hass.async_block_till_done()

    # Assert: unique_id follows the new name
    assert result["type"] is FlowResultType.ABORT
    assert result["reason"] == "reconfigure_successful"
    subentry = entry.subentries[subentry_id]
    assert subentry.title == "Second"
    assert subentry.unique_id == "conversation:second"

    # Act: the old name is free again
    result = await _start_flow(hass, entry, SUBENTRY_TYPE_CONVERSATION)
    result = await hass.config_entries.subentries.async_configure(
        result["flow_id"], {CONF_NAME: "Assist", CONF_MODEL: "mistral-5-0-flash"}
    )

    # Assert: no false duplicate rejection
    assert result["type"] is FlowResultType.FORM
    assert result["step_id"] == "options"
    assert not result.get("errors")


async def test_subentry_reconfigure_rename_collision(
    hass, aioclient_mock, models_response: dict, llm_apis: None
) -> None:
    """Renaming to an existing subentry's name is still rejected."""
    # Arrange
    entry = await _setup_entry(
        hass,
        aioclient_mock,
        models_response,
        subentries_data=[
            {
                "data": {CONF_MODEL: "mistral-5-0-flash"},
                "subentry_type": SUBENTRY_TYPE_CONVERSATION,
                "title": "Assist",
                "unique_id": "conversation:assist",
            },
            {
                "data": {CONF_MODEL: "mistral-5-0-flash"},
                "subentry_type": SUBENTRY_TYPE_CONVERSATION,
                "title": "Second",
                "unique_id": "conversation:second",
            },
        ],
    )
    subentry_id = next(
        key
        for key, subentry in entry.subentries.items()
        if subentry.unique_id == "conversation:assist"
    )
    result = await _start_reconfigure(hass, entry, subentry_id)

    # Act: rename "Assist" to the existing "Second"
    result = await hass.config_entries.subentries.async_configure(
        result["flow_id"], {CONF_NAME: "Second", CONF_MODEL: "mistral-5-0-flash"}
    )

    # Assert
    assert result["type"] is FlowResultType.FORM
    assert result["step_id"] == "reconfigure"
    assert result["errors"] == {CONF_NAME: "already_configured"}


async def test_tts_flow_voices_error_fallback(
    hass, aioclient_mock, models_response: dict
) -> None:
    """A failing voices endpoint falls back to the free-text voice field."""
    # Arrange
    aioclient_mock.get(VOICES_URL, status=500)
    entry = await _setup_entry(hass, aioclient_mock, models_response)
    result = await _start_flow(hass, entry, SUBENTRY_TYPE_TTS)

    # Act
    result = await hass.config_entries.subentries.async_configure(
        result["flow_id"],
        {CONF_NAME: "Speaker", CONF_MODEL: "voxtral-mini-tts-2603"},
    )

    # Assert: free-text voice instead of a crashed flow
    assert result["type"] is FlowResultType.FORM
    assert result["step_id"] == "options"
    assert _field_names(result) == {CONF_VOICE}

    # Act: submit with a free-text voice
    result = await hass.config_entries.subentries.async_configure(
        result["flow_id"], {CONF_VOICE: "my-voice"}
    )

    # Assert
    assert result["type"] is FlowResultType.CREATE_ENTRY
    assert result["data"][CONF_VOICE] == "my-voice"


async def test_conversation_options_no_function_calling(
    hass,
    aioclient_mock,
    models_response: dict,
    llm_apis: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Models without function calling hide the LLM API field."""
    # Arrange: a synthetic chat model without function calling
    base = next(
        model for model in models_response["data"] if model["id"] == "mistral-5-0-flash"
    )
    synthetic = {
        **base,
        "id": "no-tools-model",
        "billing_model_name": "no-tools-model",
        "aliases": [],
        "capabilities": {**base["capabilities"], "function_calling": False},
    }
    entry = await _setup_entry(hass, aioclient_mock, models_response)
    monkeypatch.setattr(entry.runtime_data, "get_cached_models", lambda: [synthetic])
    result = await _start_flow(hass, entry, SUBENTRY_TYPE_CONVERSATION)

    # Act
    result = await hass.config_entries.subentries.async_configure(
        result["flow_id"], {CONF_NAME: "Plain", CONF_MODEL: "no-tools-model"}
    )

    # Assert: no LLM API field without function calling
    assert result["step_id"] == "options"
    assert _field_names(result) == {
        CONF_PROMPT,
        CONF_TEMPERATURE,
        CONF_MAX_TOKENS,
        CONF_REASONING_EFFORT,
        CONF_STREAMING,
    }


@pytest.mark.parametrize("selection", [{CONF_LLM_HASS_API: []}, {}])
async def test_conversation_options_llm_api_opt_out(
    hass,
    aioclient_mock,
    models_response: dict,
    llm_apis: None,
    selection: dict[str, Any],
) -> None:
    """Deselecting all LLM APIs never restores the suggested one."""
    # Arrange
    entry = await _setup_entry(hass, aioclient_mock, models_response)
    result = await _start_flow(hass, entry, SUBENTRY_TYPE_CONVERSATION)
    result = await hass.config_entries.subentries.async_configure(
        result["flow_id"], {CONF_NAME: "Assist", CONF_MODEL: "mistral-5-0-flash"}
    )
    assert _suggested_llm_apis(result) == ["assist"]
    user_input = _conversation_input()
    del user_input[CONF_LLM_HASS_API]

    # Act: opt out of Home Assistant tools
    result = await hass.config_entries.subentries.async_configure(
        result["flow_id"], {**user_input, **selection}
    )

    # Assert
    assert result["type"] is FlowResultType.CREATE_ENTRY
    assert not result["data"].get(CONF_LLM_HASS_API)


async def test_tts_flow_instruction_field(
    hass,
    aioclient_mock,
    models_response: dict,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """TTS models with instruction support show the instruction field."""
    # Arrange: a synthetic TTS model with instruction support
    base = next(
        model
        for model in models_response["data"]
        if model["id"] == "voxtral-mini-tts-3-1"
    )
    synthetic = {
        **base,
        "id": "tts-instruct",
        "billing_model_name": "tts-instruct",
        "aliases": [],
        "audio_speech_capabilities": {
            **base["audio_speech_capabilities"],
            "instruction": True,
        },
    }
    aioclient_mock.get(
        VOICES_URL, json={"data": [{"id": "voice-1", "name": "Voice One"}]}
    )
    entry = await _setup_entry(hass, aioclient_mock, models_response)
    monkeypatch.setattr(entry.runtime_data, "get_cached_models", lambda: [synthetic])
    result = await _start_flow(hass, entry, SUBENTRY_TYPE_TTS)

    # Act
    result = await hass.config_entries.subentries.async_configure(
        result["flow_id"], {CONF_NAME: "Speaker", CONF_MODEL: "tts-instruct"}
    )

    # Assert: instruction field appears
    assert result["step_id"] == "options"
    assert CONF_INSTRUCTION in _field_names(result)

    # Act: submit with an instruction
    model = get_model([synthetic], "tts-instruct")
    assert model is not None
    result = await hass.config_entries.subentries.async_configure(
        result["flow_id"],
        {
            CONF_VOICE: "voice-1",
            CONF_INSTRUCTION: "Speak cheerfully",
        },
    )

    # Assert
    assert result["type"] is FlowResultType.CREATE_ENTRY
    assert result["data"][CONF_INSTRUCTION] == "Speak cheerfully"


async def test_reconfigure_reasoning_effort_suggested_filtered(
    hass, aioclient_mock, models_response: dict
) -> None:
    """A stored reasoning effort outside the new model's list falls back."""
    # Arrange: stored effort "xhigh" exists for deepseek but not for glm
    entry = await _setup_entry(
        hass,
        aioclient_mock,
        models_response,
        subentries_data=[
            {
                "data": {
                    CONF_MODEL: "deepseek-v4-1-flash-1017",
                    CONF_REASONING_EFFORT: "xhigh",
                },
                "subentry_type": SUBENTRY_TYPE_CONVERSATION,
                "title": "Assistant",
                "unique_id": "conversation:assistant",
            }
        ],
    )
    subentry_id = next(iter(entry.subentries))
    result = await _start_reconfigure(hass, entry, subentry_id)

    # Act: switch to a model whose efforts do not include "xhigh"
    result = await hass.config_entries.subentries.async_configure(
        result["flow_id"], {CONF_NAME: "Assistant", CONF_MODEL: "zai-glm-5-3-flash"}
    )

    # Assert: the unknown effort is not the default; the first option is
    assert result["step_id"] == "options"
    effort_field = {
        str(key): key.default()
        for key in result["data_schema"].schema
        if str(key) == CONF_REASONING_EFFORT
    }
    assert effort_field[CONF_REASONING_EFFORT] == "low"


@pytest.mark.usefixtures("llm_apis")
@pytest.mark.parametrize(
    ("stored", "suggested"),
    [
        ("assist", ["assist"]),
        ("", []),
        ("nonexistent-api", []),
        (["assist", "nonexistent-api"], ["assist"]),
    ],
)
async def test_reconfigure_llm_api_suggested_filtered(
    hass,
    aioclient_mock,
    models_response: dict,
    stored: str | list[str],
    suggested: list[str],
) -> None:
    """Stored LLM APIs are suggested in both formats when still registered."""
    # Arrange
    entry = await _setup_entry(
        hass,
        aioclient_mock,
        models_response,
        subentries_data=[
            {
                "data": {
                    CONF_MODEL: "mistral-5-0-flash",
                    CONF_PROMPT: "Be nice",
                    CONF_TEMPERATURE: 0.5,
                    CONF_MAX_TOKENS: 512,
                    CONF_REASONING_EFFORT: "high",
                    CONF_LLM_HASS_API: stored,
                    CONF_STREAMING: True,
                },
                "subentry_type": SUBENTRY_TYPE_CONVERSATION,
                "title": "Assist",
                "unique_id": "conversation:assist",
            }
        ],
    )
    subentry_id = next(iter(entry.subentries))
    result = await _start_reconfigure(hass, entry, subentry_id)

    # Act: keep name and model
    result = await hass.config_entries.subentries.async_configure(
        result["flow_id"], {CONF_NAME: "Assist", CONF_MODEL: "mistral-5-0-flash"}
    )

    # Assert
    assert result["step_id"] == "options"
    assert _suggested_llm_apis(result) == suggested


async def test_reconfigure_empty_voice_rejected(
    hass, aioclient_mock, models_response: dict
) -> None:
    """The reconfigure path also rejects an empty voice."""
    # Arrange: unparseable voices response forces the free-text voice field
    aioclient_mock.get(VOICES_URL, json={"unexpected": True})
    entry = await _setup_entry(
        hass,
        aioclient_mock,
        models_response,
        subentries_data=[
            {
                "data": {
                    CONF_MODEL: "voxtral-mini-tts-2603",
                    CONF_VOICE: "old-voice",
                },
                "subentry_type": SUBENTRY_TYPE_TTS,
                "title": "Speaker",
                "unique_id": "tts:speaker",
            }
        ],
    )
    subentry_id = next(iter(entry.subentries))
    result = await _start_reconfigure(hass, entry, subentry_id)
    result = await hass.config_entries.subentries.async_configure(
        result["flow_id"], {CONF_NAME: "Speaker", CONF_MODEL: "voxtral-mini-tts-2603"}
    )
    assert result["step_id"] == "options"

    # Act: submit an empty voice
    result = await hass.config_entries.subentries.async_configure(
        result["flow_id"], {CONF_VOICE: ""}
    )

    # Assert: the form is shown again with a field error, nothing saved
    assert result["type"] is FlowResultType.FORM
    assert result["errors"] == {CONF_VOICE: "voice_required"}


async def test_reconfigure_voice_suggested_filtered(
    hass, aioclient_mock, models_response: dict
) -> None:
    """A stored voice that is no longer offered falls back to the first."""
    # Arrange
    aioclient_mock.get(
        VOICES_URL,
        json={"data": [{"id": "voice-1", "name": "Voice One"}]},
    )
    entry = await _setup_entry(
        hass,
        aioclient_mock,
        models_response,
        subentries_data=[
            {
                "data": {
                    CONF_MODEL: "voxtral-mini-tts-2603",
                    CONF_VOICE: "old-voice",
                },
                "subentry_type": SUBENTRY_TYPE_TTS,
                "title": "Speaker",
                "unique_id": "tts:speaker",
            }
        ],
    )
    subentry_id = next(iter(entry.subentries))
    result = await _start_reconfigure(hass, entry, subentry_id)

    # Act: keep name and model
    result = await hass.config_entries.subentries.async_configure(
        result["flow_id"], {CONF_NAME: "Speaker", CONF_MODEL: "voxtral-mini-tts-2603"}
    )

    # Assert: the unknown voice is not the default; the first option is
    assert result["step_id"] == "options"
    voice_field = {
        str(key): key.default()
        for key in result["data_schema"].schema
        if str(key) == CONF_VOICE
    }
    assert voice_field[CONF_VOICE] == "voice-1"


@pytest.mark.parametrize(
    "subentry_type",
    [
        SUBENTRY_TYPE_CONVERSATION,
        SUBENTRY_TYPE_AI_TASK,
        SUBENTRY_TYPE_TTS,
        SUBENTRY_TYPE_STT,
    ],
)
async def test_subentry_flow_entry_not_loaded(
    hass, aioclient_mock, subentry_type: str
) -> None:
    """Without a loaded account, the flow explains why nothing can be added."""
    # Arrange
    entry = MockConfigEntry(
        domain=DOMAIN,
        data={CONF_API_KEY: "test-key", CONF_API_REGION: "global"},
        unique_id="test-unique-id",
    )
    entry.add_to_hass(hass)
    aioclient_mock.get(MODELS_URL, status=500)
    assert not await hass.config_entries.async_setup(entry.entry_id)

    # Act
    result = await _start_flow(hass, entry, subentry_type)

    # Assert
    assert result["type"] is FlowResultType.ABORT
    assert result["reason"] == "entry_not_loaded"


async def test_reconfigure_cleared_fields_stay_empty(
    hass, aioclient_mock, models_response: dict, llm_apis: None
) -> None:
    """Fields the user cleared neither keep nor get back their old value."""
    # Arrange
    entry = await _setup_entry(
        hass,
        aioclient_mock,
        models_response,
        subentries_data=[
            {
                "data": {CONF_MODEL: "mistral-5-0-flash", **_conversation_input()},
                "subentry_type": SUBENTRY_TYPE_CONVERSATION,
                "title": "Assist",
                "unique_id": "conversation:assist",
            }
        ],
    )
    subentry_id = next(iter(entry.subentries))
    names = {CONF_NAME: "Assist", CONF_MODEL: "mistral-5-0-flash"}
    user_input = _conversation_input()
    del user_input[CONF_PROMPT], user_input[CONF_MAX_TOKENS]

    # Act: the frontend omits cleared fields
    result = await _start_reconfigure(hass, entry, subentry_id)
    result = await hass.config_entries.subentries.async_configure(
        result["flow_id"], names
    )
    await hass.config_entries.subentries.async_configure(result["flow_id"], user_input)
    await hass.async_block_till_done()

    # Assert
    data = entry.subentries[subentry_id].data
    assert CONF_PROMPT not in data
    assert CONF_MAX_TOKENS not in data

    # Assert: the next form does not suggest the initial values again
    result = await _start_reconfigure(hass, entry, subentry_id)
    result = await hass.config_entries.subentries.async_configure(
        result["flow_id"], names
    )
    suggested = {
        str(key): key.description["suggested_value"]
        for key in result["data_schema"].schema
        if str(key) in {CONF_PROMPT, CONF_MAX_TOKENS}
    }
    assert suggested == {CONF_PROMPT: None, CONF_MAX_TOKENS: None}

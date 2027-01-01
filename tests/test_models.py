"""Tests for the model capability helpers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from custom_components.mistral_ai.models import (
    deduplicate_models,
    default_temperature,
    filter_by_capability,
    get_model,
    model_options,
    reasoning_efforts,
    stt_languages,
    stt_supports_diarization,
    stt_timestamp_granularities,
    supports_temperature,
    to_iso639_1,
    tts_languages,
    tts_offline_capable,
    tts_response_formats,
    tts_supports_instruction,
)

FIXTURE_PATH = Path(__file__).parent / "fixtures" / "mistral_models.json"


@pytest.fixture
def models() -> list[dict[str, Any]]:
    """Load the verified real GET /v1/models response."""
    return json.loads(FIXTURE_PATH.read_text())["data"]


def _model(model_id: str, **overrides: Any) -> dict[str, Any]:
    """Build a synthetic model entry for edge-case tests."""
    model: dict[str, Any] = {
        "id": model_id,
        "name": model_id,
        "capabilities": {},
        "billing_model_name": model_id,
    }
    model.update(overrides)
    return model


def test_filter_by_capability(models: list[dict[str, Any]]) -> None:
    """Filtering uses the boolean flags strictly."""
    # Act and assert
    assert len(filter_by_capability(models, "completion_chat")) == 41
    assert len(filter_by_capability(models, "audio_speech")) == 5
    # Realtime models have audio_transcription false and are excluded.
    assert len(filter_by_capability(models, "audio_transcription")) == 8
    assert filter_by_capability(models, "nonexistent_flag") == []


def test_deduplicate_models_groups_aliases(models: list[dict[str, Any]]) -> None:
    """Alias groups collapse to one representative each."""
    # Act
    result = deduplicate_models(models)

    # Assert
    ids = [model["id"] for model in result]
    assert len(ids) == len(set(ids))
    # The mistral-5-flash group has two aliases and collapses to one.
    flash_group = [i for i in ids if i.startswith("mistral-5-")]
    assert len(flash_group) == 2  # flash and nano groups
    assert ids == sorted(ids)


def test_deduplicate_models_prefers_dated_and_avoids_deprecated() -> None:
    """Within a group, dated IDs beat -latest and deprecated members lose."""
    # Arrange
    group = [
        _model("m-x-latest", billing_model_name="group"),
        _model("m-x-2501", billing_model_name="group"),
        _model("m-x-2401", billing_model_name="group", deprecation="2026-01-01"),
    ]

    # Act
    result = deduplicate_models(group)

    # Assert
    assert [model["id"] for model in result] == ["m-x-2501"]


def test_deduplicate_models_falls_back_to_id() -> None:
    """Models without billing_model_name group by their own ID."""
    # Arrange
    models = [_model("a"), _model("b")]

    # Act
    result = deduplicate_models(models)

    # Assert
    assert [model["id"] for model in result] == ["a", "b"]


def test_model_options_uses_name_as_label(models: list[dict[str, Any]]) -> None:
    """Selector options deduplicate alias groups and use names as labels."""
    # Act
    options = model_options(models, "audio_speech")

    # Assert
    # The 5 TTS models form 3 billing groups; -latest aliases are not offered.
    assert len(options) == 3
    values = [option["value"] for option in options]
    assert not any(value.endswith("-latest") for value in values)
    by_id = {model["id"]: model for model in models}
    for option in options:
        assert set(option) == {"value", "label"}
        model = by_id[option["value"]]
        assert option["label"] == str(model.get("name") or model["id"])


def test_get_model(models: list[dict[str, Any]]) -> None:
    """Model lookup finds known IDs and returns None for gone models."""
    # Act and assert
    assert get_model(models, "mistral-5-flash") is not None
    assert get_model(models, "gone-model") is None


def test_supports_temperature(models: list[dict[str, Any]]) -> None:
    """Temperature support follows default_model_temperature."""
    # Arrange
    chat_model = get_model(models, "mistral-5-flash")
    embed_model = get_model(models, "mistral-embed")
    assert chat_model is not None
    assert embed_model is not None

    # Act and assert
    assert supports_temperature(chat_model) is True
    assert supports_temperature(embed_model) is False
    assert default_temperature(chat_model) == 1.0
    assert default_temperature(embed_model) == 0.0


def test_reasoning_efforts(models: list[dict[str, Any]]) -> None:
    """Reasoning efforts come from the API, empty when unsupported."""
    # Arrange
    flash = get_model(models, "mistral-5-flash")
    codestral = get_model(models, "codestral-2508")
    assert flash is not None
    assert codestral is not None

    # Act and assert
    assert reasoning_efforts(flash) == ["low", "high", "max"]
    assert reasoning_efforts(codestral) == []
    assert reasoning_efforts(_model("x", reasoning_efforts="high")) == []


def test_tts_capabilities(models: list[dict[str, Any]]) -> None:
    """TTS helpers read the audio_speech_capabilities object."""
    # Arrange
    tts_31 = get_model(models, "voxtral-mini-tts-3-1")
    tts_30 = get_model(models, "voxtral-mini-tts-3-0")
    assert tts_31 is not None
    assert tts_30 is not None

    # Act and assert
    assert len(tts_languages(tts_31)) == 37
    assert tts_languages(tts_30) == []  # empty means unspecified
    assert "mp3" in tts_response_formats(tts_31)
    assert tts_supports_instruction(tts_31) is False
    assert tts_offline_capable(tts_31) is True
    assert tts_languages(_model("x")) == []
    assert tts_supports_instruction(_model("x")) is False
    assert tts_offline_capable(_model("x")) is False


def test_tts_synthetic_instruction_and_realtime() -> None:
    """Synthetic models cover the instruction and realtime-only branches."""
    # Arrange
    model = _model(
        "x",
        audio_speech_capabilities={
            "instruction": True,
            "modes": ["realtime"],
            "languages": ["de"],
            "response_formats": ["wav"],
        },
    )

    # Act and assert
    assert tts_supports_instruction(model) is True
    assert tts_offline_capable(model) is False
    assert tts_languages(model) == ["de"]


def test_stt_capabilities(models: list[dict[str, Any]]) -> None:
    """STT helpers read the audio_transcription_capabilities object."""
    # Arrange
    transcribe = get_model(models, "voxtral-mini-transcribe-3-1")
    mini = get_model(models, "voxtral-mini-2602")
    assert transcribe is not None
    assert mini is not None

    # Act and assert
    assert len(stt_languages(transcribe)) > 50
    assert stt_supports_diarization(transcribe) is True
    assert stt_timestamp_granularities(transcribe) == ["segment"]
    assert stt_timestamp_granularities(mini) == ["segment", "word"]
    assert stt_languages(_model("x")) == []
    assert stt_supports_diarization(_model("x")) is False
    assert stt_timestamp_granularities(_model("x")) == []


def test_to_iso639_1() -> None:
    """HA language codes are mapped to ISO 639-1 for the Mistral API."""
    # Arrange & Act & Assert
    assert to_iso639_1(None) is None
    assert to_iso639_1("de") == "de"
    assert to_iso639_1("pt-BR") == "pt"
    assert to_iso639_1("zh_Hans") == "zh"
    assert to_iso639_1("EN") == "en"

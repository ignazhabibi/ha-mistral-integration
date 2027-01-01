"""Model capability helpers built on the GET /v1/models response.

All helpers follow the project rules: models are filtered strictly over the
boolean flags in ``capabilities``; the ``*_capabilities`` objects are only
used for option values; ``null`` or empty lists mean "not applicable".
"""

from __future__ import annotations

from typing import Any, cast

from homeassistant.helpers.selector import SelectOptionDict

Model = dict[str, Any]


def _capability_dict(model: Model, key: str) -> dict[str, Any]:
    """Return a nested capabilities object, or an empty dict."""
    raw = model.get(key)
    if not isinstance(raw, dict):
        return {}
    return cast(dict[str, Any], raw)


def capability_flag(model: Model, flag: str) -> bool:
    """Return whether a boolean capability flag is true."""
    return _capability_dict(model, "capabilities").get(flag) is True


def filter_by_capability(models: list[Model], capability: str) -> list[Model]:
    """Return the models whose boolean capability flag is true."""
    return [model for model in models if capability_flag(model, capability)]


def _representative_sort_key(model: Model) -> tuple[bool, bool, str]:
    """Sort key shaping the selector representative of a billing group."""
    model_id = str(model.get("id", ""))
    return (
        model.get("deprecation") is not None,
        model_id.endswith("-latest"),
        model_id,
    )


def deduplicate_models(models: list[Model]) -> list[Model]:
    """Return one representative per billing group for the model selector.

    Groups are formed by ``billing_model_name`` (falling back to the model
    ID). Within a group, deprecated members are avoided, ``-latest`` aliases
    rank below dated IDs, and ties break lexicographically. This only shapes
    the selector list; the stored model ID remains the user's choice, since
    all aliases of a group behave identically.
    """
    groups: dict[str, list[Model]] = {}
    for model in models:
        key = str(model.get("billing_model_name") or model.get("id", ""))
        groups.setdefault(key, []).append(model)
    representatives = [
        min(group, key=_representative_sort_key) for group in groups.values()
    ]
    return sorted(representatives, key=lambda model: str(model.get("id", "")))


def model_options(models: list[Model], capability: str) -> list[dict[str, str]]:
    """Build selector options (value/label) for one capability."""
    return [
        {
            "value": str(model["id"]),
            "label": str(model.get("name") or model["id"]),
        }
        for model in deduplicate_models(filter_by_capability(models, capability))
    ]


def get_model(models: list[Model], model_id: str) -> Model | None:
    """Return the model entry for an ID, or None if it is gone."""
    for model in models:
        if model.get("id") == model_id:
            return model
    return None


def supports_temperature(model: Model) -> bool:
    """Return whether the model accepts a temperature parameter."""
    return model.get("default_model_temperature") is not None


def default_temperature(model: Model) -> float:
    """Return the model's default temperature (0.0 when unsupported)."""
    value = model.get("default_model_temperature")
    return float(value) if value is not None else 0.0


def reasoning_efforts(model: Model) -> list[str]:
    """Return the reasoning effort values the model accepts (empty if none)."""
    efforts = model.get("reasoning_efforts")
    if not isinstance(efforts, list):
        return []
    return [str(effort) for effort in cast(list[Any], efforts)]


def _capability_list(model: Model, key: str, field: str) -> list[str]:
    """Return a string list from a nested capabilities object."""
    values = _capability_dict(model, key).get(field)
    if not isinstance(values, list):
        return []
    return [str(value) for value in cast(list[Any], values)]


def tts_languages(model: Model) -> list[str]:
    """Return the languages a TTS model specifies (empty means unspecified)."""
    return _capability_list(model, "audio_speech_capabilities", "languages")


def tts_response_formats(model: Model) -> list[str]:
    """Return the audio formats a TTS model can produce."""
    return _capability_list(model, "audio_speech_capabilities", "response_formats")


def tts_supports_instruction(model: Model) -> bool:
    """Return whether a TTS model accepts a style instruction."""
    capabilities = _capability_dict(model, "audio_speech_capabilities")
    return capabilities.get("instruction") is True


def tts_offline_capable(model: Model) -> bool:
    """Return whether a TTS model supports offline (non-realtime) synthesis."""
    return "offline" in _capability_list(model, "audio_speech_capabilities", "modes")


def stt_languages(model: Model) -> list[str]:
    """Return the languages an STT model specifies (empty means unspecified)."""
    return _capability_list(model, "audio_transcription_capabilities", "languages")


def stt_supports_diarization(model: Model) -> bool:
    """Return whether an STT model supports speaker diarization."""
    return (
        _capability_dict(model, "audio_transcription_capabilities").get("diarization")
        is True
    )


def stt_timestamp_granularities(model: Model) -> list[str]:
    """Return the timestamp granularities an STT model supports."""
    return _capability_list(
        model, "audio_transcription_capabilities", "timestamp_granularities"
    )


def to_iso639_1(language: str | None) -> str | None:
    """Map a Home Assistant language code to ISO 639-1 for the Mistral API.

    Home Assistant codes may carry region or script subtags (for example
    ``pt-BR`` or ``zh-Hans``); the Mistral API expects the plain language
    subtag. ``None`` passes through as ``None``.
    """
    if language is None:
        return None
    return language.replace("_", "-").split("-")[0].lower()


def _voice_language_codes(voice: dict[str, Any]) -> list[str]:
    """Return the upper-cased primary language codes of a voice item."""
    raw = voice.get("languages")
    if not isinstance(raw, list):
        return []
    codes: list[str] = []
    for code in cast(list[Any], raw):
        if isinstance(code, str) and code:
            primary = code.replace("_", "-").split("-")[0].upper()
            if primary not in codes:
                codes.append(primary)
    return codes


def voice_options(response: dict[str, Any]) -> list[SelectOptionDict]:
    """Build voice selector options from a voices response, defensively.

    Returns value/label dicts for every entry with an ``id``; the label
    carries the voice's language codes (for example ``Lars (DE)``) so users
    can pick a voice matching their language. Unparseable responses yield
    an empty list so callers can fall back to free text.
    """
    data = response.get("data")
    if not isinstance(data, list):
        return []
    options: list[SelectOptionDict] = []
    for item in cast(list[Any], data):
        if not isinstance(item, dict):
            continue
        voice = cast(dict[str, Any], item)
        voice_id = voice.get("id")
        if not isinstance(voice_id, str) or not voice_id:
            continue
        name = voice.get("name")
        label = str(name) if isinstance(name, str) and name else voice_id
        languages = _voice_language_codes(voice)
        if languages:
            label = f"{label} ({', '.join(languages)})"
        options.append({"value": voice_id, "label": label})
    return options


def voice_languages(response: dict[str, Any]) -> dict[str, list[str]]:
    """Map voice ids to their primary language codes (upper-cased)."""
    data = response.get("data")
    if not isinstance(data, list):
        return {}
    result: dict[str, list[str]] = {}
    for item in cast(list[Any], data):
        if not isinstance(item, dict):
            continue
        voice = cast(dict[str, Any], item)
        voice_id = voice.get("id")
        if isinstance(voice_id, str) and voice_id:
            result[voice_id] = _voice_language_codes(voice)
    return result

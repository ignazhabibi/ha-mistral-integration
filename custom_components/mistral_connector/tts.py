"""Text-to-speech entity for the Connector for Mistral AI integration."""

from __future__ import annotations

import logging
from typing import Any

from homeassistant.components.tts import (
    TextToSpeechCommonOption,
    TextToSpeechEntity,
    TtsAudioType,
    Voice,
)
from homeassistant.config_entries import ConfigSubentry
from homeassistant.core import HomeAssistant, callback
from homeassistant.exceptions import HomeAssistantError
from homeassistant.helpers.entity_platform import AddConfigEntryEntitiesCallback
from propcache.api import cached_property

from . import MistralConfigEntry
from .api import MistralAuthError, MistralError
from .const import (
    CONF_INSTRUCTION,
    CONF_MODEL,
    CONF_VOICE,
    DEFAULT_AUDIO_LANGUAGES,
    SUBENTRY_TYPE_TTS,
)
from .models import (
    get_model,
    to_iso639_1,
    tts_languages,
    voice_languages,
    voice_options,
)

_LOGGER = logging.getLogger(__name__)

# Playable container formats the Mistral speech API can produce. Raw PCM
# is deliberately excluded: without a container header no browser or media
# player can play it back.
_PLAYABLE_FORMATS: frozenset[str] = frozenset({"wav", "mp3", "flac", "opus"})
_FORMAT_ALIASES: dict[str, str] = {"ogg": "opus", "oga": "opus"}
_DEFAULT_FORMAT = "mp3"


def _resolve_response_format(options: dict[str, Any]) -> str:
    """Map HA's preferred_format call option to a Mistral response format.

    Following the HA core pattern (OpenAI TTS), the format is a per-call
    option rather than a configuration field: the pipeline's preferred
    format wins when it is a playable container format, anything else
    (including raw PCM) falls back to the default so the returned audio
    is always playable.
    """
    raw = options.get(TextToSpeechCommonOption.PREFERRED_FORMAT)
    if not isinstance(raw, str):
        return _DEFAULT_FORMAT
    fmt = _FORMAT_ALIASES.get(raw.lower(), raw.lower())
    return fmt if fmt in _PLAYABLE_FORMATS else _DEFAULT_FORMAT


async def async_setup_entry(
    hass: HomeAssistant,
    entry: MistralConfigEntry,
    async_add_entities: AddConfigEntryEntitiesCallback,
) -> None:
    """Set up one text-to-speech entity per TTS subentry."""
    for subentry in entry.subentries.values():
        if subentry.subentry_type != SUBENTRY_TYPE_TTS:
            continue
        async_add_entities(
            [MistralTTSEntity(entry, subentry)],
            config_subentry_id=subentry.subentry_id,
        )


class MistralTTSEntity(TextToSpeechEntity):
    """A Mistral AI text-to-speech entity backed by one subentry."""

    _attr_has_entity_name = True

    def __init__(self, entry: MistralConfigEntry, subentry: ConfigSubentry) -> None:
        """Initialize the entity from its subentry configuration."""
        self._entry = entry
        self._subentry = subentry
        # Allow the voice assistant dialog to override the voice and the
        # audio format per call. The format option must be declared here:
        # HA core only passes preferred_format through to the entity when
        # it is declared, otherwise it pops the option and transcodes the
        # audio with ffmpeg instead.
        self._attr_supported_options = [
            TextToSpeechCommonOption.VOICE,
            TextToSpeechCommonOption.PREFERRED_FORMAT,
        ]
        self._attr_unique_id = subentry.subentry_id
        self._attr_name = subentry.title
        self._model_id = str(subentry.data[CONF_MODEL])
        self._voice = str(subentry.data.get(CONF_VOICE) or "").strip()
        self._instruction = subentry.data.get(CONF_INSTRUCTION)
        model = get_model(entry.runtime_data.get_cached_models() or [], self._model_id)
        languages = tts_languages(model) if model is not None else []
        self._model_languages = languages or list(DEFAULT_AUDIO_LANGUAGES)
        self._voices: list[Voice] | None = None
        self._voice_languages: dict[str, list[str]] = {}
        # Pre-fill the voice assistant dialog with the configured voice and
        # the default format; the dialog may still override both per call.
        default_options: dict[str, Any] = {
            TextToSpeechCommonOption.PREFERRED_FORMAT: _DEFAULT_FORMAT
        }
        if self._voice:
            default_options[TextToSpeechCommonOption.VOICE] = self._voice
        self._attr_default_options = default_options

    def _voice_language_codes(self) -> list[str]:
        """Return the lower-cased language codes of the configured voice."""
        if not self._voice:
            return []
        return [code.lower() for code in self._voice_languages.get(self._voice, [])]

    @cached_property
    def supported_languages(self) -> list[str]:
        """Return the languages of the configured voice when known.

        The voice metadata carries its language codes, so the language
        follows the selected voice instead of a separate config field.
        Until the voice list is loaded (or when loading fails), all model
        languages are offered so the entity stays selectable.
        """
        codes = self._voice_language_codes()
        return codes or list(self._model_languages)

    @cached_property
    def default_language(self) -> str:
        """Return the primary language of the configured voice."""
        languages = self.supported_languages
        return languages[0] if languages else "en"

    async def async_internal_added_to_hass(self) -> None:
        """Fetch the voice list once when the entity is added."""
        await super().async_internal_added_to_hass()
        await self._async_load_voices()

    async def _async_load_voices(self) -> None:
        """Load the voice list from the API into the entity cache."""
        try:
            response = await self._entry.runtime_data.async_get_voices()
        except MistralAuthError:
            # A rejected key must surface as reauth, not as a broken picker.
            self._entry.async_start_reauth(self.hass)
            self._voices = None
            return
        except MistralError as err:
            _LOGGER.warning("Could not load voices from Mistral AI: %s", err)
            self._voices = None
            return
        self._voices = [
            Voice(voice_id=option["value"], name=option["label"])
            for option in voice_options(response)
        ] or None
        self._voice_languages = voice_languages(response)
        # The voice metadata arrived after entity creation; drop any cached
        # language properties so they recompute from the configured voice.
        vars(self).pop("supported_languages", None)
        vars(self).pop("default_language", None)
        if self._voices is None:
            # Every account has preset voices; an empty list means the
            # response could not be parsed and the voice picker stays empty.
            _LOGGER.warning("Mistral AI returned no usable voices")

    @callback
    def async_get_supported_voices(self, language: str) -> list[Voice] | None:
        """Return the cached voices, voices matching the language first.

        All voices stay selectable; voices whose metadata lists the requested
        language are sorted to the top so the picker leads with matching
        voices (for example German voices for a German pipeline).
        """
        if self._voices is None:
            return None
        requested = (language or "").replace("_", "-").split("-")[0].lower()

        def _rank(voice: Voice) -> int:
            codes = {
                code.lower() for code in self._voice_languages.get(voice.voice_id, [])
            }
            return 0 if requested in codes else 1

        return sorted(self._voices, key=_rank)

    async def async_get_tts_audio(
        self, message: str, language: str, options: dict[str, Any]
    ) -> TtsAudioType:
        """Generate speech audio with the Mistral speech API.

        A voice passed in the call options (voice assistant dialog) overrides
        the configured default voice.
        """
        response_format = _resolve_response_format(options)
        option_voice = options.get(TextToSpeechCommonOption.VOICE)
        voice_id = (
            option_voice.strip()
            if isinstance(option_voice, str) and option_voice.strip()
            else self._voice
        )
        if not voice_id:
            raise HomeAssistantError(
                "No voice is configured for this text-to-speech entity"
            )
        language_code = to_iso639_1(language)
        # Clamp against the effective voice (a per-call override wins), so
        # the API never receives a voice/language mismatch.
        voice_codes = [code.lower() for code in self._voice_languages.get(voice_id, [])]
        if voice_codes and language_code not in voice_codes:
            # The requested language does not match the effective voice;
            # synthesize in the voice's own language instead of sending an
            # unsupported voice/language combination to the API.
            language_code = voice_codes[0]
        try:
            audio = await self._entry.runtime_data.async_speech(
                model=self._model_id,
                input_text=message,
                voice_id=voice_id,
                response_format=response_format,
                language=language_code,
                instruction=self._instruction,
            )
        except MistralAuthError as err:
            self._entry.async_start_reauth(self.hass)
            raise HomeAssistantError(
                "Mistral AI rejected the API key; reauthentication is required"
            ) from err
        except MistralError as err:
            raise HomeAssistantError(f"Error talking to Mistral AI: {err}") from err
        return response_format, audio

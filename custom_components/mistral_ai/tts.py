"""Text-to-speech entity for the Mistral AI integration."""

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

from . import MistralConfigEntry
from .api import MistralAuthError, MistralError
from .const import (
    CONF_INSTRUCTION,
    CONF_MODEL,
    CONF_RESPONSE_FORMAT,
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
        # Allow the voice assistant dialog to override the voice per call.
        self._attr_supported_options = [TextToSpeechCommonOption.VOICE]
        self._attr_unique_id = subentry.subentry_id
        self._attr_name = subentry.title
        self._model_id = str(subentry.data[CONF_MODEL])
        self._voice = str(subentry.data.get(CONF_VOICE) or "").strip()
        self._format = str(subentry.data.get(CONF_RESPONSE_FORMAT, "mp3"))
        self._instruction = subentry.data.get(CONF_INSTRUCTION)
        model = get_model(entry.runtime_data.get_cached_models() or [], self._model_id)
        languages = tts_languages(model) if model is not None else []
        self._attr_supported_languages = languages or list(DEFAULT_AUDIO_LANGUAGES)
        self._attr_default_language = self._attr_supported_languages[0]
        self._voices: list[Voice] | None = None
        self._voice_languages: dict[str, list[str]] = {}
        # Pre-fill the voice assistant dialog with the configured voice; the
        # dialog may still override it per call via options.
        self._attr_default_options = (
            {TextToSpeechCommonOption.VOICE: self._voice} if self._voice else None
        )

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
        try:
            audio = await self._entry.runtime_data.async_speech(
                model=self._model_id,
                input_text=message,
                voice_id=voice_id,
                response_format=self._format,
                language=to_iso639_1(language),
                instruction=self._instruction,
            )
        except MistralAuthError as err:
            self._entry.async_start_reauth(self.hass)
            raise HomeAssistantError(
                "Mistral AI rejected the API key; reauthentication is required"
            ) from err
        except MistralError as err:
            raise HomeAssistantError(f"Error talking to Mistral AI: {err}") from err
        return self._format, audio

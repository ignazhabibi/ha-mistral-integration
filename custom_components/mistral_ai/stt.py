"""Speech-to-text entity for the Mistral AI integration."""

from __future__ import annotations

import io
import logging
import wave
from collections.abc import AsyncIterable

from homeassistant.components.stt import (
    AudioBitRates,
    AudioChannels,
    AudioCodecs,
    AudioFormats,
    AudioSampleRates,
    SpeechMetadata,
    SpeechResult,
    SpeechResultState,
    SpeechToTextEntity,
)
from homeassistant.config_entries import ConfigSubentry
from homeassistant.core import HomeAssistant
from homeassistant.helpers.entity_platform import AddConfigEntryEntitiesCallback

from . import MistralConfigEntry
from .api import MistralAuthError, MistralError
from .const import (
    CONF_DIARIZE,
    CONF_MODEL,
    DEFAULT_AUDIO_LANGUAGES,
    SUBENTRY_TYPE_STT,
)
from .models import get_model, stt_languages, to_iso639_1

_LOGGER = logging.getLogger(__name__)


def _ensure_wav_container(audio: bytes, metadata: SpeechMetadata) -> bytes:
    """Return the audio as a WAV container, wrapping raw PCM samples if needed.

    Assist pipelines deliver raw PCM samples while the metadata declares the
    WAV format; HTTP APIs expect a self-describing file, so add the RIFF
    header built from the metadata unless the audio already is a WAV
    container.
    """
    if audio[:4] == b"RIFF":
        return audio
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setnchannels(int(metadata.channel))
        wav.setsampwidth(int(metadata.bit_rate) // 8)
        wav.setframerate(int(metadata.sample_rate))
        wav.writeframes(audio)
    return buffer.getvalue()


async def async_setup_entry(
    hass: HomeAssistant,
    entry: MistralConfigEntry,
    async_add_entities: AddConfigEntryEntitiesCallback,
) -> None:
    """Set up one speech-to-text entity per STT subentry."""
    for subentry in entry.subentries.values():
        if subentry.subentry_type != SUBENTRY_TYPE_STT:
            continue
        async_add_entities(
            [MistralSTTEntity(entry, subentry)],
            config_subentry_id=subentry.subentry_id,
        )


class MistralSTTEntity(SpeechToTextEntity):
    """A Mistral AI speech-to-text entity backed by one subentry."""

    _attr_has_entity_name = True

    def __init__(self, entry: MistralConfigEntry, subentry: ConfigSubentry) -> None:
        """Initialize the entity from its subentry configuration."""
        self._entry = entry
        self._subentry = subentry
        self._attr_unique_id = subentry.subentry_id
        self._attr_name = subentry.title
        self._model_id = str(subentry.data[CONF_MODEL])
        self._diarize = bool(subentry.data.get(CONF_DIARIZE, False))
        model = get_model(entry.runtime_data.get_cached_models() or [], self._model_id)
        languages = stt_languages(model) if model is not None else []
        self._languages = languages or list(DEFAULT_AUDIO_LANGUAGES)

    @property
    def supported_languages(self) -> list[str]:
        """Return the languages the configured model supports."""
        return self._languages

    @property
    def supported_formats(self) -> list[AudioFormats]:
        """Return the supported audio formats (Assist pipeline standard)."""
        return [AudioFormats.WAV]

    @property
    def supported_codecs(self) -> list[AudioCodecs]:
        """Return the supported audio codecs."""
        return [AudioCodecs.PCM]

    @property
    def supported_bit_rates(self) -> list[AudioBitRates]:
        """Return the supported audio bit rates."""
        return [AudioBitRates.BITRATE_16]

    @property
    def supported_sample_rates(self) -> list[AudioSampleRates]:
        """Return the supported audio sample rates."""
        return [AudioSampleRates.SAMPLERATE_16000]

    @property
    def supported_channels(self) -> list[AudioChannels]:
        """Return the supported audio channels."""
        return [AudioChannels.CHANNEL_MONO]

    async def async_process_audio_stream(
        self, metadata: SpeechMetadata, stream: AsyncIterable[bytes]
    ) -> SpeechResult:
        """Transcribe the audio stream with the Mistral transcription API."""
        audio = _ensure_wav_container(
            b"".join([chunk async for chunk in stream]), metadata
        )
        # The transcription language always follows the pipeline metadata;
        # a separate config field could contradict the pipeline language and
        # produce garbage transcriptions.
        language = to_iso639_1(metadata.language)
        try:
            data = await self._entry.runtime_data.async_transcribe(
                audio,
                filename=f"audio.{metadata.format}",
                model=self._model_id,
                language=language,
                diarize=self._diarize,
            )
        except MistralAuthError:
            self._entry.async_start_reauth(self.hass)
            _LOGGER.warning("Mistral AI rejected the API key during transcription")
            return SpeechResult(text=None, result=SpeechResultState.ERROR)
        except MistralError as err:
            _LOGGER.warning("Error transcribing audio with Mistral AI: %s", err)
            return SpeechResult(text=None, result=SpeechResultState.ERROR)
        text = data.get("text")
        if not isinstance(text, str):
            return SpeechResult(text=None, result=SpeechResultState.ERROR)
        return SpeechResult(text=text, result=SpeechResultState.SUCCESS)

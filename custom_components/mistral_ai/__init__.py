"""The Mistral AI integration."""

from __future__ import annotations

from homeassistant.config_entries import ConfigEntry

from .api import MistralClient

type MistralConfigEntry = ConfigEntry[MistralClient]

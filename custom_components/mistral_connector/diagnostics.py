"""Diagnostics support for the Connector for Mistral AI integration."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from homeassistant.components.diagnostics import async_redact_data  # pyright: ignore[reportUnknownVariableType]
from homeassistant.config_entries import ConfigEntryState
from homeassistant.const import CONF_API_KEY
from homeassistant.core import HomeAssistant

from .const import CONF_INSTRUCTION, CONF_PROMPT

if TYPE_CHECKING:
    from . import MistralConfigEntry

# Keys that must never appear in diagnostics output: the API key and free-text
# user input (conversation prompts and TTS instructions). Audio data is never
# stored in the configuration at all.
TO_REDACT = {CONF_API_KEY, CONF_PROMPT, CONF_INSTRUCTION}


async def async_get_config_entry_diagnostics(
    hass: HomeAssistant, entry: MistralConfigEntry
) -> dict[str, Any]:
    """Return diagnostics for a config entry with sensitive data redacted.

    The client section is only included while the entry is loaded; diagnostics
    can be requested for entries in any state (e.g. setup retry after an API
    outage), where no client exists yet.
    """
    diagnostics: dict[str, Any] = {
        "entry": {
            "title": entry.title,
            "data": async_redact_data(dict(entry.data), TO_REDACT),
        },
        "subentries": [
            {
                "title": subentry.title,
                "subentry_type": subentry.subentry_type,
                "data": async_redact_data(dict(subentry.data), TO_REDACT),
            }
            for subentry in entry.subentries.values()
        ],
    }
    if entry.state is ConfigEntryState.LOADED:
        client = entry.runtime_data
        diagnostics["client"] = {
            "cached_models": len(client.get_cached_models() or []),
        }
    return diagnostics

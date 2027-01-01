"""The Mistral AI integration."""

from __future__ import annotations

from homeassistant.config_entries import ConfigEntry
from homeassistant.const import CONF_API_KEY
from homeassistant.core import HomeAssistant
from homeassistant.exceptions import ConfigEntryNotReady

from .api import MistralClient, MistralError
from .const import CONF_API_REGION, DEFAULT_API_REGION, api_base_url

type MistralConfigEntry = ConfigEntry[MistralClient]


async def async_setup_entry(hass: HomeAssistant, entry: MistralConfigEntry) -> bool:
    """Set up the Mistral AI config entry.

    Raises:
        ConfigEntryAuthFailed: If the API key is rejected (via the client).
        ConfigEntryNotReady: If the API is unreachable.
    """
    client = MistralClient(
        hass,
        entry.data[CONF_API_KEY],
        base_url=api_base_url(entry.data.get(CONF_API_REGION, DEFAULT_API_REGION)),
    )
    try:
        await client.async_get_models(setup=True)
    except MistralError as err:
        raise ConfigEntryNotReady(f"Error setting up Mistral AI: {err}") from err
    entry.runtime_data = client
    return True


async def async_unload_entry(hass: HomeAssistant, entry: MistralConfigEntry) -> bool:
    """Unload the Mistral AI config entry."""
    return True

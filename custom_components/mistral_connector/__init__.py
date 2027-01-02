"""The Connector for Mistral AI integration."""

from __future__ import annotations

from homeassistant.config_entries import ConfigEntry
from homeassistant.const import CONF_API_KEY
from homeassistant.core import HomeAssistant
from homeassistant.exceptions import ConfigEntryNotReady

from .api import MistralClient, MistralError
from .const import (
    ALL_PLATFORMS,
    CONF_API_REGION,
    DEFAULT_API_REGION,
    SUBENTRY_PLATFORMS,
    api_base_url,
)
from .repairs import async_check_subentry_models

type MistralConfigEntry = ConfigEntry[MistralClient]


def _platforms_for_entry(entry: MistralConfigEntry) -> list[str]:
    """Return the platforms implied by the entry's subentries."""
    return sorted(
        {
            platform
            for subentry in entry.subentries.values()
            for platform in SUBENTRY_PLATFORMS.get(subentry.subentry_type, [])
        }
    )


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
        models = await client.async_get_models(setup=True)
    except MistralError as err:
        raise ConfigEntryNotReady(f"Error setting up Mistral AI: {err}") from err
    entry.runtime_data = client
    # Surface deprecated and disappeared models as repairs issues.
    async_check_subentry_models(hass, entry, models)
    if platforms := _platforms_for_entry(entry):
        await hass.config_entries.async_forward_entry_setups(entry, platforms)
    # Subentry changes (add, remove, reconfigure) reload the entry so the
    # platform entities follow the configuration.
    entry.async_on_unload(entry.add_update_listener(_async_update_listener))
    return True


async def _async_update_listener(
    hass: HomeAssistant, entry: MistralConfigEntry
) -> None:
    """Reload the entry when its data or subentries change."""
    await hass.config_entries.async_reload(entry.entry_id)


async def async_unload_entry(hass: HomeAssistant, entry: MistralConfigEntry) -> bool:
    """Unload the Mistral AI config entry.

    All known platforms are unloaded unconditionally: when the last
    subentry of a type was deleted, the current subentries no longer imply
    its platform, but the platform must still be unloaded. Unloading a
    platform that was never forwarded is a no-op in Home Assistant.
    """
    return await hass.config_entries.async_unload_platforms(entry, ALL_PLATFORMS)

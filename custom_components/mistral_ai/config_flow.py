"""Config flow for the Mistral AI integration."""

from __future__ import annotations

import hashlib
from typing import Any

import probatio as vol
from homeassistant.config_entries import ConfigFlow, ConfigFlowResult
from homeassistant.const import CONF_API_KEY
from homeassistant.exceptions import HomeAssistantError
from homeassistant.helpers import selector

from .api import MistralAuthError, MistralClient
from .const import (
    API_REGIONS,
    CONF_API_REGION,
    DEFAULT_API_REGION,
    DOMAIN,
    api_base_url,
)


def _key_schema(region: str) -> vol.Schema:
    """Build the API key and region form schema."""
    return vol.Schema(
        {
            # HA selector classes use PEP 695 generics over TypedDict configs,
            # whose member types pyright cannot fully resolve.
            vol.Required(CONF_API_KEY): selector.TextSelector(  # pyright: ignore[reportUnknownMemberType]
                selector.TextSelectorConfig(type=selector.TextSelectorType.PASSWORD)
            ),
            vol.Optional(CONF_API_REGION, default=region): selector.SelectSelector(  # pyright: ignore[reportUnknownMemberType]
                selector.SelectSelectorConfig(
                    options=API_REGIONS,
                    mode=selector.SelectSelectorMode.DROPDOWN,
                    translation_key="api_region",
                )
            ),
        }
    )


def _unique_id_for_key(api_key: str) -> str:
    """Return a stable unique ID for an API key without storing the key."""
    return hashlib.sha256(api_key.encode()).hexdigest()


class MistralConfigFlow(ConfigFlow, domain=DOMAIN):
    """Handle the config flow for Mistral AI."""

    VERSION = 1

    async def _async_validate(self, api_key: str, region: str) -> dict[str, str]:
        """Validate credentials; return form errors (empty on success)."""
        if not api_key:
            return {CONF_API_KEY: "invalid_auth"}
        client = MistralClient(self.hass, api_key, base_url=api_base_url(region))
        try:
            await client.async_validate_api_key()
        except MistralAuthError:
            return {CONF_API_KEY: "invalid_auth"}
        except HomeAssistantError:
            return {"base": "cannot_connect"}
        return {}

    async def async_step_user(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Handle the initial step: API key and region."""
        errors: dict[str, str] = {}
        region = DEFAULT_API_REGION
        if user_input is not None:
            api_key = user_input[CONF_API_KEY].strip()
            region = user_input.get(CONF_API_REGION, DEFAULT_API_REGION)
            await self.async_set_unique_id(_unique_id_for_key(api_key))
            self._abort_if_unique_id_configured()
            errors = await self._async_validate(api_key, region)
            if not errors:
                return self.async_create_entry(
                    title="Mistral AI",
                    data={CONF_API_KEY: api_key, CONF_API_REGION: region},
                )
        return self.async_show_form(
            step_id="user",
            data_schema=_key_schema(region),
            errors=errors,
        )

    async def async_step_reauth(self, entry_data: dict[str, Any]) -> ConfigFlowResult:
        """Handle a reauth request by showing the confirmation form."""
        return await self.async_step_reauth_confirm()

    async def async_step_reauth_confirm(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Handle reauth with a new API key for the existing entry."""
        errors: dict[str, str] = {}
        entry = self._get_reauth_entry()
        region = entry.data.get(CONF_API_REGION, DEFAULT_API_REGION)
        if user_input is not None:
            api_key = user_input[CONF_API_KEY].strip()
            region = user_input.get(CONF_API_REGION, region)
            unique_id = _unique_id_for_key(api_key)
            # Only a different entry holding this key is a conflict; the
            # reauth target itself must not match.
            existing = self.hass.config_entries.async_entry_for_domain_unique_id(
                DOMAIN, unique_id
            )
            if existing is not None and existing.entry_id != entry.entry_id:
                errors["base"] = "already_configured"
            else:
                errors = await self._async_validate(api_key, region)
                if not errors:
                    return self.async_update_reload_and_abort(  # pyright: ignore[reportUnknownMemberType]
                        entry,
                        unique_id=unique_id,
                        data_updates={
                            CONF_API_KEY: api_key,
                            CONF_API_REGION: region,
                        },
                        reason="reauth_successful",
                    )
        return self.async_show_form(
            step_id="reauth_confirm",
            data_schema=_key_schema(region),
            errors=errors,
        )

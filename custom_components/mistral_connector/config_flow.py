"""Config flow for the Connector for Mistral AI integration."""

from __future__ import annotations

import hashlib
from typing import Any

import probatio as vol
from homeassistant.config_entries import (
    ConfigEntry,
    ConfigFlow,
    ConfigFlowResult,
    ConfigSubentryFlow,
)
from homeassistant.const import CONF_API_KEY
from homeassistant.core import callback
from homeassistant.exceptions import HomeAssistantError
from homeassistant.helpers import selector

from .api import MistralAuthError, MistralClient
from .const import (
    API_REGIONS,
    CONF_API_REGION,
    CONSOLE_URL,
    DEFAULT_API_REGION,
    DOMAIN,
    SUBENTRY_TYPE_AI_TASK,
    SUBENTRY_TYPE_CONVERSATION,
    SUBENTRY_TYPE_STT,
    SUBENTRY_TYPE_TTS,
    api_base_url,
)
from .subentry_flows import (
    AITaskSubentryFlow,
    ConversationSubentryFlow,
    STTSubentryFlow,
    TTSSubentryFlow,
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

    @classmethod
    @callback
    def async_get_supported_subentry_types(
        cls, config_entry: ConfigEntry
    ) -> dict[str, type[ConfigSubentryFlow]]:
        """Return the subentry types this integration supports."""
        return {
            SUBENTRY_TYPE_CONVERSATION: ConversationSubentryFlow,
            SUBENTRY_TYPE_AI_TASK: AITaskSubentryFlow,
            SUBENTRY_TYPE_TTS: TTSSubentryFlow,
            SUBENTRY_TYPE_STT: STTSubentryFlow,
        }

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

    async def _async_apply_credentials(
        self,
        entry: ConfigEntry,
        user_input: dict[str, Any],
        region: str,
        reason: str,
    ) -> tuple[dict[str, str], ConfigFlowResult | None]:
        """Validate new credentials and update the entry on success.

        Returns the form errors and, on success, the abort result. Only a
        different entry holding the same key is a conflict; the entry being
        updated itself must not match.
        """
        api_key = user_input[CONF_API_KEY].strip()
        unique_id = _unique_id_for_key(api_key)
        existing = self.hass.config_entries.async_entry_for_domain_unique_id(
            DOMAIN, unique_id
        )
        if existing is not None and existing.entry_id != entry.entry_id:
            return {"base": "already_configured"}, None
        errors = await self._async_validate(api_key, region)
        if errors:
            return errors, None
        # A loaded entry reloads through its update listener. Without one, for
        # example after a failed setup, the flow has to schedule the reload.
        data_updates = {CONF_API_KEY: api_key, CONF_API_REGION: region}
        if entry.update_listeners:
            return {}, self.async_update_and_abort(  # pyright: ignore[reportUnknownMemberType]
                entry, unique_id=unique_id, data_updates=data_updates, reason=reason
            )
        return {}, self.async_update_reload_and_abort(  # pyright: ignore[reportUnknownMemberType]
            entry, unique_id=unique_id, data_updates=data_updates, reason=reason
        )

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
                    title="Connector for Mistral AI",
                    data={CONF_API_KEY: api_key, CONF_API_REGION: region},
                )
        return self.async_show_form(
            step_id="user",
            data_schema=_key_schema(region),
            errors=errors,
            description_placeholders={"console_url": CONSOLE_URL},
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
            region = user_input.get(CONF_API_REGION, region)
            errors, result = await self._async_apply_credentials(
                entry, user_input, region, "reauth_successful"
            )
            if result is not None:
                return result
        return self.async_show_form(
            step_id="reauth_confirm",
            data_schema=_key_schema(region),
            errors=errors,
            description_placeholders={"console_url": CONSOLE_URL},
        )

    async def async_step_reconfigure(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Handle user-initiated reconfiguration of key and region."""
        errors: dict[str, str] = {}
        entry = self._get_reconfigure_entry()
        region = entry.data.get(CONF_API_REGION, DEFAULT_API_REGION)
        if user_input is not None:
            region = user_input.get(CONF_API_REGION, region)
            errors, result = await self._async_apply_credentials(
                entry, user_input, region, "reconfigure_successful"
            )
            if result is not None:
                return result
        return self.async_show_form(
            step_id="reconfigure",
            data_schema=_key_schema(region),
            errors=errors,
        )

"""Repairs issues for deprecated and disappeared models."""

from __future__ import annotations

from typing import TYPE_CHECKING

from homeassistant.core import HomeAssistant
from homeassistant.helpers import issue_registry as ir

from .const import CONF_MODEL, DOMAIN
from .models import Model, get_model

if TYPE_CHECKING:
    from . import MistralConfigEntry


def async_check_subentry_models(
    hass: HomeAssistant, entry: MistralConfigEntry, models: list[Model]
) -> None:
    """Create or clear repairs issues for the models of all subentries.

    A subentry whose model disappeared from the API gets a ``model_gone``
    issue; a subentry whose model is deprecated gets a ``model_deprecated``
    issue naming the replacement. Issues are cleared again when the model
    is available (and not deprecated) on a later reload.
    """
    for subentry in entry.subentries.values():
        model_id = str(subentry.data.get(CONF_MODEL, ""))
        if not model_id:
            continue
        gone_issue = f"model_gone_{subentry.subentry_id}"
        deprecated_issue = f"model_deprecated_{subentry.subentry_id}"
        model = get_model(models, model_id)
        if model is None:
            ir.async_create_issue(
                hass,
                DOMAIN,
                gone_issue,
                config_entry_id=entry.entry_id,
                config_subentry_id=subentry.subentry_id,
                is_fixable=False,
                severity=ir.IssueSeverity.WARNING,
                translation_key="model_gone",
                translation_placeholders={
                    "model": model_id,
                    "name": subentry.title,
                },
            )
            ir.async_delete_issue(hass, DOMAIN, deprecated_issue)
            continue
        ir.async_delete_issue(hass, DOMAIN, gone_issue)
        if model.get("deprecation"):
            replacement = model.get("deprecation_replacement_model")
            placeholders = {
                "model": model_id,
                "name": subentry.title,
            }
            translation_key = "model_deprecated"
            if replacement:
                translation_key = "model_deprecated_replacement"
                placeholders["replacement"] = str(replacement)
            ir.async_create_issue(
                hass,
                DOMAIN,
                deprecated_issue,
                config_entry_id=entry.entry_id,
                config_subentry_id=subentry.subentry_id,
                is_fixable=False,
                severity=ir.IssueSeverity.WARNING,
                translation_key=translation_key,
                translation_placeholders=placeholders,
            )
        else:
            ir.async_delete_issue(hass, DOMAIN, deprecated_issue)

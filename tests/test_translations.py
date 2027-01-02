"""Tests for the translation files of the integration."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pytest

INTEGRATION = Path(__file__).parents[1] / "custom_components" / "mistral_connector"
TRANSLATIONS = INTEGRATION / "translations"


def _flatten(data: dict[str, Any], prefix: str = "") -> dict[str, str]:
    """Flatten nested translations to ``path: text`` pairs."""
    result: dict[str, str] = {}
    for key, value in data.items():
        path = f"{prefix}{key}"
        if isinstance(value, dict):
            result.update(_flatten(value, f"{path}."))
        else:
            result[path] = value
    return result


def _load(path: Path) -> dict[str, str]:
    """Load one translation file as flat pairs."""
    return _flatten(json.loads(path.read_text(encoding="utf-8")))


def _placeholders(text: str) -> set[str]:
    """Return the placeholder names used in a text."""
    return set(re.findall(r"{(\w+)}", text))


@pytest.mark.parametrize("language", ["de"])
def test_translation_matches_english(language: str) -> None:
    """A translation has the keys and placeholders of the English file."""
    english = _load(TRANSLATIONS / "en.json")
    translated = _load(TRANSLATIONS / f"{language}.json")

    assert translated.keys() == english.keys()
    assert {key: _placeholders(text) for key, text in translated.items()} == {
        key: _placeholders(text) for key, text in english.items()
    }


def test_english_matches_strings() -> None:
    """The English file is strings.json with all references resolved."""
    strings = _load(INTEGRATION / "strings.json")
    prefix = "[%key:component::mistral_connector::"
    resolved = {
        key: strings[text.removeprefix(prefix).removesuffix("%]").replace("::", ".")]
        if text.startswith(prefix)
        else text
        for key, text in strings.items()
    }

    assert _load(TRANSLATIONS / "en.json") == resolved


def test_every_form_field_has_a_help_text() -> None:
    """Every labelled form field also has a description."""
    english = _load(TRANSLATIONS / "en.json")
    labels = {key for key in english if ".data." in key}

    assert labels
    assert {key.replace(".data.", ".data_description.") for key in labels} <= set(
        english
    )

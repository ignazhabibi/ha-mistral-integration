"""Shared test fixtures for the Mistral AI integration tests."""

from __future__ import annotations

from pathlib import Path

import pytest
from homeassistant.core import HomeAssistant


@pytest.fixture(autouse=True)
def _tts_cache_dir(hass: HomeAssistant) -> None:
    """Create the cache directory the TTS integration requires at setup.

    The TTS integration initializes a cache below the config directory when
    it is set up (which happens whenever a TTS subentry is forwarded). The
    directory does not exist in a fresh test environment, so create it here
    for every test.
    """
    Path(hass.config.path("tts")).mkdir(parents=True, exist_ok=True)

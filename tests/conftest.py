"""Shared test fixtures for the Connector for Mistral AI integration tests."""

from __future__ import annotations

from collections.abc import AsyncGenerator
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


@pytest.fixture(autouse=True)
async def _drain_pending_tasks(hass: HomeAssistant) -> AsyncGenerator[None]:
    """Drain pending tasks before the cleanup verification runs.

    Subentry changes reload the config entry through the update listener.
    That reload task must finish within the test; otherwise it is still in
    flight when Home Assistant stops and schedules storage writes during
    shutdown, which fails the lingering timer verification.
    """
    yield
    await hass.async_block_till_done()

# Connector for Mistral AI

> [!NOTE]
> Please note this is not an officially supported integration and is not affiliated with Mistral AI in any way.

> [!NOTE]
> **Status: in development.** The integration is functional (config flow,
> conversation agents, AI tasks, TTS, and STT are implemented and tested).
> It is still a young project — please report problems via the issue tracker.
> Marketplace installs the latest [published release](https://github.com/ignazhabibi/ha-mistral-connector/releases/latest).
> To install the current development version, see [Manual installation](#manual).

This integration connects Home Assistant to the
[Mistral AI API](https://docs.mistral.ai). It provides conversation agents for
Assist, AI tasks for automations, text-to-speech, and speech-to-text — each as
independently configurable instances under a single Mistral account.

This is a community custom integration for Home Assistant. It is not
affiliated with, maintained by, or supported by Home Assistant either.

> [!CAUTION]
> **Privacy and costs:** Text, audio, and images you send through this
> integration are processed by the Mistral cloud API. API usage is billed by
> Mistral according to your account's price list. Review the Mistral terms
> before using the integration with sensitive data.

## Why this integration

- **One account, many instances:** A single config entry holds the API key.
  Conversation agents, AI tasks, TTS voices, and STT engines are added as
  config subentries, each with its own model, prompt, and parameters — so you
  can run, for example, one Assist agent with tool access and another without,
  or several TTS voices in parallel.
- **Capability-driven configuration:** Model options are built at runtime from
  the API's own `GET /v1/models` capability data. Reasoning-effort levels,
  temperature support and voices are shown exactly as the selected model
  supports them — with no per-model maintenance in the integration.
  Audio language and format are not config fields: the TTS language
  follows the configured voice, the STT language follows the pipeline,
  and the TTS format is HA's per-call `preferred_format` option
  (default mp3).
- **Own lightweight client:** The API client uses Home Assistant's shared
  aiohttp session and has no runtime dependencies.

## Functionality

| Platform | Functionality |
| --- | --- |
| `conversation` | Conversation agents for Assist pipelines and `conversation.process`, with optional Home Assistant tool control (`CONTROL`), streaming responses, and thinking-content support |
| `ai_task` | AI task entities for `ai_task.generate_data` and related actions, with structured output via JSON schema |
| `tts` | Text-to-speech entities with per-instance model and voice, for Assist responses and `tts.speak`; language follows the voice, format is the per-call HA `preferred_format` option (default mp3) |
| `stt` | Speech-to-text entities for Assist pipelines with per-instance model; the transcription language follows the pipeline |

Realtime audio models are out of scope for the initial release.

## Prerequisites

1. A [Mistral AI](https://console.mistral.ai) account with API access.
2. An API key created in the Mistral console ("La Plateforme").

## Installation

### Marketplace (recommended)

1. In Home Assistant, go to **Settings › Marketplace › Add from link**.
2. Enter `https://github.com/ignazhabibi/ha-mistral-connector` and choose
   **Integration** as the repository type.
3. Open the repository in Marketplace and select **Install**.

### Manual

Copy `custom_components/mistral_connector/` from this repository into the
`custom_components/` directory of your Home Assistant configuration and
restart Home Assistant.

## Configuration

1. Go to **Settings › Devices & services › Add integration › Connector for Mistral AI**.
2. Enter your API key and select the API region (global, EU, or US). The
   connection is tested before the entry is created.
3. Open the entry and add subentries via **Add entry** on the integration
   card: a conversation agent, an AI task, a TTS engine, or an STT engine.
   Each subentry asks only for the options its selected model actually
   supports (for example temperature, reasoning effort, or voice).
4. Use the entities:
   - **Conversation agents** appear as selectable agents in Assist
     pipelines and can be called via `conversation.process`.
   - **AI task entities** can be used with `ai_task.generate_data`.
   - **TTS entities** can be picked as the voice of an Assist pipeline or
     used with `tts.speak`.
   - **STT entities** can be picked as the speech-to-text engine of an
     Assist pipeline.

Reauthentication happens at the account entry and keeps all subentries and
their entities intact. The account entry can also be reconfigured (API key
and region) from its three-dot menu.

## Data updates

This integration does not poll. Requests to the Mistral API happen on demand
when Assist or an action calls an entity. The model list from
`GET /v1/models` is cached with a time-to-live and refreshed on reload.

## Known limitations

- Requires internet access and availability of the Mistral API; there is no
  local fallback.
- Available options depend on the models your API key can access and on the
  capabilities Mistral reports for them.
- API usage creates costs on your Mistral account; use the per-instance
  `max_tokens` option of conversation agents and AI tasks as a cost control.
- Realtime transcription and realtime TTS models are not supported.
- Conversation agents control Home Assistant only when a Home Assistant LLM
  API is selected in the subentry (the default); choosing "None" creates an
  agent without tool access.

## Troubleshooting

### The API key is rejected

Create a new key in the Mistral console and use the reauthentication flow on
the existing entry — do not remove and re-add the integration.

### A configured model stopped working

Mistral may deprecate or remove models. The integration raises a repair issue
when a configured model is deprecated or no longer appears in the model list;
follow the suggested replacement model and reconfigure the affected subentry.

### Enable debug logging

```yaml
logger:
  default: warning
  logs:
    custom_components.mistral_connector: debug
```

Logs never contain the API key, prompts, responses, or audio content. Remove
debug logging after collecting the relevant information, and never share logs
that include account data.

## Removing the integration

Delete the entry under **Settings › Devices & services**; its subentries and
entities are removed with it. To revoke access completely, delete or rotate
the API key in the Mistral console.

## Development

### Development setup

```bash
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install '.[dev]'
pre-commit install --install-hooks
```

### Quality checks

```bash
python scripts/quality_check.py

# Run the same gate manually through pre-commit.
pre-commit run --all-files
```

The quality gate runs Ruff (lint + format), Pyright, and pytest with a
coverage check: every integration module must exceed 95% line coverage, while
`config_flow.py` must remain at 100%.

The production integration is fully strictly typed: Pyright runs in strict
mode for `custom_components/mistral_connector` and `scripts`, while tests remain in
standard type-checking mode.

CI additionally validates the integration with Home Assistant's `hassfest`
and the Marketplace validation action (`hacs/action`).

The binding concept, architecture decisions, and the quality-scale strategy
live in [PLAN.md](PLAN.md). For Python and test standards, read
[CONTRIBUTING.md](CONTRIBUTING.md). Automated coding agents must also follow
[AGENTS.md](AGENTS.md).

## License

MIT License — see [LICENSE](LICENSE).

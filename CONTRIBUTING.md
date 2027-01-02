# Contributing

This guide is for everyone who works on the code. Installation and usage are
described in the [README](README.md).

The binding architecture decisions and the release process are documented in
[AGENTS.md](AGENTS.md), which also contains the rules for coding agents.

## Development Setup

```bash
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install '.[dev]'
pre-commit install --install-hooks
```

## Quality Checks

Run the complete quality gate before proposing a commit or push:

```bash
python scripts/quality_check.py
```

It runs Ruff (lint and format), Pyright, and pytest with the coverage check
described in [Snapshots and CI](#snapshots-and-ci). To run the same gate
through pre-commit:

```bash
pre-commit run --all-files
```

## Python

- Python 3.14+ is the project baseline. Follow the Ruff and Pyright
  configuration in `pyproject.toml`; do not duplicate their mechanically
  enforceable rules here.
- The complete production integration directory and `scripts` are checked
  with Pyright strict; tests remain in standard type-checking mode.
  Strict-rule exceptions are limited to the targeted, documented
  `# pyright: ignore` comments listed in `pyproject.toml` (the Home Assistant
  cached-property override and HA helper member types pyright cannot
  resolve).
- Prefer precise types and built-in generics. Avoid expanding `Any` usage;
  tighten existing typing incrementally. Use a typed config entry alias
  (`type MistralConfigEntry = ConfigEntry[MistralClient]`) everywhere a config
  entry is received.
- Use specific exceptions and EAFP where appropriate. Do not catch bare
  `Exception` or leak HTTP-layer exceptions into integration logic; translate
  API errors according to [Error Handling](#error-handling).
- Use descriptive identifiers. Avoid single-letter local variables except for
  conventional, short-lived uses; name booleans with `is_`, `has_`, or
  `should_`. Sort collections when their order has no semantic meaning.
- Use `pathlib.Path` for filesystem paths. Keep log messages free of trailing
  periods and free of secrets, prompts, responses, and audio content.
- Start every Python file, including test files, with a concise module docstring
  describing its purpose.

## Error Handling

| Situation | During setup | At runtime |
| --- | --- | --- |
| 401/403 | `ConfigEntryAuthFailed`, which starts reauthentication | Start reauthentication and raise `HomeAssistantError` |
| 429 | `ConfigEntryNotReady` with the `Retry-After` hint | `MistralRateLimitError` carrying `Retry-After`; not retried by the client |
| 5xx, timeout, or network failure | `ConfigEntryNotReady`, without retries | `HomeAssistantError` after a limited number of retries with backoff; streaming requests and a `POST` that timed out after connecting are not retried |
| Answer cut off at the token limit | Not applicable | Conversation agents keep partial text and log a warning; AI tasks, incomplete tool calls, and answers without text raise `HomeAssistantError` |
| Other 4xx | `ConfigEntryNotReady` | `HomeAssistantError` |
| Cancelled stream | Not applicable | Close the SSE connection and propagate the cancellation without logging an error |

- Speech-to-text is the exception at runtime: it logs a warning and returns
  an error result instead of raising.
- Never log the API key, prompts, responses, or audio content. Messages for
  other 4xx errors may include the API's own `message` field, truncated and
  with the API key scrubbed.
- Diagnostics use an allowlist and redact secrets.

## Translations

- Home Assistant loads the UI texts from `translations/en.json` and
  `translations/de.json`. Change both files and `strings.json` together; the
  tests compare their keys and placeholders.
- `[%key:...%]` references work only in `strings.json`. Write the texts out in
  full in the translation files.
- Give every form field a help text under `data_description`, and pass URLs as
  placeholders instead of writing them into the texts.
- In German, address the user with "du" and use the terms of the Home
  Assistant frontend, for example "Konversationsagent" and "KI-Tools".

## Documentation and Comments

- Use Google-style docstrings for public classes, functions, and methods.
  Describe their purpose and externally observable behavior. Explain design
  rationale or constraints when they are not apparent from the code. Do not
  repeat parameter or return types already present in annotations.
- Include a `Raises:` section for exceptions that are intentionally raised,
  translated, or form a relevant part of the callable's public contract. Do
  not list incidental implementation exceptions that callers cannot reasonably
  handle. Test functions do not require docstrings when their name and
  Arrange-Act-Assert structure describe the scenario clearly.
- Keep comments meaningful and scenario-specific. Explain non-obvious reasons
  and constraints; omit code paraphrases, agent reasoning notes, and abandoned
  implementation plans.
- Code comments and docstrings must be self-contained: never reference
  planning documents, pull requests, issues, or review
  processes. Describe behavior and design rationale inherent to the code
  itself; process context belongs in PR descriptions and commit messages.

## Tests

- Use pytest functions and the Home Assistant test stack
  (`pytest-homeassistant`). Use `MockConfigEntry` when setting up the
  integration and its config subentries.
- Mock the Mistral API at the HTTP layer with the `aioclient_mock`
  (`AiohttpClientMocker`) fixture, since the client uses Home Assistant's
  shared aiohttp session. Use the verified real response in
  `tests/fixtures/mistral_models.json` (sanitized copy of a real
  `GET /v1/models` answer) for model-list tests instead of hand-written
  minimal payloads.
- Structure every test according to Arrange-Act-Assert. Add explicit,
  test-specific `# Arrange:`, `# Act:`, and `# Assert:` comments when the test
  is long enough that its phases are not immediately apparent, or when it has
  multiple phases, state transitions, concurrent operations, or substantial
  fixture and mock setup. Do not add comments that merely restate obvious code.
  Use native `assert` statements for values and state, mock assertion helpers
  for interactions, and `pytest.raises` for expected exceptions.
  Exception-focused tests may use `# Act and assert: ...` when separating the
  phases would be artificial. In multi-step scenarios, label each additional
  phase explicitly; do not place new mock setup or actions under an Assert
  comment.
- Cover the error taxonomy explicitly: 401/403, 429 with and without
  `Retry-After`, 5xx, timeouts, and SSE stream cancellation.

## Snapshots and CI

- Use snapshots for config-flow and diagnostics coverage; inspect every
  `.ambr` diff rather than accepting it blindly.
- The quality gate (`scripts/quality_check.py`) enforces line coverage for
  every integration module: each module must exceed 95%, while
  `config_flow.py` must remain at 100%.
- When snapshots or `pytest-homeassistant` change, a green
  Linux CI run is required in addition to local validation. CI additionally
  validates the integration with Home Assistant's `hassfest` and the
  Marketplace validation action (`hacs/action`), and runs the local quality
  gate via the `quality-check` job.

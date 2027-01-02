# AGENTS.md

## Scope and Priorities

Follow runtime instructions first, then this file, then the repository's
configured tooling. Treat the implementation and configuration as newer than
examples or assumptions in documentation.

Keep changes small and directly related to the request. Do not refactor or
clean up unrelated code. State assumptions and tradeoffs when they materially
affect the solution.

## Project Context

- This is a Home Assistant custom integration for the Mistral AI API
  (domain `mistral_connector`). It provides conversation agents, AI tasks,
  text-to-speech, and speech-to-text for Home Assistant and its Assist
  pipelines.
- Integration code is in `custom_components/mistral_connector/`; tests are in
  `tests/`.
- The architecture decisions in this section are binding. When one of them
  changes, update this file in the same change.
- Quality-scale progress is tracked in
  `custom_components/mistral_connector/quality_scale.yaml`. Aim to fulfill as
  many rules as possible and update the file when a rule's status changes.
- The `MistralClient` lives in `custom_components/mistral_connector/api.py` inside
  this repository and uses Home Assistant's shared aiohttp session. There are
  no runtime dependencies. If the client is later extracted into a separate
  PyPI package, treat that package as an external codebase: never edit its
  files from this repository; explain the required library change, its
  rationale, and the expected version bump instead. The extracted package
  must ship a `py.typed` marker (PEP 561).
- Config entry = Mistral account (API key + region, reauthentication at the
  entry). Repeatable, independently configurable parts are config subentries
  of four types: `conversation`, `ai_task`, `tts`, `stt`. Do not move
  per-instance settings into the config entry options.
- Model capabilities come from `GET /v1/models` at runtime, never from a
  maintained static matrix and never from a runtime learning mechanism.
  Filter models strictly over the boolean flags in `capabilities`; use the
  `*_capabilities` objects only for option values. `null` or an empty list
  means "not applicable": hide the field and do not send the parameter.
- Entity `unique_id` values derive from the config subentry ID, never from
  the model ID, so a model change keeps entity history.
- Error handling follows the taxonomy in
  [CONTRIBUTING.md](CONTRIBUTING.md#error-handling): 401/403 map to
  `ConfigEntryAuthFailed` (setup) or a reauth prompt (runtime), 429 respects
  `Retry-After`, 5xx/timeout map to `ConfigEntryNotReady` (setup) or
  `HomeAssistantError` (runtime). Never log the API key, prompts, responses,
  or audio content. 4xx exceptions may include the API's own error `message`
  field, truncated and with the API key scrubbed, so client errors stay
  diagnosable.
- The production integration and `scripts` run under Pyright strict, while
  tests stay in standard type-checking mode; strict-mode exceptions are
  limited to the targeted, documented `# pyright: ignore` comments listed in
  `pyproject.toml` (the Home Assistant cached-property override and HA helper
  member types pyright cannot resolve).

## Python and Tests

For Python implementation, test, or review work, read
[CONTRIBUTING.md](CONTRIBUTING.md) before starting.

## Local Quality Gate

Before proposing a commit or push, run the complete quality gate. For
development setup and commands, read
[Development Setup](CONTRIBUTING.md#development-setup) and
[Quality Checks](CONTRIBUTING.md#quality-checks) in `CONTRIBUTING.md`.

## Git, Pull Requests, and Releases

- `main` is protected. Use short-lived branches and pull requests; never
  commit or merge directly to `main` without an explicitly confirmed emergency
  bypass.
- Before creating a new branch, run `git fetch origin` and fast-forward local
  `main` to `origin/main` so work starts from the latest merged state.
- When a pull request implements an issue, include `Closes #<issue-number>` in
  its body so GitHub closes the issue when the pull request merges.
- Stage only requested files. Before committing, show the files, summary, and
  proposed Conventional Commit message; no additional confirmation is needed.
- Wait for the GitHub `quality-check`, `hassfest`, and `hacs` jobs before
  treating a PR as merge-ready.
  Use GitHub squash merge only with explicit authorization.
- For multi-line GitHub issue or PR bodies, use a heredoc or `--body-file` so
  GitHub receives real newlines, then verify the rendered body.
- After a merge, fast-forward local `main` and delete the confirmed merged
  local branch.
- Releases must keep `pyproject.toml` and `manifest.json` versions aligned.
  For a release, analyze commits since the previous tag, propose the semantic
  version bump and changelog, and wait for confirmation. Land the version bump
  and the confirmed changelog as `release-notes/vX.Y.Z.md` through a PR, then
  create the tag on the merged `main` commit: stable releases use `vX.Y.Z`,
  prereleases use `vX.Y.Z-alpha.N`, `-beta.N`, or `-rc.N`.
- HACS `zip_release` assets must contain the integration files at the zip
  root (build from inside `custom_components/<domain>/`, e.g.
  `cd custom_components/mistral_connector && zip -r ../../mistral_connector.zip . -x
  '*__pycache__*'`), not wrapped in a `<domain>/` folder: HACS extracts the
  zip into `custom_components/<domain>/`, so a wrapped folder nests the
  integration one level too deep and `manifest.json` is not found.
- Write release notes as `# Changelog`, followed by only the applicable
  sections in this order: `### Breaking Changes 🚨`, `### New Features 💫`,
  `### Other Changes ☀️`, and `### Bug Fixes 🐞`. Omit empty sections instead
  of adding `None` entries. Each entry is
  ``- `short-sha` Summary. ([#PR](https://github.com/owner/repo/pull/PR))``.

## Pull Request Reviews

Every pull request requires two independent reviews before merge, each by a
fresh subagent session with no prior context:

1. one session on GLM 5.3 (`zai-glm-5-3`, reasoning effort high)
2. one session on Mistral Large 4 (`mistral-large-4-0`, reasoning effort high)

Both review the PR diff against this file and CONTRIBUTING.md and report
findings with severity (critical/high/medium/low) back to the
coordinating session. Review sessions are read-only: they never modify files
and never comment on the PR directly. Address critical and high findings
before merge; document accepted medium/low findings in the PR body.

Pure documentation PRs (changes limited to Markdown/docs files, no code)
do not require the dual review and may be merged directly once CI is green.

## Documentation Drift

After changes to architecture, dependencies, setup, tests, CI, GitHub policy,
or releases, check `README.md`, `CONTRIBUTING.md`, `AGENTS.md`,
`pyproject.toml`, and relevant `.github/workflows/` files. Update affected
documentation in the same change, or explicitly state that no update was
needed.

`README.md` is the guide for users of the integration. Keep development
content in `CONTRIBUTING.md`.

## Agent skills

### Issue tracker

Issues and specs live in this repository's GitHub Issues. Write GitHub issues,
tickets, and specifications in English, even when the surrounding conversation
is in another language.

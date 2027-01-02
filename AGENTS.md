# AGENTS.md

Guidance for coding agents working in this repository. Read
[CONTRIBUTING.md](CONTRIBUTING.md) before changing or reviewing code; it covers
the development setup, Python and test standards, and error handling.

## Project

Connector for Mistral AI is a Home Assistant custom integration (domain
`mistral_connector`). It provides conversation agents, AI tasks,
text-to-speech, and speech-to-text through the Mistral AI API.

| Path | Content |
| --- | --- |
| `custom_components/mistral_connector/` | The integration |
| `tests/` | Tests, fixtures, and snapshots |
| `scripts/quality_check.py` | The quality gate, also run by CI |
| `release-notes/` | One changelog per release |

## Working Principles

- Keep changes small and directly related to the request. Do not refactor or
  clean up unrelated code.
- When documentation and code disagree, check the code and configuration, then
  correct the documentation.
- State assumptions and tradeoffs when they materially affect the solution.

## Architecture

These decisions are binding. If a task requires changing one of them, ask first
and update this section in the same change.

- **Accounts and subentries:** A config entry is one Mistral account (API key
  and region). Everything that can exist more than once is a config subentry of
  type `conversation`, `ai_task`, `tts`, or `stt`. Do not move per-instance
  settings into the config entry.
- **Model capabilities:** They come from `GET /v1/models` at runtime, never
  from a static matrix or a learning mechanism. Filter models only by the
  boolean flags in `capabilities`; use the `*_capabilities` objects only for
  option values. `null` or an empty list means "not applicable": hide the field
  and do not send the parameter.
- **Entity identity:** `unique_id` derives from the subentry ID, never from the
  model ID, so that changing the model keeps the entity and its history.
- **API client:** All HTTP access goes through `MistralClient` in `api.py`,
  which uses Home Assistant's shared aiohttp session. The integration has no
  runtime dependencies.
- **Privacy:** Never log the API key, prompts, responses, or audio content.

## Quality

- Run the complete [quality gate](CONTRIBUTING.md#quality-checks) before
  committing. Report failures as they are; do not lower thresholds or skip
  tests to make it pass.
- Update `custom_components/mistral_connector/quality_scale.yaml` when a change
  affects the status of a rule.

## Documentation

- `README.md` is for users of the integration, `CONTRIBUTING.md` is for
  developers, and this file holds the architecture and agent rules. Do not
  repeat content across them.
- Update affected documentation in the same change.
- Write documentation, commit messages, issues, and pull requests in English,
  even when the conversation is in another language.

## Git and Pull Requests

- `main` is protected on GitHub: changes land only through pull requests with
  green checks, and force pushes are blocked, also for administrators. Never
  weaken or bypass the protection without the user's explicit confirmation.
- Run `git fetch origin`, fast-forward local `main`, and create a short-lived
  branch from it.
- Stage only files that belong to the change, and use
  [Conventional Commits](https://www.conventionalcommits.org/).
- Add `Closes #<issue-number>` to the pull request body when it resolves an
  issue.
- A pull request is ready to merge when `quality-check`, `hassfest`, and `hacs`
  are green. Use squash merge, and merge only when the user explicitly asks for
  it.
- After a merge, fast-forward local `main` and delete the merged local branch.

## Releases

1. Review the commits since the previous tag, propose a semantic version and a
   changelog, and wait for confirmation.
2. Set the same version in `pyproject.toml` and
   `custom_components/mistral_connector/manifest.json`, add the changelog as
   `release-notes/vX.Y.Z.md`, and land both through a pull request.
3. After the merge, tag the commit on `main` as `vX.Y.Z`. Prereleases use
   `vX.Y.Z-alpha.N`, `-beta.N`, or `-rc.N`.
4. Build the release asset from the tag:

   ```bash
   git archive --format=zip --output=mistral_connector.zip vX.Y.Z:custom_components/mistral_connector
   ```

   The integration files must be at the root of the zip, because it is
   extracted directly into `custom_components/mistral_connector/`.
5. Publish a GitHub release for the tag with the changelog as its text and
   `mistral_connector.zip` attached.

A changelog starts with `# Changelog` and contains only the sections that
apply, in this order:

- `### Breaking Changes 🚨`
- `### New Features 💫`
- `### Other Changes ☀️`
- `### Bug Fixes 🐞`

Each entry has the form
``- `short-sha` Summary. ([#PR](https://github.com/owner/repo/pull/PR))``.

# AGENTS.md — working instructions for this repo

## Repo basics

- Python gateway (`app/`), voice agent (`apps/agent/`), admin UI (`apps/admin/`), engine
  spikes (`spikes/NNN-*/`), deployment (`deploy/`), docs site (`website/`).
- Engine edge contracts: `docs/EPIC_INTERFACE_UNIFICATION.md` (source of truth).
- Adapter code: `app/adapters/` (`base.py` shared types, `stt.py`, `tts.py`,
  per-engine modules, `registry.py`).
- Custom engine images: `engines/<family>/` (Dockerfile + harness server +
  `capability.json`); shared serving layer: `engines/harness/`.
- Tests: `python -m pytest tests/` (repo `.venv` lacks pipecat; use an env that
  has it). Lint touched paths: `uvx ruff check <paths>`.
- Badges before PR merge: committed badge files go stale (CI never rewrites
  them). Run `scripts/update_badges.sh` before committing/pushing a PR that
  changes measured coverage, and commit the regenerated files with the PR
  (`--check` verifies without writing).
- Prefer editing existing files over creating new ones. Docs-only changes need
  no container builds and no model loads.


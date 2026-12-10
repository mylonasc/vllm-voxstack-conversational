# AGENTS.md — working instructions for this repo

## Repo basics

- Python gateway (`app/`), voice agent (`agent/`), admin UI (`admin/`), engine
  spikes (`spikes/NNN-*/`), deployment (`deploy/`), docs site (`website/`).
- Engine edge contracts: `docs/EPIC_INTERFACE_UNIFICATION.md` (source of truth).
- Adapter code: `app/adapters/` (`base.py` shared types, `stt.py`, `tts.py`,
  per-engine modules, `registry.py`).
- Tests: `python -m pytest tests/` (repo `.venv` lacks pipecat; use an env that
  has it). Lint touched paths: `uvx ruff check <paths>`.
- Prefer editing existing files over creating new ones. Docs-only changes need
  no container builds and no model loads.

<!-- BEGIN EPIC-WORKFLOW (delete this section when engine-interface-dev merges to main) -->

## EPIC workflow: engine interface unification (parent #27, slices EIFN-01…09)

- Each implementation slice (`EIFN-01`…`EIFN-09`, issues #28–#36) is implemented
  in **its own worktree and branch**, forked from the integration branch:
  - Integration branch: `engine-interface-dev` (forked from
    `docs/epic-split-eifn-slices`, which holds the epic spec + protocol groundwork).
  - Slice branches: `feature/eifn-01-contracts`, `feature/eifn-02-protocol`, …
    one worktree per branch, e.g. `/tmp/opencode/eifn-01`.
  - Review a slice against its issue's acceptance criteria, then merge the slice
    branch **into `engine-interface-dev`** (never directly to `main`).
- Cross-slice dependencies follow the epic §8 table: `01 → 02 → 03 → 04/05 →
  06/07 → 08`, plus `03,06,07 → 09`. Do not start a slice whose `Depends on`
  slices are unmerged.
- Keep slice diffs scoped to their issue; shared conflicts are resolved on
  `engine-interface-dev`.
- When `engine-interface-dev` is ready for `main`: delete this section from
  `AGENTS.md`, then use the EPIC comments and the results recorded on issues
  #27–#36 to update `docs/EPIC_INTERFACE_UNIFICATION.md` (and
  `docs/notes/deferred-interfaces.md`) so the documentation is consistent with
  the final implementations.

<!-- END EPIC-WORKFLOW -->

#!/usr/bin/env bash
# Local lint gate. Mirrors the CI `Lint` step exactly:
#   ruff check app apps factory tests examples/python scripts
# so a failure can never be a surprise at push time.
#
# Usage: ./scripts/lint.sh [--fix]  (extra args are passed to ruff)
set -u
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

if [ -x .venv/bin/python ] && .venv/bin/python -c "import ruff" 2>/dev/null; then
  exec .venv/bin/python -m ruff check app apps factory tests examples/python scripts "$@"
elif command -v ruff >/dev/null 2>&1; then
  exec ruff check app apps factory tests examples/python scripts "$@"
else
  exec uvx ruff check app apps factory tests examples/python scripts "$@"
fi

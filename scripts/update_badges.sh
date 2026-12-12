#!/usr/bin/env bash
# Refresh committed README badges from real local runs.
#
# CI serves its own status live (the CI badge needs no maintenance), but
# badges backed by committed files go stale unless regenerated: run this
# before committing/pushing a PR that changes what a badge measures, and
# commit the regenerated files with the PR.
#
# Usage: ./scripts/update_badges.sh [--check]
#
#   (no args)  Regenerate badges in place.
#   --check    Report stale badges and exit non-zero (writes nothing).
#
# Badges (one function each; extend here when adding new ones):
#   coverage   docs/coverage.svg (+ README alt text) from the pytest-cov
#              TOTAL over $COVERAGE_PKGS.
#
# Environment:
#   PYTHON     Test interpreter (default: .venv/bin/python when present,
#              else python3).

set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

# Packages whose coverage the badge reports (space-separated).
COVERAGE_PKGS="app admin supervisor factory"

PYTHON="${PYTHON:-}"
if [ -z "$PYTHON" ]; then
  if [ -x .venv/bin/python ]; then
    PYTHON=.venv/bin/python
  else
    PYTHON=python3
  fi
fi

CHECK=0
if [ "${1:-}" = "--check" ]; then
  CHECK=1
elif [ $# -gt 0 ]; then
  echo "usage: $0 [--check]" >&2
  exit 2
fi

# Print the pytest-cov TOTAL percent (integer) for $COVERAGE_PKGS.
measure_coverage() {
  local args=()
  local pkg
  for pkg in $COVERAGE_PKGS; do
    args+=(--cov="$pkg")
  done
  local total
  total="$(
    "$PYTHON" -m pytest -p no:cacheprovider -q "${args[@]}" \
      --cov-report=term 2>/dev/null | awk '/^TOTAL/ {print $NF}'
  )"
  total="${total%\%}"
  if ! [[ "$total" =~ ^[0-9]+$ ]]; then
    echo "error: could not parse coverage TOTAL" >&2
    return 1
  fi
  echo "$total"
}

# Shields-style color for a coverage percent.
badge_color() {
  local pct="$1"
  if [ "$pct" -ge 90 ]; then
    echo "#4c1"
  elif [ "$pct" -ge 80 ]; then
    echo "#97ca00"
  elif [ "$pct" -ge 60 ]; then
    echo "#dfb317"
  elif [ "$pct" -ge 50 ]; then
    echo "#fe7d37"
  else
    echo "#e05d44"
  fi
}

# Render the coverage SVG for $1 (percent) into $2.
render_coverage_svg() {
  local pct="$1" out="$2"
  local text="${pct}%"
  local color
  color="$(badge_color "$pct")"
  local left=62
  local right=$((20 + 6 * ${#text}))
  local total=$((left + right))
  local rx=$((left + right / 2))
  cat >"$out" <<EOF
<svg xmlns="http://www.w3.org/2000/svg" width="${total}" height="20" role="img" aria-label="coverage: ${text}">
  <title>coverage: ${text}</title>
  <linearGradient id="s" x2="0" y2="100%">
    <stop offset="0" stop-color="#bbb" stop-opacity=".1"/>
    <stop offset="1" stop-opacity=".1"/>
  </linearGradient>
  <clipPath id="r"><rect width="${total}" height="20" rx="3" fill="#fff"/></clipPath>
  <g clip-path="url(#r)">
    <rect width="${left}" height="20" fill="#555"/>
    <rect x="${left}" width="${right}" height="20" fill="${color}"/>
    <rect width="${total}" height="20" fill="url(#s)"/>
  </g>
  <g fill="#fff" text-anchor="middle" font-family="DejaVu Sans,Verdana,Geneva,sans-serif" font-size="11">
    <text x="31" y="15" fill="#010101" fill-opacity=".3">coverage</text>
    <text x="31" y="14">coverage</text>
    <text x="${rx}" y="15" fill="#010101" fill-opacity=".3">${text}</text>
    <text x="${rx}" y="14">${text}</text>
  </g>
</svg>
EOF
}

update_coverage_badge() {
  local pct
  pct="$(measure_coverage)"
  echo "coverage TOTAL: ${pct}%"
  local svg="docs/coverage.svg"
  if [ "$CHECK" = 1 ]; then
    local tmp
    tmp="$(mktemp)"
    render_coverage_svg "$pct" "$tmp"
    if ! cmp -s "$tmp" "$svg"; then
      echo "stale: $svg (run $0 to refresh)" >&2
      rm -f "$tmp"
      return 1
    fi
    rm -f "$tmp"
    if ! grep -q "alt=\"coverage: ${pct}%\"" README.md; then
      echo "stale: README coverage alt text (run $0 to refresh)" >&2
      return 1
    fi
    return 0
  fi
  render_coverage_svg "$pct" "$svg"
  sed -i -E "s/alt=\"coverage: [0-9]+%\"/alt=\"coverage: ${pct}%\"/" README.md
  echo "updated: $svg + README alt text"
}

STALE=0
update_coverage_badge || STALE=1
rm -f .coverage

if [ "$STALE" -ne 0 ]; then
  echo "badges stale" >&2
  exit 1
fi
echo "badges up to date"

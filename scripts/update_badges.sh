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
#   typing     docs/typing.svg (+ README alt text) with the share of
#              annotated params + returns over $TYPING_PKGS (stdlib ast,
#              no type checker needed).
#
# Environment:
#   PYTHON     Test interpreter (default: .venv/bin/python when present,
#              else python3).

set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

# Packages whose coverage the badge reports (space-separated).
# apps.agent is excluded: its tests need pipecat and run with the agent
# image's interpreter, not this venv (same split the README documents).
COVERAGE_PKGS="app apps.admin apps.supervisor factory"
# Packages whose annotation completeness the typing badge reports.
# apps.agent is included: typing is static (stdlib ast) and needs no runtime.
TYPING_PKGS="app apps factory"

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

# Print "<annotated> <total>" param/return annotation slots over $TYPING_PKGS.
# One slot per parameter (method self/cls excluded) plus one per return
# annotation; stdlib ast only, so unparseable files fail loudly.
measure_typing() {
  "$PYTHON" - "$@" <<'EOF'
import ast
import sys
from pathlib import Path

annotated = total = 0

def visit(node, in_class):
    global annotated, total
    for child in ast.iter_child_nodes(node):
        if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
            params = (
                list(child.args.posonlyargs)
                + list(child.args.args)
                + list(child.args.kwonlyargs)
            )
            if child.args.vararg is not None:
                params.append(child.args.vararg)
            if child.args.kwarg is not None:
                params.append(child.args.kwarg)
            for i, arg in enumerate(params):
                if in_class and i == 0 and arg.arg in ("self", "cls", "mcs"):
                    continue
                total += 1
                if arg.annotation is not None:
                    annotated += 1
            total += 1
            if child.returns is not None:
                annotated += 1
            visit(child, False)
        elif isinstance(child, ast.ClassDef):
            visit(child, True)
        else:
            visit(child, in_class)

for pkg in sys.argv[1:]:
    for path in sorted(Path(pkg).rglob("*.py")):
        visit(ast.parse(path.read_text(encoding="utf-8")), False)
print(f"{annotated} {total}")
EOF
}

# Shields-style color for a percent.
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

# Render a shields-style badge for $1 (label) / $2 (right text) in $4,
# with left segment $5 wide, into $6. $3 is the right-segment color.
render_badge() {
  local label="$1" text="$2" color="$3" left="$4" out="$5"
  local right=$((20 + 6 * ${#text}))
  local total=$((left + right))
  local lx=$((left / 2)) rx=$((left + right / 2))
  cat >"$out" <<EOF
<svg xmlns="http://www.w3.org/2000/svg" width="${total}" height="20" role="img" aria-label="${label}: ${text}">
  <title>${label}: ${text}</title>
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
    <text x="${lx}" y="15" fill="#010101" fill-opacity=".3">${label}</text>
    <text x="${lx}" y="14">${label}</text>
    <text x="${rx}" y="15" fill="#010101" fill-opacity=".3">${text}</text>
    <text x="${rx}" y="14">${text}</text>
  </g>
</svg>
EOF
}

# Render the coverage SVG for $1 (percent) into $2.
render_coverage_svg() {
  local pct="$1" out="$2"
  render_badge "coverage" "${pct}%" "$(badge_color "$pct")" 62 "$out"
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

update_typing_badge() {
  local counts annotated total pct
  local pkgs=()
  local pkg
  for pkg in $TYPING_PKGS; do
    pkgs+=("$pkg")
  done
  counts="$(measure_typing "${pkgs[@]}")"
  annotated="${counts% *}"
  total="${counts#* }"
  pct=$((100 * annotated / total))
  echo "typing annotated: ${annotated}/${total} (${pct}%)"
  local svg="docs/typing.svg"
  if [ "$CHECK" = 1 ]; then
    local tmp
    tmp="$(mktemp)"
    render_badge "typing" "${pct}%" "$(badge_color "$pct")" 56 "$tmp"
    if ! cmp -s "$tmp" "$svg"; then
      echo "stale: $svg (run $0 to refresh)" >&2
      rm -f "$tmp"
      return 1
    fi
    rm -f "$tmp"
    if ! grep -q "alt=\"typing: ${pct}%\"" README.md; then
      echo "stale: README typing alt text (run $0 to refresh)" >&2
      return 1
    fi
    return 0
  fi
  render_badge "typing" "${pct}%" "$(badge_color "$pct")" 56 "$svg"
  sed -i -E "s/alt=\"typing: [0-9]+%\"/alt=\"typing: ${pct}%\"/" README.md
  echo "updated: $svg + README alt text"
}

STALE=0
update_coverage_badge || STALE=1
update_typing_badge || STALE=1
rm -f .coverage

if [ "$STALE" -ne 0 ]; then
  echo "badges stale" >&2
  exit 1
fi
echo "badges up to date"

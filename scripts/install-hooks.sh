#!/usr/bin/env bash
# Install this repo's git hooks (currently: pre-push lint gate).
# Git does not sync .git/hooks, so every checkout needs this once:
#   ./scripts/install-hooks.sh
set -u
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
HOOK="$ROOT/.git/hooks/pre-push"
mkdir -p "$ROOT/.git/hooks"
cat > "$HOOK" <<'EOF'
#!/usr/bin/env bash
# Pre-push gate: run the repo lint script. Block the push on failure.
ROOT="$(git rev-parse --show-toplevel)"
if ! "$ROOT/scripts/lint.sh"; then
  echo "pre-push: lint failed — push blocked. Run ./scripts/lint.sh --fix to auto-fix." >&2
  exit 1
fi
EOF
chmod +x "$HOOK"
echo "installed $HOOK"

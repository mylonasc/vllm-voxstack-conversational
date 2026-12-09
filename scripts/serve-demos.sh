#!/usr/bin/env bash
# Serve the standalone browser demos (STT, TTS, voice agent) over HTTP.
#
# The demos are static files in examples/browser/ and no container serves
# them, so they stay down until this script runs. Point a browser at the
# printed URLs; the demo pages themselves warn when a backend service
# (gateway :8100, agent :8103) is unreachable.
#
# Usage: ./scripts/serve-demos.sh [--port 5173] [--check-only] [--background]
#
#   --port N      Serve on port N (default: $DEMOS_PORT or 5173).
#   --check-only  Don't start anything; report what is up and exit non-zero
#                 when the demo server is down.
#   --background  Detach with nohup instead of running in the foreground.
#
# Environment:
#   DEMOS_PORT    Default port when --port is not given.
#   GATEWAY_URL   Gateway base URL probed for the status table
#                 (default http://127.0.0.1:8100).
#   AGENT_URL     Agent base URL probed for the status table
#                 (default http://127.0.0.1:8103).
set -u

PORT="${DEMOS_PORT:-5173}"
CHECK_ONLY=0
BACKGROUND=0

usage() {
    sed -n '2,20p' "$0" | sed 's/^# \?//'
}

while [ $# -gt 0 ]; do
    case "$1" in
        --port)
            PORT="${2:?--port needs a value}"; shift 2 ;;
        --check-only)
            CHECK_ONLY=1; shift ;;
        --background)
            BACKGROUND=1; shift ;;
        -h|--help)
            usage; exit 0 ;;
        *)
            echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
    esac
done

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
EXAMPLES_DIR="$REPO_ROOT/examples/browser"
BASE_URL="http://127.0.0.1:$PORT"
GATEWAY_URL="${GATEWAY_URL:-http://127.0.0.1:8100}"
AGENT_URL="${AGENT_URL:-http://127.0.0.1:8103}"

http_ok() {
    # $1 = url; true when something answers HTTP (any status).
    curl -sS -m 5 -o /dev/null "$1" 2>/dev/null
}

health() {
    # $1 = base url, $2 = label; prints a status row, returns 0 when healthy.
    # A port can be open without the service behind it, so the body must
    # look like a /health response (a JSON object with a "status" key).
    if out=$(curl -sS -m 5 "$1/health" 2>/dev/null) && printf '%s' "$out" | grep -q '"status"'; then
        printf '  %-8s %s  %s\n' "up" "$2" "$1"
        return 0
    fi
    printf '  %-8s %s  %s\n' "DOWN" "$2" "$1"
    return 1
}

print_table() {
    echo "VoxStack demo UIs:"
    echo "  STT demo:         $BASE_URL/"
    echo "  TTS demo:         $BASE_URL/tts.html"
    echo "  Voice agent demo: $BASE_URL/agent.html (full pipeline: mic -> STT -> LLM -> TTS)"
    echo "Backend services:"
    local failed=0
    health "$GATEWAY_URL" "gateway" || failed=1
    health "$AGENT_URL" "agent" || failed=1
    if [ "$failed" -ne 0 ]; then
        echo "Start missing backends with:"
        echo "  docker compose -f deploy/compose.yaml up -d api agent"
        echo "(the agent also needs OPENAI_API_KEY in .env)"
    fi
    return "$failed"
}

if [ "$CHECK_ONLY" -eq 1 ]; then
    if http_ok "$BASE_URL/"; then
        print_table
    else
        echo "Demo server is not running at $BASE_URL."
        echo "Start it with: ./scripts/serve-demos.sh"
        exit 1
    fi
    exit 0
fi

if http_ok "$BASE_URL/"; then
    echo "Demo server already serving at $BASE_URL (stop that first to use another port)."
    print_table
    exit 0
fi

if [ ! -x "$(command -v python3)" ]; then
    echo "python3 is required to serve examples/browser." >&2
    exit 2
fi

echo "Serving $EXAMPLES_DIR at $BASE_URL (Ctrl-C to stop) ..."
print_table || true
if [ "$BACKGROUND" -eq 1 ]; then
    # shellcheck disable=SC2086
    nohup python3 -m http.server "$PORT" -d "$EXAMPLES_DIR" \
        >/tmp/opencode/voxstack-demos.log 2>&1 &
    echo "Detached (PID $!). Logs: /tmp/opencode/voxstack-demos.log"
    exit 0
fi
exec python3 -m http.server "$PORT" -d "$EXAMPLES_DIR"

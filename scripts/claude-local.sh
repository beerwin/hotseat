#!/usr/bin/env bash
# Launch Claude Code against Hotseat (local models), starting Hotseat if needed (Linux, macOS).
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
HOTSEAT_PORT="${HOTSEAT_PORT:-8642}"
HOTSEAT_URL="http://127.0.0.1:${HOTSEAT_PORT}"

if ! curl -s -o /dev/null "${HOTSEAT_URL}/health"; then
    LOG="${ROOT}/logs/hotseat-serve.log"
    mkdir -p "${ROOT}/logs"
    echo "Starting Hotseat (log: ${LOG})..."
    nohup uv run --project "${ROOT}" hotseat serve --port "${HOTSEAT_PORT}" >>"${LOG}" 2>&1 &
    for _ in $(seq 1 120); do
        sleep 1
        if curl -s -o /dev/null "${HOTSEAT_URL}/health"; then
            break
        fi
    done
    if ! curl -s -o /dev/null "${HOTSEAT_URL}/health"; then
        echo "Hotseat did not start; see ${LOG}." >&2
        exit 1
    fi
fi

export ANTHROPIC_BASE_URL="${HOTSEAT_URL}"
export ANTHROPIC_AUTH_TOKEN="local-hotseat"
# Background calls use the haiku model name, which Hotseat sends to its router model.
export ANTHROPIC_DEFAULT_HAIKU_MODEL="claude-haiku-local"
# "auto" is not a model Claude Code knows; tell it the window so it compacts in time (see claude-local.cmd).
export CLAUDE_CODE_MAX_CONTEXT_TOKENS="${CLAUDE_CODE_MAX_CONTEXT_TOKENS:-65536}"
export CLAUDE_CODE_MAX_OUTPUT_TOKENS="${CLAUDE_CODE_MAX_OUTPUT_TOKENS:-8192}"
# A local model can need minutes to read a long prompt; Hotseat pings the stream meanwhile.
export API_TIMEOUT_MS="${API_TIMEOUT_MS:-3600000}"
export CLAUDE_STREAM_IDLE_TIMEOUT_MS="${CLAUDE_STREAM_IDLE_TIMEOUT_MS:-1800000}"
exec claude --model auto "$@"

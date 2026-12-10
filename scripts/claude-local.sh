#!/usr/bin/env bash
# Launch Claude Code against the local model harness, starting the harness if needed (Linux, macOS).
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
HARNESS_PORT="${HARNESS_PORT:-8642}"
HARNESS_URL="http://127.0.0.1:${HARNESS_PORT}"

if ! curl -s -o /dev/null "${HARNESS_URL}/health"; then
    LOG="${ROOT}/logs/harness-serve.log"
    mkdir -p "${ROOT}/logs"
    echo "Starting the harness (log: ${LOG})..."
    nohup uv run --project "${ROOT}" harness serve --port "${HARNESS_PORT}" >>"${LOG}" 2>&1 &
    for _ in $(seq 1 120); do
        sleep 1
        if curl -s -o /dev/null "${HARNESS_URL}/health"; then
            break
        fi
    done
    if ! curl -s -o /dev/null "${HARNESS_URL}/health"; then
        echo "The harness did not start; see ${LOG}." >&2
        exit 1
    fi
fi

export ANTHROPIC_BASE_URL="${HARNESS_URL}"
export ANTHROPIC_AUTH_TOKEN="local-harness"
# Background calls use the haiku model name, which the harness sends to its router model.
export ANTHROPIC_DEFAULT_HAIKU_MODEL="claude-haiku-local"
# "auto" is not a model Claude Code knows; tell it the window so it compacts in time (see claude-local.cmd).
export CLAUDE_CODE_MAX_CONTEXT_TOKENS="${CLAUDE_CODE_MAX_CONTEXT_TOKENS:-65536}"
export CLAUDE_CODE_MAX_OUTPUT_TOKENS="${CLAUDE_CODE_MAX_OUTPUT_TOKENS:-8192}"
# A local model can need minutes to read a long prompt; the harness pings the stream meanwhile.
export API_TIMEOUT_MS="${API_TIMEOUT_MS:-3600000}"
export CLAUDE_STREAM_IDLE_TIMEOUT_MS="${CLAUDE_STREAM_IDLE_TIMEOUT_MS:-1800000}"
exec claude --model auto "$@"

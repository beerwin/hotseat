@echo off
rem Launch Claude Code against Hotseat (local models), starting Hotseat if needed.
setlocal
set "ROOT=%~dp0.."
if "%HOTSEAT_PORT%"=="" set "HOTSEAT_PORT=8642"
set "HOTSEAT_URL=http://127.0.0.1:%HOTSEAT_PORT%"

curl -s -o nul "%HOTSEAT_URL%/health" || (
    echo Starting Hotseat in a new window...
    start "hotseat" cmd /k uv run --project "%ROOT%" hotseat serve --port %HOTSEAT_PORT%
    for /l %%i in (1,1,120) do (
        timeout /t 1 /nobreak >nul
        curl -s -o nul "%HOTSEAT_URL%/health" && goto ready
    )
    echo Hotseat did not start; check its window.
    exit /b 1
)
:ready

set "ANTHROPIC_BASE_URL=%HOTSEAT_URL%"
set "ANTHROPIC_AUTH_TOKEN=local-hotseat"
rem Background calls use the haiku model name, which Hotseat sends to its router model.
set "ANTHROPIC_DEFAULT_HAIKU_MODEL=claude-haiku-local"
rem "auto" is not a model Claude Code knows; tell it the window so it compacts in time.
rem 65536 = the context of the MoE models that serve Claude Code (config\models.yaml). Its system
rem prompt alone is ~18k tokens, so a 32k window makes it compact after almost every turn.
if "%CLAUDE_CODE_MAX_CONTEXT_TOKENS%"=="" set "CLAUDE_CODE_MAX_CONTEXT_TOKENS=65536"
rem Claude Code reserves room for its max output (32k by default) when deciding to compact.
rem At ~10 tokens/s, 8k tokens is already a 15-minute answer.
if "%CLAUDE_CODE_MAX_OUTPUT_TOKENS%"=="" set "CLAUDE_CODE_MAX_OUTPUT_TOKENS=8192"
rem A local model can need several minutes to read a long prompt before its first token. Hotseat
rem pings the stream meanwhile; also allow long waits (30 min is the most the idle limit allows).
if "%API_TIMEOUT_MS%"=="" set "API_TIMEOUT_MS=3600000"
if "%CLAUDE_STREAM_IDLE_TIMEOUT_MS%"=="" set "CLAUDE_STREAM_IDLE_TIMEOUT_MS=1800000"
claude --model auto %*

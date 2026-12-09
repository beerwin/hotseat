@echo off
rem Launch Claude Code against the local model harness, starting the harness if needed.
setlocal
set "ROOT=%~dp0.."
if "%HARNESS_PORT%"=="" set "HARNESS_PORT=8642"
set "HARNESS_URL=http://127.0.0.1:%HARNESS_PORT%"

curl -s -o nul "%HARNESS_URL%/health" || (
    echo Starting the harness in a new window...
    start "local-model-harness" cmd /k uv run --project "%ROOT%" harness serve --port %HARNESS_PORT%
    for /l %%i in (1,1,120) do (
        timeout /t 1 /nobreak >nul
        curl -s -o nul "%HARNESS_URL%/health" && goto ready
    )
    echo The harness did not start; check its window.
    exit /b 1
)
:ready

set "ANTHROPIC_BASE_URL=%HARNESS_URL%"
set "ANTHROPIC_AUTH_TOKEN=local-harness"
rem Background calls use the haiku model name, which the harness sends to its router model.
set "ANTHROPIC_DEFAULT_HAIKU_MODEL=claude-haiku-local"
rem "auto" is not a model Claude Code knows; tell it the window so it compacts in time.
rem 32768 = the smallest context among the main models in config\models.yaml.
if "%CLAUDE_CODE_MAX_CONTEXT_TOKENS%"=="" set "CLAUDE_CODE_MAX_CONTEXT_TOKENS=32768"
claude --model auto %*

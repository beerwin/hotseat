# hotseat

A Python proxy (FastAPI) that routes OpenAI/Anthropic requests to local llama.cpp models, starting and
swapping `llama-server` processes as needed. See README.md for behaviour and configuration.

## Layout
- `src/hotseat/config.py`: `HotseatConfig` (hotseat.yaml); relative paths resolve against the config dir.
- `src/hotseat/registry.py`: `ModelSpec` / `Registry` (models.yaml); capabilities and scores.
- `src/hotseat/downloader.py`: GGUF paths and Hugging Face downloads.
- `src/hotseat/backend/`: one `LlamaServer` process per model; `procutil` ties children to Hotseat.
- `src/hotseat/manager.py`: `ModelManager`; pinned router slot plus one main slot, leases, swap and idle unload; vision files loaded on demand.
- `src/hotseat/backend/kvcache.py`: saves/restores slots' KV caches around unloads (llama-server slot API).
- `src/hotseat/router/`: `features` (parse requests), `rules`, `classifier` (router model), `policy`, `session`; `Router.decide` combines them.
- `src/hotseat/api/app.py`: endpoints; streaming pass-through with keepalives (`keepalive_stream`).
- `scripts/bench.py`: speed/tool/vision check of models through a running Hotseat.
- `src/hotseat/cli.py`: `hotseat serve | models | pull | route | status | gui`.
- `src/hotseat/client/`: desktop client. `workspace.py` (file tools confined to a folder; prepare a `Change`, then `apply`), `agent.py` (GUI-free chat/tool loop, events), `gui.py` (PySide6 window; agent runs on a thread, `Bridge` signals carry events and approvals back); auto-starts/connects Hotseat), `settings.py` (comment-preserving hotseat.yaml/models.yaml edits via ruamel; keep config comments out of flow lists), `options.py` (Options dialog, incl. the Client tab), `transcript.py` (entries with status/timing, HTML rendering, animated busy dot), `history.py` (saved chats). `viewers.py` (right pane: FileView with Pygments highlighting, Markdown/HTML Code/Preview/Split, ImageView; HTML via QtWebEngine with JS off and network blocked), `widgets.py` (Hint labels, two-line list delegate, monospace font). `theme.py` (light/dark palettes, the app stylesheet, code colour themes; `theme.apply(mode)`). `icons.py` (Lucide line icons from inline SVG, coloured per theme). `attachments.py` (files/images for a message: fenced text or OpenAI image parts; Qt imported lazily so the agent stays GUI-free). `mcp_client.py` (MCP servers: mcp.json in mcpServers format, a background asyncio loop with one session per server, tools exposed as mcp__<server>__<tool>; mcp SDK 2.x API: MCPServer, streamable_http_client). `commands.py` (run_command: shell argv, streaming output with OEM code-page fallback, tree kill on timeout/cancel, approval rules). `guard.py` (safety check: check() for commands, check_write() for file changes, check_mcp() for MCP arguments, each -> Verdict(block, ask); gui.must_review() decides what the auto-apply toggle may skip; quote-aware splitting, nested shells, encoded/obfuscated PowerShell; COMMON_PREFIXES; tests/test_guard.py holds the blocked/ask/fine corpus, extend it with every rule). `skills.py` (Agent Skills: SKILL.md discovery from the user dir and <workspace>/.claude/skills, use_skill/read_skill_file, /skill-name expansion). `agent.py` also does compaction (prune, then summarise; auto at a threshold, on overflow, or manual).

## Running
- `config/` is untracked: it is the user's live config (their running Hotseat reads it). Never commit it or edit it for tests; tests use `examples/m4000-workstation/` or a copy. New defaults go in `src/hotseat/defaults/`, and changes to the author's setup that should be public go in the example too.
- Hotseat runs on **Windows** (Vulkan builds are the main GPU path for the Quadro M4000) and in **WSL** (llama.cpp's official CUDA 12.8 build; CUDA 13 dropped Maxwell).
- From WSL, run through Windows uv in the project folder:
  `cd /mnt/e/SoftwareProjects/llm/local-model-harness && timeout 300 cmd.exe /c "uv run pytest -q"`
- Tests use `tests/fake_llama_server.py` (same flags as llama-server, plus `--fake-fail` / `--fake-startup-delay` / `--fake-crash-on-request`; request fields `fake_delay` / `fake_status`), so no GPU is needed.
- Always bound test runs with `timeout`.
- Tune model args with `llama-bench.exe` (in the winget llama.cpp folder) before editing models.yaml; it is much faster than going through Hotseat.
- GUI tests run Qt offscreen (`QT_QPA_PLATFORM=offscreen`, `QT_QPA_FONTDIR` = Windows fonts). Set `HOTSEAT_GUI_SHOTS=<dir>` to keep screenshots, then view the PNGs.
- GUI tests must pass `chat_store=ChatStore(tmp_path / ...)`, or they write chats into the real %APPDATA%.
- QtWebEngine ships as its own wheel (`pyside6-webengine`), not in PySide6-Addons. Offscreen `grab()` of a WebEngine view is blank: take visual checks on the real platform (window moved off-screen). Draw text only after the QApplication exists, or Qt aborts (0xC0000409).
- Screenshots of menus/popups: Windows moves shown popups onto the visible screen (they flash for the user); render menus with `menu.grab()` without showing them and composite.
- Tests for MCP use `tests/fake_mcp_server.py` (stdio). Running third-party MCP servers (uvx/npx packages) in automated checks needs the user's OK.

Cross-platform: Windows, Linux, macOS. Per-system settings in hotseat.yaml ({windows, macos, linux, default}; config.for_platform, Settings edits PLATFORM's value only). Client data in history.app_dir(). Commands: commands.SHELLS/default_shell/command_env. guard.py rules are OS-agnostic text patterns (Windows and POSIX both checked everywhere), so tests/test_guard.py runs on any OS. Linux test run from WSL: UV_PROJECT_ENVIRONMENT=~/.venvs/lmh ~/.local/share/uv-standalone/uv sync --frozen, then QT_QPA_PLATFORM=offscreen ~/.venvs/lmh/bin/python -m pytest -q -p no:cacheprovider.

# Hotseat

A local proxy that looks at each request, decides which local model the task needs, loads that model in
[llama.cpp](https://github.com/ggml-org/llama.cpp)'s `llama-server`, and forwards the request to it.
It speaks the OpenAI (`/v1/chat/completions`) and Anthropic (`/v1/messages`) APIs, so Claude Code and any
OpenAI-compatible tool can point at it.

```
client ──► Hotseat :8642 ──► router ──► model manager ──► llama-server (one per loaded model)
                               │  rules → small router model → registry policy
```

It also comes with a desktop client (chat with the models about the files in one folder, with file and
command tools, MCP servers and skills), system prompts per model, and image generation through
[stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp). It is written for one machine
with a small GPU and plenty of system RAM. It picks the model for each task, and you can still pick one
by name.

## Quick start

You need [uv](https://docs.astral.sh/uv/), git, and llama.cpp's `llama-server`. Any GPU llama.cpp
supports works (Vulkan, CUDA, Metal), and so does a CPU on its own. The shipped model list targets an 8 GB GPU with
32 GB or more of system RAM; see [Model sizes](#model-sizes) for smaller machines.

```sh
# 1. Tools (pick your system's line)
winget install ggml.llamacpp                     # Windows
winget install astral-sh.uv
brew install llama.cpp uv                        # macOS, or Linux with Homebrew

# 2. Hotseat
git clone https://github.com/beerwin/hotseat
cd hotseat
uv sync --all-extras          # --all-extras adds the desktop client (Qt); leave it out for the proxy only

# 3. First run: writes your own config/ (hotseat.yaml, models.yaml) and lists the models
uv run hotseat models
uv run hotseat runners list   # shows the llama-server it found

# 4. Models: the router (1.2 GB, needed) and one main model (any other: see "Adding models")
uv run hotseat pull router qwen3.5-9b

# 5. Run it
uv run hotseat serve          # the proxy on http://127.0.0.1:8642
uv run hotseat gui            # the desktop client, in another terminal (it starts the proxy if needed)
```

Then point a client at it: `scripts/claude-local.sh` (or `scripts\claude-local.cmd` on Windows) starts
Claude Code on it, and any OpenAI-compatible tool can use `http://127.0.0.1:8642/v1` with the model
`auto`. Without llama.cpp from a package manager, `uv run hotseat runners install llama.cpp` downloads
an official release build into `runners/` instead; see [Installing runners](#installing-runners).

> [!WARNING]
> Hotseat downloads and runs what you tell it to: model files from Hugging Face and llama-server
> programs (runners) from GitHub, or built from their source. **Choosing and vetting them is your own
> responsibility**, as are their licenses. See [Adding models](#adding-models) and
> [Installing runners](#installing-runners).

**Your settings are yours.** `config/` is not tracked by git: the first run writes it from
`src/hotseat/defaults/`, and every change from the Options window or the `hotseat` commands goes
there. Model files, runners, caches and logs go to folders beside it (`models/`, `runners/`, `cache/`,
`logs/`), also untracked. [`examples/m4000-workstation/`](examples/m4000-workstation/) is the author's
own setup (Windows and WSL on a Quadro M4000): copy its `images.yaml` into `config/` to get the image
models, or any of its files to start from it.

### Model sizes

The default `models.yaml` (all GGUF files from Hugging Face; `hotseat models` shows them):

| model | download | needs | for |
|---|---|---|---|
| `router` (Qwen3.5 2B) | 1.2 GB | CPU, ~2 GB RAM | classifying tasks, background calls; always loaded |
| `qwen3.5-9b` | 6.1 GB | ~7 GB VRAM | general, images; the one to start with |
| `gemma-4-e4b` | 5.0 GB | ~4 GB VRAM | small model that hears and sees |
| `qwen3-coder-30b-a3b` | 17.3 GB | ~5 GB VRAM + ~20 GB RAM | code (MoE: experts in system RAM) |
| `qwen3.5-35b-a3b` | 21.3 GB | ~5.5 GB VRAM + ~24 GB RAM | best reasoning, images |
| `qwen3-omni-30b-a3b` | 18.6 GB | ~5 GB VRAM + ~20 GB RAM | audio and video |

Set `vram_budget_mb` in `config/hotseat.yaml` a little below your GPU's memory: models that need more
are never picked. On a smaller GPU, lower a model's `-ngl` (layers on the GPU) in `models.yaml`; on a
bigger one, lower the MoE models' `--n-cpu-moe` (expert layers kept in system RAM) or drop it. Options ›
Models edits all of it, and `scripts/bench.py` measures a model through the running Hotseat.

## Adding models

> [!WARNING]
> **Choosing and vetting model files is your own responsibility.** Hotseat downloads whatever repository
> and file you name and does not check who published it or what is in it. Model files are data, but
> they are read by native code (llama.cpp, stable-diffusion.cpp), and a crafted file can exploit a bug
> in a reader; a model can also be fine-tuned to give wrong or harmful answers, or to misuse the tools
> it is given. Prefer the model's original publisher or well-known quantizers, check the model card, and
> prefer `.gguf` and `.safetensors` to `.ckpt` (a Python pickle format, which can carry code for tools
> that load it with Python). Each model has its own license (on its Hugging Face page), and some limit
> commercial use.

### From the list

`uv run hotseat models` lists the models in `config/models.yaml` and whether each is downloaded.
`uv run hotseat pull <id> [<id>…]` downloads them (`--all` for every one) into
`models/<owner>__<repo>/`, or use Options › Models › Download in the client. Routing only picks
downloaded models, so a model you haven't pulled is never chosen (unless `auto_download: true`).

### Any GGUF model

Hotseat runs anything llama.cpp runs, as a GGUF file. To add one:

1. **Find it on Hugging Face.** Search for the model name plus "GGUF" (unsloth, bartowski and
   ggml-org publish most of them). A repository holds the same model at several quantizations: `Q4_K_M`
   is a good default, `Q5_K_M` / `Q6_K` are closer to the original and bigger, and below `Q4` quality
   drops quickly. The file size is roughly the memory the weights take.
2. **Add it to `config/models.yaml`** under `models:`, or with Options › Models › Add (Hugging Face
   repository and file, the rest of the fields below):

   ```yaml
     - id: llama-3.1-8b                   # the name you pick it by
       description: Llama 3.1 8B Instruct, general and tools.
       repo: bartowski/Meta-Llama-3.1-8B-Instruct-GGUF
       file: Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf      # 4.9 GB
       # mmproj: mmproj-F16.gguf           # the vision (or audio) file, if the repository has one
       ctx: 16384                          # context window to load it with
       vram_mb: 6500                       # GPU memory it needs, checked against vram_budget_mb
       capabilities: {chat: 6, tools: 6, reasoning: 4, code: 4}
       args: [-ngl, 99]                    # extra llama-server flags
   ```

3. **Download and check it:** `uv run hotseat pull llama-3.1-8b`, then `uv run hotseat models`.
   `uv run hotseat route "write a sorting function"` shows which model a task would go to.
4. **Restart `hotseat serve`** (in the client: Restart Hotseat), which reads `models.yaml` at start.

What the fields do:

- **`capabilities`** (0-10 each: `chat`, `code`, `reasoning`, `vision`, `audio`, `tools`) decide
  routing. A task needing `code` goes to the downloaded model with the highest `code` score that fits.
  `tools`, `vision` and `audio` are also requirements: a model without a `tools` score never gets a
  request that has tool definitions (Claude Code always sends them), and `vision` / `audio` need the
  `mmproj` file. Give a new model scores below the existing ones if you want it only by name.
- **By name.** Any model can be asked for directly with `"model": "<id>"` (or picked in the client's
  model box), whatever its scores.
- **`vram_mb` and `args`.** A model fully on the GPU (`-ngl 99`) needs about its file size plus 1-2 GB
  for the context. If it doesn't fit, lower `-ngl` (fewer layers on the GPU) or, for an MoE model ("A3B"
  and the like), keep the experts in system RAM with `--n-cpu-moe 99 --no-op-offload`, as the shipped
  30B models do; then `vram_mb` is only a few GB. `-ngl 0` runs it on the CPU (`vram_mb: 0`).
- **Split files** (`…-00001-of-00003.gguf`): name the first part in `file`; `pull` gets all parts.
- **`runner`** picks a llama-server build when you have several (see [Runners](#runners-llama-server-builds));
  a model new enough to need a newer llama.cpp than winget's or Homebrew's can name one installed with
  `hotseat runners install llama.cpp`.

**A file you already have** (downloaded by hand, or by LM Studio): use `path:` instead of `repo`/`file`,
absolute or relative to `config/`, and `mmproj_path:` for its vision file. `pull` only checks it is there.

**Gated models** (Llama, some Gemma and Mistral releases): accept the license on the model's Hugging Face
page, create an access token there, and run `uv run hf auth login` once; `pull` then uses it.

**Replacing the router:** the model with `role: router` classifies tasks and answers background calls.
There is one; it should be small and fast on the CPU (the shipped one is Qwen3.5 2B, `-ngl 0`).

### A new image model

Image models are listed in `config/images.yaml` and run with stable-diffusion.cpp's `sd-cli`; see
[Image models](#image-models). stable-diffusion.cpp runs models that come as one checkpoint file
(Stable Diffusion 1.x, 2.x, SDXL and their fine-tunes, as `.safetensors`, `.ckpt` or `.gguf`). Download
the file (`uv run hf download <owner>/<repo> <file> --local-dir models/<owner>__<repo>`, or from wherever it
is published; [vetting it is up to you](#adding-models)) and add it in Options › Image generators › Add,
or in `images.yaml`:

```yaml
models:
  my-sdxl-finetune:
    description: An SDXL fine-tune.
    model: ../models/someone__my-sdxl-finetune/model.safetensors   # relative to config/
    vae: ../models/madebyollin__sdxl-vae-fp16-fix/sdxl_vae.safetensors   # optional
    runner: [stable-diffusion.cpp-b1248-vulkan, stable-diffusion.cpp-b1248-cpu]
    width: 1024
    height: 1024
    steps: 20
    cfg_scale: 6.0
    sampler: dpm++2m
```

The model page usually gives its size, steps, guidance and sampler. `images.yaml` is read for every
picture, so no restart is needed; `uv run hotseat images` says whether its files are present.

## Installing runners

A runner is one llama-server program: Hotseat starts it for each model. It needs at least one: a
llama.cpp from a package manager on PATH (`winget install ggml.llamacpp`, `brew install llama.cpp`), or
one installed into `runners/` with `hotseat runners install` (or Options › Runners › Download or build…).
Image models use stable-diffusion.cpp's `sd-cli` instead, installed by hand (see [Image models](#image-models)).

> [!WARNING]
> **Choosing and vetting runners is your own responsibility.** A runner is a program that runs with
> your user's rights. Hotseat only takes builds from each project's official GitHub repository and
> checks the SHA-256 GitHub publishes for each file, which shows the download arrived intact, not that
> the program is safe. Building from source runs the project's own build scripts and compiler on your
> machine, and a `--patch` you add changes the code that runs. A program you pick yourself (Options ›
> Runners › Choose program…) is run as it is, with no check at all. Hotseat's authors don't review or
> vouch for any of them.

### Download an official build

llama.cpp publishes builds for Windows, Linux and macOS with every release. Without `--build`, the
command lists the builds of the latest release for this system:

```sh
uv run hotseat runners install llama.cpp
#   llama.cpp: official release b13412 of ggml-org/llama.cpp
#   download b13412, one of:
#     win-cpu-x64  win-cuda-12.4-x64  win-cuda-13.5-x64  win-vulkan-x64  ...
uv run hotseat runners install llama.cpp --build win-vulkan-x64
uv run hotseat runners install llama.cpp --tag b13171 --build win-cuda-12.4-x64   # an older release
```

| build | for |
|---|---|
| `vulkan` | any recent GPU (NVIDIA, AMD, Intel); the safe first choice |
| `cuda-12.x` | NVIDIA; the one for older cards (CUDA 13 dropped Maxwell, Pascal and Volta) |
| `cuda-13.x` | NVIDIA, Turing (RTX 20) and newer |
| `rocm`, `sycl`, `openvino` | AMD (ROCm), Intel (SYCL, OpenVINO) |
| `cpu` (Windows), `x64` (Linux) | no GPU |
| `macos-arm64` | Apple silicon, with Metal |

The build is unpacked into `runners/<name>` (default name `<project>-<build number>-<backend>`, e.g.
`llama.cpp-b13412-vulkan`; `--name` sets another), with the CUDA runtime it needs, and added to
`config/hotseat.yaml`. [llamafile](https://github.com/mozilla-ai/llamafile) works the same way
(`hotseat runners install llamafile`, builds `full` or `thin`).

### Build from source

A project that publishes no builds for this system is built from its official source instead:
[ik_llama.cpp](https://github.com/ikawrakow/ik_llama.cpp) (faster CPU and hybrid MoE kernels) on every
system. The source is downloaded as an archive (no git needed) into `build/src`, compiled for this CPU,
and installed into `runners/<name>` with a `build-info.json` recording the commit, build type and patches.

```sh
uv run hotseat runners install ik_llama.cpp                      # the commit it would build, and the builds
uv run hotseat runners install ik_llama.cpp --build cpu
uv run hotseat runners install ik_llama.cpp --build cpu --tag <commit or branch> --patch my.patch
```

What the build needs:

- **Windows:** nothing installed. The first build downloads portable GCC (WinLibs), CMake and Ninja into
  `build/tools` (about 330 MB, 1.5 GB unpacked; no administrator rights). Only `cpu` builds.
- **Linux:** a C/C++ compiler (`sudo apt install build-essential`, or your distribution's). The
  system's CMake is used if it has one; otherwise portable CMake and Ninja are downloaded into
  `build/tools` (about 60 MB, no root needed). `cuda` builds are offered
  when `nvcc` (the CUDA toolkit) is on PATH, `vulkan` when `glslc` (the Vulkan SDK) is.
- **macOS:** Xcode's command line tools (`xcode-select --install`) and CMake (`brew install cmake`);
  CPU builds include Metal.

A build takes a few minutes (much longer on a slow disk, such as WSL reading a Windows drive), runs at
low priority and can be cancelled; the compiler's output goes to `build/logs/<name>-<system>.log`.
`patches/` holds the patches the author uses, with notes on what each does.

To build again later: `uv run hotseat runners rebuild <runner>` (the same commit, in place) or
`--latest` (the newest source, as a new runner; the models using the old one move to it).

A llama-server you built yourself, or got elsewhere: Options › Runners › Add, then Choose program…, or
add it to `config/hotseat.yaml` by hand:

```yaml
runners:
  my-llama.cpp-cuda:
    path: /home/me/llama.cpp/build/bin/llama-server     # or {windows: ..., linux: ...}
```

### Use a runner

- **For every model:** `default_runner: <name>` in `config/hotseat.yaml` (Options: Default runner).
  Models that name no runner start on it, else on `llama_server` (the one on PATH).
- **For one model:** `runner: <name>` in its `models.yaml` entry, or a list tried in order
  (`runner: [ik_llama.cpp-b5461-cpu, llama.cpp-b13412-vulkan]`: the next one when a runner is missing on
  this system or the model fails to start on it).
- **Check them:** `uv run hotseat runners list` shows each runner's version and backend and which models
  use it; `uv run hotseat runners check` shows the flags a runner doesn't know (Hotseat leaves those
  out); `uv run hotseat runners bench <model> -r <runner> -r <other>` compares speeds.
- Restart `hotseat serve` to use a new runner. More in [Runners](#runners-llama-server-builds).

## How a model is chosen

1. **By name.** `model` is a registry id (`qwen3.5-9b`), or `auto:<capability>` (`auto:code`, `auto:reasoning`, ...).
2. **Background calls.** Model names containing `haiku` (Claude Code's small title and summary calls) go to the
   router model, so they never cause a swap.
3. **Same conversation.** A conversation (same system prompt and first user message) stays on the model it
   started on, unless a new request needs something that model lacks (an image, audio, more context).
4. **Rules.** Audio means `audio`; an image (or video frames) means `vision`. Code fences, tracebacks, file names or programming vocabulary mean `code`.
5. **Router model.** Otherwise a small model on the CPU classifies the task as `code`, `reasoning` or `chat`.
6. **Policy.** The highest-scoring registry model for that capability wins. It must also support every
   *required* capability (`tools` when the request has tool definitions, `vision` when it has images, `audio`
   when it has sound), fit the
   prompt in its context, fit the VRAM budget, and be downloaded. If the loaded model scores within `swap_hysteresis` points
   of the best, it stays loaded instead of being swapped.

Each response carries `X-Hotseat-Model` and `X-Hotseat-Route` (for example `rule:code`) headers, and the
server log prints every decision.

## Model slots

- **Router slot:** the small router model runs CPU-only (`-ngl 0`) and stays loaded.
- **Main slot:** one GPU model at a time. A request for a different model waits until requests on the
  current one finish, and new requests for the current model queue behind it, so it can't starve.
  Then the old process is stopped and the new one started. Otherwise the main model stays loaded: with
  `idle_ttl_s: 0` (the default) it is never unloaded for being idle, since reloading it means re-reading
  a long conversation. The one other reload is a chat's first image on a model loaded without its vision
  file (`load_vision_on_demand`).

**KV cache across unloads.** Before a model is swapped out, unloaded for being idle, or stopped with the
Hotseat, its KV cache (what it has already read) is saved to `kv_cache_dir`, and restored when the model
loads again, so a conversation continues without re-reading its whole prompt. A cache saved under
different settings (model file, context, flags) is discarded. Measured: a 2k-token cache saves and restores
in 0.4 s (about 50 KB per token for the coder's q8_0 cache). Two limits of llama-server:
- It can't save a cache while a vision file is loaded, so by default (`load_vision_on_demand`) vision files
  load only for requests with images; the model then reloads once with vision (about 15 s).
- For Qwen3.5 models (hybrid attention/recurrent layers) a restored cache is saved and restored, but
  llama-server can't reuse it for the next turn: their in-memory checkpoints aren't part of the save.
  Within one load they continue quickly; across a swap they re-read the prompt. The coder (plain
  attention) reuses its restored cache fully.

llama-server processes are bound to Hotseat (a Windows job object, or `PR_SET_PDEATHSIG` on Linux),
so they die with it and don't keep holding VRAM. macOS has no such mechanism: Hotseat stops them when
it exits normally, but a Hotseat killed with `kill -9` leaves them running. Their output goes to `logs/<model-id>.log`.

## Setup

Windows, Linux and macOS. Hotseat needs llama.cpp's `llama-server` and [uv](https://docs.astral.sh/uv/).
A bare `llama_server: llama-server` is looked up on PATH, then where installers put it (winget's package
folder; Homebrew in `/opt/homebrew/bin`, `/usr/local/bin` or `/home/linuxbrew/.linuxbrew/bin`;
`~/.local/bin`; `~/llama.cpp/build/bin`).

**Windows:**

```bat
winget install ggml.llamacpp
winget install astral-sh.uv
git clone https://github.com/beerwin/hotseat
cd hotseat
uv sync --all-extras
uv run hotseat models              :: what's registered and downloaded
uv run hotseat pull --all          :: ~70 GB; or pick: hotseat pull router qwen3.5-9b
uv run hotseat serve
```

winget's llama.cpp is the Vulkan build, which runs on any recent GPU. For an NVIDIA card,
`uv run hotseat runners install llama.cpp` lists the official CUDA builds too.

**macOS** (Apple silicon uses Metal; the GPU shares system memory, so `vram_budget_mb` is how much of
it the models may take):

```sh
brew install llama.cpp uv
git clone https://github.com/beerwin/hotseat
cd hotseat
uv sync --all-extras
uv run hotseat pull router qwen3.5-9b
uv run hotseat serve
```

**Linux:** `brew install llama.cpp`, your distribution's package, or a build from
[llama.cpp](https://github.com/ggml-org/llama.cpp) (`cmake -B build -DGGML_VULKAN=ON` or `-DGGML_CUDA=ON`,
then `cmake --build build -j`; Hotseat finds `~/llama.cpp/build/bin/llama-server`). Install uv with
your package manager or from its website, then `uv sync --all-extras` and the same commands as above. The client needs
Qt's usual system libraries (on Ubuntu: `libegl1 libxkbcommon0 libfontconfig1 libdbus-1-3 libnss3
libxcb-cursor0`).

**WSL** (Windows Subsystem for Linux) is Linux: install uv inside it, `uv sync --all-extras` from the
same checkout (`/mnt/<drive>/...`), and get runners with `hotseat runners install` (Linux builds of
llama.cpp, ik_llama.cpp built from source). One `config/hotseat.yaml` can serve both sides: per-system
values give WSL its own `runners_dir` (for example `runners-linux`, with the same runner names as
Windows') and `kv_cache_dir`, and a model whose runners are all Windows-only starts on the
`default_runner` instead; models, build sources and tools (named per system) are shared
([the example](examples/m4000-workstation/hotseat.yaml) does this). The client opens through WSLg. The GPU
is reached through CUDA only (WSL has no GPU Vulkan or OpenGL). WSL reads a checkout on a Windows drive
slowly (loading a 17 GB model took about 4 minutes the first time, and compiling a runner is several
times slower than on WSL's own disk), and it gets only the processors `.wslconfig` gives it.

Routing only picks models that are already downloaded, so pull the ones you want. With
`auto_download: true`, a request that needs a missing model downloads it first instead, which can take many
minutes for the large ones. Files go to `models_dir` (`models/` in the workspace).

**The workspace.** Everything Hotseat keeps is in folders beside `config/`, created when missing (a
fresh checkout makes them on its first start). The settings are found in this order: `$HOTSEAT_CONFIG`,
`config/hotseat.yaml` in the current folder, the source checkout's `config/hotseat.yaml`. With none of
them (an installed Hotseat started in an empty folder), the current folder becomes a new workspace: a
starting `config/hotseat.yaml` and `config/models.yaml` (no runners, a general model list; nothing
downloaded) and the folders below. A missing `models.yaml` is written the same way. Then
`hotseat runners install llama.cpp` (or an installed llama.cpp on PATH) and `hotseat pull router` make it
usable; until then requests say what's missing.

| folder | setting | what |
|---|---|---|
| `runners/` | `runners_dir` | every runner (llama-server build) in its own folder: `runners/<name>/` |
| `models/` | `models_dir` | model files, one folder per Hugging Face repository |
| `cache/` | `cache_dir`, `kv_cache_dir` | saved caches: KV caches (`cache/kv`), what each runner supports (`cache/runners-<system>.json`) |
| `build/` | `build_dir` | building runners: sources (`build/src`), build tools (`build/tools`), logs (`build/logs`) |
| `temp/` | `temp_dir` | downloads in progress, copies and builds before they are moved into place |
| `logs/` | `log_dir` | each model's llama-server output, Hotseat's own log |

Runner paths in `hotseat.yaml` are absolute or relative to `config/`. A runner that lives elsewhere (a
winget install, a program picked with Options › Runners › Choose program…) can be copied into
`runners/<name>` (the original stays): `hotseat runners tidy` does it for every runner of this system,
`hotseat runners list` marks any outside.
KV caches are tied to a model file's name, size and date and the runner build's, not their folders, so
moving the workspace keeps them.

## Using it

**Claude Code:** run `scripts\claude-local.cmd` (Windows) or `scripts/claude-local.sh` (Linux, macOS). It starts Hotseat if it isn't running, then launches
`claude` with `ANTHROPIC_BASE_URL` pointing at Hotseat and `--model auto`.

A local model can take minutes to read Claude Code's long prompt, and llama-server sends nothing until
it is done. Claude Code gives up on a silent stream (5 minutes by default) and retries from scratch, so
Hotseat answers streamed requests at once and sends a keepalive every `stream_keepalive_s`
(Anthropic `ping` events, SSE comments for OpenAI) until the model speaks. The launcher also raises
`API_TIMEOUT_MS` and `CLAUDE_STREAM_IDLE_TIMEOUT_MS`. Because the 200 status goes out before the backend
answers, a backend failure on a streamed request arrives as an SSE `error` event.

The launcher also tells Claude Code the context window (`CLAUDE_CODE_MAX_CONTEXT_TOKENS=65536`, the MoE
models' context) and caps output at 8k tokens. Claude Code's own system prompt is ~18k tokens; with a
smaller window it compacts after almost every turn, and every compaction re-reads the whole prompt.

**Desktop client:** `uv run hotseat gui [FOLDER]` opens a native window (Qt) for chatting with the local
models about the files in one folder:

- **Left:** the folder's files. Double-click to open one; right-click to insert its path into your message.
- **Middle:** the chat. Every output line has a status marker (a pulsing blue dot while it works, a
  green ✓ when done, a red ✗ when it failed or was stopped), its elapsed time and its speed, e.g.
  `✓ qwen3-coder-30b-a3b · rule:code · 1:42 · 7.3 tok/s`. A line also says when it is waiting for the
  model (loading, or reading a long prompt) and, while a tool call is being written, what it writes:
  `writing write_file → ANALYSIS.md · 4,648 tokens`. The status bar shows how much of the model's
  context the chat uses: a bar and e.g. `Context 45,100 / 65,536 (69%) · compacting soon`
  (amber near the compaction threshold, red when nearly full with automatic compaction off; the
  tooltip has the numbers). Extra information sits under collapsed **▸** links, click to open: the
  model's thinking, a step's details (why Hotseat picked that model, prompt tokens read and
  cached, speeds, context in use), a tool call's arguments and the result the model got back, and
  a compaction's summary.
- **Message box:** Send is the round button inside it (it turns into Stop while a reply runs). Above
  it: **Attach files**, **Compact**, and the keys. **↑ / ↓** step through the messages you sent in
  this chat (from the first / last line as shown; your draft comes back), **Ctrl+R** searches them
  backwards like a shell (Ctrl+R again: older match, Enter: use it, Esc: cancel). Each chat has its
  own: they're its saved messages, so a new chat starts with none.
- **Attachments:** Attach files (Ctrl+Shift+A), dropping files onto the chat or the message box
  (also from the Files tree), or pasting files or a screenshot (Ctrl+V). They show as chips above the
  message box until sent. Text files go into the message as fenced code (up to 256 KB each); images go
  as image input (scaled to at most 1568 px), and Hotseat routes the chat to a vision model.
  Audio (wav, mp3, flac, ogg, m4a, …) is converted to 16 kHz mono WAV and sent as `input_audio`; the
  Hotseat routes it to a model that can hear (`audio` capability). A video (mp4, mkv, mov, webm, …)
  becomes its sound track plus frames, one every 2 s, at most 24, scaled to 448 px, each labelled
  with its time, so a model that sees and hears gets both (llama.cpp's own video input passes only
  frames). Audio and video need ffmpeg (`winget install Gyan.FFmpeg`, `brew install ffmpeg`, or your
  package manager); limits are in Options › Client › Audio and video attachments. The chat file keeps
  what was sent (length, frames), not the media.
- **Web search** (Options › Tools › **Web**): `web_search` searches the web with a search engine (DuckDuckGo,
  then Bing if it gives nothing; a Brave Search API key or your own SearXNG go first when set), or Stack Overflow,
  MDN, GitHub, Microsoft Learn and Wikipedia through their own search. `web_fetch` opens a page on **any public
  site** and lists its links, so the model can follow results and navigate. Sites under **Never open** are refused.
  - *Going out:* GET only, no body, cookies, credentials (proxy and .netrc settings are ignored) or personal
    details; standard ports, no IP addresses, every redirect hop must resolve to a public address, and searches
    can't be redirected off the search site. Queries (at most 200 characters) and addresses are checked for keys
    and tokens, private keys, JWTs, `password=`-style values, credentials in URLs, emails, card numbers, your user
    name, this computer's name, user-folder paths and values from the project's `.env`-style files (queries, and
    addresses the model made up, also for IP addresses, internal host names, UUIDs and long random strings). If
    any is found nothing is sent, and the model is told the kind of data (not the data). An address the model
    builds itself, not taken from results, pages or your messages, may carry only a little data, so a page
    can't get it to smuggle your data out in a URL.
  - *Coming back:* text only (3 MB at most), with hidden elements (`display:none`, zero-size, off-screen,
    `aria-hidden`…) and invisible Unicode removed. Chat-template and tool-call markup (`<|im_start|>`,
    `<tool_call>`, `[INST]`…) is defanged so page text can't pose as a turn or a tool call. Everything sits
    between "untrusted web content" markers with a random id a page can't forge, and passages that look like
    instructions aimed at AI assistants are flagged ⚠ with a warning.
  - *After web content:* once the chat holds web content, commands not on your allowlist, MCP calls and file
    changes always ask you first (even with "never ask" or auto-apply), saying a web page may have asked for
    them. A task may make at most 30 web requests.
  - Wikipedia refuses programs that give no contact, so its search and pages work only after you enter one
    (a URL or email, sent to Wikimedia sites only).
- **MCP servers** (Options › **MCP**): extra tools for the model from Model Context Protocol servers,
  either programs started by the client (stdio: command, arguments, environment, working folder) or
  HTTP servers (URL, headers). **Import JSON…** takes the `mcpServers` format of Claude Desktop and Claude
  Code; **Test** connects and lists the tools. Saved in `<app folder>/mcp.json`, where the app folder is
  `%APPDATA%\hotseat` on Windows, `~/Library/Application Support/hotseat` on
  macOS and `$XDG_DATA_HOME/hotseat` (`~/.local/share/…`) on Linux.
  The model sees the tools as `mcp__<server>__<tool>` next to its file tools. Each call is shown for
  **Allow / Deny** first, unless the server's "Ask me before each call" is off or "apply without
  asking" is on. `${workspace}` in a setting means the open folder, which is also the default working
  folder. The status bar shows connected servers and tools (amber if one failed; details in the
  tooltip); a server's own error output goes to `logs\mcp-<name>.log` next to mcp.json.
- **Skills** (Options › **Skills**, and the **Skills** button above the message box): Agent Skills, folders
  with a `SKILL.md` (a `name` and `description` in YAML front matter, then instructions) and any files it
  refers to, as Claude Code uses them. Yours are in `<app folder>/skills/<name>/`;
  a project's are in its `.claude/skills/<name>/` (a project skill wins over yours of the same name). The
  model sees each enabled skill's name and description, loads one with `use_skill` when it fits and reads
  its files with `read_skill_file`; starting a message with `/skill-name` hands it the skill directly.
  Options › Skills lists them (on/off, preview), creates one from a template, imports a skill folder, and
  removes your own. Skills can't run their scripts: the client has no tool that runs commands.
- **Commands** (`run_command`): the model can run shell commands (builds, tests, git, a skill's scripts)
  in the open folder, in PowerShell or Command Prompt on Windows, and bash, zsh or sh elsewhere (your login
  shell by default; on macOS the Homebrew and `~/.local/bin` folders are added to PATH, since apps started
  from the Dock get a bare one). Each command is shown with **Run / Deny**, with
  "Don't ask again for commands starting with …"; output streams into the tool line's details; a timeout
  or Stop kills the command and everything it started. Options › **Tools**: which built-in tools the model
  gets, the shell, when to ask (every time, unless an allowed prefix matches, never), the allowed prefixes
  (whole words, never chained commands; **Add common prefixes** fills in read-only commands, version checks
  and the usual test and build commands, which is also the default), the timeout and how much output is
  kept. The toolbar's "apply file changes without asking" doesn't cover commands.
- **Safety check** (`guard.py`, on by default): every command is checked before anything else, whatever
  the prefix or approval setting. It looks inside chains, pipelines, `$(…)`, nested shells (`powershell -c`,
  `cmd /c`, `bash -c`, `wsl`, `sudo`, `Start-Process`), `-EncodedCommand` payloads and inline `python -c` /
  `node -e` code, and sees through backtick and caret escapes, `'Rem'+'ove-Item'` and `$env:ComSpec`.
  Refused without asking (the model is told why): recursive or wildcard deletes of the whole folder,
  deletes outside the open folder or of system and home folders, formatting and disk tools, registry,
  services, accounts, permissions, firewall, Defender, scheduled tasks, shutdown, elevation, killing
  processes, Invoke-Expression, download-and-run, base64 and char-code obfuscation, mshta/rundll32/
  certutil and similar, credential and private-key reads, uploads, force pushes, `reset --hard`,
  `clean -f`, branch deletion, history rewrites and package publishing. Always asks (never runs on its
  own): deleting a folder or a wildcard inside the open folder, sending data with curl/Invoke-WebRequest,
  running a command named by a variable. With the check off, what it would refuse asks instead. It
  matches known patterns: a guard rail against a model's mistakes, not a sandbox.
  - **Linux and macOS:** the same for `rm`/`find -delete`/`find -exec rm` (a project under `/home` or
    `/Users` counts as the open folder, not a system folder), `sudo`/`su -c`/`pkexec`, disk tools
    (`mkfs`, `wipefs`, `dd of=/dev/…`, `diskutil erase…`, `cryptsetup`, LVM), boot and kernel (`grub`,
    `efibootmgr`, `nvram`, `modprobe -r`, `sysctl -w`), SELinux/AppArmor, SIP and Gatekeeper (`csrutil`,
    `spctl`), `chattr`, setuid `chmod`, services (`systemctl`, `launchctl`), accounts (`useradd`, `dscl`,
    `sysadminctl`), firewall and network (`ufw`, `iptables`, `nft`, `pfctl`, `ip`, `nmcli`, `networksetup`),
    Time Machine deletes, keychain and keyring reads (`security find-generic-password`, `secret-tool`),
    `/etc/shadow`, `~/.gnupg`, writing shell startup files and LaunchAgents/autostart/cron, reverse shells
    (`/dev/tcp`, `nc -e`), `curl … | sh`, `bash <(curl …)`, `eval "$(curl …)"`, AppleScript `do shell
    script` with administrator privileges. Ask: package installs (`brew`, `apt`, `dnf`, `pacman`…),
    `ssh`, `scp`/`rsync` to another machine, `rsync --delete`, `xattr -d` (quarantine), `defaults write`,
    other AppleScript, `open -a` / installers, `mount`.
  - **File changes:** changes to files other programs run always ask, even with "apply file changes
    without asking": scripts (`.ps1`, `.bat`, `.cmd`, `.sh`, `.command`, `.desktop`, systemd units, files
    starting with `#!` and no extension…), `.git/` (hooks, config), git hook
    managers, CI pipelines, `conftest.py` / `pyproject.toml` / `setup.py` and other test and build
    configuration, Makefiles, `build.rs`, `.vscode/tasks.json`, `.claude/settings.json`, `.mcp.json`,
    MSBuild `<Exec>` steps, and changed npm scripts. The lines a change adds to these (npm scripts, task
    commands, Makefile recipes, conftest/setup code) are checked like commands, and a change adding
    something the check blocks is refused.
  - **Code in any language** (Python, JavaScript/TypeScript, PowerShell, shell, Ruby, Perl, PHP, Lua, R,
    Go, Java/Kotlin, C#, Swift, VBScript, AutoHotkey, AppleScript… and any file starting with `#!`): what
    the added lines do is checked near each call: commands they run (`subprocess`, `child_process`,
    `Process.Start`, `system()`, backticks…) are judged like typed commands, and deleting or writing in
    system or home folders, downloading and running code, running decoded code, reading credentials,
    registry and autostart changes, administrator rights, stopping system processes and shutting down
    are refused. Deleting or writing outside the open folder, recursive deletes of a computed path,
    and uploading file contents ask. In scripts (the scratch folder, shell scripts, files tools run on
    their own) the refusals stand; in the project's other code they ask instead, so code that does
    such things on purpose can still be edited.
- **Scratch folder:** scripts and files the model makes only to check something (test scripts,
  screenshots, logs) go in `.hotseat/tmp/` in the open folder, never among the project's files. It is
  deleted when the task ends, however it ends. A helper worth reusing goes in `.hotseat/scripts/`
  (kept; the model is told what is there). Git ignores `.hotseat/` through `.git/info/exclude`, so
  `.gitignore` isn't touched. Writing a script into `.hotseat/tmp/` doesn't ask (running it is a
  command, which follows the command rules), but its contents are checked as above.
  - **MCP calls:** command-like arguments (`command`, `cmd`, `script`, `args`…) and code arguments are
    checked like commands; paths to private keys are refused; paths outside the open folder and
    destructive SQL (DROP, TRUNCATE, DELETE without WHERE) ask. A server set to ask always asks; the
    toolbar toggle no longer overrides it.
- **Chats:** every conversation is saved (in `<app folder>/chats`) after each message.
  The *Chats* tab lists the folder's chats; click one to continue it, right-click to delete it. The
  client reopens the last chat when it starts.
- **Compaction:** when a chat fills the threshold share of the model's context (75% by default), the
  client first replaces old file contents the model has moved past with a one-line note, then has the
  model summarise everything but the last few messages; the summary replaces them in what is sent (the
  transcript keeps everything). **Compact** does it on demand. A request the model rejects for being too
  long is compacted and retried once. Compaction costs a summary (about a minute) and a re-read of the
  shorter prompt, so it is best left to the threshold.
- **Review:** *Apply file changes without asking* (the toolbar's double tick) is on by default, so
  ordinary file changes apply as the model makes them. Changes the safety check flags, calls to MCP
  servers set to ask, and commands still ask. Turn it off (remembered) to review each change as a diff
  with **Apply** and **Reject** (add a reason and the model sees it).
- **What was done:** under a task's last answer, a grey line lists what the tools actually did: files
  created or edited (+/− lines), changes rejected or refused, commands run and their exit codes, MCP
  calls. The model sees the same list after each file change. When an answer says something was changed
  or fixed, the model is shown that record and asked to compare: if it claimed more, it makes the
  missing changes or corrects the answer; if it matched, its "Verified" is dropped and only a ✓ line
  remains. That costs one short request (usually 10–40 s; the prompt is cached). Turn it off in
  Options › Tools › Answers. A change is refused if the file was modified on disk after the model read it.
- **Right:** opened files. Code is syntax-highlighted (Pygments) and editable; Ctrl+S saves. Markdown
  and HTML have **Code / Preview / Split**, and the preview follows your edits. The HTML preview is a
  Chromium view (QtWebEngine) with real CSS, but JavaScript is off and network requests are blocked:
  only CSS, images and fonts next to the file load, and clicked links open in your browser. Images
  (PNG, JPEG, GIF, WebP, SVG, BMP, ICO, TIFF) show fitted or at 100%. A file the model changes reloads
  in its tab.
- **Look:** a light and a dark theme (Fusion with JetBrains-style colours) that follow the system's light/dark
  setting, or one chosen in Options › Client. Code is coloured with GitHub's light or dark palette by
  default, or another theme (One Dark, Dracula, Nord, Solarized, …); editors have line numbers and a
  highlighted current line.
- **Menus:** File (open folder or file, recent folders, save, close, options, exit), Edit, View (sidebar,
  file pane, appearance, code colours), Conversation (new, send, stop, compact, model, rename, export as
  Markdown, copy the last answer, delete), Hotseat (start, restart, stop, log and settings folders) and
  Help. Right-click a chat in the Chats list, or the chat itself, for the conversation actions.
- **Toolbar** (icons, with tooltips): open a folder, new chat, the model (`auto` or a specific one), apply
  changes without asking, Hotseat state (green: running, amber: starting or loading, grey: not
  running; the full state is in the status bar), start Hotseat, **Options**
  (Hotseat settings, models, and on the *Client* tab: the longest answer in tokens, the compaction
  threshold, and reopening the last chat).
- **Hotseat:** at launch the client connects to Hotseat at the address in `hotseat.yaml`. If none is
  running there, it starts one in the background, and that one stops when the window closes
  (`--no-start` turns this off). The toolbar shows what's loaded, or *started elsewhere* for a Hotseat
  the client didn't start.
- **Options:** every `hotseat.yaml` setting, with an explanation of each, and the model list: add,
  duplicate, remove and edit models (source, context, VRAM, scores, llama-server flags), and download
  missing ones with a progress bar. Saving validates everything first and keeps the files' comments,
  then offers to restart Hotseat so the changes apply. The restart uses `POST /hotseat/shutdown`,
  which only accepts requests from this machine.

The model can only reach files inside the chosen folder: it can list, read, search, create and edit
them. It cannot run commands. Use `--url` (or `HOTSEAT_URL`) to point the client at a Hotseat elsewhere.

**OpenAI-compatible tools:** base URL `http://127.0.0.1:8642/v1`, any API key, model `auto`.

```bash
curl http://127.0.0.1:8642/v1/chat/completions -H "content-type: application/json" \
  -d '{"model":"auto","messages":[{"role":"user","content":"write a python function that merges two sorted lists"}]}' -i
```

## Commands

| Command | |
|---|---|
| `hotseat serve` | run the proxy (`-v` for debug logs) |
| `hotseat models` | list registered models, download state, capabilities |
| `hotseat pull <id>... \| --all` | download model files |
| `hotseat route "<task>" [--tools] [--image] [--audio] [--model auto:code]` | dry run: which model would serve it |
| `hotseat status` | what the running proxy has loaded |
| `hotseat gui [folder]` | the desktop client |
| `hotseat runners list [--refresh]` | runners (llama-server builds), their version and backend, which models use them |
| `hotseat runners check` | per model: the runner it starts on and flags that runner doesn't know |
| `hotseat runners install <llama.cpp\|ik_llama.cpp> [--tag T] [--build B] [--patch F…]` | get a runner and add it: the official release build when the project publishes them for this system (SHA-256 checked), else built here from its source, with local patches if given; without `--build` it says which and lists the builds |
| `hotseat runners tidy` | copy this system's runners that live elsewhere into the runners folder, make every runner path absolute |
| `hotseat runners rename <old> <new>` | rename a runner everywhere: hotseat.yaml, the models that use it, its folder |
| `hotseat runners rebuild <runner> [--latest \| --ref R] [--name N] [--no-switch]` | build a source-built runner again from its recipe (commit, build type, patches): in place, or the newest source as a new runner with the same args and environment, its models moved to it |
| `hotseat runners bench <model> -r <runner> [-r <runner>…]` | start the model on each runner in turn: load time, prompt and generation speed |

HTTP: `GET /v1/models`, `GET /hotseat/status`, `GET /health`, `POST /v1/messages/count_tokens` (an estimate),
`POST /hotseat/shutdown` (stops Hotseat and its models; only from this machine).

## Image models

Hotseat also makes pictures, with [stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp)
(official release builds, installed into `runners/`). `config/images.yaml` lists the builds and the
models with their settings (size, steps, guidance, sampler); Options › Image generators edits it. A new
workspace has none; to start from the example:

1. Copy [`examples/m4000-workstation/images.yaml`](examples/m4000-workstation/images.yaml) into `config/`.
   It has sd-turbo and SDXL 1.0, run by `stable-diffusion.cpp-b1248-vulkan` (falling back to `-cpu`).
2. Download those builds from [stable-diffusion.cpp's releases](https://github.com/leejet/stable-diffusion.cpp/releases)
   (`master-1248-c48ce01`, or a newer one) and unpack each into `runners/<name>/`. The example's paths are
   Windows ones (`sd-cli.exe`); on other systems, change them or add `linux:` / `macos:` values. Vetting
   these builds is your responsibility, as for [any runner](#installing-runners).
3. Download the model files into `models/` at the paths `images.yaml` names, for example
   `uv run hf download stabilityai/sd-turbo sd_turbo.safetensors --local-dir models/stabilityai__sd-turbo`
   (and `madebyollin/taesd` for fast pictures). `uv run hotseat images` says which files are missing.

`images.yaml` is read for every picture, so edits apply without a restart. Pictures are saved in `images/` (`images_dir`).

- **Desktop client:** pick an image model in the model box; each message is then a picture prompt, and
  the picture is the answer (click it to open the file). Image prompts aren't sent to the language models;
  the chat keeps its language model for when you switch back. Stop cancels the picture.
  **Save to…** under a picture copies it into a folder you pick; the dialog opens in the folder
  selected in the Files panel (a selected file's folder, or the project folder).
  The Seed field under the message is empty for a random seed; after each picture it holds the seed
  used, so sending again repeats it (with the same settings, the same picture) until you clear it.
- **Negative prompts** (what the picture should not show) work with models run at guidance (`cfg_scale`)
  above 1, such as `sdxl-1.0`; at 1 (`sd-turbo`) sd-cli skips the pass they steer, so Hotseat leaves
  them out and says so in the answer's `notes`. Each model may have a default (`negative_prompt` in
  images.yaml, Options › Image generators), used when a request gives none. In the chat, the Avoid field under the
  message (shown for such models, kept per model); `hotseat image --negative "..."`; the API's
  `negative_prompt`.
- **Command line:** `hotseat images` lists them; `hotseat image sd-turbo "a red fox in fresh snow"`
  (`--fast`, `--seed`, `--steps`, `--size 768x512`, `-n 2`, `-o copy.png`, `--runner`). It goes through the
  running Hotseat, or runs sd-cli directly when none is running.
- **API:** `POST /v1/images/generations` (OpenAI's: `model`, `prompt`, `n`, `size`, `response_format`
  `b64_json` or `url`), plus `negative_prompt`, `steps`, `cfg_scale`, `seed`, `fast`, `runner` and `id`;
  `POST /hotseat/images/cancel {"id": ...}` stops one. The answer also gives each picture's `path`, the
  `seed`, the `runner` and the `seconds`.

While a picture is made Hotseat has the machine to itself: it waits for running requests, unloads
the main model (as for a model swap; the router stays) and holds other requests until it is done. Each
picture is one sd-cli run (the model loads in a second or two); its output goes to `logs/images.log`.

| model | size | here (2026-12-16) |
|---|---|---|
| `sd-turbo` | 512×512, 1 step | GPU 9 s (6 s fast), CPU 19 s (8 s fast) |
| `sdxl-1.0` (with the fp16-fixed VAE) | 1024×1024, 20 steps | GPU ~10 min (28 s a step, card at 97-100 C), CPU 41-49 s a step |

Fast pictures are decoded with the tiny decoder (TAESD; nearly the same picture).

## Configuration

- `config/hotseat.yaml`: binary path, ports, models dir, VRAM budget, idle TTL, routing switches.
  Set `HOTSEAT_CONFIG` to use a different file. Any setting can differ per system, so one file serves a
  machine that dual-boots or a repo shared between them:
  ```yaml
  runners_dir:
    windows: ../runners
    linux: ../runners-linux     # WSL beside Windows: its own builds
    default: ../runners         # anything not listed
  ```
  Options › Hotseat shows and edits this system's value only. Fields that hold several values (runner
  lists, llama-server args, args per runner, a runner's args and environment, MCP arguments, environment
  and headers, background model names, the llama-server command) have a **…** button that opens them in
  a window, one value or flag per row (add, remove, reorder; runner names from a list). In the Runners
  table it appears when a cell is being edited (double-click).
- `config/models.yaml`: the registry. Each model has a Hugging Face `repo` + `file` (+ optional `mmproj` for
  vision and audio), or a local `path`, plus `ctx`, `vram_mb`, capability scores 0-10, and extra llama-server `args`.
  `runner` picks the llama-server build that runs it (below); `llama_server` (optional, may differ per system)
  gives a model its own program instead, the older way.
- `config/prompts.yaml` (Options › System prompts): system prompts Hotseat adds to every chat request,
  from the desktop client, Claude Code or any other tool, after the caller's own system prompt. `default` is
  for every model without its own; a model's own prompt (under `models`, by id) replaces it. The prompt is
  for the model Hotseat picked (or the one asked for); the router gets none. The file is read again
  when it changes, so edits apply to the next request without a restart. No file: no prompts. Each
  answer's `X-Hotseat-System-Prompt` header says which was used (`model`, `default` or `none`).
  ```yaml
  default: |
    Answer in English. Keep answers short.
  models:
    qwen3-coder-30b-a3b: |
      Prefer small, focused changes.
  ```

### Runners (llama-server builds)

A runner is one llama-server program: a llama.cpp version, its CUDA, Vulkan, CPU or OpenVINO build,
[ik_llama.cpp](https://github.com/ikawrakow/ik_llama.cpp), a fork with faster CPU and hybrid MoE kernels
that takes mostly the same flags, or [llamafile](https://github.com/mozilla-ai/llamafile) (kind
`llamafile`), Mozilla's single-file llama.cpp with its own CPU kernels, which Hotseat runs as
`llamafile --server`; its bundled GPU libraries are Vulkan and CUDA for compute capability 7.5+. Name them `<project>-<build>-<backend>` in `hotseat.yaml` and pick one
per model (Options › **Runners** and Options › Models › Runner do the same):

```yaml
# hotseat.yaml
runners:
  llama.cpp-b8575-vulkan:     {path: {windows: ../runners/llama.cpp-b8575-vulkan/llama-server.exe}}
  llama.cpp-b13171-cuda-12.4: {path: {windows: ../runners/llama.cpp-b13171-cuda-12.4/llama-server.exe}, args: [-fa, "on"]}
  ik_llama.cpp-b5432-cpu:     {path: {windows: ../runners/ik_llama.cpp-b5432-cpu/llama-server.exe}, kind: ik_llama.cpp}
  ik_llama.cpp-b5451-cpu-pinned:                       # built here with a local patch
    path: {windows: ../runners/ik_llama.cpp-b5451-cpu-pinned/llama-server.exe}
    kind: ik_llama.cpp
    args: {windows: [--cpu-range, "0,2,4,…,46,1,3,…,47"]}
    env: {windows: {GGML_PIN_MAX_THREADS: "24"}}        # environment variables for its llama-server
default_runner: llama.cpp-b8575-vulkan   # optional: models without a runner use it (else llama_server)

# models.yaml
  - id: qwen3-coder-30b-a3b
    runner: [ik_llama.cpp-b5432-cpu, llama.cpp-b8575-vulkan]   # in order: missing here or fails to start -> the next
    runner_args: {ik_llama.cpp: [-rtr], llama.cpp-b13171-cuda-12.4: [-ub, 1024]}   # for one runner or kind only
  - id: qwen3.5-35b-a3b
    runner: ik_llama.cpp-b5432-cpu
    vision_runner: llama.cpp-b8575-vulkan    # requests with images start on another build
```

- **Flags follow the runner.** Hotseat reads each runner's `--help` once (cached per build in
  `<log_dir>/runners.json`) and leaves out model flags it doesn't know, so one set of `args` works on an
  older llama.cpp, a newer one and ik_llama.cpp. What was left out is written to the model's log and shown
  by `hotseat runners check` and `/hotseat/status`. `runner_args` replace the same flags in `args`.
- **Versions.** `hotseat runners list` shows each runner's build number, commit and backend (from the
  libraries beside it); `/hotseat/status` reports the runner of each loaded model.
- **Images on another build.** `vision_runner` names the runner(s) for requests with images, when the fast
  build's vision support fails for a model. With `load_vision_on_demand` the text-only model runs on `runner`;
  an image request reloads the model with its vision file on `vision_runner`, and it stays there until the
  next model swap.
- **Crashes.** If a backend stops on an internal error (`GGML_ASSERT`, "Fatal error"), the client is told
  the build may not support the request, with the end of its log; the GPU-watchdog hint is only given for
  GPU builds.
- **KV caches** saved by one build are only restored into the same build (a runner's program is part of
  the cache's signature, its name isn't: renaming a runner keeps them). A runner that is the same program
  as `llama_server` signs like it, so caches from before runners stay valid.
- **Getting runners: download or build.** Options › Runners › **Download or build…** (or
  `hotseat runners install <project>`) looks up the project's official repository first. If its releases
  have builds for this system (llama.cpp, github.com/ggml-org/llama.cpp), it downloads the one you pick,
  with the CUDA runtime it needs, checks the SHA-256 GitHub publishes for each file, unpacks it into
  `runners/<name>` and adds it as a runner; a released project is never built. llamafile releases are one
  program, `full` (with its GPU libraries) or `thin` (CPU only). If not (ik_llama.cpp,
  github.com/ikawrakow/ik_llama.cpp, publishes none), it builds llama-server from the official source: the
  commit (default: the main branch) is downloaded into `build/src`, stamped with its build number
  (commits up to it) and hash so `--version` reports them, compiled for this CPU (`GGML_NATIVE`) at low
  priority, and written to `runners/<name>` with a `build-info.json`; the full compiler output goes to
  `build/logs/<name>-<system>.log`. Building takes a few minutes and can be cancelled.
- **Local patches.** A build from source can carry patches (unified diffs, as `git diff` or `diff -u`
  write them): `hotseat runners install ik_llama.cpp --build cpu --patch my.patch`, or the Patches field
  of Download or build…. They are applied to a copy of the source (`build/src/<kind>-<commit>-p<hash>`;
  the downloaded source stays clean), each change matched by its context so it may have moved; one that no
  longer matches stops the build and names the file and line. The patches are copied into
  `<runner>/patches` and listed, with their SHA-256, in its `build-info.json`. `patches/` in this repository
  holds the ones in use, with what they do and what they gained.
- **Rebuilding.** Options › Runners › **Rebuild…** (or `hotseat runners rebuild <runner>`) builds a
  source-built runner again from its `build-info.json`: the same commit in place, with today's build tools
  and its patches (stop Hotseat first on Windows, where a running program can't be replaced), or the
  newest source (`--latest`, or `--ref` for a branch, tag or commit) as a new runner named after its build
  number (`ik_llama.cpp-b5451-cpu-pinned` → `ik_llama.cpp-b5460-cpu-pinned`) with the old one's args and
  environment. The models that used the old runner move to the new one: it replaces the old in their
  `runner` lists, or goes before it when the old one also runs on other systems (it stays their
  fallback there). Downloaded runners are updated by getting a newer release instead.
- **Build tools.** On Windows the tools are portable and downloaded on the first build into
  `build/tools` (about 330 MB, 1.5 GB unpacked, SHA-256 checked, no administrator rights, nothing
  on C:): GCC (WinLibs' MinGW-w64 build), CMake and Ninja. GCC rather than clang because these projects are
  developed with GCC and their code relies on headers GCC's C++ library includes indirectly. Two settings
  make GCC's Windows builds work: the assembler turns aligned AVX moves into unaligned ones
  (`-Wa,-muse-unaligned-vector-move`; GCC can't keep the stack 32-byte aligned on Windows, GCC bug 54412,
  and the ik build crashed on its first prompt), and ggml uses its own thread pool instead of OpenMP
  (GCC's libgomp wakes threads so slowly on Windows that ik generated 2.4 instead of 15 tok/s). Elsewhere the
  system's compiler is used (`build-essential`, or Xcode's tools), with the system's `cmake` if it has one;
  on Linux without it, portable CMake and Ninja are downloaded the same way (about 60 MB, no root needed).
  Tool folders are named per system, so Windows and Linux share `build/`.
  Only CPU builds are offered on Windows (on macOS they include Metal): NVIDIA's compiler there works only
  with Microsoft's, whose Build Tools need several GB on C:. On Linux, CUDA and Vulkan builds are offered
  when `nvcc` or `glslc` is found.
- **Comparing.** `hotseat runners bench qwen3-coder-30b-a3b -r llama.cpp-b8575-vulkan -r ik_llama.cpp-b5432-cpu --rounds 2` starts the model on
  each runner in turn, with a short random pause between runs (the GPU stays warm, as in use), and prints
  load time, prompt and generation speed. Stop Hotseat first: both would share the GPU.

The shipped registry targets an 8 GB GPU with plenty of system RAM: a 2B router on the CPU, two 30B-class
MoE models whose expert weights stay in RAM (`--n-cpu-moe`) while attention and the KV cache sit on the
GPU, a 9B that fits entirely on the GPU as a fallback for machines without the RAM, and Qwen3-Omni 30B-A3B
(same layout as the coder) for requests with audio or video, plus Gemma 4 E4B, a small model that also hears
and sees, entirely on the GPU, used when picked by name (`gemma-4-e4b`) or when Qwen3-Omni is missing.
Tune `-ngl` / `--n-cpu-moe` / `ctx` per model for your hardware; `scripts/bench.py` measures a model through
the running Hotseat, and `llama-bench` (shipped with llama.cpp) compares raw settings quickly.

## Notes for this machine (Quadro M4000 8 GB, Xeon E5-2670 v3)

The author's machine, a Dell Precision 7810 (2 × Xeon E5-2670 v3, 24 cores; 128 GB RAM; Quadro M4000
8 GB, Maxwell), on Windows 10 and WSL. Its settings are in
[`examples/m4000-workstation/`](examples/m4000-workstation/); the measurements behind them follow.

- **Runners.** The coder and the 35B run on ik_llama.cpp's CPU build (`ik_llama.cpp-b5432-cpu`, built here
  from source; about twice winget's prompt speed, tables below), the 35B's image requests and the 9B and router on the
  llama.cpp b8575 (`llama.cpp-b8575-vulkan`, Vulkan; first installed with winget), and Qwen3-Omni and Gemma on
  `llama.cpp-b13159-vulkan`, the first build with Qwen3-Omni's audio encoder; b8575 runs the rest 20-25%
  faster than b13159. Runners compared with `hotseat runners bench` (2026-12-12, tok/s, prompt /
  generation, one run each, the GPU warm; the ik rows are Thireus's MSVC builds of ik b5849, which the
  build from source replaced):

  | runner | coder 3k | coder 15k | 35B 3k | 35B 15k |
  |---|---|---|---|---|
  | b8575 Vulkan (winget) | 75 / 11.6 | 43 / 8.7 | 82 / 13.2 | 60 / 9.9 |
  | b13171 CUDA 12.4 (official) | 48 / 11.1 | | 77 / 13.9 | |
  | ik_llama.cpp b5849, CPU only | **166 / 20.6** | **86 / 13.6** | 168 / 14.7 | 125 / **15.8** |
  | ik_llama.cpp b5849, CUDA, experts on the CPU (`-op -1,0`) | 107 / 11.1 | 81 / 5.2 | **201 / 15.0** | **153** / 12.4 |
  | ik_llama.cpp b5849, CUDA, default offload | 76 / 10.9 | | | |

  Again on 2026-12-14 (3k prompts), with the build from source and the other official builds:

  | runner | coder | 35B |
  |---|---|---|
  | b8575 Vulkan (winget) | 76-82 / 10.9-13.4 | 82 / 13.4 |
  | ik_llama.cpp b5432 (1052042db), CPU, built here | **165 / 15.8** | **150 / 12.1** |
  | ik_llama.cpp b5849, CPU (Thireus's build) | 163-173 / 20.5-21.2 | 165 / 17.5 |
  | llama.cpp b13263, CPU only (official) | 57 / 11.3 | 90 / 12.0 |
  | llama.cpp b13263, OpenVINO (official) | 51 / 0.9, load 235 s | |
  | llamafile 0.10.7, CPU (`--device none`) | 56 / 9.3 | 69 / 8.8 |

  The build from source reads prompts as fast as Thireus's but generates about a quarter slower. Thireus's
  build comes from Thireus's fork (467 commits not in ik's main branch, 50 of main's missing) and is
  compiled with MSVC and LLVM's OpenMP, so it is a different program; only official sources are used here.

  **Qwen4-35B-A3B** (trial, 2026-12-16; `qwen4-35b-a3b`, picked by name only): unsloth's UD-Q4_K_M is two
  files (36 GB, the second an 11.5 GB n-gram table; `hotseat pull` fetches every part of a split GGUF). It
  runs on ik_llama.cpp b5451 (built from main the same day, with its Qwen4 kernels) on the CPU, and on
  llama.cpp CUDA b13171 for images (ik's vision fails an assert on its image tokens). 3k prompt, tok/s:

  | runner | prompt / generation |
  |---|---|
  | ik_llama.cpp b5451, CPU, pinned (`ik_llama.cpp-b5451-cpu-pinned`, the entry) | 83-151 / **10.7-12.5** (6 runs) |
  | ik_llama.cpp b5451, CPU, `-t 12` | 55-148 / 7.7-12.0 (runs land at ~11 or ~7.8) |
  | same, `-t 24` | 114-142 / 8.4-10.0 |
  | same, MTP depth 2 + `-mtprot iq4_ks` | 124 / 10.6 |
  | same, MTP depth 1 / 2 / 3 | 103-113 / 3.9-7.7 |
  | llama.cpp CUDA b13171 (b13361 the same), attention on the GPU | 73 / 12.0 |
  | same, MTP depth 2 (`--spec-type draft-mtp --spec-draft-n-max 2`) | 68 / **16.3** |
  | llama.cpp b13263, CPU, MTP depth 2 | 59 / 9.9 |
  | llama.cpp b13159, Vulkan, MTP depth 2 | 37 / 7.8 |

  Multi-token prediction (built into every Qwen4 GGUF) is accepted 50-75% of the time, but on the CPU each
  guessed token wakes another 8 of the 256 experts, so checking guesses costs as much as it saves; with
  the GPU it gains a third. ik without it has the shortest turns (a 3k prompt and 300 tokens: 51 s, CUDA
  with MTP 62 s), but the Qwen3.5 35B is still faster here (45 s). ik b5451 runs the coder and the 35B
  as fast as b5432 (170 / 16 and 189 / 12).

  **Threads and pinning** (2026-12-16, Windows; two sockets, CPUs 0-23 and 24-47, hyper-thread pairs
  (0,1), (2,3)…). Generation reads memory, so thread count barely matters for the coder (15-16 tok/s from
  8 to 24 threads) and 48, every hyper-thread, collapses it to 3.2; Qwen4 does best with 12 (more to
  synchronize per token). Pinning the whole process to one socket gained the coder 9% in generation and
  cost 40% in prompts. ik_llama.cpp pins its worker threads only on Linux, so
  `patches/ik_llama.cpp/windows-cpu-affinity.patch` adds it on Windows, limited to generation
  (`GGML_PIN_MAX_THREADS`: pinning prompt batches too made Qwen4's prompts 4x slower). With one thread per
  physical core, the coder generates **19.2** tok/s instead of 16.2 (three runs each, 18.7-19.5), prompts
  unchanged; Qwen4 11.8 instead of 11.0, within its noise. The coder runs on that build
  (`ik_llama.cpp-b5451-cpu-pinned`).

  More pairings (2026-12-16, Windows, 3 runs each, tok/s prompt / generation; `logs/e2e/runners-bench-untested.jsonl`):

  | model | runner | prompt / generation |
  |---|---|---|
  | router | **ik b5451 pinned** (now used) | **385-394 / 35-37** |
  | | ik b5451 | 261-271 / 26-28 |
  | | llama.cpp b13263 CPU | 228-270 / 29-30 |
  | | b8575 Vulkan (before) | 114-135 / 25 |
  | Qwen3.5 35B | **ik b5451 pinned** (now used) | 189-194 / **17.1-17.9** |
  | | ik b5451 | 190-193 / 12.5-14.3 |
  | | ik b5432 (before) | 189-194 / 11.8-13.7 |
  | Qwen3-Omni | **CUDA b13361** (now used) | 49-72 / 11.5-12.1 |
  | | b13159 Vulkan (before) | 56 / 11.0-11.5 |
  | Gemma 4 E4B | **CUDA b13361** (now used) | 137-196 / 7-8 (card at 94-98 C) |
  | | b13159 Vulkan (before) | 78-84 / 5.8 (one cool run: 18.5) |
  | Qwen3.5 9B | b8575 Vulkan (kept) | one cool run 27 / 13.9, then 22-24 / 4 |
  | | CUDA b13361 | 19-40 / 2.1-2.3 |

  The 9B and Gemma, fully on the GPU, ran with the card at its 98 C limit and its base clock, so their
  generation numbers are mostly the heat; Omni and Gemma hear the same on CUDA as on Vulkan.

  Measured in WSL (2026-12-14; 24 of the 48 logical CPUs, prompt of ~3k tokens, tok/s prompt / generation,
  load in s):

  | runner (Linux build) | coder | 35B |
  |---|---|---|
  | ik_llama.cpp b5432, CPU (`--no-mmap`) | 52 / 17.1, load 57 | 50 / 14.4, load 61 |
  | llama.cpp b13263, CPU | 31 / 9.0 | |
  | llama.cpp b13263, CUDA 12.8 (attention on the M4000) | 45 / 8.9 | 72 / 6.6 |
  | llamafile 0.10.7, CPU (`--device none`) | 18 / 6.7 | |

  ik's CPU kernels win again, and in WSL it generates faster than any Windows runner did (13 tok/s). With
  mmap, reading the models from `/mnt/e` took about 4 minutes per load (ik: 229 s; llama.cpp's
  `--load-mode none` didn't help it), so ik runs with `--no-mmap` there. llamafile's CUDA library needs
  compute capability 7.5+ and aborts on the M4000; in WSL it must be started through `sh`, or WSL hands
  the file (which also starts like a Windows program) to Windows, where Linux paths don't exist.

  Other runners considered (2026-12-14): llama.cpp's official CPU-only and OpenVINO builds and llamafile
  0.10.7 fit (llama-server's flags and API); the Windows builds are downloaded but not measured yet. OpenVINO's llama.cpp
  backend is validated mainly on Intel Core Ultra laptops, not Xeons. KoboldCpp (and its fork croco.cpp)
  runs the same llama.cpp engine behind its own command line, so it would add no speed; mistral.rs has
  only a CPU build for Windows; KTransformers, fastllm, vLLM, SGLang and ExLlama need Linux, a newer GPU or
  AVX-512/AMX.

  ik's CPU kernels for these quantizations beat the M4000 even for attention, and with the CPU build the GPU
  stays idle and cool (it reached 91 C during the GPU runs; generation then drops). `-rtr` made no
  difference. ik's vision crashes on Qwen3.5 ("Failed to sample token" after any image), hence
  `vision_runner: default`. Tool calls (OpenAI and Anthropic), KV cache save and restore and the coder's
  n-gram speculation work on ik. CUDA 13 builds of llama.cpp no longer support Maxwell (sm_52).
  Qwen3-Omni on the GPU: an 11 s speech clip in ~9 s, a 10 s video (5 frames and its sound) in ~45-60 s.
- **Speculative decoding.** The coder uses `--spec-type ngram-mod`: when its answer repeats text already
  in the chat, it checks a run of guessed tokens in one step (rewriting a 180-line file: 200 s -> 102 s,
  identical output; prose unaffected). The 35B can't on b8575 (recurrent layers), and b13159, which can,
  reads prompts ~29% slower. Tried without gain: `--numa distribute`, `-t 12`, b13159's `--moe-cache-mib`.
- **GPU temperature.** The M4000's fan already runs at 100% under load and the card reached 97 C (it slows
  down at 99 C, targets 81 C) while Gemma kept it fully busy; generation fell from 19 to 4-5 tok/s. A hot card
  runs at lower clocks, so each GPU step takes longer, which also brings steps closer to the 2 s watchdog.

- **GPU watchdog (TDR).** Windows resets the GPU if a single dispatch runs longer than 2 s, and llama-server
  dies with it (Event Viewer → System, event 4101 from "Display"). Long prompts with the default batch size
  did that on the M4000, so GPU models use a smaller physical batch (`-ub 128` for the 9B, `-ub 512` for the
  MoE models: a prompt step's attention work grows with the context before it, and a 1024-token step at
  ~28k tokens crashed the 35B; 512 is as fast). Encoding images did it too
  (a 4-screenshot request crashed the 35B), so the vision models encode images on the CPU
  (`--no-mmproj-offload`); four screenshots then take about a minute. If a backend crashes,
  Hotseat waits for it to exit (Windows error reporting holds a crashing process for a few seconds),
  returns its exit code, a hint and the end of its log, and the next request starts it again. The lasting
  fix is a longer watchdog (`TdrDelay` in `HKLM\System\CurrentControlSet\Control\GraphicsDrivers`, a
  reboot, and administrator rights), which this project doesn't change for you.
- **Speed on b8575** (`scripts/bench.py`, prompt speed at ~3k / ~15k tokens; see Runners above for ik):

  | model | load | generation | prompt 3k | prompt 15k | VRAM |
  |---|---|---|---|---|---|
  | qwen3.5-35b-a3b | 17 s | 10 tok/s | 78 tok/s | 57 tok/s | ~5.5 GB |
  | qwen3-coder-30b-a3b | 12 s | 10 tok/s | 72 tok/s | 40 tok/s | ~4.7 GB |
  | qwen3.5-9b | 11 s | 11 tok/s | 26 tok/s | 21 tok/s | ~7 GB |

  Vulkan on Maxwell has no fp16 or matrix cores, so the 24 CPU cores beat the GPU on the MoE experts.
  `--no-op-offload` keeps them on the CPU for prompts too: without it llama.cpp copies the expert
  weights over PCIe for every batch, and prompts ran at 18 tok/s instead of 72. Claude Code's first
  request is a ~15k-token prompt, so it takes 4–6 minutes on the MoE models; later turns reuse the cache.
- **Thinking.** Qwen3.5 models think before answering by default. The router has `--reasoning off`. For a
  main model, add `--reasoning off` to its `args`, or send `"chat_template_kwargs": {"enable_thinking": false}`
  per request.

## Development

```sh
uv run pytest
```

The suite runs on Windows and Linux (and is written for macOS too: shells, paths and the safety
check's rules are per system; nothing in it was run on a Mac).

The tests start `tests/fake_llama_server.py` in place of llama-server, so they need no GPU or model files.

## License

[MIT](LICENSE). The models and runners Hotseat downloads have their own licenses (shown on their Hugging
Face and GitHub pages); SD-Turbo, for one, is for non-commercial use without Stability AI's license.

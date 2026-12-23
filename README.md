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

# Optional: transcripts and subtitles (1.6 GB; also offers to install ffmpeg, which all audio and video needs)
uv run hotseat speech install
# Optional: a model that hears and sees, for questions about sound and video (5 GB)
uv run hotseat pull gemma-4-e4b
# Optional: a model that makes pictures (5 GB)
uv run hotseat images install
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
`logs/`), also untracked. [`examples/m4000-workstation/`](examples/m4000-workstation/) is the setup of
the test machine (Windows and WSL): copy any of its files into `config/` to start from it.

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
Models › Language models edits all of it, and `scripts/bench.py` measures a model through the running Hotseat.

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
`models/<owner>__<repo>/`, or use Options › Models › Language models › Download in the client. Routing only picks
downloaded models, so a model you haven't pulled is never chosen (unless `auto_download: true`).

### Any GGUF model

Hotseat runs anything llama.cpp runs, as a GGUF file. One command adds it, whether it only chats or also sees
images or hears:

```sh
uv run hotseat add unsloth/Qwen3.5-9B-GGUF                  # a repository on Hugging Face
uv run hotseat add <owner>/<repo>/<file>.gguf               # one file of it, or its web address
uv run hotseat add <owner>/<repo> --quant Q5_K_M --for vision
```

It reads the start of the file on Hugging Face to see what the model is, picks a 4-bit version and the file it sees
or hears with, works out how to fit it into `vram_budget_mb`, writes it to `config/models.yaml`, downloads it, and
starts it once with a question (about a picture, if it sees). The memory figure is an estimate. The new model's scores
start low, so `auto` doesn't prefer it until you say so with `--for`, or later:

```sh
uv run hotseat use                                 # which model `auto` takes for what
uv run hotseat use qwen3.5-9b --for vision         # images go to this one; also audio, code, reasoning, chat
uv run hotseat check qwen3.5-9b                    # start it and ask it something (no name: every downloaded one)
```

`use` changes the scores in `models.yaml`: it raises this model's and lowers those that are too close. Restart
Hotseat afterwards. A model whose chat template has no tools never gets the desktop client's chats on `auto`, which
bring tools; pick it by name.

To add one by hand instead:

1. **Find it on Hugging Face.** Search for the model name plus "GGUF" (unsloth, bartowski and
   ggml-org publish most of them). A repository holds the same model at several quantizations: `Q4_K_M`
   is a good default, `Q5_K_M` / `Q6_K` are closer to the original and bigger, and below `Q4` quality
   drops quickly. The file size is roughly the memory the weights take.
2. **Add it to `config/models.yaml`** under `models:`, or with Options › Models › Language models › Add (Hugging Face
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
4. **Restart `hotseat serve`** (in the client: Harness › Restart harness), which reads `models.yaml` at start.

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
[Image models](#image-models). `uv run hotseat images install <owner>/<repo>/<file>` adds one. stable-diffusion.cpp runs models that come as one checkpoint file
(Stable Diffusion 1.x, 2.x, SDXL and their fine-tunes, as `.safetensors`, `.ckpt` or `.gguf`). By hand: download
the file (`uv run hf download <owner>/<repo> <file> --local-dir models/<owner>__<repo>`, or from wherever it
is published; [vetting it is up to you](#adding-models)) and add it in Options › Models › Image models › Add,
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
one installed into `runners/` with `hotseat runners install` (or Options › Runners › Language model runners › Download or build…).
Image models use stable-diffusion.cpp's `sd-cli` instead, installed with `hotseat images install` (see [Image models](#image-models)), and
speech recognition uses whisper.cpp's `whisper-cli` (`hotseat speech install`; see
[Speech recognition](#speech-recognition)).

> [!WARNING]
> **Choosing and vetting runners is your own responsibility.** A runner is a program that runs with
> your user's rights. Hotseat only takes builds from each project's official GitHub repository and
> checks the SHA-256 GitHub publishes for each file, which shows the download arrived intact, not that
> the program is safe. Building from source runs the project's own build scripts and compiler on your
> machine, and a `--patch` you add changes the code that runs. A program you pick yourself (Options ›
> Runners › Language model runners › Choose program…) is run as it is, with no check at all. Hotseat's authors don't review or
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
`patches/` holds the patches used on the test machine, with notes on what each does.

To build again later: `uv run hotseat runners rebuild <runner>` (the same commit, in place) or
`--latest` (the newest source, as a new runner; the models using the old one move to it).

A llama-server you built yourself, or got elsewhere: Options › Runners › Language model runners › Add, then Choose program…, or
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
winget install, a program picked with Options › Runners › Language model runners › Choose program…) can be copied into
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
  package manager); limits are in Options › Client › Attachments. The chat shows
  only a description (length, frames), but its saved file holds the converted sound and frames, so you can
  continue it later: about 2.5 MB per minute of sound.
- **Media files in the open folder:** you don't have to attach them. Ask for "a transcript of talk.mp4,
  saved as a text file" and the model opens the file itself with `open_media`, hears or sees it, and writes
  the result into the folder with `write_file`, which you review like any other change. It can take a part
  (start and end), only a video's sound or only its frames, and filter out steady background noise first.
  The model's own audio encoder does the listening, so this needs a
  model with the `audio` capability (`vision` for pictures). On `auto`, Hotseat moves the chat to one once
  the file is open; a model you chose by name has to have it. Sound longer than the limit above
  is opened in parts. These models understand speech, but only in the languages they were trained to hear, and
  they misspell: for the words themselves, set up a speech model (next item).
- **Transcripts and subtitles:** with a [speech model](#speech-recognition), the model gets a `transcribe` tool,
  whichever model you chat with. "Transcribe talk.mp4 and save it" writes `talk.txt` and, uncorrected,
  `talk.raw.txt`; "make subtitles for talk.mp4" writes `talk.srt`. You review each file, and an existing file
  with other content is never replaced (the new one gets a number). After the speech model, a language model
  corrects misheard words; a correction that doesn't sound like what was heard is refused, and the original
  words stay, marked `[?]`. Check a transcript against the recording before you publish it: a correction can be
  plausible and wrong. Turn both tools off in Options › Tools › **Built-in tools**.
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
- **MCP servers** (Options › Tools › **MCP servers**): extra tools for the model from Model Context Protocol servers,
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
- **Skills** (Options › Tools › **Skills**, and the **Skills** button above the message box): Agent Skills, folders
  with a `SKILL.md` (a `name` and `description` in YAML front matter, then instructions) and any files it
  refers to, as Claude Code uses them. Yours are in `<app folder>/skills/<name>/`;
  a project's are in its `.claude/skills/<name>/` (a project skill wins over yours of the same name). The
  model sees each enabled skill's name and description, loads one with `use_skill` when it fits and reads
  its files with `read_skill_file`; starting a message with `/skill-name` hands it the skill directly.
  Options › Tools › Skills lists them (on/off, preview), creates one from a template, imports a skill folder, and
  removes your own. The model runs a skill's scripts with `run_command` (below), in the
  open folder or the skill's own, under the same approval rules and safety check as any command.
- **Commands** (`run_command`): the model can run shell commands (builds, tests, git, a skill's scripts)
  in the open folder, in PowerShell or Command Prompt on Windows, and bash, zsh or sh elsewhere (your login
  shell by default; on macOS the Homebrew and `~/.local/bin` folders are added to PATH, since apps started
  from the Dock get a bare one). Each command is shown with **Run / Deny**, with
  "Don't ask again for commands starting with …"; output streams into the tool line's details; a timeout
  or Stop kills the command and everything it started. Options › Tools › **Built-in tools**: which ones
  the model gets. Options › Tools › **Commands**: the shell, when to ask (every time, unless an allowed prefix matches, never), the allowed prefixes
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
  Options › Tools › Safety › Answers. A change is refused if the file was modified on disk after the model read it.
- **Right:** opened files (double-click one in the file tree). The pane is there only while a file is open. Code is syntax-highlighted (Pygments) and editable; Ctrl+S saves. Markdown
  and HTML have **Code / Preview / Split**, and the preview follows your edits. The HTML preview is a
  Chromium view (QtWebEngine) with real CSS, but JavaScript is off and network requests are blocked:
  only CSS, images and fonts next to the file load, and clicked links open in your browser. Images
  (PNG, JPEG, GIF, WebP, SVG, BMP, ICO, TIFF) show fitted or at 100%. A file the model changes reloads
  in its tab.
- **Look:** a light and a dark theme (Fusion with JetBrains-style colours) that follow the system's light/dark
  setting, or one chosen in Options › Client › Appearance. Code is coloured with GitHub's light or dark palette by
  default, or another theme (One Dark, Dracula, Nord, Solarized, …); editors have line numbers and a
  highlighted current line.
- **Menus:** File (open folder or file, recent folders, save, close, options, exit), Edit, View (sidebar,
  file pane, appearance, code colours), Conversation (new, send, stop, compact, model, rename, export as
  Markdown, copy the last answer, delete), Harness (start, restart, stop, log and settings folders) and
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

The model's file tools only reach files inside the chosen folder (and the files of enabled skills, to read).
Commands it runs start there or in a skill's folder, but have your account's permissions, so they can reach
further: see **Commands** and **Safety check** above. Use `--url` (or `HOTSEAT_URL`) to point the client at a Hotseat elsewhere.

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
| `hotseat add <owner/repo> [--quant Q] [--for TASK]` | add any GGUF model from Hugging Face, or a file here: finds its files, estimates its memory, downloads and tries it |
| `hotseat use [<model> --for TASK]` | which model `auto` takes for images, audio, code, reasoning and chat, or choose one |
| `hotseat check [<model>...]` | start models and ask each a question, with a picture if it sees |
| `hotseat images` | the image models, and what is missing for them |
| `hotseat images install [<model>] [--build B] [--tag T]` | set up an [image model](#image-models): stable-diffusion.cpp and SD-Turbo, SDXL or another checkpoint |
| `hotseat image <model> "<prompt>"` | make a picture |
| `hotseat route "<task>" [--tools] [--image] [--audio] [--model auto:code]` | dry run: which model would serve it |
| `hotseat status` | what the running proxy has loaded |
| `hotseat gui [folder]` | the desktop client |
| `hotseat speech install [--model M] [--build B] [--proofread-with ID]` | set up [speech recognition](#speech-recognition), or add a model: whisper.cpp, a Whisper model and ffmpeg |
| `hotseat speech use [<model>] [--proofread-with ID]` | list the speech models, or choose the one in use and what corrects it |
| `hotseat speech check` | try the speech models in speech.yaml and look for ffmpeg |
| `hotseat runners list [--refresh]` | runners (llama-server builds), their version and backend, which models use them |
| `hotseat runners check` | per model: the runner it starts on and flags that runner doesn't know |
| `hotseat runners install <llama.cpp\|ik_llama.cpp> [--tag T] [--build B] [--patch F…]` | get a runner and add it: the official release build when the project publishes them for this system (SHA-256 checked), else built here from its source, with local patches if given; without `--build` it says which and lists the builds |
| `hotseat runners tidy` | copy this system's runners that live elsewhere into the runners folder, make every runner path absolute |
| `hotseat runners rename <old> <new>` | rename a runner everywhere: hotseat.yaml, the models that use it, its folder |
| `hotseat runners rebuild <runner> [--latest \| --ref R] [--name N] [--no-switch]` | build a source-built runner again from its recipe (commit, build type, patches): in place, or the newest source as a new runner with the same args and environment, its models moved to it |
| `hotseat runners bench <model> -r <runner> [-r <runner>…]` | start the model on each runner in turn: load time, prompt and generation speed |

HTTP: `GET /v1/models`, `GET /hotseat/status`, `GET /health`, `POST /v1/messages/count_tokens` (an estimate),
`POST /hotseat/shutdown` (stops Hotseat and its models; only from this machine).

## Speech recognition

Hotseat turns speech into text with [whisper.cpp](https://github.com/ggml-org/whisper.cpp). One command sets it up:

```sh
uv run hotseat speech install
```

It downloads whisper.cpp's official CPU build for Windows or Linux into `runners/` (SHA-256 checked) and the Whisper
model `large-v3-turbo` (1.6 GB, about 100 languages) into `models/`, writes them to `config/speech.yaml`, tries them
once, and offers to install ffmpeg with winget or Homebrew if it is missing (on Linux it tells you to use your
package manager). What is already there is kept, so you can run it again. Then restart the desktop client.

- **macOS:** whisper.cpp publishes no builds for it. Run `brew install whisper-cpp` first; the command then uses that.
- **On an NVIDIA GPU (Windows):** `--build win-cuda-12.4.0-x64`. Hotseat then unloads the language model while it
  transcribes. `--tag b5907` picks a release, `--program <path>` a whisper-cli you built yourself.
- **Check it:** `uv run hotseat speech check` tries every model in `speech.yaml` and looks for ffmpeg.

### Choosing the models

Two models share the work, and you can change both, for your language or for speed. In the client:
Options › Models › **Speech recognition**. Or with the commands:

```sh
uv run hotseat speech install --model small        # add a model; it becomes the one in use
uv run hotseat speech use                          # list the installed ones (* in use)
uv run hotseat speech use large-v3-turbo           # switch
uv run hotseat speech use large-v3-turbo --proofread-with qwen3.5-35b-a3b
```

- **The speech model** hears the words. `small` (0.5 GB) is faster and less exact, `large-v3` (3 GB) slower; any other
  `ggml-<name>.bin` of [ggerganov/whisper.cpp](https://huggingface.co/ggerganov/whisper.cpp) works too. Each covers
  about 100 languages, some much better than others.
- **A model fine-tuned for your language:** `--model` also takes a file on your computer (used where it is), or one on
  Hugging Face: its address, or `owner/repo/file.bin`. It must be in whisper.cpp's format (ggml); for others, see
  whisper.cpp's `models/convert-h5-to-ggml.py`.
- **The correcting model** fixes misheard words for the client. By default Hotseat picks the best chat model you have
  downloaded. `--proofread-with <model id>` names one that writes your language well, and `none` turns corrections
  off. Small models correct little.
- **The language** is detected from the first 30 seconds. If it guesses wrong, set `language: hu` (a code) for the
  model in `speech.yaml`.

### By hand, and from other programs

To set it up by hand, start from [`examples/m4000-workstation/speech.yaml`](examples/m4000-workstation/speech.yaml).
The warnings about vetting [models](#adding-models) and [runners](#installing-runners) apply here too.

`speech.yaml` is read for every recording. A CPU build runs next to the loaded language model; give a GPU build
`gpu: true`, and Hotseat unloads the language model while it runs. One recording is transcribed at a time;
`logs/speech.log` has whisper-cli's output, not what was said.

Other programs can use OpenAI's API: `POST /v1/audio/transcriptions` (multipart form: `file`, `model`, `language`,
`prompt`, `temperature`, `response_format` json, text, verbose_json, srt or vtt). It gives the uncorrected text.
`whisper-1`, or no model, means the one in use. wav, mp3, flac and ogg are read directly; other formats
need ffmpeg.

```bash
curl http://127.0.0.1:8642/v1/audio/transcriptions -F file=@talk.mp3 -F response_format=srt
```

## Image models

Hotseat also makes pictures, with [stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp)
(official release builds, installed into `runners/`). `config/images.yaml` lists the builds and the
models with their settings (size, steps, guidance, sampler); Options › Models › Image models and
Runners › Image runners edit it. A new
workspace has none. One command sets one up:

```sh
uv run hotseat images install            # SD-Turbo: 5.2 GB, 512x512, the faster one
uv run hotseat images install sdxl       # SDXL 1.0: 7.3 GB, 1024x1024, better and much slower
uv run hotseat images                    # the installed ones
```

It downloads an official build of stable-diffusion.cpp (SHA-256 checked) and the model's files, lists them in
`images.yaml` and makes a small test picture. With a GPU it takes the Vulkan build (Metal on a Mac with Apple
silicon), and if that fails on your GPU, the CPU build. What is already there is kept, so you can run it again.

- **Another model:** give a Stable Diffusion 1.x, 2.x or SDXL checkpoint: a file on your computer, or one on Hugging
  Face (its address, or `<owner>/<repo>/<file>`). Hotseat recognizes `.safetensors` files and starts from that
  kind's usual settings; for others, say `--like sd1.5`, `sd2` or `sdxl`. The model's page may recommend other steps
  and guidance.
- **Another build:** `--build cpu`, `vulkan` or, on Windows, `cuda12` (1 GB); `--tag latest` gets the newest
  release, `--program <path>` uses an sd-cli you built yourself.
- **Licenses:** SD-Turbo is free for personal use; commercial use needs Stability AI's license. SDXL's license lists
  uses that are not allowed. Vetting builds and models is [your responsibility](#adding-models).

To set it up by hand, start from [`examples/m4000-workstation/images.yaml`](examples/m4000-workstation/images.yaml).

`images.yaml` is read for every picture, so edits apply without a restart. Pictures are saved in `images/` (`images_dir`).

- **Desktop client:** pick an image model in the model box; each message is then a picture prompt, and
  the picture is the answer (click it to open the file). Image prompts aren't sent to the language models;
  the chat keeps its language model for when you switch back. Stop cancels the picture.
  **Save to…** under a picture copies it into a folder you pick; the dialog opens in the folder
  selected in the Files panel (a selected file's folder, or the project folder).
  The Seed field under the message is empty for a random seed; after each picture it holds the seed
  used, so sending again repeats it (with the same settings, the same picture) until you clear it.
- **Text added to every prompt** (`prompt_template` in images.yaml, Options › Models › Image models › Added to
  prompts): standing text for one image model, such as a style. It goes after the prompt, or around it where
  you write `{prompt}`: `photo of {prompt}, 35 mm, natural light`. The full prompt is shown with the picture
  (`revised_prompt` in the API's answer). It takes the place of a system prompt, which image models don't
  have: their text encoders match descriptions, they don't follow instructions.
- **Negative prompts** (what the picture should not show) work with models run at guidance (`cfg_scale`)
  above 1, such as `sdxl-1.0`; at 1 (`sd-turbo`) sd-cli skips the pass they steer, so Hotseat leaves
  them out and says so in the answer's `notes`. Each model may have a default (`negative_prompt` in
  images.yaml, Options › Models › Image models), used when a request gives none. In the chat, the Avoid field under the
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

| model | size | on the test machine (2026-12-16) |
|---|---|---|
| `sd-turbo` | 512×512, 1 step | GPU 9 s (6 s fast), CPU 19 s (8 s fast) |
| `sdxl-1.0` (with the fp16-fixed VAE) | 1024×1024, 20 steps | GPU ~10 min (28 s a step), CPU 41-49 s a step |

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
  Options › Harness shows and edits this system's value only. Fields that hold several values (runner
  lists, llama-server args, args per runner, a runner's args and environment, MCP arguments, environment
  and headers, background model names, the llama-server command) have a **…** button that opens them in
  a window, one value or flag per row (add, remove, reorder; runner names from a list). In the Runners
  table it appears when a cell is being edited (double-click).
- `config/models.yaml`: the registry. Each model has a Hugging Face `repo` + `file` (+ optional `mmproj` for
  vision and audio), or a local `path`, plus `ctx`, `vram_mb`, capability scores 0-10, and extra llama-server `args`.
  `runner` picks the llama-server build that runs it (below); `llama_server` (optional, may differ per system)
  gives a model its own program instead, the older way.
- `config/prompts.yaml` (Options › Models › System prompts): system prompts Hotseat adds to every chat request,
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
per model (Options › Runners › **Language model runners** and Options › Models › Language models › Runner do the same):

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
- **Getting runners: download or build.** Options › Runners › Language model runners › **Download or build…** (or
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
- **Rebuilding.** Options › Runners › Language model runners › **Rebuild…** (or `hotseat runners rebuild <runner>`) builds a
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

## Notes from a test machine

Hotseat is tested on an older workstation: two server CPUs with 24 cores in all, 128 GB of RAM and an
8 GB GPU of an older generation, on Windows and in WSL. Its settings, with the measurements behind them,
are in [`examples/m4000-workstation/`](examples/m4000-workstation/). What it showed that may help on
other machines:

- **MoE models on a small GPU.** Keep the expert weights in system RAM (`--n-cpu-moe 99`) and attention
  and the KV cache on the GPU, and add `--no-op-offload`: without it llama.cpp copies the experts to the
  GPU for every prompt batch, and prompts ran 4 times slower. On a GPU without fast fp16, the CPU cores
  did the experts' work faster than the GPU.
- **ik_llama.cpp on the CPU** read prompts about twice as fast as llama.cpp for the MoE models, generated
  as fast or faster, and left the GPU free. Its vision support failed on some models, which is what
  `vision_runner` is for. `hotseat runners bench` compares runners on your own machine.
- **Threads.** Generation is limited by memory speed: 8 to 24 threads made little difference, and using
  every hyper-thread made it much slower. One thread per physical core for generation (`-t`), more for
  prompts (`-tb`). On a two-socket machine, keeping the generation threads on separate cores helped
  (`patches/ik_llama.cpp/windows-cpu-affinity.patch`, for Windows).
- **Speculative decoding.** `--spec-type ngram-mod` checks guessed tokens copied from the chat, which
  halved the time to rewrite a file, with identical output. Multi-token prediction (Qwen4) helped with
  the GPU and cost time on the CPU.
- **WSL** reads models on a Windows drive slowly through mmap: `--no-mmap` made loads 4 times faster.
- **Windows GPU resets.** Windows resets a GPU when one step takes longer than 2 s (TDR; Event Viewer
  shows event 4101), and llama-server dies with it. On a slow GPU, a smaller physical batch (`-ub 128` or
  `-ub 512`) and encoding images on the CPU (`--no-mmproj-offload`) avoid it. Hotseat reports the crash
  with the end of the model's log and starts the model again on the next request.
- **Claude Code's first request** is a prompt of about 15k tokens, which takes minutes on a CPU-bound
  model; later turns reuse the cache.
- **Thinking.** Qwen3.5 models think before answering by default. The router has `--reasoning off`. For
  a main model, add `--reasoning off` to its `args`, or send `"chat_template_kwargs": {"enable_thinking":
  false}` per request.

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

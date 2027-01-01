# Local Forge — chat and fine-tuning for local models

A Rust app with a **Material 3 (Material You)** interface — the same design
system as on Pixel and in MUI. Training runs in a Python engine (`python/`):
the app starts it, shows live progress and sends commands
(pause / save / stop / profile).

```bash
local-forge run        # or just double-click local-forge.exe
```

The `--release` build is a windowed app: a double-click opens the window
without a black console. The working folder comes from `--project`, otherwise
the current folder, and when it has no `models/` and `database/` (a
double-click), the project root next to the exe.

Python is looked up as `python.exe` on PATH (a full path, not the bare string
“python”: the project root contains an empty file named `python`, and Windows
found that first). You can override it with `--python` or a `python.txt` file
next to the exe (one line with the path to `python.exe`).

## Screens

On the left is M3-style navigation: the logo, “New chat”, **Chat** (the main
screen), **Model hub**, **Training**, **Settings**, the **Workspaces**
section (each workspace lists its saved chats), the default workspace,
“Ungrouped” chats and a user card. Light theme by default; **Dark** and
**OLED** (true black) are available in Settings. On first launch a short
onboarding introduces the app, confirms the language detected from the system,
asks what you enjoy (chatting, experimenting or training) and sets starter
defaults for it, lets you pick the theme and requires model folders from LM
Studio or Ollama.
At least one model folder from those apps is required before setup can
finish; the **Model app required** step can re-scan after they are installed.
The onboarding text and buttons are English; the selected language is applied
to the app afterwards (Russian, English or Spanish). Existing installations
skip it. The bottom of the
Settings tab shows whether the Python dependencies are installed and lets you
install them or check again; settings are saved before that prompt appears.
Settings also has a **Loaded models** card showing what is in memory right
now — this Local Forge window (chat and training), Ollama, other
`llama-server`/`llama-cli` processes and other Local Forge training runs.

Chat history lives in `%APPDATA%\LocalForge\chats.json`. A chat started in a
workspace is saved there; with no workspace it goes to the default workspace.
Removing a workspace does not delete its chats — they move to **Ungrouped**.
Selecting a workspace opens its latest chat; **New chat** saves the current
one first. Titles come from the first user message and the sidebar shows the
last activity time. Every chat row has a pin button on the right: pinned chats
form the **Pinned** section at the top, and the same pin unpins them. Existing
chats without the field load as unpinned.

Python processes (chat engine, llama.cpp, Hugging Face) are started with
`CREATE_NO_WINDOW`, so no console windows appear. Loading is shown with an
indicator in the UI.

### Chat

- Models from `models/` (safetensors) and `models_gguf/` (GGUF), plus model
  folders from LM Studio and Ollama added during onboarding or in Settings.
  GGUF files are scanned in place; LM Studio folders are searched recursively,
  and Ollama manifests/blobs are read without copying anything. GGUF goes
  through **llama.cpp** (`llama_bin/llama-server.exe`): mmap loading, a KV
  cache across turns, streaming output — the fastest path on CPU. Q4 is
  offered first. If the llama.cpp build supports `-fa`, flash attention is
  enabled automatically (on failure the server restarts without it); threads
  are capped at physical cores — SMT heats the laptop without speeding up the
  step much.
- **A model can be larger than free RAM**: weights are loaded through mmap
  (`--load-mode mmap`, `--fit off`), pages are pulled from disk as needed —
  it works, just slower. If llama.cpp still cannot allocate memory, the
  context is halved automatically and a smaller batch is set; the status
  shows what is happening.
- **Split GGUF** (`name-00001-of-00003.gguf`) is shown as one model: the
  first shard goes into the list, llama.cpp picks up the rest itself.
- If a file is incomplete or incompatible, the chat says so directly: “the
  required tensors are missing, re-download the whole model”, not a generic
  “out of memory”.
- LoRA adapter from any `output*/` folder: attached to the base model. For
  safetensors models, transformers + `model_loader` is used (mmap/offload, so
  it does not run out of RAM).
- Launch parameters (a collapsible block): context, **KV cache type**
  (f16 / q8_0 / q4_0), threads, max tokens, temperature.
- **DFlash 2** (speculative decoding, GGUF via llama.cpp): a “DFlash 2”
  toggle in Launch parameters. It needs a draft model (`DFlash`/`DFlash2`
  GGUF) next to the main one: the app searches `models_gguf/` automatically,
  and you can pick the path manually. The engine passes
  `--spec-type draft-dflash2 -md <draft> --spec-draft-n-max 7`; without a
  draft file speculation silently stays off. GGUF needs a llama.cpp build
  with `--spec-type`; DFlash 2 does not apply to transformers.
- **Dory 2.0** (NVIDIA-Nemotron-Labs-Dory2.0-4B, looped architecture):
  a shared block of 24 layers repeats 1–4 times; “Loops” and “Loop KV cache”
  (per_loop / last_loop, or “from model”) appear in Launch parameters. The
  engine reads the architecture from the GGUF and picks the `llama_bin-dory2/`
  build by itself (llama.cpp from `shan18/nemotron-academia`,
  commit c7a2009), passing `--override-kv
  "dory2.num_loops=int:N,dory2.recurrent_kv_cache_mode=str:…"`.
  Regular models and GigaChat 4 use the previous `llama_bin/`.
- **Memory estimate** in Launch parameters and in the chat header: weights +
  KV cache (from layers / heads / context / KV type) + compute buffers,
  compared with free RAM or VRAM. The estimate is cached and updated in the
  background, so the GUI stays responsive; the pre-training check shows a
  similar figure (weights + activations + logits) on a separate line.
- Streaming output, a “Stop” button and a tokens-per-second counter.
- **Activity** on the empty new-chat screen: a 12-month heatmap of activity.
  Hover or click a day to see training minutes (CPU / GPU / CPU+GPU) and
  generated tokens broken down by the model you used. Stats live in
  the Local Forge app-data directory (`%APPDATA%\LocalForge\activity.jsonl`
  on Windows).
- The empty new-chat screen shows 4 random prompt buttons from a pool of **40**;
  click inserts a complete prepared prompt into the composer, not just a label.
  The set is re-rolled on every new chat/restart.
- The chat also works without a safetensors model — just pick a GGUF.

### Shared API over Radmin VPN

In the chat's “Parameters”, enable **“Share access to the current model”**.
The API starts automatically after the model loads and is available at
`http://<IP>:<port>/v1`, where the IP comes from the Radmin VPN adapter by
default (the “IP” field can be filled manually; empty = auto).

- the key is always `1`: `Authorization: Bearer 1` (or `X-API-Key: 1`);
- the model is `current-activated`;
- the client only receives the loaded model's name in the system prompt; the
  Local Forge persona and settings never leave the machine;
- supported: `GET /v1/models`, `POST /v1/chat/completions`, `stream: true`
  (SSE), CORS.

Example:

```bash
curl http://26.0.0.5:8000/v1/models -H "Authorization: Bearer 1"

curl http://26.0.0.5:8000/v1/chat/completions \
  -H "Authorization: Bearer 1" -H "Content-Type: application/json" \
  -d '{"model":"current-activated","messages":[{"role":"user","content":"Hello"}],"max_tokens":128}'
```

With the Python OpenAI SDK:

```python
from openai import OpenAI
client = OpenAI(base_url="http://26.0.0.5:8000/v1", api_key="1")
print(client.chat.completions.create(
    model="current-activated",
    messages=[{"role": "user", "content": "Hello"}],
).choices[0].message.content)
```

The API runs while Local Forge is open and a model is loaded; requests to one
model are processed sequentially. Key `1` and no HTTPS are for a trusted
Radmin network only: do not forward the port to the internet, and allow the
port in Windows Firewall for Radmin VPN.

### Projects

The **Projects** section in the left menu: the **+** button opens the system
folder picker (no console window). The project becomes active right away and
its path becomes the agent folder. Clicking a row again switches the active
project, the cross removes it from the list (files on disk are not touched).
The list and the active project are saved in settings.

### Chat modes: Agent, Think, Web

Agent is not a separate tab but a toggle under the composer: the same chat,
but the model can take actions. Think and Web sit next to it.

- **Agent** — the model reads and edits files in the project folder, runs
  commands and keeps going until the task is done. Tools: `list_dir`,
  `read_file`, `write_file`, `append_file`, `replace_in_file`,
  `run_command`, and with Web — `web_search` and `web_fetch`; all file paths
  are confined to the project folder. Progress is shown as a block right in
  the chat feed. The folder is set in the “Parameters” button in the chat
  header (the working folder by default).
- **Think** — if the model's chat template supports `enable_thinking`,
  native reasoning is enabled. Without a native mode (for example
  Gemma/Forge GGUF), Local Forge asks the model to put reasoning in
  `<think>...</think>` and splits the stream itself: reasoning goes to a
  collapsed block, and after `</think>` comes the final answer. Without
  Think enabled, the model may reason right inside the answer.
- **Web** — search before answering **and page reading**: the top links are
  opened, readable text is extracted from the HTML and inserted into the
  context (snippets remain only as hints). In Agent mode the model can call
  `web_fetch` for any link itself and read the whole page, not just the
  description. Engines: **DuckDuckGo, Bing, Google, Yandex** (selected next
  to the toggle). Google and Yandex often return a captcha without an API —
  then the app says so and shows Bing/DuckDuckGo results. No keys or accounts
  are needed; local/private addresses are blocked for `web_fetch`.
- **No timeouts**: the HTTP model request and `run_command` (up to 15
  minutes) wait as long as needed. A long file write is never cut off.
- The modes are saved in `%APPDATA%\LocalForge\settings.json` and survive a
  restart; `--tab agent` opens the chat with the agent already enabled.

### Mods and MCP

The agent's tool list can be extended by **MCP mods**. A mod is a folder in
the Local Forge app-data directory (`%APPDATA%\LocalForge\mods` on Windows)
with a `mod.json` manifest and an MCP server (JSON-RPC 2.0 over stdio).
Settings has a **Mods and MCP** card with the list of detected mods, an
“Open mods folder” button and **Create MCP example**, which scaffolds a
working echo/time server you can edit.

- Every MCP tool is offered to the agent as `mcp_<mod-id>__<tool>`; the tool
  list is rebuilt before every agent step, so new mods are picked up without
  restarting the app.
- You can ask the agent itself to create a tool: it calls `create_mcp_tool`
  with an id, description, JSON Schema and Python handler body; the tool is
  available on the next agent step and in later chats.
- Mods run as local processes with your user privileges. MCP server errors go
  to the chat log (`%TEMP%\local_forge_chat.log` on Windows).

See [MODS.md](MODS.md) for the manifest format, handler contract and the raw
MCP example.

### Headless core for mods

For mods that need chat, Hugging Face downloads or model management without
the UI, the release also ships `local-forge-core/` — a small headless program
with both a CLI and an MCP (stdio) server. It exposes only the essentials:
chat with a local model, HF search/download, and adding local model files. It
reuses the chat engine and `hf_tools.py`, needs a workspace with `llama_bin/`
for GGUF chat, and is documented in `local-forge-core/MCP.md`.

- MCP: `python lfcore.py mcp --workspace <dir>`
- CLI: `python lfcore.py --workspace <dir> chat --model <id>`
- MCP tools: `list_models`, `add_local_model`, `hf_search`, `hf_files`,
  `hf_download`, `load_model`, `chat`, `reset_chat`, `unload_model`.

### Model hub

The **Discover** feed is built from three sections, and it keeps **GGUF
only** — those models can actually be downloaded as a list of files and run
in the chat:

1. **Fresh author releases** — up to three latest GGUF from Hugging Face. The
   author is set in settings (default `YoSaNoo`), with a blue checkmark next
   to the name so you can see it is the right account.
2. **Quants** — switched in settings:
   - “Fit your hardware” (default) — fresh GGUF from Unsloth; the app reads
     shard sizes (`-00001-of-000NN`), adds them up to the real quant weight
     and takes the best-quality one that fits the budget. The budget is
     computed from free RAM and the CPU thread count (about 1.25 GB per
     thread); the header shows `RAM free / total` and `CPU`.
   - “Unsloth” — just the three latest Unsloth GGUF repositories.
3. **Popular on Hugging Face** — by downloads, GGUF only as well.

- The hub header is pinned: the list on the left and the card on the right
  scroll independently, so the title, search and switches stay put and the
  file/README never overlap.
- A result row: logo, name (full name in the tooltip), author with a
  checkmark, quant and weight, likes/downloads and update age. New releases
  are marked with a dot.
- The right card: name, author with a checkmark, coloured tags, metadata
  (updated, created, likes, downloads, library) and **quant** selection, as in
  Unsloth: `-00001-of-000NN` shards are merged into one option (`UD-IQ1_S`,
  `Q4_K_M`, `BF16`…), each showing the total weight. “Download” pulls all
  shards of the selected quant; for repositories without GGUF, file selection
  remains.
- README renders as markdown: headings, lists, links, code — links open in
  the browser.
- The file list now includes `.gguf` (the extension used to be lost and
  downloading answered “no suitable files”). Downloading split quants was
  tested on a repository with three shards.

### Training

On the left is the full setup, on the right **“Launch preview”**: model,
dataset, method, LoRA r, context, batch/accum, LR, optimizer, hardware, free
RAM and check status. At the bottom are “Check” and “Start training”.

1. **Settings — the full training config.** Model, dataset, validation,
   identity, output folder; epochs, LR, grad norm, warmup, context, samples,
   batch, grad accumulation, save step; LoRA r/alpha/LoRA+, lora/full mode;
   load profile, optimizer, dtype, AMP and AMP dtype, gradient
   checkpointing, QLoRA, LISA; length grouping / packing / cache; KD
   distillation (teacher soft targets); replay, KL anchor, SFT/ORPO; expert
   flags (attn, Liger, compile, extra arguments). An empty field means “let
   main.py's auto-plan decide”. On launch, values are filled in from the
   auto-plan for your hardware.
2. **Custom command.** At the top you can paste a line like
   `python main.py --model models/gemma_base --epochs 2 --packing` — the
   flags are parsed and fill the form (native main.py names are supported,
   as well as `--data`/`--out`). Unknown flags go to “extra arguments”; after
   applying, the hardware check runs right away. The auto-plan does not
   overwrite the entered values.
3. **Training** — step/total, progress bar, ETA, loss / LR / RAM / threads /
   profile cards, a log, and a control panel at the bottom.
4. **Done** — a summary, the path to the adapters, “Open folder” and “Try
   again” buttons.

The theme is **Light**, **Dark**, or **OLED** (true black); choose it in
Settings. The first-launch onboarding also offers the same three choices.

## CPU acceleration: what was borrowed from colibri

colibri is a C engine for **MoE models**: experts live in VRAM/RAM/disk, the
router decides where to read from, with prefetch and int4. For dense Gemma
through transformers this does not apply directly. What was ported in spirit:

- **GGUF + mmap via llama.cpp** — a heavy model is computed on the CPU from a
  memory-mapped file, without loading all weights into RAM;
- **KV cache across turns** — llama-server does not re-read the history;
- **streaming output** and stopping mid-word;
- **quantization choice** — Q4 instead of F16 where speed matters;
- for safetensors — mmap/offload from `model_loader` (the same “do not hold
  everything in RAM” principle).

Not ported: expert tiering across devices, routing, MTP speculation — those
are parts of specific MoE engines, not universal knobs.

## Pre-launch check

Before training, the app runs `python/forge_plan.py` — the same hardware and
planning code as the trainer (`hardware.py`, `memory_plan.py`) — and checks
every setting against it:

- **paths**: model and `*.safetensors`, tokenizer, dataset (first JSON line),
  output folder, ORPO file;
- **memory**: weights vs RAM/VRAM, activation estimate from context and
  batch, logits size (vocab × tokens), disk-stream mode;
- **context**: not above the model's `max_position_embeddings`, compared
  with the auto-plan recommendation;
- **precision**: bf16 on CPU (AVX512-BF16), fp16 on CPU, QLoRA without CUDA;
- **features**: flash-attn, Liger, torch.compile without a compiler, ORPO +
  packing;
- **data**: average dialogue length with packing (whether a window is enough).

The result is a list with levels: error / warning / ok. **On errors the
“Start training” button does not launch the process** and shows what to fix.
If settings changed, the check runs again before launch.

## Design: Material You

The interface is Material 3 (Material You): the colour scheme is derived
entirely from one seed colour, the shapes are tonal pills and cards.

- `src/color.rs` — dynamic M3 scheme: primary/secondary/tertiary, surface
  containers, inverse roles. Tones 0–100, as in the specification.
- `src/theme.rs` — Material You components: filled/tonal/outlined/text
  buttons — 40 px pills with a hover state layer; segmented buttons and a
  52×32 switch; radius-8 chips; 20–24 cards; 28 dialogs; input fields —
  filled `surface_container_highest` with a bottom indicator.
- `src/gui.rs` — a 56 px top app bar with a round tonal LF mark; a
  navigation drawer with a `secondary_container` pill on the active item; an
  extended “New chat” FAB in `primary_container`; theme swatches — 32 px
  circles.
- Chat: a tonal badge, a 50 px headline, 4 random assist chips from a 40-prompt
  pool (a click inserts the full prompt into the composer), bubbles with one
  cut corner, a 28 composer capsule and a round send FAB.
- Text: Roboto Medium for headings and labels, Roboto Mono only for
  metadata. Fonts are embedded in the exe (`assets/fonts/`), so the look is
  the same on any system. Icons are Material Symbols Rounded (a 5 KB subset
  with only the needed glyphs), not hand-drawn strokes.

## What's inside

```
local-forge.exe      the built app
python/              a copy of the fine-tuning engine (main.py, trainer.py, ...)
src/                 theme.rs, gui.rs, parse.rs, runner.rs, ...
```

`python/` is a snapshot of the files from the project root at build time. If
you edit the engine in the project root, point to it explicitly:
`--engine "C:\...\Forge Learning AI"`.

## Building

```bash
cargo build --release
copy target\release\local-forge.exe .
```

## Commands

```bash
local-forge doctor                    # hardware + auto-plan
local-forge run                       # settings window, then training
local-forge run --start               # start training right away
local-forge checkpoints --out output_model
```

`run` flags:

| flag | meaning |
|---|---|
| `--model`, `--data`, `--out` | model, dataset, output folder |
| `--preset` | `game` / `work` / `max` / `turbo` |
| `--max-samples`, `--max-length`, `--batch-size`, `--grad-accum` | same as in main.py |
| `--lora-r`, `--lora-alpha` | LoRA parameters |
| `--group-by-length`, `--packing` | padding modes |
| `--kd`, `--kd-weight`, `--kd-top-k` | distillation: KL over the teacher's top-k probabilities (needs a dataset with a `soft` field) |
| `--start` | skip the settings screen |
| `--tab chat\|agent\|train\|download\|settings` | which tab to open |
| `--theme light\|dark\|oled` | colour theme |
| `--plain` | no window: stream output to the terminal |
| `--tui` | the old terminal dashboard |
| `--project`, `--engine`, `--python` | working paths and interpreter |
| `-- ...` | any other main.py arguments as-is |

If the window cannot be opened (SSH/no display), the app switches to terminal
mode by itself.

### KD distillation

For a dataset from `distill/run_distill.py`, use `train_distill.kd.jsonl.gz`:
each line holds a regular dialogue plus `soft` — the teacher's top-k
probabilities. In “Data and modes”, tick **“KD distillation”**, set the KL
weight (0.5 by default) and top-k (8). Packing is disabled automatically in
this mode: soft targets are tied to token positions.

The trainer maps teacher tokens to the student's first token, normalizes
top-k and adds `KL(teacher || student)` to the regular CE. It works on top of
LoRA, LISA, AMP and CPU training; `KD: ...` appears in the log.

A note on context: teacher reasoning is often longer than `max_length`. In
KD mode the dataset first drops `<think>...`</think> and keeps the final
answer, and if the answer does not fit either, it skips the sample (with a
warning) so it does not train on a truncation. For long answers, raise
“Context” to 1024–2048 or generate the dataset with `--max-answer-tokens`.
The system prompt in distill data matches the Local Forge chat prompt.

## Control during training

| item | action |
|---|---|
| game / work / max / turbo | load profile on the fly (threads within physical cores) |
| Pause / Resume | pause and resume |
| Save | checkpoint now |
| Stop | stop cleanly and save |

In terminal mode (`--tui`) the same actions are on keys: `1–4`, `p`, `s`, `t`,
`x`/`q`, `Ctrl+C`.

## How it works

1. The app builds the command `python python/main.py ...` and runs it as a
   child process in the working folder (`PYTHONUNBUFFERED=1`, so output is
   not buffered in blocks).
2. Two threads read stdout/stderr; the parser extracts step, loss, LR, RAM,
   epoch, the step plan and errors.
3. The GUI updates from a message channel; buttons write commands to the
   child's stdin.
4. `doctor` runs `hardware.py` + `memory_plan.py` and prints the auto-plan.

## How it differs from Unsloth and MUI

Unsloth replaces the training loop itself with Python. MUI is a React
component library for Material Design. Here training stays the same
(transformers + PEFT + torch), while the Material interface and controls are
written in Rust: the app does not duplicate the settings selection logic —
Python still computes it (`--auto`).

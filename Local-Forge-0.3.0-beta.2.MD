# Local Forge 0.3.0-beta.2 — change journal

This records everything added to the project after the 0.2.0-beta.1 public
beta. Format: what was added, why, how to enable it, and what its limits are.
The journal covers the current 0.3.0-beta.2 development branch; 0.3.0-beta.1
changes remain below as history.

Start date: 2026-11-28.

---

## 1. Model selection without auto-load

### Before
Picking a model in the chat menu immediately sent `load` to the engine.
Context, threads, KV cache and adapter could not be changed before loading.

### After
- Selecting a model only remembers it and sets the chat to `Unloaded`.
- The old engine is shut down when the model changes, so a `Ready` status
  cannot refer to a different model and RAM is freed.
- A **“Load model”** button appears in the composer row.
- The **“Parameters”** dialog still has a “Load model” button — change
  settings first, then load.
- Hub → “Use model” goes through the same path (`Chat::select_model`).
- While a model is loading, generating or running an agent, switching models
  is ignored.

### Files
- `src/chat.rs` — `select_model()`, `unload()`, the load button.
- `src/gui.rs` — the hub uses `select_model()`.
- `src/i18n.rs` — the “Pick a model above.” hint.
- test `selecting_model_waits_for_explicit_load`.

---

## 2. Experimental lazy MoE mode (Gemma 4 E2B and similar)

### Idea
Like Edge0 (streaming MoE inference): do not keep all expert weights in RAM.
At each layer the router picks top-k experts, and only their weights are read
from safetensors on demand. The remaining experts stay on SSD. Weights that
were read go into a bounded LRU cache; old ones are evicted.

**This is deliberately experimental:** many small SSD reads, the page cache
and the CPU run at their limits. The goal is to test the approach and get a
working base; predicting the next experts (like the trained router in Edge0)
is not implemented yet.

### How to enable
**Settings → Chat → “MoE: load only the experts in use (experimental)”** or
in chat: **Parameters → the same checkbox**. Both places change one value and
save it.

The setting is saved in `%APPDATA%\LocalForge` (`chat_moe_lazy`). It applies
on the next model load and works for both paths: transformers (safetensors)
and GGUF (llama.cpp).

The expert cache size is the `LOCAL_FORGE_MOE_CACHE_MB` environment variable
(default ~25% of free RAM, no more than 2048 MB and no less than 256 MB).

### What happens technically
1. The GUI sends a `load` command with `"moe_lazy": true` to `chat_engine.py`.
2. `TransformersBackend` passes the flag into
   `model_loader.load_model_auto(..., moe_lazy=True)`.
3. The loader checks the config (`num_experts`, `num_local_experts`,
   `n_routed_experts`, `moe_intermediate_size`, etc.).
4. The model is built on the meta device; all **non-expert** weights are
   substituted through mmap.
5. Expert modules (`*Experts` with `gate_up_proj`/`down_proj` — Gemma 4 MoE,
   Qwen2/3-MoE, Mixtral, etc.) **are not populated at all**. Instead their
   `forward` is replaced with a streaming one:
   - the same `top_k` is computed as in the stock router;
   - for each called expert only its slice `gate_up_proj[e]` / `down_proj[e]`
     is read (or the separate `gate_proj/up_proj/down_proj` in the old
     checkpoint format);
   - the layer math repeats the stock one (verified by comparing logits).
6. The weights read are put into `_StreamExpertCache` — an LRU with a byte
   limit. On overflow old tensors are dropped and memory is freed.
7. If the architecture is not recognized, the old fallback mode is used:
   mmap + dropping expert pages after generation.
8. The `ready` event `info` gains `moe_lazy: true` and `moe_stream: true`.

### GGUF branch (Qwen3-MoE and other MoE in GGUF)
llama.cpp already loads GGUF through mmap and touches only selected experts,
so this experiment is different:
- with the setting on, `--no-warmup` is added (warmup does not read the weights
  of all experts at startup);
- after each reply the pages are dropped:
  - **Windows** — `EmptyWorkingSet` for the `llama-server` process
    (evicts the whole working set, not just the experts);
  - **Linux/macOS** — `posix_fadvise(POSIX_FADV_DONTNEED)` for the GGUF file
    (drops the model's page cache specifically);
- the model status gets a `MoE mmap` tag.

Verified on the existing GGUF (Forge-1-E2B-Q4_K_M): loading without warmup,
two replies in a row, page drop between them, the process stays alive, the
working-set RSS drops to ~0 MB, the next generation works.

### Limits (important)
- Architectures with a `*Experts` module and `gate_up_proj`/`down_proj` are
  supported. Exotic MoE with a different layout still use the fallback path.
- There is no next-expert-set prediction: the cache warms up only from actual
  calls. The first token and topic changes will read a lot from SSD.
- The mode is incompatible with a LoRA adapter (automatically disabled when
  an adapter is set) and with 4-bit GPU (bitsandbytes).
- Not used in training.
- Works with safetensors (transformers) and GGUF (llama.cpp). On Windows the
  GGUF branch evicts the whole `llama-server` working set, not just experts;
  the KV cache goes to the pagefile too — the heaviest variant.
- Speed on a real large MoE model has not been measured; on CPU it is
  expected to be slow, but RAM is bounded by the cache rather than the number
  of experts.

### Files
- `python/model_loader.py` — `_is_moe_config()`, `_stream_specs()`,
  `_StreamExpertCache`, `_make_stream_forward()`, `trim_expert_pages()`
  (fallback path), the `moe_lazy` parameter.
- `python/chat_engine.py` — `TransformersBackend(moe_lazy=...)`, disabling
  under LoRA, parsing `moe_lazy` from the `load` command;
  `GgufBackend(moe_lazy=...)`, `--no-warmup` and `_trim_pages()` after a reply.
- `src/chat.rs` — the `moe_lazy` field, passed into `load`.
- `src/settings.rs` — `chat_moe_lazy`.
- `src/gui.rs` — the checkbox in Settings and in the chat's Parameters.
- `src/i18n.rs` — RU/EN strings.

### Next (candidates)
- Next-expert-set prediction (a trained or heuristic router) and async
  prefetch, like Edge0.
- A per-layer “hot expert” cache instead of a global LRU.
- Support for other MoE layouts (DeepSeek, GPT-OSS, Llama 4, etc.).
- A cache size setting in the GUI.

---

## 3. Project root detected upwards through folders

### Before
Running `target/release/local-forge.exe` from its own folder made the app
treat `target/release` as the working folder. The hardware check reported
`models/gemma_base` and `database/train_all.jsonl` as missing although they
were in the project root.

### After
`workspace()` now looks for `models/` or `database/` not only in cwd and one
folder up, but up to 6 levels — both from cwd and from the exe folder. So the
exe in `target/release` and the exe in `Learning on CPU` find the project root
equally.

A fresh exe is also placed in the usual spot
`Learning on CPU/local-forge.exe`; the old one (11.11.2026) is kept as
`local-forge-11.11.2026.exe.bak`.

### Files
- `src/main.rs` — `find_project()`, updated `workspace()`.

---

## 4. Streaming experts in training (experiment, LoRA only)

### Added
The same mechanism as in chat now works in the trainer:
- the **“MoE: stream experts from SSD (experimental, LoRA only)”** checkbox
  in the “Precision, memory and hardware” block;
- the `--moe_lazy` CLI flag (main.py → TrainingConfig.moe_lazy);
- the loader keeps expert weights on disk, forward reads only the ones the
  router selected.

### How backward works
Since the base is frozen (LoRA), expert weights do not need gradients.
`_StreamLinear` (an autograd.Function) was added:
- forward: `linear(x, W)`, W is read from the cache or disk;
- backward: W is **not kept in the graph**, it is read again, and only
  `grad_x = grad_out @ W` is computed.
So the cache stays bounded during training too instead of growing step by step.
Gradient checkpointing is compatible — on recompute the experts are read again.

### Limits
- `tune_mode = "lora"` only. With `full`/GaLore the mode is switched off
  automatically (expert weights stay meta and would not train).
- Incompatible with `torch.compile` — when both are on, the mode is disabled.
- 4-bit GPU (QLoRA NF4) is incompatible: normal loading is used.
- Every step reads experts from SSD: training will be **very** slow,
  especially with gradient checkpointing (double reads). This is an experiment.
- Cache size — `LOCAL_FORGE_MOE_CACHE_MB` (as in chat).

### Verification
On a mini Qwen3-MoE (2 layers, 8 experts, stacked checkpoint):
- loss and LoRA gradients with `moe_lazy=True` match normal loading:
  `dloss = 0.0`, `grad maxdiff = 0.0`;
- checked both without checkpointing (input gradients) and with gradient
  checkpointing;
- one real `loss.backward()` step passes, all LoRA gradients are finite.

### Files
- `python/model_loader.py` — `_StreamLinear`, streaming forward.
- `python/trainer.py` — compatibility checks, passing `moe_lazy`.
- `python/config.py` — `moe_lazy`.
- `python/main.py` — `--moe_lazy`.
- `src/main.rs` — the `Launch.moe_lazy` field, CLI and arguments.
- `src/gui.rs` — the checkbox in the training form, flag parser.
- `src/validate.rs` — settings mirror.

---

## 5. “Required resources” window at startup

### Why
Python may not be where you expect: on this machine all Python lived in the
Hermes-Agent venv, and after PyPath was closed the dependencies disappeared.
Previously the app simply could not start the engine. Now at startup the GUI
checks the environment in the background and, if something is missing, opens
a separate window asking to install the resources.

### What is checked
`src/setup_check.rs` runs `python -c` with `importlib.util.find_spec`
(without importing torch, fast):
- the interpreter starts;
- the modules `torch`, `transformers`, `peft`, `safetensors`, `psutil` exist;
- if torch exists — it is imported and CUDA is checked:
  `torch.cuda.is_available()`, `torch.version.cuda`, the GPU name;
- `llama_bin/llama-server(.exe)` exists for GGUF.

### What the window shows
- the path to the found Python or the launch error;
- a list of missing modules;
- PyTorch CUDA status: version and GPU name, or a warning that torch is
  CPU-only;
- a llama-server warning;
- buttons: **Download Python** (python.org), **Install dependencies** (runs
  `setup.bat` / `setup.sh` in a separate terminal), **How to enable GPU**
  (pytorch.org), **Check again**, **Open settings**, **Close**.

The window also opens when GPU is selected and `torch.cuda.is_available()`
returned `false`.

The check does not block the GUI start: the window appears after the splash.
A repeated check resolves Python again and sees `<ws>/.venv` created by the
setup script. A custom path can be set in Settings → Paths (`python.txt` next
to the exe or the Python field).

### Files
- `src/setup_check.rs` — the background check.
- `src/gui.rs` — `SetupState`, the window, buttons, starting setup.
- `src/main.rs` — `resolve_python` now also looks at `<ws>/.venv`.
- `src/i18n.rs` — RU/EN strings.

---

## 6. CPU / GPU selection

### Added
A shared setting **Settings → Device → Auto / CPU / GPU**. One for the whole
project: it applies to chat and training.

- **Auto** — for training CUDA when available, otherwise CPU; for chat CPU
  (conservative, so a 9B model does not run into 8 GB VRAM).
- **CPU** — CPU forced.
- **GPU** — CUDA forced.

The “Device” card shows CUDA status (version, GPU name or “PyTorch CPU-only”)
and has a **“Check environment”** button that re-runs the check from the
resources window.

CLI: `--device auto|cpu|cuda`; config: `config.device`.

### Chat
- transformers: with GPU the model is moved with `model.to("cuda")` after
  loading; if `torch.cuda.is_available() == False` — a clear error asking to
  install a CUDA PyTorch build / driver. MoE streaming is disabled on GPU.
- GGUF: if `ggml-cuda.dll`/`libggml-cuda.so` is next to `llama-server`,
  `-ngl 99` is added; otherwise a warning and CPU (the release llama.cpp build
  is CPU-only).

### Training
- `--device cuda` without CUDA → `SystemExit` (no silent fallback).
- `--device cpu` — even if CUDA is present.
- An mmap model is not moved to GPU: `--quant4 on` or a model smaller than
  VRAM is needed; the trainer logs this.

### Limits
- A CUDA PyTorch build is required (on Windows `pip install torch` usually
  gives CUDA; Linux `setup.sh` installs a CPU build — reinstall manually for
  GPU).
- For GGUF a CUDA llama.cpp build is required; the current `llama_bin` is
  CPU-only.
- The “GPU” setting without a driver/build does not “cheat” or silently fall
  back to CPU — it errors.

### Files
- `src/settings.rs` — `device`.
- `src/gui.rs` — the “Device” card, passing it to chat/training.
- `src/chat.rs` — `device` in the `load` command.
- `src/main.rs` — `Launch.device`, `--device`.
- `python/config.py`, `python/main.py`, `python/trainer.py` — device choice.
- `python/chat_engine.py` — GPU in transformers and `-ngl` in GGUF.

---

## 7. GigaChat 4 support

### What architecture it is
GigaChat 4 is a hybrid MoE from Sber: 37B-A4B and 708B-A41B, 32/64 layers,
Gated DeltaNet (GDN) and MLA with DeepSeek Sparse Attention (DSA) alternating,
192/256 experts, 8 active + 1 shared, context up to 1M. HF checkpoints
(`ai-sage/GigaChat4-*`) come with `trust_remote_code` and FP8.

### Added
- **HF/transformers:** `model_loader` now passes `trust_remote_code=True` to
  `AutoConfig`/`AutoModelForCausalLM` (`from_pretrained` and `from_config`).
  This is needed for the custom `modeling_gigachat4.py`; without the flag
  loading failed on an unknown architecture.
- **GGUF:** a Windows CPU build of `llama-server` from llama.cpp draft PR
  **#32767** (commit b7d68b6, branch `pr-32767`). The binary knows the
  `gigachat4` architecture; the old `llama_bin` is kept as
  `llama_bin-cpu-old`, the new one is in `llama_bin/llama-server.exe`.
- For files with `gigachat` in the name the engine automatically adds:
  `--jinja`, `--reasoning-format deepseek`, `-np 1`
  (hybrid GDN layers are faster with a single slot).
- **VRAM mode (Edge0 approach):** for GigaChat 4 and with the MoE checkbox on,
  `--cpu-moe` is always added (all expert weights stay in RAM/on disk;
  attention and dense layers go to GPU). After each reply the model pages are
  evicted so experts do not accumulate in RAM. With a CUDA llama.cpp build
  this gives `-ngl 99 --cpu-moe`: attention in VRAM, experts in RAM/SSD. The
  current `llama_bin` is a CPU build, so the CPU path runs in practice, no
  VRAM.
- If the llama.cpp build does not know `gigachat4`, the engine prints a clear
  hint about PR #32767 instead of a bare `unknown model architecture`.

### VRAM/SSD policy
- `LOCAL_FORGE_MOE_TRIM=auto|always|never` (default `auto`). `auto` drops
  pages only when RAM ≥90% or free <1.5 GB, no more than once a minute;
  `never` — never. This keeps SSD from re-reading experts after each reply
  and heats less.
- The new `llama-server` (PR #32767 + patch) got `POST /evict-experts`: it
  evicts only host `*_exps` tensors through `OfferVirtualMemory` (Windows) or
  `madvise(MADV_DONTNEED)` (Linux/macOS). The KV cache, attention and
  embeddings stay in memory. The patch and instructions are in
  `Learning on CPU/tools/llama-gigachat4/`.
- GigaChat 4 is always loaded with `--no-warmup`, so startup does not read
  the weights of all experts from disk.
- Expert cache size: `LOCAL_FORGE_MOE_CACHE_MB` (default ~25% RAM).

### Limits
- Support in llama.cpp is still a **draft PR**, not in stable/master. Official
  builds (and the Linux CI, which downloads the official ubuntu-x64) will
  **not load** GigaChat 4 — a build from the PR is needed.
- 37B FP8 ~40 GB, 708B — hundreds of GB; not runnable on 16 GB RAM / 8 GB
  VRAM. The practical path is GGUF Q4 37B (~23 GB) on a machine with more
  RAM/GPU.
- The llama.cpp build was made with MinGW (GNU 16.2.0) with
  `_WIN32_WINNT=0x0A00`; CUDA is not included in it, CPU only.
- MTP/DFlash2 speculative decoding was not enabled; plain inference only.

### Verification
- `llama-server --version` → `1.0.0-dev (build 1501, commit b7d68b6e)`.
- The string `gigachat4` was found in the binary.
- The new build was checked on the existing dense GGUF
  (`Forge-1-E2B-Q4_K_M`): health 200, generation works.
- GigaChat 4 itself was not downloaded (23 GB for 37B Q4 and the RAM
  requirements); loading the architecture was not tested live.

---

## 8. CPU+GPU experiment in training (`--cpuandgpu`)

### What it is
The `--cpuandgpu` flag (and the “CPU+GPU: some layers on GPU, some on CPU”
checkbox in the “Precision, memory and hardware” block) splits the model
through `accelerate.device_map`: some layers stay on CPU, some go to GPU.
The batch goes through the layers sequentially; this is **not** two
simultaneous forwards, but a pipeline with activations passed between
devices.

### How the split is chosen
- GPU budget: ~85% of free VRAM at load time;
- CPU budget: ~80% of available RAM;
- `device_map="auto"` + `max_memory`, `USE_HUB_KERNELS=NO` (no triton on
  Windows, and liger hub kernels are not needed for device_map).

### Limits
- LoRA only. With `tune_mode != "lora"`, `torch.compile`, MoE streaming on or
  `device=cpu` the mode is switched off automatically.
- A CUDA PyTorch build is required. 4-bit/quant4 with split is not used.
- Slower than pure GPU, faster than CPU — useful when the model does not fit
  into VRAM.
- Resume/checkpoint with mixed-device weights is experimental.

### Measurement (random Qwen3 1.64B, LoRA, 1 step, bf16)
| Mode | Step time |
|---|---|
| CPU-only | 1.56–1.78 s |
| GPU-only | 0.12–0.19 s |
| Manual split 50/50 | 0.99 s |
| accelerate split, GPU budget 2 GiB | 0.50 s |

Conclusion: the split is ~1.5–3x faster than CPU, but 3–8 times slower than
pure GPU. So the flag only makes sense when VRAM is short.

### Files
- `python/config.py` — `cpuandgpu`.
- `python/main.py` — `--cpuandgpu`.
- `python/model_loader.py` — the `device_map` + `max_memory` branch.
- `python/trainer.py` — compatibility checks, `_place_model` for the split.
- `src/main.rs`, `src/gui.rs` — the flag and the checkbox.

---

## 9. transformers hub kernels and stop during loading

- In `main.py`, `trainer.py`, `chat_engine.py` and `model_loader.py`,
  `USE_HUB_KERNELS=NO` is set before importing transformers. Otherwise
  transformers 5.x on CUDA pulls `kernels-community/activation` and liger
  kernels, spams
  `WARNING:kernels._internals._versions:You are using version 1 ...`
  and can hang for a long time during initialization — it looks like
  “training does not start”.
- `_start_listener()` is now called at the start of `train()`, before loading
  the model. `stop`/`pause` sent during a long load are no longer ignored:
  after loading the trainer sees `stop_requested` and exits without training.

---

## 10. GPU training on 8 GB: 4-bit QLoRA

For Gemma 4 E2B (10.2 GB bf16) on an RTX 5050 Laptop 8 GB the path
`--device cuda --quant4 auto` was verified:

- `bitsandbytes 0.50.2` (Windows wheel) + CUDA PyTorch 2.11/cu128;
- NF4 loading: ~16 s, **6.74 GB VRAM** (including buffers), process RAM
  ~1.6 GB;
- AMP is off for QLoRA (bnb computes in bf16), GradScaler is not needed;
- 3 training steps passed, loss is printed, the LoRA adapter is saved.

This is the practical GPU analogue of “mmap” when VRAM is short: weights sit
in 4-bit in VRAM instead of fully in bf16. `--cpuandgpu` is worse for such a
model — it loads all weights through `from_pretrained` and splits the layers.

Limits: 8 GB is tight; on OOM reduce `--max_length` (for example 512),
`--batch_size 1`, enable gradient checkpointing (on by default).

---

## 11. OpenCode bridge (MVP)

`python/opencode_proxy.py` was added — a local OpenAI-compatible proxy between
OpenCode and Local Forge:

- OpenCode connects to `http://127.0.0.1:8765/v1`;
- `/v1/models` returns `current-activated` immediately, without starting the
  model;
- on the first `/v1/chat/completions` the proxy opens `local-forge.exe`,
  waits for the model to load and forwards the request to the Local Forge API
  (`:8000`);
- SSE streaming is preserved;
- when launched without a GUI it edits `settings.json` (`chat_api=true`) so
  the API starts after loading;
- the key is fixed `1`; ports and the exe path are configurable by arguments.

Files: `python/OPENCODE_PROXY.md`,
`python/opencode_local_forge.example.jsonc`,
`python/start_opencode_proxy.bat`.

---

## 12. Qwen4 (Qwen4-35B-A3B)

Qwen4 architecture support was added.

**GGUF:**

- `chat_engine` detects `qwen4` in the file name and enables:
  `--jinja`, `--reasoning-format deepseek`, `-np 1`, `--no-warmup`,
  `--cpu-moe`.
- It looks for a separate PLE/engram table next to the model and in
  `engram/ple/ngram`, and passes it in `--ple` (Q8_0 first, otherwise BF16).
- The current `llama_bin/llama-server.exe` knows `qwen4exp` and supports
  `--ple`.
- The HF model is split into two GGUF shards; Local Forge picks the first.

**Transformers:**

- `transformers` raised to `5.26.0`, `tiktoken` and `xgrammar` added.
- `model_loader` for Qwen4 takes the nested `text_config` and loads
  `Qwen4MoeForCausalLM` through `AutoModelForCausalLM`.
- Limitation: the PLE/ngram table of Qwen4-35B-A3B is ~90 GB and sharded; the
  mmap loader does not merge it. For 35B the practical path is GGUF;
  transformers suits text/small Qwen4.

---

## 13. Guides tab

A separate **Guides** tab (`Tab::Docs`) was added with built-in step-by-step
material. The texts live in `python/docs/*.ru.md` and `*.en.md` and are
embedded into the exe through `include_str!` (`src/docs.rs`).

The first guide is “What to do if the NVIDIA GPU does not work on a laptop?”.
The card has a **“Check GPU and driver”** button:

- `python/nvidia_check.py` finds the NVIDIA GPU through WMI/PowerShell and
  `nvidia-smi`;
- shows the installed driver version;
- queries the latest version for the PCI Device ID from the NVIDIA GFE service;
- shows whether the driver is current and a button to open the official page.

The check runs in the background and does not block the GUI.

---

## 14. exe signing (local)

`sign_exe.ps1` creates a self-signed code-signing certificate
`CN=Local Forge Dev` in `Cert:\CurrentUser\My`, imports the public part into
`CurrentUser\Root` and `TrustedPublisher`, and signs:
`Learning on CPU\local-forge.exe`, `target\release\local-forge.exe`,
`llama_bin\llama-server.exe`.

```powershell
powershell -ExecutionPolicy Bypass -File .\sign_exe.ps1 -Create -Trust
Get-AuthenticodeSignature "Learning on CPU\local-forge.exe"
```

Limits:
- the certificate is self-signed: other machines/users do not trust it;
- a public release needs an Authenticode certificate from a CA;
- the signature disappears after each exe rebuild — sign again;
- signing **does not change** requestedExecutionLevel; the manifest stays
  `asInvoker`.

---

## Verification

- `cargo test --all-targets` — 18 passed (as of writing).
- `python -m py_compile model_loader.py chat_engine.py` — OK.
- Streaming mode was checked on a built mini-MoE (Qwen3-MoE, 8 experts,
  2 layers) in both checkpoint formats — packed 3D and per-expert: logits
  match normal loading (maxdiff ≤ 6e-8), the cache fills and is bounded.
- Training: loss and LoRA gradients with streaming experts match normal
  loading (dloss = 0, grad maxdiff = 0), including with gradient checkpointing.
- Speed and RSS on a real large MoE model have not been measured yet.

---

## 15. Dory 2.0 (NVIDIA looped model)

### What it is
NVIDIA-Nemotron-Labs-Dory2.0-4B is a GDP + attention hybrid whose shared
block of 24 layers repeats 1–4 times (`n_recurrent_loops`). Attention KV cache
exists only for `*` layers (6 of 52 in this model); in `last_loop` mode the
loops share one cache (memory as with one loop).

### How it was added
- **llama.cpp:** branch `shan18/llama.cpp`, `nemotron-academia`, commit
  `c7a2009584dce855eb7dece379010e89f1ceb521`. A Windows CPU build was made
  (MinGW/Ninja) → `llama_bin-dory2/` with MinGW runtime DLLs.
- **Build selection:** `chat_engine.find_llama_server_for(arch)` reads
  `general.architecture` from the GGUF; `dory2`/`qwen4exp` → `llama_bin-dory2`,
  `gigachat4` and others → `llama_bin`. There is a check that the binary
  knows the architecture (a string in the file), otherwise a clear error.
- **Loops:** `GgufBackend` accepts `dory_loops` and `dory_kv_mode` and passes
  `--override-kv "dory2.num_loops=int:N,dory2.recurrent_kv_cache_mode=str:…"`.
- **GUI:** in Launch parameters Dory models show “Loops” (from model /
  1..max_loops) and “Loop KV cache”; settings are saved in `settings.json`
  (`chat_dory_loops`, `chat_dory_kv_mode`).
- **Memory:** the estimate takes the loop count and `last_loop` into account
  (KV only on attention layers via `layer_pattern`).
- **Verification:** Dory2.0-4B-Q4_K-small loaded, the server answered
  `{"status":"ok"}`, the chat returned a reply; loops=2/3 and
  per_loop/last_loop are passed to the alpha server, the status shows
  “Dory2 loops=N (mode)”.

### Limits
- CPU build (like the previous one); a CUDA Dory build was not tested on
  Windows.
- The loop selector is visible only for a model with `architecture=dory2`.
- The loop ceiling comes from `dory2.loop_conditioning.max_loops` (4 for 4B).

---

## 16. Loaded models in Settings (after 0.3.0-beta.1)

A **Loaded models** card in Settings shows what is in memory right now:

- this Local Forge window: the chat model (ready / generating / loading) and
  the training model when training is running;
- Ollama models through `http://127.0.0.1:11434/api/ps` (name, size, VRAM,
  context);
- other `llama-server` / `llama-cli` processes (model from `-m`/`--model`,
  PID, RSS, context, port);
- other Local Forge training runs (`python main.py --model …`: model name,
  PID, memory).

The scanner is `python/loaded_models.py` (psutil), started by the GUI in a
separate process via `src/loaded.rs` every 8 seconds while Settings is open;
the refresh button starts it immediately. Own processes are filtered by the
window PID and its ancestor chain so they are not duplicated; the Windows
`.venv\Scripts\python.exe` launcher is merged with its worker. Polling does
not block frames. An unavailable Ollama does not fail the whole scan.

Commits: `94fbdfb`, `b19e45e`, `a6cc29d`.

---

## 17. Model load no longer hangs on the log file (after 0.3.0-beta.1)

When `%TEMP%\local_forge_llama.log` could not be opened (for example an ACL
denial or a previous server still holding it), the engine fell back to
`tempfile.mkstemp`. On Windows, when the directory ACL denies writes while
`os.access` reports it writable, mkstemp can retry billions of names; the
engine's command loop thread blocked in that call forever, so the `load`
command was never read and the model never started. This was the cause of
“the model does not start” with no `LOAD` line in the chat log.

The fix replaces mkstemp with a bounded loop of up to 8 of the engine's own
unique names (`local_forge_llama_<pid>_<timestamp>_<n>.log`), then loads
without a log. Verified with an unwritable and a missing TEMP directory:
`llama-server` loads and the chat answers.

Commit: `8ded749`.

---

## 18. Sessions heatmap on the new-chat screen (after 0.3.0-beta.1)

The empty new-chat screen now shows a **Sessions** card for the last 3 months
(a rolling window: the same date three months ago through today, aligned to
weeks). Each day is a cell; the colour is relative to the busiest day.
Hovering or clicking a cell shows that day's details in the card footer and a
tooltip:

- training minutes, split into CPU / GPU / CPU+GPU (split mode);
- generated tokens, with a per-model breakdown (the models selected in chat).

Data is written by the engines to `activity.jsonl` in the Local Forge
app-data directory (`%APPDATA%\LocalForge` on Windows) as JSON Lines:
`{"ts": ..., "kind": "tokens", "model": ..., "tokens": N}` and
`{"ts": ..., "kind": "training", "device": "cpu|gpu|mixed", "seconds": S}`.
The chat engine records tokens for ordinary chat, the agent (usage from the
llama-server response) and the public API; for transformers it now counts the
actual generated tokens from `generate()` instead of streamed text pieces.
The trainer runs a `TrainingTimer` while the training loop is active (paused
time is excluded) and classifies the device from the final `self.device` and
`_split_mode`; Heretic runs use the same timer. Appends are a single
`O_APPEND` write, so the chat engine and the trainer can write at the same
time.

The GUI reads the file in `src/activity.rs`, aggregates by local date with
`chrono` (new dependency, available offline), and draws the grid. The file is
refreshed when its mtime changes (throttled to 1.5 s); while the empty chat
screen is visible the card requests a repaint every 2 s. There is no backfill:
the history starts accumulating from the first run with this build.

`cargo test`: 30 passed, 2 ignored.

Later expanded to a full 12-month window and to random prompt chips; see
section 21.

---

## 19. Mods and MCP tools (after 0.3.0-beta.1)

Local Forge Agent can now load **MCP mods** from the app-data `mods/` folder
(`%APPDATA%\LocalForge\mods` on Windows). Each mod has a `mod.json` manifest
and an MCP server that speaks JSON-RPC 2.0 over stdio. The server is started
lazily when the agent runs; its tools are offered to the model as
`mcp_<mod-id>__<tool>` and handled by `execute_tool`. The mod tool list is
rebuilt before every agent step, and the manager reloads servers when
`mod.json` or a top-level code file changes.

Two ways to create a custom MCP:

- **Manually:** **Settings → Mods and MCP → Create MCP example** writes
  `example-mcp/mod.json` and a working Python server (echo + local_time);
  the user edits it or writes any MCP server. `MODS.md` documents the manifest,
  placeholders (`{python}`, `{mod_dir}`, env vars), tool naming and security.
- **By asking the agent:** the built-in `create_mcp_tool` lets the agent write
  `mods/<id>/mod.json` and a generated Python MCP server from a compact spec
  (tool names, JSON Schema and Python handler bodies). The new tools appear on
  the next agent step, including in the same run. The generated server is
  compiled before writing; `overwrite=true` replaces an existing id.

Files: `python/mods.py` (MCP client/manager, `create_mcp_tool`),
`python/chat_engine.py` (agent tools, prompt, `execute_tool`, shutdown and
Windows Job Object hook), `src/mods.rs` (mods list, folder, template creation),
`src/gui.rs` (Settings card), `src/mod_templates/server.py` and
`src/mod_templates/mod.json`, `MODS.md`.

Verified: MCP `initialize`/`tools/list`/`tools/call` against the generated
example, a fake two-step agent run that creates and then calls
`mcp_calc__double` (returns 42), a real Forge-1-E2B agent run that creates
`calc`/`double` and calls it (returns 42), and `cargo test` — 31 passed,
2 ignored.

---

## 20. Local Forge Core — headless CLI/MCP for mods (after 0.3.0-beta.1)

The UI is not needed for a mod that has to talk to a model. `local-forge-core/`
is a small headless program with a CLI and an MCP stdio server and only three
features: chat with local models, Hugging Face search/download, and adding
local model files/directories.

- `lfcore.py` is the entry point. `python lfcore.py mcp --workspace DIR` starts
  the MCP server; `models`, `chat`, `search`, `files`, `download`, `add` are
  the CLI commands. `--workspace` (or `LOCAL_FORGE_CORE_WORKSPACE`) selects the
  folder with `models_gguf/`, `models/` and `llama_bin/`.
- Engine modules are copied into the core package so it can be shipped inside
  a mod: `chat_engine.py`, `hf_tools.py`, `activity.py`, `mods.py`,
  `model_loader.py`. The chat engine runs as a child process; the core itself
  imports only the standard library. MCP tools: `list_models`,
  `add_local_model`, `hf_search`, `hf_files`, `hf_download`, `load_model`,
  `chat`, `reset_chat`, `unload_model`.
- `add_local_model` registers an external path in
  `<workspace>/local_forge_models.json` by default or copies the model into
  the workspace with `copy=true`. GGUF files downloaded with a quant are
  flattened into `models_gguf/`; split shards are grouped in `list_models`.
- `hf_download` supports GGUF quants via `hf_files` and Transformers repos
  (possibly a single `file`). The actual HF work still uses `hf_tools.py`.
- `MCP.md` documents the workspace, MCP protocol, every tool/schema, CLI,
  typical flows, and notes for AI agents. `requirements.txt` contains the
  minimal Python dependencies; `LICENSE` is the AGPL-3.0 text.
- Packaging: `local-forge-core/` is included in the release/source ZIPs by
  `pack_release.py`/`pack_source.py`. `pack_core.py` builds a standalone code
  ZIP and, when `llama_bin/` exists, a `local-forge-core-0.1.0-win64.zip` that
  also includes llama.cpp's server and license. The core source folder does
  not bundle `llama_bin`; point `--workspace` at a folder with `llama_bin/`
  (for example an extracted Local Forge release root or the win64 core ZIP).

Verified: py_compile; core CLI `models`; MCP `initialize` → `tools/list` →
`list_models` → `load_model` (Forge-1-E2B, ctx 1024) → `chat` ("Hello") →
`reset_chat` → `unload_model`; CLI one-shot and interactive piped chat;
Hugging Face search, `files` for `gpt2`, and a small `config.json` download;
register/copy of a local GGUF and split-shard grouping; mocked GGUF quant
download flattening.

---

## 21. Sessions for 12 months and random prompt chips (28.12.2026)

The **Sessions** card now covers **12 months** instead of 3. To keep a full
year readable, the heatmap cells are 9 px with a 2 px gap (about 53–54 week
columns); the subtitle is `за 12 месяцев` / `last 12 months`. The rolling
window still starts 12 months before today, aligned to weeks.

Layout is responsive: the card stays beside the headline when the content
width is at least 1200 logical px. On narrower windows it moves under the
headline, and the top part of the empty chat (headline + card) is wrapped in
a vertical `ScrollArea` so the composer and the Agent/Think/Web row always
stay inside the window; the scroll area is keyed per new chat, so New chat
returns to the top. The `Sessions` card footer/tooltip still shows the
selected day, training split (CPU/GPU/CPU+GPU) and tokens by model.

The four assist chips are now chosen from a pool of **40** ready prompts in
`src/prompts.rs`. They are stored as localized `(ru_label, en_label,
ru_prompt, en_prompt)` entries; 4 unique entries are sampled with a
time/counter-seeded xorshift shuffle and re-rolled on every `new_chat`
(New chat, model switch, app start). A click inserts the full prepared prompt
into the composer, not just the short label. The pool covers code
explanation/debugging/refactoring/tests, planning, translation, summaries,
editing, comparison, research, study, drawing/regex/SQL/shell, prompts for
other AI, risk review, and more.

Verified with debug UI screenshots (Russian/English, light/dark, default and
maximized): 12 month labels Jan–Dec, a full-year grid, the card beside the
hero on a wide window, card scrolling on a 1180×760 default window with the
composer visible, a chip click filling the composer with the complete prompt,
and New chat re-rolling the four labels. `cargo test`: 33 passed, 2 ignored.

---

## 22. Activity title and a fixed card position (28.12.2026)

The heatmap card is now titled **Activity** / **Активность** (subtitle still
`за 12 месяцев` / `last 12 months`), so it reads “Активность за 12 месяцев”.

The card no longer jumps when the four random prompt chips change. The
left hero column is now top-aligned with the card and has a fixed 500 px
width in the wide (side-by-side) layout; the card is aligned with
`ui.horizontal_top`. The 40-prompt re-roll can therefore change labels,
chip wrapping, and the hero height without moving the Activity card.

Verified in the debug UI: two maximized screenshots before/after New chat
with different prompt sets kept the card at the same x/y, the title read
“Активность за 12 месяцев”, and the composer stayed visible. `cargo test`:
33 passed, 2 ignored.

---

## 23. First-run onboarding, OLED, and model folders from other apps (28.12.2026)

### First launch only
- A new `welcome_done` setting is false only for a fresh install. Existing
  `settings.json` files without the field are treated as already welcomed;
  a file with a BOM or broken JSON is also treated as an existing installation.
  Resetting settings keeps `welcome_done` true, so onboarding does not return.
- The version is bumped to `0.3.0-beta.2`; the onboarding wordmark shows the
  human-readable `0.3-Beta.2` (derived from `CARGO_PKG_VERSION`).

### Intro and setup
- Minimal M3 eyes open, look left/right, merge into one oval and stretch into
  a pill containing **Local Forge**; the version appears below. The intro can
  be skipped, and waits on a **Continue** button after the animation.
- Setup step 1: the language is detected from the Windows UI language
  (`GetUserDefaultUILanguage`; `LC_ALL`/`LC_MESSAGES`/`LANG` on other systems)
  and preselected. The step, its labels and all onboarding buttons are English;
  the selected language is applied when setup finishes.
- Setup step 2: **Light**, **Dark**, and **OLED**. OLED uses true-black
  `surface`/`surface_dim`/lowest containers, with slightly tinted tonal
  containers so cards remain visible. The same choice is in Settings and via
  `--theme oled`.
- Setup step 3 is always present and requires at least one model source from
  LM Studio or Ollama. It shows the detected app folders, their model counts
  and a per-source **Use** switch. Nothing is copied; selected folders are
  stored in `extra_model_dirs`. **Finish** is disabled until at least one
  source is selected. If no source is found, the step stops on **Model app
  required** with **Check again** and does not let setup finish.

### Model folders from other apps
- LM Studio is detected through `~/.lmstudio/settings.json` (`downloadsFolder`)
  with standard-path fallbacks; GGUF files are scanned recursively, split
  shards are grouped, and `mmproj`/projector/imatrix files are skipped.
- Ollama is detected through `OLLAMA_MODELS` or `~/.ollama/models`. Manifests
  are read to map `model:tag` names to `blobs/sha256-*` GGUF files, so models
  do not need to be duplicated.
- `Chat` merges extra folders into the model list, keeps workspace models first,
  and displays friendly labels. The model menu is capped and scrollable.
  A Settings card lists the connected folders, removes them, and re-detects
  LM Studio/Ollama.
- The engine accepts extensionless GGUF files by checking the `GGUF` magic
  header; the GUI sends a display name for token statistics. This also covers
  the Local Forge Core engine copy.

### Files
- `src/onboarding.rs` (new) — intro animation, language/theme/folder steps.
- `src/model_sources.rs` (new) — LM Studio/Ollama detection and extra-folder scan.
- `src/chat.rs` — extra folders, model labels, scrollable model menu, display name.
- `src/settings.rs` — welcome flag, OLED flag, extra folders, safe loading.
- `src/color.rs`, `src/theme.rs` — OLED palette and theme constructor.
- `src/gui.rs`, `src/i18n.rs`, `src/main.rs` — onboarding integration, Settings
  card, `--theme oled`, and mode selection.
- `python/chat_engine.py` (and the core copy) — extensionless GGUF + display name.

### Verification
- `cargo test --offline` — all non-ignored tests pass (2 ignored).
- UI walk-through on a fresh APPDATA: intro, language detection and English/
  Russian selection, Light/Dark/OLED, LM Studio (6 models) and Ollama
  (13 models) detection, Finish, Russian and English main UI, OLED main UI.
- Existing settings (including a BOM-prefixed file) skip onboarding. A Settings
  re-check lists both folders and their remove buttons. The model menu contains
  LM Studio and Ollama models, and Ollama blobs are recognized by the engine.
- The local `Learning on CPU/local-forge.exe` is rebuilt. GitHub release assets
  were not repackaged and the release body was not edited.

---

## 24. Dependency prompt at the end of Settings and mandatory model sources (28.12.2026)

- The last Settings card is now **Dependencies** / **Зависимости**. It shows
  the latest Python dependency check:
  - missing modules or a broken Python path are shown in the error colour;
  - **Download Python** appears when Python did not start;
  - **Install dependencies** opens `setup.bat` / `setup.sh`;
  - **Check again** reruns the background check.
- The existing startup **Required resources** window still appears when
  dependencies are missing. Onboarding persists settings before that window
  is shown, so the dependency prompt never loses the selected language, theme
  or model folders.
- Onboarding no longer skips the model folder step. A fresh install must have
  at least one source with models from LM Studio or Ollama; with none, setup
  is blocked on **Model app required**. The step has no Local Forge-owned
  model folder option. The existing Model Hub and workspace model scan are
  unchanged; removing those is a separate product change.
- Files: `src/gui.rs` (Settings card), `src/onboarding.rs` (mandatory source),
  `src/i18n.rs` (RU/EN strings), README/README_BETA/README_SOURCE.
- Verification:
  - `cargo test --offline` — 38 passed, 2 ignored.
  - A temporary virtualenv with no `torch`/`transformers`/`peft`/`safetensors`/
    `psutil` made the app report all five missing; the startup window and the
    Settings **Dependencies** card showed the warning and install/re-check
    actions. Onboarding completed with that Python and saved its settings
    before the prompt appeared.
  - A temporary `USERPROFILE` without `.lmstudio`/`.ollama` forced the
    **Model app required** step; `Finish` was absent and **Check again** was
    offered.
  - The local `Learning on CPU/local-forge.exe` is rebuilt. GitHub release
    assets were not repackaged and the release body was not edited.

---

## 25. Spanish interface (28.12.2026)

- The interface is now **Russian / English / Spanish**. `i18n` stores three
  language codes, `tr()` falls back Russian → English → Spanish, and the new
  `i18n_es.rs` module holds the Spanish table.
- `tf!` now takes a third literal:
  `crate::tf!("ru {}", "en {}", "es {}", value)`. Every call site carries
  its Spanish format string, so runtime statuses, errors, counters and
  progress lines are localized too.
- Onboarding's language step offers **Spanish interface** and detects Spanish
  from the Windows UI language (`GetUserDefaultUILanguage` primary language
  `0x000A`; `LC_ALL`/`LC_MESSAGES`/`LANG` starting with `es` elsewhere).
  The onboarding chrome itself remains English by design.
- Settings → **Interface language** has `RU / EN / ES`. The selected language
  is applied immediately and saved in `settings.json`.
- Model Hub tabs are localized from the same `tf!` path (`Descubrir`,
  `En el dispositivo`, `modelos`, `conjuntos`).
- All 40 ready-made chat prompts have Spanish labels and full instructions.
  Activity month/weekday names are Spanish, and the built-in NVIDIA guide has
  `python/docs/nvidia_gpu.es.md` (`Docs` now carries `ru`, `en`, `es`).
- Files: `src/i18n.rs`, `src/i18n_es.rs` (new), `src/main.rs`,
  `src/onboarding.rs`, `src/gui.rs`, `src/prompts.rs`, `src/activity.rs`,
  `src/docs.rs`, `src/settings.rs`, `src/downloads.rs`,
  `python/docs/nvidia_gpu.es.md`,
  README/README_BETA/README_SOURCE.
- Verification:
  - `cargo test --offline` — 39 passed, 2 ignored (including a Spanish map
    translation/fallback test).
  - Spanish main screen, prompt chips, Settings (ES selected), Model Hub
    tabs, Training and the NVIDIA guide were checked with `lang: "es"`.
  - Onboarding language step was checked with the new third option; the
    card fits at the standard window size.
  - The local `Learning on CPU/local-forge.exe` is rebuilt. GitHub release
    assets were not repackaged and the release body was not edited.

---

## 26. Reasoning tokens no longer leak into the answer (28.12.2026)

- Dory 2.0 has `<think>` / `</think>` special tokens; its template opens
  `<think>` in the assistant prompt. `llama_bin-dory2` (llama.cpp
  `c7a2009` build) with the default `--reasoning-format auto` already returns
  `reasoning_content` separately from `content`; the Python engine forwards
  them as `reasoning` and `token` events.
- The GUI bug: `Chat::ask` added an empty assistant placeholder, reasoning
  events inserted a `reasoning` message after it, and token events appended
  to the last message — which had become the reasoning message. The final
  answer was rendered inside the collapsible **Размышления** block, even
  though the model had emitted the end-of-thinking token.
- Fix: the placeholder is gone; the first answer token creates (or extends)
  an assistant message after the reasoning message. Reasoning now stays
  above the final answer.
- Added `chat::tests::reasoning_stays_separate_from_answer`.
- Verification:
  - raw `llama_bin-dory2` with Dory2.0-4B-Q8_K_XL and `think=true` returned
    reasoning and content separately; `think=false` returned content only;
  - the app engine with the same model also delivered separate `reasoning`
    and `token` events;
  - `cargo test --offline` — 40 passed, 2 ignored.
- Files: `src/chat.rs`. The local `Learning on CPU/local-forge.exe` is
  rebuilt; GitHub release assets were not repackaged.

---

## 27. Saved chat history grouped by workspaces (28.12.2026)

- Chat history is now persisted in `%APPDATA%\LocalForge\chats.json`, next to
  `settings.json`. Each session stores `id`, title, workspace path, model,
  created/updated timestamps and user/assistant messages. Reasoning and
  agent/tool messages are intentionally not stored. The file is replaced
  through `chats.json.tmp` (atomic rename, with direct-write fallback).
- The session title is the first user message, normalized and clipped to 80
  characters. The sidebar shows the last-activity time (`сейчас`, `6мин`,
  `16д`).
- The sidebar section is now **Рабочие пространства**: each workspace shows
  its sessions nested underneath, sorted by `updated`. A synthetic **Рабочая
  область по умолчанию** represents the app workspace; sessions whose stored
  workspace is no longer present appear under **Разгруппировано**. Removed
  projects therefore do not delete their chats.
- Clicking a chat loads its messages. Clicking a workspace activates it and
  opens its latest chat (or starts a new one). **New chat** saves the current
  session first. The latest session for the active workspace is restored on
  startup.
- Autosave runs at the end of each frame, throttled to one write per second
  while the model is busy and forced when idle, when switching
  chat/workspace and on exit. A model switch on an open session does not bump
  its activity time.
- The history list is scrollable; drag-to-scroll is disabled so rows receive
  normal clicks. Sidebar width is 300 px. Long user/assistant messages now
  wrap inside their bubbles.
- Files: `src/chat_store.rs` (new), `src/chat.rs`, `src/gui.rs`,
  `src/i18n.rs`, `src/i18n_es.rs`, `src/main.rs`, `README.md`,
  `README_BETA.md`, `README_SOURCE.md`.
- Verification:
  - `cargo test --offline` — 46 passed, 2 ignored.
  - A temp APPDATA with sessions under two projects, the default workspace and
    a removed project produced the workspace tree, default workspace,
    **Разгруппировано**, timestamps and active highlights.
  - Clicking a chat loaded its messages; clicking `llama.cpp` loaded its
    latest chat; `New chat` cleared the active selection.
  - Loading Forge-1-E2B and sending a prompt created a new session in
    `chats.json` under the active project with the user and assistant
    messages; the sidebar showed it immediately.
  - A long saved message wraps in the bubble instead of being clipped.
  - The local `Learning on CPU/local-forge.exe` is rebuilt; GitHub release
    assets were not repackaged.

---

## 28. Pinned chats (29.12.2026)

- `ChatSession` has a new `pinned` field (`#[serde(default)]`, so older
  `chats.json` files load with every chat unpinned) and `ChatStore::toggle_pin`.
- Pinned chats are collected in a **«Закреплённые»** / **Pinned** / **Fijados**
  section at the top of the sidebar. They are removed from their workspace
  and **Разгруппировано** groups, so each chat appears exactly once.
- Each chat row has a pin button on the right (Material Symbols `push_pin` /
  `keep`). A click toggles the state without opening the chat; the state is
  saved immediately and survives restart. Tooltips: «Закрепить чат» /
  «Открепить чат».
- The embedded icon subset grew from 22 to 24 glyphs (5,100 bytes instead of
  4,428): `push_pin` U+F10D and `keep` U+F027 were added from the full
  Material Symbols Rounded variable font (instantiated at FILL 0 / GRAD 0 /
  opsz 24 / wght 400); all 22 previous glyph coordinates are unchanged.
  `tools/font_glyphs.py` knows both new names.
- Files: `src/chat_store.rs`, `src/gui.rs`, `src/theme.rs`, `src/i18n.rs`,
  `src/i18n_es.rs`, `tools/font_glyphs.py`,
  `assets/fonts/MaterialSymbols-subset.ttf`, README/README_BETA.
- Verification:
  - `cargo test --offline` — 48 passed, 2 ignored (added tests for pin
    toggling, `upsert` keeping the flag, and old sessions loading as
    unpinned).
  - A temp APPDATA with three pinned chats in two workspaces and an unknown
    workspace produced the **Закреплённые** section; clicking the pin on an
    unpinned chat set `pinned: true`, clicking the pinned icon cleared
    `pinned` in `chats.json`, and neither click opened the chat.
  - The local `Learning on CPU/local-forge.exe` is rebuilt; GitHub release
    assets were not repackaged.

---

## 29. Пасхалка в память о Heretic (29.12.2026)

- Автор Heretic, Philipp Emanuel Weidmann (p-e-w), 28.11.2026 закрыл
  репозиторий с прощальным письмом. В интерфейсе это отмечено как дань
  уважения, без вывода о причине.
- В карточке «Метод» при выборе цели `heretic` появилась маленькая свеча
  (Material Symbols `candle`, U+F588). Наведение показывает подсказку
  «Прощание» / «Farewell» / «Adiós»; клик открывает окно памяти: имя автора,
  годы 2025–2026, его прощальная фраза о еретиках, строка «… Спасибо»,
  GitHub и «Закрыть». Это не ссылка и не поле формы — заметить можно только
  при выборе метода Heretic.
- Строки переведены на ru/en/es (`i18n.rs`, `i18n_es.rs`); испанский тест
  покрывает новые ключи. Свеча добавлена в `src/theme.rs` как
  `icons::CANDLE`; subset шрифта вырос с 24 до 25 глифов (5,416 байт), все
  прежние координаты глифов не изменились. `tools/font_glyphs.py` знает
  `candle`.
- Файлы: `src/gui.rs`, `src/theme.rs`, `src/i18n.rs`, `src/i18n_es.rs`,
  `tools/font_glyphs.py`, `assets/fonts/MaterialSymbols-subset.ttf`,
  журнал.
- Проверка:
  - `cargo test --offline` — 48 passed, 2 ignored.
  - В изолированном APPDATA: выбор `heretic` показывает свечу в карточке
    «Метод»; клик открывает окно памяти на ru, en и es, кнопка «Закрыть»
    закрывает его.
  - Локальный `Learning on CPU/local-forge.exe` пересобран; ассеты релиза
    на GitHub не перепаковывались.

---

## 30. Подготовка выпуска 0.3.0-beta.2 (29.12.2026)

- Версия **0.3.0-beta.2** подготовлена локально. Тег `v0.3.0-beta.2` и
  GitHub Release не создавались, новых ассетов на GitHub нет — публичного
  объявления выпуска не было.
- Собраны артефакты в `dist/`:
  `local-forge-0.3.0-beta.2-win64.zip` (20.2 MB),
  `local-forge-0.3.0-beta.2-linux-x64.tar.gz` (38.7 MB),
  `local-forge-0.3.0-beta.2-src.zip` (1.23 MB),
  `local-forge-core-0.1.0.zip` (0.08 MB) и
  `local-forge-core-0.1.0-win64.zip` (7.16 MB).
  Linux-архив собран через `workflow_dispatch` workflow `Linux beta` на
  `main`; `Attach to GitHub Release` при этом не выполнялся (он только для
  тегов `v*`).
- Сообщение для выпуска: `release-notes-0.3.0-beta.2.md` — What's new,
  Fixed, Installation (Windows), Linux, Local Forge Core (CLI / MCP),
  Important, Credits и ссылка на сравнение
  `v0.3.0-beta.1...v0.3.0-beta.2`.
- `pack_release.py` теперь кладёт в Windows-архив `LICENSE` и
  `THIRD_PARTY_NOTICES.md`, а также `LICENSE` llama.cpp в `llama_bin` и
  `llama_bin-dory2`. `pack_source.py` и раньше кладёт лицензию Heretic и
  уведомления; он пересобран после обновления README_SOURCE.
- `README.md` и `README_BETA.md` дополнены карточкой **Loaded models**;
  `README_SOURCE.md` — закреплёнными чатами, Loaded models, Activity и
  отдельными пакетами Local Forge Core. Обновлён workflow
  `linux-beta.yml` (копия лицензии llama.cpp в `llama_bin-dory2`).
- Проверка:
  - `cargo test --offline` — 48 passed, 2 ignored.
  - `local-forge.exe --version` → `forge-train 0.3.0-beta.2`;
    exe внутри Windows-архива совпадает с локальным.
  - Windows-архив распакован и запущен: окно открывается, `--version`
    работает; в архиве есть `local-forge-core/`, `MODS.md`, `LICENSE`,
    `THIRD_PARTY_NOTICES.md`, `llama_bin/LICENSE`.
  - Linux-архив: 254 файла, есть `local-forge`, `local-forge-core/`,
    `MODS.md`, `README_LINUX.md`, `LICENSE`, `THIRD_PARTY_NOTICES.md`,
    `llama_bin` и `llama_bin-dory2`, в том числе `llama_bin-dory2/LICENSE`.
  - Standalone CLI: `lfcore.py --version` → `local-forge-core 0.1.0`,
    `models` выводит JSON.

---

## 31. Выпуск 0.3.0-beta.2 (30.12.2026)

- Тег **`v0.3.0-beta.2`** создан и запушен 30.12.2026 (аннотированный,
  «Local Forge 0.3.0-beta.2»); `main` на момент тега — `9ef27d6`.
- GitHub Actions `Linux beta` по тегу собрал
  `local-forge-0.3.0-beta.2-linux-x64.tar.gz` (run 52670664564, success) и
  через `softprops/action-gh-release@v2` создал Pre-Release
  **Local Forge 0.3.0-beta.2** на теге `v0.3.0-beta.2` (`prerelease: true`).
- Вручную в тот же Release загружены:
  `local-forge-0.3.0-beta.2-win64.zip` (20 247 025 байт),
  `local-forge-core-0.1.0.zip` (80 543),
  `local-forge-core-0.1.0-win64.zip` (7 156 733); Linux-ассет загрузил CI
  (38 696 718). Тело релиза взято из `release-notes-0.3.0-beta.2.md`
  (6042 символа), заголовок **Local Forge 0.3.0-beta.2**, статус
  **Pre-release**; проверено API и HTTP-страницей (200).
- `local-forge-0.3.0-beta.2-src.zip` в Release не прикладывался — по
  политике (source zip отдельно; GitHub сам добавляет source archives).
- Linux-ассет CI по тегу немного отличается от локально собранного из
  `main` (38 696 718 vs 38 688 160 байт); локальный `dist/` синхронизирован
  со скачанным релизным файлом.
- Подтверждено: Windows-архив запускается, exe внутри совпадает с локальным
  (`forge-train 0.3.0-beta.2`); Linux-архив содержит `local-forge`,
  `local-forge-core/`, `MODS.md`, `README_LINUX.md`, `LICENSE`,
  `THIRD_PARTY_NOTICES.md`, `llama_bin` и `llama_bin-dory2` с лицензиями.

---

## 32. Вопрос «что вам нравится?» и стартовый профиль (30.12.2026)

- В онбординг первого запуска после выбора языка добавлен шаг **Focus**:
  «What do you enjoy?» с вариантами **Chatting with AI**, **Experimenting** и
  **Training** (тексты шага английские, как весь онбординг). Выбор хранится
  в `settings.profile` (`chat` / `experiment` / `train`); старые
  `settings.json` получают `chat` по умолчанию.
- Профиль задаёт только стартовые значения, всё это можно поменять в
  Настройках:
  - `chat` — агент, Think и веб-поиск выключены; max tokens 256; профиль
    нагрузки `work`; хаб — под железо.
  - `experiment` — агент и Think включены, веб-поиск выключен; max tokens
    512; профиль нагрузки `work`; хаб — Unsloth.
  - `train` — агент, Think и веб-поиск выключены; max tokens 256; профиль
    нагрузки `max`; хаб — под железо.
- В Настройках появилась карточка «Что вам нравится?» с тем же выбором и
  подсказкой, какие стартовые значения он выставляет. При смене профиля
  сразу обновляются `settings` и профиль нагрузки в форме обучения; после
  сохранения применяются к чату.
- Функция: `settings::apply_profile`; в `Onboarding` добавлен шаг `Focus` и
  поле `profile` в `Action::Finish`; `README.md`, `README_SOURCE.md`,
  `README_BETA.md` дополнены описанием вопроса.
- Проверка: собрано; 50 passed, 2 ignored (в том числе
  `profiles_pick_starter_settings` и `finish_carries_profile_choice`).
  Локальный exe пересобран; релизные ассеты, тег и GitHub Release не
  трогались.

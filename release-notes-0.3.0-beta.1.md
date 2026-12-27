# Local Forge 0.3.0-beta.1 — Material You, Dory 2.0, DFlash 2

First beta of the 0.3 branch: a new Material You interface, support for the
NVIDIA Dory 2.0 looped model with selectable loop count, DFlash 2 speculative
decoding and memory estimates against available RAM/VRAM.

## What's new

- **Dory 2.0** (NVIDIA-Nemotron-Labs-Dory2.0-4B): a shared block of 24 layers
  repeats 1–4 times. Launch parameters now include the loop count
  (“from model” or 1–4) and the KV cache mode (`per_loop` / `last_loop`).
  The app reads the architecture from the GGUF and picks the `llama_bin-dory2/`
  build by itself (llama.cpp from `shan18/nemotron-academia`,
  commit c7a2009); regular models and GigaChat 4 keep using `llama_bin/`.
  Loops are passed as
  `--override-kv "dory2.num_loops=int:N,dory2.recurrent_kv_cache_mode=str:…"`.
  Verified on Dory2.0-4B-Q4_K-small: loading, chat replies, different loop
  counts and `last_loop`.
- **DFlash 2** (speculative decoding): a toggle in Launch parameters. The
  draft GGUF is discovered next to the main model (`dflash`/`draft` in the
  name) or picked manually; the engine passes `--spec-type draft-dflash2`.
- **Memory estimates** before loading: weights + KV cache + compute buffers
  against free RAM/VRAM. Dory takes loop count and `last_loop` into account
  (KV only for attention layers). Shown in the chat header, in Launch
  parameters, and as a line in the pre-training check (weights + activations
  + logits).
- **Material You**: dynamic M3 palette from a seed colour (primary / secondary
  / tertiary, surface roles, inverse), pill and segmented buttons, 52×32
  switches, radius-8 chips, 20–24 cards, 56 px top bar, navigation pill,
  extended FAB, round theme swatches, suggestion chips in the empty chat.
- **Qwen4 GGUF** (`qwen4exp`) in the build; **GigaChat 4 GGUF** in a separate
  build; **Guides** tab with an NVIDIA driver check; **OpenCode** proxy;
  faster GPU chat (CUDA for transformers when `auto` is selected); chat
  starts from a fresh engine; idle GUI repaint fixed (was endless redraws,
  now 0% CPU at idle).
- Memory estimates are cached and VRAM is polled in the background, so the
  GUI stays responsive.

## Installation (Windows)

1. Download `local-forge-0.3.0-beta.1-win64.zip`.
2. Python 3.10+ is required (python.org, “Add to PATH”).
3. Run `setup.bat` — it creates `.venv` and installs the dependencies.
4. Run `local-forge.exe`.
5. Models are downloaded from the **Model hub** tab (not included in the zip).

For GPU: install a CUDA build of PyTorch and the NVIDIA driver (the GGUF
builds in the zip are CPU-only; Dory / GigaChat / Qwen4 use separate
`llama_bin` builds). For Heretic: [uv](https://docs.astral.sh/uv/) +
`setup_heretic.bat`.

## Linux

Download `local-forge-0.3.0-beta.1-linux-x64.tar.gz`, unpack it, run
`./setup.sh`, then `./local-forge`. The Linux CI builds the Dory build
automatically; `llama_bin-dory2` may be missing if that build failed — the
other models still work.

## Important

- This is a beta: bugs are possible, the code is not signed — SmartScreen may
  warn.
- Public API: key `1`, no HTTPS, Radmin VPN / closed network only.
- Dory 2.0 is still a draft PR in llama.cpp (#32766): official builds do not
  know it.
- DFlash 2 needs a suitable draft GGUF and a llama.cpp build with `--spec-type`.
- Dory / GigaChat / Qwen4 GGUF in the Linux build only work if it was built
  from the matching llama.cpp branch.

## Fixed after the first release

- **The llama-server log no longer blocks loading.** On a reload or a retry,
  the previous llama-server could still hold `%TEMP%\local_forge_llama.log`.
  The engine now stops the previous server first, closes the parent handle
  right after launching the child, and on a busy file writes to a unique
  `local_forge_llama_*.log` (or runs without a log) instead of failing with
  `PermissionError`. On Windows llama-server is bound to a Job Object
  (KILL_ON_JOB_CLOSE) and dies with the engine even if the GUI kills Python
  on timeout.
- **Stale error in the GUI.** The `ready` event clears the old error, so a
  message from a failed attempt no longer stays next to a successfully loaded
  model (Dory 2.0 was loading fine — both logs confirm it).
- **Model load no longer hangs on the log file.** When the log could not be
  created, the engine used `tempfile.mkstemp`, which on Windows can retry for
  a huge number of names when the directory ACL denies writes while
  `os.access` reports it writable. The walker thread blocked forever, so the
  `load` command was never read and the model never started. The engine now
  tries a bounded number of its own file names and falls back to running
  without a log.

## Changes on main after 0.3.0-beta.1 (next beta)

- **Loaded models** card in Settings: shows what is in memory right now —
  this Local Forge window (chat and training), Ollama via
  `http://127.0.0.1:11434/api/ps`, other `llama-server` / `llama-cli`
  processes and other Local Forge training runs (`python main.py --model`).
  The scanner is `python/loaded_models.py` (psutil), started by the GUI in a
  separate process every 8 seconds while Settings is open; own processes are
  filtered by PID chain and the `.venv` launcher is merged with its worker.


# Local Forge 0.2.0-beta.3 — third public beta

Local Forge's third beta: local GGUF chat, a Hugging Face hub, fine-tuning and
an OpenAI-compatible API — all in one window, no cloud. The main theme of
this version is GPU: device selection, 4-bit QLoRA and GigaChat 4 support.

## What's new

- **Auto / CPU / GPU device selection** in settings: applies to both chat and
  training. CUDA requires a CUDA build of PyTorch and the NVIDIA driver.
- **4-bit QLoRA on GPU** — a working path for 8 GB VRAM: Gemma 4 E2B (10.2 GB)
  loads in NF4 (~6.7 GB VRAM) and trains. AMP is disabled for QLoRA.
- **GigaChat 4**:
  - HF models with `trust_remote_code` (`GigaChat4ForCausalLM`);
  - GGUF: the Windows `llama-server` is built from llama.cpp draft PR #32767
    (commit b7d68b6), architecture `gigachat4`; for gigachat files the engine
    adds `--jinja`, `--reasoning-format deepseek`, `-np 1` automatically,
    plus `--cpu-moe` — experts in RAM/on disk, not in VRAM.
  - The Linux CI still uses the official llama.cpp, which does not know
    GigaChat 4; Linux needs a manual build from the PR.
- **CPU+GPU experiment (`--cpuandgpu`)**: `accelerate.device_map` puts some
  layers on the GPU and some on the CPU. Slower than pure GPU, faster than
  CPU; only useful when VRAM is tight.
- **"Required resources" window at startup**: checks Python, modules
  (`torch`, `transformers`, `peft`, `safetensors`, `psutil`), CUDA
  (`torch.cuda.is_available`, version, GPU name) and llama-server. Buttons:
  "Download Python", "Install dependencies", "How to enable GPU",
  "Check again".
- **Chat diagnostics**: `chat_engine` writes stderr to
  `%TEMP%\local_forge_chat.log`; the GUI no longer waits forever — when the
  engine is silent it shows an error and the log tail. A "Copy" button copies
  the whole training log.
- Transformers hub kernels are disabled (`USE_HUB_KERNELS=NO`) — no more
  `WARNING:kernels._internals` spam and hangs on Windows without triton.
- `stop`/`pause` work during model loading (the command listener starts
  before loading).
- Changing the LoRA adapter unloads the current engine; with `device=cpu` the
  model is no longer quantized onto CUDA.

## Installation (Windows)

1. Download `local-forge-0.2.0-beta.3-win64.zip`.
2. Python 3.10+ is required (python.org, "Add to PATH").
3. Run `setup.bat` — it creates `.venv` and installs the dependencies
   (including `bitsandbytes` for QLoRA).
4. Run `local-forge.exe`.
5. Models are downloaded from the **Hub** tab (not included in the zip).

For GPU: install a CUDA build of PyTorch (on Windows `pip install torch`
usually gives CUDA) and the NVIDIA driver. For Heretic:
[uv](https://docs.astral.sh/uv/) + `setup_heretic.bat`.

## Linux

Download `local-forge-0.2.0-beta.3-linux-x64.tar.gz`, unpack it, run
`./setup.sh`, then `./local-forge`. `setup.sh` installs a CPU build of
PyTorch; for GPU, reinstall torch with CUDA manually.

## Important

- This is a beta: bugs are possible, the code is not signed — SmartScreen may warn.
- Public API: key `1`, no HTTPS, Radmin VPN / closed network only.
- GigaChat 4 GGUF will not load in the Linux build (the official llama.cpp
  does not know `gigachat4` yet).
- QLoRA on 8 GB is tight; on OOM, reduce context/batch.

**Full Changelog**: https://github.com/sandis4/Local-Forge/compare/v0.2.0-beta.2...v0.2.0-beta.3

# Local Forge 0.2.0-beta.2 — second public beta

Local Forge's second beta: local GGUF chat, a Hugging Face hub, fine-tuning and
an OpenAI-compatible API — all in one window, no cloud.

## What's new

- **Selecting a model no longer starts loading it right away.** The model is
  only selected; context, threads, KV cache and adapter can be changed
  first, then press "Load model" (in chat or in "Parameters").
- **Experimental MoE mode (Gemma 4 MoE, Qwen2/3-MoE, Mixtral).**
  - In chat: expert weights are read from SSD on demand (router top-k) and
    cached with a RAM cap (`LOCAL_FORGE_MOE_CACHE_MB`).
  - In GGUF: loading without warmup + dropping pages after a reply.
  - In training: streaming experts for LoRA (autograd re-reads weights in
    backward, the cache does not grow). LoRA only, very slow — this is an
    experiment.
- **Fixed project root detection.** The exe from `target/release` now finds
  `models/` and `database/` instead of treating `target/release` as the
  working folder.
- **Fixed GUI/engine output** after the cleanup: `println!` around `tf!` was
  restored, and protocol lines are parsed regardless of the interface
  language.
- Other cleanup: serde events for the hub and chat, unified flag tables, less
  duplication in the GUI and the Python engine.

## Installation (Windows)

1. Download `local-forge-0.2.0-beta.2-win64.zip`.
2. Python 3.10+ is required (python.org, "Add to PATH").
3. Run `setup.bat` — it creates `.venv` and installs the dependencies.
4. Run `local-forge.exe`.
5. Models are downloaded from the **Hub** tab (not included in the zip).

For Heretic: install [uv](https://docs.astral.sh/uv/) and run
`setup_heretic.bat`.

## Linux

Download `local-forge-0.2.0-beta.2-linux-x64.tar.gz`, unpack it and run
`./setup.sh`, then `./local-forge`.

## Important

- This is a beta: bugs are possible, the code is not signed — SmartScreen may warn.
- Public API: fixed key `1`, no HTTPS. Radmin VPN / closed network only, do
  not open the port to the internet.
- Chat and training run on CPU; a CUDA build is not included.
- MoE mode is experimental: crashes and very slow runs are possible,
  especially in training.

**Full Changelog**: https://github.com/sandis4/Local-Forge/compare/beta...v0.2.0-beta.2

# Local Forge — Linux beta

## Requirements
- Ubuntu 22.04/24.04 or a compatible x86_64 distribution
- Python 3.10+ and `python3-venv`
- OpenGL/X11 or Wayland
- For building: Rust stable, `pkg-config`, `libxkbcommon-dev`, `libwayland-dev`, `libx11-dev`, `libxi-dev`, `libgl1-mesa-dev`

## Quick start (ready archive)
1. Unpack `local-forge-0.3.0-beta.2-linux-x64.tar.gz`.
2. `./setup.sh` — creates `.venv` and installs the CPU dependencies.
3. `./local-forge`
4. Models are downloaded from the **Hub** tab; they are not included in the archive.
5. For Heretic: install `uv` and run `./setup_heretic.sh`.

## Local Forge Core
`local-forge-core/` is the small headless CLI + MCP program for mods — chat,
Hugging Face downloads and adding local models, without the UI. It uses a
workspace with `llama_bin/` for GGUF chat; see `local-forge-core/MCP.md`.

## Building from source
```bash
sudo apt install -y build-essential pkg-config libxkbcommon-dev libwayland-dev \
  libx11-dev libxi-dev libgl1-mesa-dev python3-venv
cargo build --release
./setup.sh
./target/release/local-forge
```

## llama_bin
GGUF chat needs `llama_bin/llama-server`. Take a Linux llama.cpp build
(`llama-*-bin-ubuntu-x64.zip`) and unpack the contents of `build/bin/` into
`llama_bin/`, or build llama.cpp yourself.

## Beta limitations
- CPU build; CUDA is not included.
- The public API uses key `1` without HTTPS — Radmin VPN / closed network only.
- Models and datasets are not included in the repository/archive.

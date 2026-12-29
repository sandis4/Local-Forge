# Local Forge 0.3.0-beta.2 — sessions, mods, onboarding and more

Second beta of the 0.3 branch: first-run onboarding with OLED and model
folders from LM Studio/Ollama, workspace chat history with pinning, a
**Loaded models** card, MCP mods and agent-created tools, a headless CLI/MCP
core, a 12-month activity heatmap, 40 ready-made prompts, Spanish interface,
dependency status in Settings and a reasoning-token fix.

## What's new

- **First-run onboarding**: a short eyes-to-pill intro and setup on a fresh
  install — language detected from the system (RU/EN/ES), **Light / Dark /
  OLED** theme, and a required model source from **LM Studio or Ollama**
  (folders are scanned in place; nothing is copied). Settings are saved before
  the dependency prompt appears; existing installations skip onboarding.
  OLED uses true-black surfaces. A fresh install needs at least one model
  source; without one, setup stops on **Model app required** with **Check
  again**.
- **Saved chat history by workspace**: chats are stored in
  `%APPDATA%\LocalForge\chats.json`, shown under workspaces in the sidebar,
  and saved atomically through a temporary file. Chats created without a
  project go to the default workspace; chats from removed projects remain
  under **Ungrouped**. The latest chat for the active workspace is restored on
  startup.
- **Pinned chats**: a pin button on every chat row moves it to the **Pinned**
  section at the top; clicking the same pin unpins it. The state is stored in
  `chats.json` and survives restarts. Older history files load with all chats
  unpinned.
- **Loaded models in Settings**: the last card before dependencies shows what
  is in memory right now — this Local Forge window (chat and training),
  Ollama via `http://127.0.0.1:11434/api/ps`, other `llama-server` /
  `llama-cli` processes and other Local Forge training runs. The scanner is
  `python/loaded_models.py`; own processes are filtered by the window PID and
  its ancestor chain so they are not duplicated. The card refreshes while
  Settings is open; an unavailable Ollama does not fail the scan.
- **Dependencies at the end of Settings**: the last card shows whether Python
  dependencies are installed, with **Install dependencies**, **Download
  Python** (when Python did not start) and **Check again**.
- **Three interface languages**: Russian, English and Spanish. The language
  is detected on first launch and switchable in Settings. Prompts, month and
  weekday names, the built-in NVIDIA guide and live status lines are
  localized too.
- **MCP mods and custom tools**: Settings has a **Mods and MCP** card — list
  mods, open the mods folder, or **Create MCP example**. MCP servers run over
  stdio; their tools are offered to the agent as `mcp_<mod-id>__<tool>` and
  refreshed before every agent step. The agent can create a new tool for
  itself with `create_mcp_tool`. See `MODS.md`.
- **Headless Local Forge Core**: `local-forge-core/` ships in the release and
  source packages — a CLI and MCP server for mods without the UI: chat with a
  local model, Hugging Face search/download and adding local models. Commands:
  `python lfcore.py mcp --workspace <dir>` and
  `python lfcore.py --workspace <dir> chat --model <id>`. Standalone packages:
  `local-forge-core-0.1.0.zip` (code) and `local-forge-core-0.1.0-win64.zip`
  (code + `llama_bin`). See `local-forge-core/MCP.md`.
- **Activity heatmap**: the new-chat screen shows **Activity** for the last
  12 months — training minutes split into CPU / GPU / CPU+GPU and generated
  tokens by model. Data lives in `%APPDATA%\LocalForge\activity.jsonl`.
- **40 ready-made prompts**: 4 random prompt chips on the new-chat screen;
  a click inserts a complete prepared prompt into the composer. The set is
  re-rolled on every new chat.

## Fixed

- **Reasoning tokens no longer leak into the final answer.** The assistant
  placeholder incorrectly received reasoning text and then the answer was
  appended to the reasoning block. The first answer token now creates or
  extends an assistant message after the reasoning message.

## Installation (Windows)

1. Download `local-forge-0.3.0-beta.2-win64.zip`.
2. Python 3.10+ is required (python.org, "Add to PATH").
3. Run `setup.bat` — it creates `.venv` and installs the dependencies.
4. Run `local-forge.exe`.
5. Models are downloaded from the **Model hub** tab (not included in the zip).
6. For Heretic (optional): install [uv](https://docs.astral.sh/uv/) and run
   `setup_heretic.bat`.

For GPU: install a CUDA build of PyTorch and the NVIDIA driver. GGUF builds in
the zip are CPU-only; Dory and GigaChat 4 use separate `llama_bin` builds.

## Linux

Download `local-forge-0.3.0-beta.2-linux-x64.tar.gz`, unpack it, run
`./setup.sh`, then `./local-forge`. The Linux CI builds Dory 2.0 automatically;
`llama_bin-dory2` may be missing if that build failed — other models still
work.

## Local Forge Core (CLI / MCP)

The release also includes `local-forge-core/`. For a standalone workspace:

- `local-forge-core-0.1.0.zip` — code, `MCP.md`, requirements and license.
- `local-forge-core-0.1.0-win64.zip` — the same plus Windows
  `llama_bin/llama-server.exe` and llama.cpp's license.

```bash
python lfcore.py mcp --workspace .
python lfcore.py --workspace . models
python lfcore.py --workspace . chat --model <id>
```

## Important

- This is a beta: bugs are possible, the code is not signed — SmartScreen may
  warn.
- Public API: key `1`, no HTTPS. Radmin VPN / closed network only; do not
  expose the port to the internet.
- Dory 2.0 is still a draft PR in llama.cpp (#32766): official builds do not
  know it. DFlash 2 needs a suitable draft GGUF and a llama.cpp build with
  `--spec-type`.
- Dory / GigaChat / Qwen4 GGUF in the Linux build only work if it was built
  from the matching llama.cpp branch.

## Credits

Heretic 2.1.0 by Philipp Emanuel Weidmann (p-e-w) is included as an optional
ARA/abliteration component under AGPL-3.0-or-later.

**Full Changelog**: https://github.com/sandis4/Local-Forge/compare/v0.3.0-beta.1...v0.3.0-beta.2

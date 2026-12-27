# Local Forge Core — MCP and CLI guide

Local Forge Core is the small, headless part of Local Forge for mods. It has
no UI and does only three things:

1. chat with a local model;
2. search/download models from Hugging Face;
3. add your own model files/directories.

It speaks the Model Context Protocol (stdio, JSON-RPC 2.0) and also has a
plain CLI. This file is intended both for people and as context for an AI
agent that connects a mod to Local Forge Core.

## Files

- `lfcore.py` — the program (CLI + MCP server).
- `chat_engine.py`, `hf_tools.py`, `activity.py`, `mods.py`, `model_loader.py` —
  engine modules copied from the Local Forge `python/` folder. Do not edit
  them unless you are changing the core itself.
- `requirements.txt` — Python dependencies.
- `MCP.md` — this guide.

## Workspace

Core uses a **workspace** folder:

```text
workspace/
  models_gguf/            # GGUF models (flat *.gguf, split shards supported)
  models/                 # Transformers models: models/<name>/config.json
  llama_bin/              # llama-server(.exe) for GGUF chat
  local_forge_models.json # created by add_local_model (external paths)
  local-forge-core/       # this folder (optional location)
```

- Default workspace: current directory.
- Override with `--workspace DIR` or `LOCAL_FORGE_CORE_WORKSPACE`.
- `--workspace` works before or after the subcommand.
- GGUF chat needs `llama_bin/llama-server(.exe)` in the workspace. You can
  point `--workspace` at an existing Local Forge workspace or copy
  `llama_bin/` next to your models.
- Transformers (HF-format) chat needs the Python packages from
  `requirements.txt` (`torch`, `transformers`, `safetensors`, …).

## Run

```bash
python lfcore.py mcp --workspace /path/to/workspace
python lfcore.py --workspace /path/to/workspace models
python lfcore.py --workspace /path/to/workspace chat --model Forge-1-E2B-Q4_K_M
python lfcore.py --help
```

MCP client config example:

```json
{
  "mcpServers": {
    "local-forge-core": {
      "command": "python",
      "args": [
        "C:\\mods\\local-forge-core\\lfcore.py",
        "mcp",
        "--workspace",
        "C:\\mods\\workspace"
      ]
    }
  }
}
```

The server writes JSON-RPC to stdout and logs to stderr. The tool names below
may be namespaced by the client (for example `lfcore__chat` or
`mcp_core__chat`); use the names the client shows you.

## MCP tools

Tool results are text. `chat` returns the assistant answer as plain text. The
other tools return pretty-printed JSON. An error sets `isError: true` with a
text message.

### `list_models`

No arguments. Returns the workspace, the loaded model (if any), and every
model found.

```json
{
  "workspace": "C:\\mods\\workspace",
  "loaded": null,
  "models": [
    {
      "id": "Forge-1-E2B-Q4_K_M",
      "name": "Forge-1-E2B-Q4_K_M",
      "kind": "gguf",
      "path": "C:\\mods\\workspace\\models_gguf\\Forge-1-E2B-Q4_K_M.gguf",
      "size_mb": 3257.9,
      "source": "workspace",
      "available": true,
      "split_total": null
    }
  ]
}
```

`id`, `name` or `path` can be passed to `load_model`/`chat`. Use
`add_local_model` to make an external path persistent.

### `add_local_model`

Arguments:

- `path` (required) — `.gguf` file or a directory with `config.json`.
- `name` — optional display name / copied file name.
- `copy` — `false` (default): register the path in
  `local_forge_models.json`; `true`: copy into `models_gguf/` or `models/`.
  For a split GGUF, pass the first shard; all shards are copied.

For large models, registration (`copy=false`) avoids duplicating multi-GB
files and keeps the original location. Use `copy=true` when the workspace
must be self-contained.

### `hf_search`

Arguments: `query` (required), `limit` 1–12 (default 8).

Returns GGUF model search results from Hugging Face with `id`, `author`,
`downloads`, `likes`, `tags`, etc.

### `hf_files`

Argument: `repo` (for example `unsloth/Qwen3-4B-GGUF`).

Returns every model file and the GGUF quant variants:

```json
{
  "repo": "unsloth/Qwen3-4B-GGUF",
  "files": [{"name": "Qwen3-4B-Q4_K_M.gguf", "size": 2490000000}],
  "variants": [{"label": "Q4_K_M", "size": 2490000000, "files": ["Qwen3-4B-Q4_K_M.gguf"]}]
}
```

Call this before `hf_download` whenever a repo has several quants.

### `hf_download`

Arguments:

- `repo` (required).
- `quant` — variant label from `hf_files` (recommended for GGUF repos).
- `file` — one exact file path in the repo (alternative to `quant`).
- If neither is given: a single GGUF variant is selected automatically; with
  several quants it returns an error listing the labels. For a Transformers
  repo, all model files are downloaded into `models/<repo-name>`.

GGUF files are flattened into `models_gguf/` so `list_models` can find them.

### `load_model`

Arguments:

- `model` (required) — id, name or path from `list_models`.
- `ctx` — context size, default 2048.
- `threads` — CPU threads, optional.
- `device` — `auto`, `cpu`, `gpu` or `cuda`.

Loading the same model with the same settings is a no-op. Switching models or
changing settings reloads it and clears the conversation.

### `chat`

Arguments:

- `message` (required).
- `model` — optional; if different from the loaded model, it is loaded with
  default settings first.
- `system` — custom system prompt; empty string restores the engine default.
- `max_tokens` — default 256.
- `temp` — default 0.7.
- `think` — enable thinking mode when the model supports it.

The tool keeps conversation history **in the core process**. Use `reset_chat`
to start a new conversation. Results are the final assistant text; internal
thinking, if any, is not included.

### `reset_chat`

No arguments. Clears history; the loaded model and custom system prompt stay.

### `unload_model`

No arguments. Stops `chat_engine.py` and frees the model/llama-server memory.

## Typical workflows

**Chat with an existing local model**

1. `list_models` → pick an `id`.
2. `load_model {model: "<id>", ctx: 2048}`.
3. `chat {message: "..."}`.
4. `reset_chat` for a new topic; `unload_model` when done.

**Download from Hugging Face**

1. `hf_search {query: "Qwen3 4B GGUF"}`.
2. `hf_files {repo: "<id from search>"}`.
3. `hf_download {repo: "<id>", quant: "<label from variants>"}`.
4. `list_models` → load the downloaded model → `chat`.

**Add your own model**

- Large file outside the workspace:
  `add_local_model {path: "D:\\models\\my.gguf", name: "My model"}` (default:
  registered, no copying).
- Copy it into the workspace:
  `add_local_model {path: "...", copy: true}`.
- Hugging Face-format folder:
  `add_local_model {path: "D:\\models\\my-transformers-folder"}`.

## CLI

```text
lfcore.py [--workspace DIR] mcp
lfcore.py [--workspace DIR] models
lfcore.py [--workspace DIR] search QUERY [--limit N]
lfcore.py [--workspace DIR] files REPO
lfcore.py [--workspace DIR] download REPO [--file FILE | --quant QUANT]
lfcore.py [--workspace DIR] add PATH [--name NAME] [--copy]
lfcore.py [--workspace DIR] chat [--model ID] [--ctx N] [--threads N]
                                  [--device auto|cpu|gpu|cuda] [--system TEXT]
                                  [--max-tokens N] [--temp T] [--think]
                                  [--reset] [PROMPT]
```

`chat` without `PROMPT` is an interactive session:

- `/reset` — clear history
- `/models` — list models
- `/model <id>` — switch model
- `/help`
- `/exit` or `/quit`

`models`, `search`, `files`, `download`, `add` print JSON. `chat` prints the
model answer.

## Notes for AI agents

- Do not guess a model id: call `list_models` first unless the user gave a
  path or a known id.
- For a GGUF repo with multiple quants, call `hf_files` and pass `quant`;
  never trigger an ambiguous download just to discover the variants.
- Use `add_local_model` with `copy=false` for large external files; use
  `copy=true` only when the workspace must be self-contained.
- `chat` is stateful. Call `reset_chat` between unrelated tasks; call
  `unload_model` when memory is needed elsewhere.
- With a small context (for example 1024), keep prompts/history short; default
  2048 is safer for tool/agent use.
- The core is local: chat and downloads run on the user's machine.

## Security

Models are local files. MCP tools, the chat engine and any mod that includes
this core run with the user's privileges. Only use model files and mods you
trust.

## License

Local Forge Core is part of Local Forge and is distributed under
AGPL-3.0-or-later; see `LICENSE`. GGUF chat uses `llama.cpp` (MIT) from the
workspace — include llama.cpp's license if you redistribute its binaries.

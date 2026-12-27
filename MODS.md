# Mods and MCP tools

Local Forge Agent can use tools from **MCP mods**. A mod is a folder in the
Local Forge app-data directory:

- Windows: `%APPDATA%\LocalForge\mods`
- Linux/macOS: `~/.config/LocalForge/mods` (or `$XDG_CONFIG_HOME/LocalForge/mods`)

Each mod folder contains a `mod.json` manifest and an MCP server that speaks
JSON-RPC 2.0 over stdio. The agent launches enabled servers on demand, offers
their tools to the model as ordinary function tools, and calls them when the
model chooses one.

## Two ways to create a tool

1. **By hand** — open **Settings → Mods and MCP** and press **Create MCP
   example**. It creates `mods/example-mcp/` with `mod.json` and a working
   Python MCP server (`echo` and `local_time` tools). Edit `server.py` to add
   your tools. A folder can also be created manually; the example shows the
   full shape.
2. **Ask the agent** — in Agent mode ask for a tool. The agent calls the
   built-in `create_mcp_tool` tool with a specification; Local Forge writes
   `mods/<id>/mod.json` and a complete Python MCP server for you. The new tools
   appear to the agent on the **next agent step** and in all later chats.

Example `create_mcp_tool` arguments:

```json
{
  "id": "calc",
  "name": "Calc tools",
  "description": "Simple math helpers",
  "tools": [
    {
      "name": "double",
      "description": "Double a number",
      "parameters": {
        "type": "object",
        "properties": {"n": {"type": "number"}},
        "required": ["n"]
      },
      "code": "return str(args['n'] * 2)"
    }
  ]
}
```

`code` is the **body** of a Python function, not a full `def`. It receives
`args` (a dict of the tool arguments) and should return a string or a
JSON-serializable value. Imports belong inside the body. The `parameters` field
is the JSON Schema the model sees. Pass `"overwrite": true` to replace an
existing mod with the same id.

## Manifest

`mod.json`:

```json
{
  "id": "calc",
  "name": "Calc tools",
  "version": "1.0.0",
  "description": "Simple math helpers",
  "enabled": true,
  "mcp": {
    "command": "{python}",
    "args": ["server.py"],
    "cwd": ".",
    "env": {},
    "timeout": 120
  }
}
```

- `id` — slug used in tool names; defaults to the folder name.
- `enabled` — set `false` to keep the mod installed but stop loading it.
- `mcp.command` / `mcp.args` — the server process. The app substitutes:
  - `{python}` — the Python interpreter running the Local Forge engine;
  - `{mod_dir}` — the mod folder;
  - environment variables (`%TEMP%`, `$HOME`, …).
- `mcp.cwd` — working directory, relative to the mod folder by default.
- `mcp.env` — extra environment variables.
- `mcp.timeout` — tool-call timeout in seconds (default 120).

On Windows a `.cmd`/`.bat` command (for example `npx`) is started through
`cmd.exe /c`.

## Tool names

Every MCP tool is exposed to the agent as:

```text
mcp_<id>__<tool>
```

For the example above that is `mcp_calc__double`. Names are sanitized and
limited to 64 characters. Built-in tools keep working separately.

## Server protocol

Use any MCP server implementation; the app needs the `tools` capability. The
stdio transport is newline-delimited JSON-RPC 2.0:

1. `initialize` with `protocolVersion`, `capabilities`, `clientInfo`;
2. notification `notifications/initialized`;
3. `tools/list` (pagination via `nextCursor` is supported);
4. `tools/call` with `name` and `arguments`.

A tool result is expected in the MCP shape:

```json
{"content": [{"type": "text", "text": "result text"}], "isError": false}
```

The source of the generated Python example is in
`Learning on CPU/src/mod_templates/server.py`; the same content is written by
**Create MCP example**.

## Reloading and errors

- The engine rescans the mods folder before every agent step. Adding a mod,
  editing `mod.json`, or editing a top-level code file (`.py`, `.js`, `.json`,
  `.toml`, …) restarts the affected servers and refreshes the tool list.
- A tool created by the agent is available on the next step of the same run.
- Server startup errors and stderr go to the chat engine log with a `[mods]`
  prefix (`%TEMP%\local_forge_chat.log` on Windows).

## Local Forge Core for mods

If a mod needs to chat with a model, download from Hugging Face or add local
models, include the headless `local-forge-core/` folder (also available as
`local-forge-core-0.1.0.zip`) and use its CLI or MCP server. It has no UI and
only those functions. See `local-forge-core/MCP.md` for the workspace layout,
MCP tools, CLI and AI integration notes.

## Security

Mods are local programs. They run with your user privileges, can access files
and the network, and are started from the command in `mod.json`. Only install
or create mods you trust.

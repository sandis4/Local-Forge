#!/usr/bin/env python3
"""Minimal MCP server for Local Forge mods.

Speaks JSON-RPC 2.0 over stdio. Add tools to TOOLS and implement them in
call_tool(). Never print logs to stdout: stdout is the protocol; use stderr.
"""

from __future__ import annotations

import datetime as _dt
import json
import sys

SERVER_NAME = "example-mcp"
SERVER_VERSION = "1.0.0"

for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8")
    except Exception:
        pass

TOOLS = [
    {
        "name": "echo",
        "description": "Return the input text unchanged.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "text": {"type": "string", "description": "Text to echo."},
            },
            "required": ["text"],
        },
    },
    {
        "name": "local_time",
        "description": "Return the current local date and time with timezone.",
        "inputSchema": {"type": "object", "properties": {}},
    },
]


def _text(value) -> dict:
    return {"content": [{"type": "text", "text": str(value)}], "isError": False}


def call_tool(name: str, arguments: dict) -> dict:
    arguments = arguments or {}
    if name == "echo":
        return _text(arguments.get("text", ""))
    if name == "local_time":
        return _text(_dt.datetime.now().astimezone().isoformat(timespec="seconds"))
    return {
        "content": [{"type": "text", "text": "Unknown tool: %s" % name}],
        "isError": True,
    }


def send(obj: dict) -> None:
    sys.stdout.write(json.dumps(obj, ensure_ascii=False, separators=(",", ":")) + "\n")
    sys.stdout.flush()


def main() -> None:
    for raw in sys.stdin:
        raw = raw.strip()
        if not raw:
            continue
        try:
            msg = json.loads(raw)
        except Exception:
            send({
                "jsonrpc": "2.0",
                "error": {"code": -32700, "message": "Parse error"},
            })
            continue
        if not isinstance(msg, dict):
            continue

        method = msg.get("method")
        msg_id = msg.get("id")
        params = msg.get("params") or {}

        if method == "initialize":
            send({
                "jsonrpc": "2.0",
                "id": msg_id,
                "result": {
                    "protocolVersion": params.get("protocolVersion") or "2025-06-18",
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": SERVER_NAME, "version": SERVER_VERSION},
                },
            })
        elif method in ("notifications/initialized", "notifications/cancelled"):
            pass
        elif method == "tools/list":
            send({"jsonrpc": "2.0", "id": msg_id, "result": {"tools": TOOLS}})
        elif method == "tools/call":
            try:
                result = call_tool(
                    str(params.get("name") or ""), params.get("arguments") or {}
                )
            except Exception as e:  # noqa: BLE001
                result = {
                    "content": [{"type": "text", "text": "Tool failed: %s" % e}],
                    "isError": True,
                }
            send({"jsonrpc": "2.0", "id": msg_id, "result": result})
        elif msg_id is not None:
            send({
                "jsonrpc": "2.0",
                "id": msg_id,
                "error": {"code": -32601, "message": "Method not found: %s" % method},
            })


if __name__ == "__main__":
    main()

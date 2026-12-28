"""MCP-моды Local Forge.

Каждая папка в ``mods/`` содержит ``mod.json`` с описанием MCP-сервера,
который общается с Local Forge через stdio (JSON-RPC 2.0).  Модуль находит
моды, запускает их серверы по требованию, отдаёт агенту список инструментов
и выполняет ``tools/call``.
"""

from __future__ import annotations

import atexit
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

import activity

PROTOCOL_VERSION = "2025-06-18"
CLIENT_INFO = {"name": "Local Forge", "version": "0.3.0-beta.2"}
MODS_DIR_NAME = "mods"
DEFAULT_CALL_TIMEOUT = 120.0
CODE_SUFFIXES = {
    ".py", ".js", ".mjs", ".cjs", ".ts", ".json", ".toml",
    ".yaml", ".yml", ".sh", ".bat", ".ps1",
}

_manager_lock = threading.Lock()
_manager = None
_process_hook = None


def mods_dir() -> Path:
    return activity.data_dir() / MODS_DIR_NAME


def set_process_hook(fn) -> None:
    """Хук для привязки дочернего процесса к Job Object (Windows)."""
    global _process_hook
    _process_hook = fn


def _log(message) -> None:
    try:
        print("[mods] %s" % message, file=sys.stderr, flush=True)
    except Exception:
        pass


def _expand(value, mod_dir: Path) -> str:
    text = str(value)
    text = text.replace("{mod_dir}", str(mod_dir))
    text = text.replace("{python}", sys.executable)
    return os.path.expandvars(text)


def _safe_name(value: str) -> str:
    value = re.sub(r"[^A-Za-z0-9_-]", "_", str(value or ""))
    return value or "mod"


def _prefixed(mod_id: str, tool_name: str) -> str:
    full = "mcp_%s__%s" % (_safe_name(mod_id), _safe_name(tool_name))
    return full[:64]


class McpError(RuntimeError):
    pass


class McpServer:
    """Один MCP-сервер (один мод)."""

    def __init__(self, mod_id: str, manifest: dict, mod_dir: Path):
        self.mod_id = mod_id
        self.manifest = manifest
        self.mod_dir = mod_dir
        self.mcp = manifest.get("mcp") or {}
        self.proc = None
        self.tools = []
        self._next_id = 0
        self._pending = {}
        self._pending_lock = threading.Lock()
        self._write_lock = threading.Lock()
        self._reader = None
        self._stderr_reader = None
        try:
            self.call_timeout = max(5.0, float(self.mcp.get("timeout") or DEFAULT_CALL_TIMEOUT))
        except (TypeError, ValueError):
            self.call_timeout = DEFAULT_CALL_TIMEOUT

    def _command_parts(self):
        command = _expand(self.mcp.get("command") or "", self.mod_dir).strip()
        if not command:
            raise McpError("mcp.command is empty")
        raw_args = self.mcp.get("args") or []
        if not isinstance(raw_args, list):
            raise McpError("mcp.args must be a list")
        args = [_expand(a, self.mod_dir) for a in raw_args]
        # На Windows npx/pnpm и подобные приходят как .cmd/.bat:
        # CreateProcess не умеет запускать их напрямую, нужен cmd.exe /c.
        resolved = shutil.which(command)
        if os.name == "nt" and resolved and resolved.lower().endswith((".cmd", ".bat")):
            return [os.environ.get("COMSPEC", "cmd.exe"), "/c", resolved] + args
        return [command] + args

    def _cwd(self) -> str:
        raw = _expand(self.mcp.get("cwd") or ".", self.mod_dir)
        path = Path(raw)
        if not path.is_absolute():
            path = (self.mod_dir / path).resolve()
        if not path.is_dir():
            raise McpError("mcp.cwd does not exist: %s" % path)
        return str(path)

    def start(self):
        command = self._command_parts()
        cwd = self._cwd()
        env = os.environ.copy()
        extra = self.mcp.get("env") or {}
        if isinstance(extra, dict):
            for key, value in extra.items():
                env[str(key)] = _expand(value, self.mod_dir)
        env.setdefault("PYTHONIOENCODING", "utf-8")
        env.setdefault("PYTHONUNBUFFERED", "1")
        flags = 0x08000000 if os.name == "nt" else 0
        try:
            self.proc = subprocess.Popen(
                command,
                cwd=cwd,
                env=env,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
                creationflags=flags,
            )
        except Exception as e:  # noqa: BLE001
            raise McpError("failed to start %r: %s" % (command[0], e)) from e
        if _process_hook:
            try:
                _process_hook(self.proc)
            except Exception:
                pass

        self._reader = threading.Thread(
            target=self._read_stdout, name="mcp-out-%s" % self.mod_id, daemon=True
        )
        self._reader.start()
        self._stderr_reader = threading.Thread(
            target=self._read_stderr, name="mcp-err-%s" % self.mod_id, daemon=True
        )
        self._stderr_reader.start()

        self.request(
            "initialize",
            {
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {},
                "clientInfo": CLIENT_INFO,
            },
            timeout=30.0,
        )
        self.notify("notifications/initialized", {})
        self.tools = self._list_tools()
        return self.tools

    def _list_tools(self):
        tools = []
        cursor = None
        for _ in range(100):
            params = {} if cursor is None else {"cursor": cursor}
            result = self.request("tools/list", params, timeout=30.0)
            if not isinstance(result, dict):
                break
            batch = result.get("tools") or []
            if isinstance(batch, list):
                tools.extend(batch)
            cursor = result.get("nextCursor")
            if not cursor:
                break
        return tools

    def _send(self, obj) -> None:
        if self.proc is None or self.proc.stdin is None:
            raise McpError("MCP server is not running")
        line = json.dumps(obj, ensure_ascii=False, separators=(",", ":")) + "\n"
        with self._write_lock:
            try:
                self.proc.stdin.write(line)
                self.proc.stdin.flush()
            except Exception as e:  # noqa: BLE001
                raise McpError("failed to write to MCP server: %s" % e) from e

    def notify(self, method: str, params=None) -> None:
        self._send({"jsonrpc": "2.0", "method": method, "params": params or {}})

    def request(self, method: str, params=None, timeout: float = 30.0):
        if self.proc is None or self.proc.poll() is not None:
            raise McpError("MCP server is not running")
        with self._pending_lock:
            self._next_id += 1
            req_id = self._next_id
            event = threading.Event()
            box = {}
            self._pending[req_id] = (event, box)
        try:
            self._send({
                "jsonrpc": "2.0",
                "id": req_id,
                "method": method,
                "params": params or {},
            })
            if not event.wait(timeout):
                raise McpError("timeout waiting for MCP %s" % method)
            if box.get("closed"):
                raise McpError("MCP server closed while waiting for %s" % method)
            msg = box.get("msg") or {}
        finally:
            with self._pending_lock:
                self._pending.pop(req_id, None)
        if "error" in msg:
            err = msg.get("error") or {}
            raise McpError("%s: %s" % (method, err.get("message") or err))
        return msg.get("result")

    def _read_stdout(self) -> None:
        try:
            assert self.proc is not None and self.proc.stdout is not None
            for raw in self.proc.stdout:
                line = raw.lstrip("\ufeff").strip()
                if not line:
                    continue
                try:
                    msg = json.loads(line)
                except Exception:
                    _log("%s: non-JSON output: %s" % (self.mod_id, line[:200]))
                    continue
                if not isinstance(msg, dict):
                    continue
                if "id" in msg:
                    with self._pending_lock:
                        item = self._pending.get(msg.get("id"))
                    if item:
                        event, box = item
                        box["msg"] = msg
                        event.set()
                elif "method" in msg:
                    # Сервер спросил клиента (roots/sampling/...). Мы не
                    # объявляем этих возможностей, но отвечаем корректно.
                    if "id" in msg:
                        if msg.get("method") == "ping":
                            self._send({"jsonrpc": "2.0", "id": msg["id"], "result": {}})
                        else:
                            self._send({
                                "jsonrpc": "2.0",
                                "id": msg["id"],
                                "error": {
                                    "code": -32601,
                                    "message": "Method not supported by Local Forge",
                                },
                            })
        except Exception as e:  # noqa: BLE001
            _log("%s: stdout reader stopped: %s" % (self.mod_id, e))
        finally:
            with self._pending_lock:
                pending = list(self._pending.values())
                self._pending.clear()
            for event, box in pending:
                box["closed"] = True
                event.set()

    def _read_stderr(self) -> None:
        try:
            assert self.proc is not None and self.proc.stderr is not None
            for raw in self.proc.stderr:
                line = raw.rstrip()
                if line:
                    _log("%s: %s" % (self.mod_id, line[:1000]))
        except Exception:
            pass

    def call(self, tool_name: str, arguments: dict):
        return self.request(
            "tools/call",
            {"name": tool_name, "arguments": arguments or {}},
            timeout=self.call_timeout,
        )

    def close(self) -> None:
        proc = self.proc
        self.proc = None
        if proc is None:
            return
        try:
            if proc.stdin is not None:
                proc.stdin.close()
        except Exception:
            pass
        try:
            proc.terminate()
            proc.wait(timeout=3.0)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass


def _format_tool_result(result) -> tuple[bool, str]:
    if not isinstance(result, dict):
        return True, "" if result is None else json.dumps(result, ensure_ascii=False)
    is_error = bool(result.get("isError"))
    parts = []
    content = result.get("content")
    if isinstance(content, list):
        for item in content:
            if not isinstance(item, dict):
                parts.append(str(item))
                continue
            kind = item.get("type")
            if kind == "text":
                parts.append(str(item.get("text") or ""))
            elif kind == "resource":
                res = item.get("resource") or {}
                parts.append(str(res.get("text") or res.get("uri") or json.dumps(res, ensure_ascii=False)))
            elif kind == "image":
                parts.append("[image %s]" % (item.get("mimeType") or "?"))
            else:
                parts.append(json.dumps(item, ensure_ascii=False))
    if not parts and "structuredContent" in result:
        parts.append(json.dumps(result.get("structuredContent"), ensure_ascii=False))
    text = "\n".join(parts).strip()
    if not text:
        text = json.dumps(result, ensure_ascii=False)
    return (not is_error), text


def _clean_code(code) -> str:
    import textwrap

    text = str(code or "").replace("\r\n", "\n").replace("\r", "\n").strip("\n")
    if text.strip().startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].strip().startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        text = "\n".join(lines)
    text = textwrap.dedent(text).strip("\n")
    return text if text.strip() else "return ''"


def _indent_block(text: str, spaces: int) -> str:
    prefix = " " * spaces
    return "\n".join((prefix + line) if line.strip() else "" for line in text.splitlines())


_SERVER_TEMPLATE = '''#!/usr/bin/env python3
"""Generated MCP server for Local Forge."""
from __future__ import annotations

import json
import sys

for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8")
    except Exception:
        pass

SERVER_NAME = @@SERVER_NAME_LITERAL@@
SERVER_VERSION = @@SERVER_VERSION_LITERAL@@
TOOLS = @@TOOLS_REPR@@


def _run_tool(name, args):
@@RUN_BODY@@
    raise ValueError("Unknown tool: %s" % name)


def _call_tool(name, args):
    try:
        value = _run_tool(name, args)
        if value is None:
            text = ""
        elif isinstance(value, str):
            text = value
        else:
            text = json.dumps(value, ensure_ascii=False)
        return {"content": [{"type": "text", "text": text}], "isError": False}
    except Exception as e:
        return {"content": [{"type": "text", "text": "%s: %s" % (type(e).__name__, e)}], "isError": True}


def _send(obj):
    sys.stdout.write(json.dumps(obj, ensure_ascii=False, separators=(",", ":")) + "\\n")
    sys.stdout.flush()


def main():
    for raw in sys.stdin:
        raw = raw.strip()
        if not raw:
            continue
        try:
            msg = json.loads(raw)
        except Exception:
            _send({"jsonrpc": "2.0", "error": {"code": -32700, "message": "Parse error"}})
            continue
        if not isinstance(msg, dict):
            continue
        method = msg.get("method")
        msg_id = msg.get("id")
        params = msg.get("params") or {}
        if method == "initialize":
            _send({"jsonrpc": "2.0", "id": msg_id, "result": {
                "protocolVersion": params.get("protocolVersion") or "2025-06-18",
                "capabilities": {"tools": {}},
                "serverInfo": {"name": SERVER_NAME, "version": SERVER_VERSION},
            }})
        elif method in ("notifications/initialized", "notifications/cancelled"):
            pass
        elif method == "tools/list":
            _send({"jsonrpc": "2.0", "id": msg_id, "result": {"tools": TOOLS}})
        elif method == "tools/call":
            _send({"jsonrpc": "2.0", "id": msg_id,
                   "result": _call_tool(str(params.get("name") or ""), params.get("arguments") or {})})
        elif msg_id is not None:
            _send({"jsonrpc": "2.0", "id": msg_id,
                   "error": {"code": -32601, "message": "Method not found"}})


if __name__ == "__main__":
    main()
'''


def _render_generated_server(server_name: str, version: str, tools_list: list) -> str:
    branches = []
    for index, tool in enumerate(tools_list):
        keyword = "if" if index == 0 else "elif"
        branches.append(
            "    %s name == %s:" % (keyword, json.dumps(tool["name"], ensure_ascii=False))
        )
        branches.append(_indent_block(tool["code"], 8))
    run_body = "\n".join(branches)
    tools_repr = repr([
        {
            "name": t["name"],
            "description": t["description"],
            "inputSchema": t["schema"],
        }
        for t in tools_list
    ])
    return (
        _SERVER_TEMPLATE
        .replace("@@SERVER_NAME_LITERAL@@", json.dumps(server_name, ensure_ascii=False))
        .replace("@@SERVER_VERSION_LITERAL@@", json.dumps(version, ensure_ascii=False))
        .replace("@@TOOLS_REPR@@", tools_repr)
        .replace("@@RUN_BODY@@", run_body)
    )


def _existing_mod_ids():
    result = {}
    base = mods_dir()
    if not base.is_dir():
        return result
    for folder in base.iterdir():
        if not folder.is_dir():
            continue
        try:
            manifest = json.loads((folder / "mod.json").read_text(encoding="utf-8"))
        except Exception:
            continue
        if isinstance(manifest, dict):
            mod_id = str(manifest.get("id") or folder.name)
            result[mod_id] = folder.name
    return result


def create_tool(spec) -> tuple[bool, str]:
    """Создать MCP-инструмент (мод) по JSON-описанию от агента."""
    try:
        if not isinstance(spec, dict):
            return False, "create_mcp_tool expects an object"
        raw_id = str(spec.get("id") or "").strip()
        if not raw_id:
            return False, "id is required"
        folder_name = _safe_name(raw_id).lower()
        name = str(spec.get("name") or raw_id)
        description = str(spec.get("description") or "")
        overwrite = bool(spec.get("overwrite"))
        raw_tools = spec.get("tools")
        if not isinstance(raw_tools, list) or not raw_tools:
            return False, "tools must be a non-empty list"

        tools = []
        seen = set()
        for index, raw in enumerate(raw_tools):
            if not isinstance(raw, dict):
                return False, "tool %d must be an object" % index
            tool_name = str(raw.get("name") or "").strip()
            if not tool_name:
                return False, "tool %d: name is required" % index
            if tool_name in seen:
                return False, "duplicate tool name: %s" % tool_name
            seen.add(tool_name)
            schema = raw.get("parameters") or {"type": "object", "properties": {}}
            if not isinstance(schema, dict):
                return False, "tool %s: parameters must be a JSON schema object" % tool_name
            schema = dict(schema)
            schema.setdefault("type", "object")
            if schema.get("type") == "object":
                schema.setdefault("properties", {})
            tools.append({
                "name": tool_name,
                "description": str(raw.get("description") or ""),
                "schema": schema,
                "code": _clean_code(raw.get("code")),
            })

        existing = _existing_mod_ids()
        base = mods_dir()
        folder = base / folder_name
        other_folder = existing.get(folder_name)
        if other_folder is not None and other_folder != folder_name:
            return False, "id '%s' is already used by folder '%s'" % (folder_name, other_folder)
        if folder.exists() and not overwrite:
            return False, "mod '%s' already exists; pass overwrite=true to replace it" % folder_name

        version = "1.0.0"
        manifest = {
            "id": folder_name,
            "name": name,
            "version": version,
            "description": description,
            "enabled": True,
            "mcp": {
                "command": "{python}",
                "args": ["server.py"],
                "cwd": ".",
            },
        }
        server_code = _render_generated_server(name, version, tools)
        try:
            compile(server_code, "server.py", "exec")
        except SyntaxError as e:
            return False, "generated server.py has a syntax error: %s (line %s)" % (e.msg, e.lineno)

        base.mkdir(parents=True, exist_ok=True)
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "mod.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        (folder / "server.py").write_text(server_code, encoding="utf-8", newline="\n")

        prefix_names = ", ".join(_prefixed(folder_name, t["name"]) for t in tools)
        return (
            True,
            "Created MCP mod '%s' with %d tool(s): %s. "
            "The tools become available on the next agent step. Path: %s"
            % (folder_name, len(tools), prefix_names, folder),
        )
    except Exception as e:  # noqa: BLE001
        return False, "create_mcp_tool failed: %s: %s" % (type(e).__name__, e)


class ModsManager:
    def __init__(self):
        self._lock = threading.RLock()
        self._servers = []
        self._tools = {}
        self._definitions = []
        self._signature = None
        self._loaded = False

    def _signature_now(self):
        base = mods_dir()
        if not base.is_dir():
            return None
        try:
            folders = sorted(base.iterdir(), key=lambda p: p.name)
        except Exception:
            return None
        items = []
        for folder in folders:
            if not folder.is_dir():
                continue
            manifest = folder / "mod.json"
            if not manifest.is_file():
                continue
            try:
                stat = manifest.stat()
                code = []
                for item in folder.iterdir():
                    if item.is_file() and item.suffix.lower() in CODE_SUFFIXES:
                        try:
                            cst = item.stat()
                            code.append((item.name, cst.st_mtime_ns, cst.st_size))
                        except OSError:
                            pass
                items.append((
                    folder.name, stat.st_mtime_ns, stat.st_size,
                    tuple(sorted(code)),
                ))
            except OSError:
                continue
        return tuple(items)

    def _close_servers(self):
        for server in self._servers:
            try:
                server.close()
            except Exception:
                pass
        self._servers = []
        self._tools = {}
        self._definitions = []

    def _load(self):
        base = mods_dir()
        if not base.is_dir():
            return
        folders = sorted(base.iterdir(), key=lambda p: p.name)
        for folder in folders:
            if not folder.is_dir():
                continue
            manifest_path = folder / "mod.json"
            if not manifest_path.is_file():
                continue
            try:
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            except Exception as e:  # noqa: BLE001
                _log("%s: invalid mod.json: %s" % (folder.name, e))
                continue
            if not isinstance(manifest, dict):
                _log("%s: mod.json must be an object" % folder.name)
                continue
            if manifest.get("enabled", True) is False:
                continue
            mcp = manifest.get("mcp")
            if not isinstance(mcp, dict):
                _log("%s: no mcp server configured" % folder.name)
                continue
            mod_id = str(manifest.get("id") or folder.name)
            server = McpServer(mod_id, manifest, folder)
            try:
                tools = server.start()
            except Exception as e:  # noqa: BLE001
                _log("%s: %s" % (mod_id, e))
                try:
                    server.close()
                except Exception:
                    pass
                continue
            self._servers.append(server)
            count = 0
            for tool in tools:
                if not isinstance(tool, dict):
                    continue
                raw_name = str(tool.get("name") or "")
                if not raw_name:
                    continue
                name = _prefixed(mod_id, raw_name)
                if name in self._tools:
                    base_name = name
                    for n in range(2, 100):
                        suffix = "_%d" % n
                        name = base_name[:64 - len(suffix)] + suffix
                        if name not in self._tools:
                            break
                schema = tool.get("inputSchema")
                if not isinstance(schema, dict):
                    schema = {"type": "object", "properties": {}}
                description = str(tool.get("description") or "")
                self._definitions.append({
                    "type": "function",
                    "function": {
                        "name": name,
                        "description": description,
                        "parameters": schema,
                    },
                })
                self._tools[name] = (server, raw_name)
                count += 1
            _log("%s: connected, %d tool(s)" % (mod_id, count))

    def _ensure(self):
        signature = self._signature_now()
        if self._loaded and signature == self._signature:
            return
        self._close_servers()
        self._signature = signature
        self._loaded = True
        if signature is None:
            return
        try:
            self._load()
        except Exception as e:  # noqa: BLE001
            _log("load failed: %s" % e)

    def tool_definitions(self):
        with self._lock:
            self._ensure()
            return list(self._definitions)

    def call_tool(self, name: str, arguments: dict):
        with self._lock:
            self._ensure()
            entry = self._tools.get(name)
        if entry is None:
            return None
        server, raw_name = entry
        try:
            result = server.call(raw_name, arguments if isinstance(arguments, dict) else {})
        except Exception as e:  # noqa: BLE001
            return False, "MCP %s: %s" % (server.mod_id, e)
        return _format_tool_result(result)

    def close(self):
        with self._lock:
            self._close_servers()
            self._signature = None
            self._loaded = False


def get_manager() -> ModsManager:
    global _manager
    with _manager_lock:
        if _manager is None:
            _manager = ModsManager()
            atexit.register(_manager.close)
        return _manager


def tool_definitions():
    return get_manager().tool_definitions()


def call_tool(name: str, arguments: dict):
    return get_manager().call_tool(name, arguments)


def close_all() -> None:
    global _manager
    with _manager_lock:
        manager = _manager
        _manager = None
    if manager is not None:
        manager.close()

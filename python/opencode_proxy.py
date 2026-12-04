#!/usr/bin/env python3
"""OpenCode -> Local Forge bridge.

OpenCode talks to this local OpenAI-compatible proxy.  On the first chat
request the proxy opens Local Forge (if it is not already running), waits for
the user to select/load a model, and then forwards the request to Local Forge's
own /v1 API.

No third-party packages are required.  Run it with Python 3.10+:

    python "Learning on CPU/python/opencode_proxy.py"

Then point OpenCode at http://127.0.0.1:8765/v1.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import ProxyHandler, Request, build_opener

API_MODEL = "current-activated"
DEFAULT_API = "http://127.0.0.1:8000"
DEFAULT_PORT = 8765
DEFAULT_KEY = "1"
# Localhost must not go through system HTTP_PROXY.
_OPENER = build_opener(ProxyHandler({}))


def log(message: str) -> None:
    print(f"[opencode] {message}", flush=True)


class BridgeError(RuntimeError):
    pass


def _app_dir() -> Path:
    # Both layouts keep local-forge next to the python/ folder:
    #   dev:     <project>/Learning on CPU/{local-forge.exe, python/}
    #   release: <install>/{local-forge.exe, python/}
    return Path(__file__).resolve().parent.parent


def _project_root() -> Path:
    env = os.environ.get("LOCAL_FORGE_WORKSPACE")
    if env:
        return Path(env).expanduser().resolve()
    app = _app_dir()
    # Dev tree: <project>/Learning on CPU/python -> <project>
    if app.name.lower() == "learning on cpu" and app.parent != app:
        return app.parent
    # Release/install: run from the folder containing local-forge.exe.
    return app


def _settings_path(exe: Path) -> Path:
    """Mirror src/settings.rs: APPDATA on Windows, otherwise next to exe."""
    appdata = os.environ.get("APPDATA")
    if appdata:
        return Path(appdata) / "LocalForge" / "settings.json"
    return exe.parent / "local-forge.json"


def _find_exe(explicit: str | None = None) -> Path | None:
    if explicit:
        p = Path(explicit).expanduser()
        return p if p.is_file() else None

    env = os.environ.get("LOCAL_FORGE_EXE")
    if env:
        p = Path(env).expanduser()
        if p.is_file():
            return p

    app = _app_dir()
    root = _project_root()
    names = ["local-forge.exe", "local-forge"] if os.name == "nt" else ["local-forge", "local-forge.exe"]
    candidates = []
    for name in names:
        candidates.extend([
            app / name,
            app / "target" / "release" / name,
            app / "target" / "debug" / name,
            root / name,
        ])
    for p in candidates:
        if p.is_file():
            return p
    return None


def _app_running(exe: Path | None) -> bool:
    name = (exe.name if exe else "local-forge.exe").lower()
    try:
        if os.name == "nt":
            out = subprocess.run(
                ["tasklist", "/FI", f"IMAGENAME eq {name}", "/NH"],
                capture_output=True, text=True, timeout=5, check=False,
            ).stdout.lower()
            return name in out
        out = subprocess.run(
            ["pgrep", "-f", name], capture_output=True, text=True, timeout=5, check=False,
        )
        return out.returncode == 0
    except Exception:
        return False


def _enable_api(exe: Path, api_port: int) -> None:
    """Enable Local Forge's API in settings.json before the app starts.

    Only called when Local Forge is not running, so we cannot overwrite a
    setting that the GUI is using right now.
    """
    path = _settings_path(exe)
    try:
        data = {}
        if path.is_file():
            data = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                data = {}
        data["chat_api"] = True
        data["chat_api_port"] = int(api_port)
        data["chat_api_host"] = ""
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, path)
        log(f"API включён в {path}")
    except Exception as e:
        log(f"не смог включить API в settings.json: {e}")


class Bridge:
    def __init__(self, api: str, api_key: str, exe: Path | None,
                 wait_seconds: int, no_launch: bool, enable_api: bool,
                 upstream_timeout: int = 900):
        self.api = api.rstrip("/")
        self.api_key = api_key
        self.exe = exe
        self.wait_seconds = max(5, int(wait_seconds))
        self.no_launch = no_launch
        self.enable_api = enable_api
        self.upstream_timeout = max(10, int(upstream_timeout))
        self._lock = threading.Lock()
        self._launch_at = 0.0

    def _auth_headers(self) -> dict:
        return {"Authorization": f"Bearer {self.api_key}"}

    def healthy(self, timeout: float = 1.5) -> bool:
        req = Request(self.api + "/v1/models", headers=self._auth_headers())
        try:
            with _OPENER.open(req, timeout=timeout) as resp:
                return 200 <= int(getattr(resp, "status", 200)) < 300
        except Exception:
            return False

    def _launch(self) -> None:
        if not self.exe:
            raise BridgeError(
                "не нашёл local-forge.exe. Укажи LOCAL_FORGE_EXE или --exe.")
        if _app_running(self.exe):
            log("Local Forge уже запущен, жду API...")
            if self.enable_api:
                log("если API выключен — включи его в Настройки → API (порт 8000)")
            return

        if self.enable_api:
            try:
                port = int(urlsplit(self.api).port or 8000)
            except Exception:
                port = 8000
            _enable_api(self.exe, port)

        log(f"открываю Local Forge: {self.exe}")
        kwargs = {"cwd": str(_project_root()), "close_fds": True}
        if os.name == "nt":
            kwargs["creationflags"] = 0x00000200  # CREATE_NEW_PROCESS_GROUP
        else:
            kwargs["start_new_session"] = True
        try:
            subprocess.Popen([str(self.exe)], **kwargs)
        except Exception as e:
            raise BridgeError(f"не удалось запустить Local Forge: {e}") from e

    def ensure_ready(self) -> None:
        if self.healthy():
            return

        with self._lock:
            if self.healthy():
                return
            now = time.monotonic()
            if not self.no_launch and now - self._launch_at > 30:
                self._launch_at = now
                self._launch()

            deadline = time.monotonic() + self.wait_seconds
            last_note = 0.0
            while time.monotonic() < deadline:
                if self.healthy():
                    log("Local Forge API готов, отправляю запрос")
                    return
                left = int(deadline - time.monotonic())
                if time.monotonic() - last_note >= 15:
                    last_note = time.monotonic()
                    log(f"жду загрузку модели в Local Forge... осталось {left} с")
                time.sleep(2.0)

        raise BridgeError(
            "Local Forge не поднял API за отведённое время. "
            "Выбери модель в Local Forge, нажми «Загрузить» и включи API "
            "(Настройки → API, порт 8000).")


def _model_list() -> dict:
    now = int(time.time())
    return {
        "object": "list",
        "data": [{
            "id": API_MODEL,
            "object": "model",
            "created": now,
            "owned_by": "local-forge",
        }],
    }


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "LocalForgeOpenCodeBridge/0.1"

    def log_message(self, fmt: str, *args) -> None:
        log(f"{self.address_string()} {fmt % args}")

    @property
    def bridge(self) -> Bridge:
        return self.server.bridge  # type: ignore[attr-defined]

    def _send_json(self, status: int, payload: dict) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(body)
        self.close_connection = True

    def _error(self, status: int, message: str, code: str = "local_forge_error") -> None:
        self._send_json(status, {
            "error": {
                "message": message,
                "type": "local_forge_error",
                "code": code,
            }
        })

    def _read_body(self) -> bytes:
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            length = 0
        return self.rfile.read(length) if length > 0 else b""

    def do_OPTIONS(self) -> None:
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Authorization, Content-Type, X-API-Key")
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_GET(self) -> None:
        path = urlsplit(self.path).path
        if path == "/health":
            self._send_json(200, {
                "ok": self.bridge.healthy(),
                "api": self.bridge.api,
                "model": API_MODEL,
            })
            return
        if path.rstrip("/") in ("/v1/models", "/models", f"/v1/models/{API_MODEL}", f"/models/{API_MODEL}"):
            if path.rstrip("/").endswith("/" + API_MODEL):
                self._send_json(200, _model_list()["data"][0])
            else:
                self._send_json(200, _model_list())
            return
        self._proxy("GET")

    def do_POST(self) -> None:
        path = urlsplit(self.path).path
        body = self._read_body()
        if path in ("/v1/chat/completions", "/chat/completions"):
            try:
                self.bridge.ensure_ready()
            except BridgeError as e:
                log(str(e))
                self._error(503, str(e), "model_not_loaded")
                return
        self._proxy("POST", body)

    def _proxy(self, method: str, body: bytes = b"") -> None:
        headers = {}
        for key, value in self.headers.items():
            lk = key.lower()
            if lk in ("host", "authorization", "content-length", "connection",
                      "transfer-encoding", "proxy-connection"):
                continue
            headers[key] = value
        headers["Authorization"] = f"Bearer {self.bridge.api_key}"

        target = self.bridge.api + self.path
        req = Request(target, data=body if method == "POST" else None,
                      headers=headers, method=method)
        try:
            upstream = _OPENER.open(req, timeout=self.bridge.upstream_timeout)
        except HTTPError as e:
            self._relay_error(e)
            return
        except URLError as e:
            self._error(502, f"Local Forge API недоступен: {e.reason}", "upstream_unreachable")
            return
        except Exception as e:
            self._error(502, f"ошибка запроса к Local Forge: {e}", "upstream_error")
            return

        try:
            with upstream:
                self.send_response(upstream.status)
                for key, value in upstream.headers.items():
                    if key.lower() in ("connection", "transfer-encoding", "content-length"):
                        continue
                    self.send_header(key, value)
                self.send_header("Connection", "close")
                self.end_headers()
                while True:
                    chunk = upstream.read(8192)
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception as e:
            log(f"stream error: {e}")
        finally:
            self.close_connection = True

    def _relay_error(self, err: HTTPError) -> None:
        try:
            body = err.read()
            self.send_response(err.code)
            for key, value in err.headers.items():
                if key.lower() in ("connection", "transfer-encoding", "content-length"):
                    continue
                self.send_header(key, value)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(body)
        except Exception:
            pass
        finally:
            self.close_connection = True


def _print_config(port: int) -> None:
    cfg = {
        "$schema": "https://opencode.ai/config.json",
        "providers": {
            "local-forge": {
                "name": "Local Forge",
                "package": "@opencode/ai/providers/openai-compatible",
                "env": ["LOCAL_FORGE_API_KEY"],
                "settings": {
                    "baseURL": f"http://127.0.0.1:{port}/v1",
                    "headerTimeout": 900000,
                },
                "models": {
                    API_MODEL: {
                        "name": "Local Forge — текущая модель",
                        "limit": {"context": 32768, "output": 4096},
                    }
                },
            }
        },
        "model": f"local-forge/{API_MODEL}",
    }
    print(json.dumps(cfg, ensure_ascii=False, indent=2))


def main() -> int:
    parser = argparse.ArgumentParser(description="OpenCode ↔ Local Forge bridge")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--api", default=os.environ.get("LOCAL_FORGE_API", DEFAULT_API),
                        help="Local Forge OpenAI API, e.g. http://127.0.0.1:8000")
    parser.add_argument("--api-key", default=os.environ.get("LOCAL_FORGE_API_KEY", DEFAULT_KEY))
    parser.add_argument("--exe", default=None, help="path to local-forge(.exe)")
    parser.add_argument("--wait", type=int, default=int(os.environ.get("LOCAL_FORGE_WAIT", "600")),
                        help="seconds to wait for model load")
    parser.add_argument("--upstream-timeout", type=int,
                        default=int(os.environ.get("LOCAL_FORGE_UPSTREAM_TIMEOUT", "900")),
                        help="seconds allowed for Local Forge to stream a response")
    parser.add_argument("--no-launch", action="store_true",
                        help="do not launch Local Forge; only proxy an already loaded model")
    parser.add_argument("--no-enable-api", action="store_true",
                        help="do not set chat_api=true in Local Forge settings")
    parser.add_argument("--print-config", action="store_true",
                        help="print an OpenCode provider config snippet and exit")
    args = parser.parse_args()

    if args.print_config:
        _print_config(args.port)
        return 0

    exe = _find_exe(args.exe)
    if not exe and not args.no_launch:
        print("[opencode] local-forge.exe не найден; используй --exe или LOCAL_FORGE_EXE",
              file=sys.stderr)
    bridge = Bridge(
        api=args.api,
        api_key=args.api_key,
        exe=exe,
        wait_seconds=args.wait,
        no_launch=args.no_launch,
        enable_api=not args.no_enable_api,
        upstream_timeout=args.upstream_timeout,
    )
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    server.daemon_threads = True
    server.bridge = bridge  # type: ignore[attr-defined]
    log(f"слушаю http://{args.host}:{args.port}/v1 -> {args.api}/v1")
    log(f"модель: {API_MODEL}; ключ: {args.api_key}")
    if exe:
        log(f"Local Forge: {exe}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        log("остановлен")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    raise SystemExit(main())

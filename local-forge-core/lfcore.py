#!/usr/bin/env python3
"""Local Forge Core — small headless CLI and MCP server.

No UI. It exposes the parts needed by mods:
  * chat with local GGUF / Transformers models;
  * Hugging Face search and model download;
  * adding your own model files/directories.

MCP mode:  python lfcore.py mcp [--workspace DIR]
CLI mode:  python lfcore.py --help
"""

from __future__ import annotations

import argparse
import json
import os
import queue
import re
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

CORE_VERSION = "0.1.0"
HERE = Path(__file__).resolve().parent
ENGINE_SCRIPT = HERE / "chat_engine.py"
HF_SCRIPT = HERE / "hf_tools.py"
REGISTRY_NAME = "local_forge_models.json"
DEFAULT_CTX = 2048
DEFAULT_MAX_TOKENS = 256
DEFAULT_TEMPERATURE = 0.7
LOAD_TIMEOUT = 1800.0
CHAT_EVENT_TIMEOUT = 900.0
HF_DOWNLOAD_TIMEOUT = 21600.0

for _stream in (sys.stdin, sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8")
    except Exception:
        pass


def log(message) -> None:
    try:
        print(str(message), file=sys.stderr, flush=True)
    except Exception:
        pass


def _creationflags() -> int:
    return 0x08000000 if os.name == "nt" else 0


def _json_text(value) -> str:
    return json.dumps(value, ensure_ascii=False, indent=2)


class CoreError(RuntimeError):
    pass


def _split_info(name: str):
    low = name.lower()
    if not low.endswith(".gguf"):
        return None
    stem = name[:-5]
    match = re.match(r"^(.*)-(\d+)-of-(\d+)$", stem, re.I)
    if not match:
        return None
    part = int(match.group(2))
    total = int(match.group(3))
    if total < 2 or part < 1 or part > total:
        return None
    return match.group(1), part, total


def _safe_filename(name: str) -> str:
    value = str(name or "").strip()
    value = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", value)
    value = value.strip(" .")
    return value or "model"


def _kind_for_path(path: Path):
    try:
        if path.is_file() and path.suffix.lower() == ".gguf":
            return "gguf"
        if path.is_dir() and (path / "config.json").is_file():
            return "transformers"
    except OSError:
        pass
    return None


def _dir_size_mb(path: Path) -> float:
    total = 0
    try:
        for item in path.rglob("*"):
            if item.is_file():
                try:
                    total += item.stat().st_size
                except OSError:
                    pass
    except OSError:
        pass
    return round(total / 1048576.0, 1)


def _file_size_mb(path: Path) -> float:
    try:
        return round(path.stat().st_size / 1048576.0, 1)
    except OSError:
        return 0.0


class EngineProcess:
    """One chat_engine.py child process."""

    def __init__(self, workspace: Path):
        self.workspace = workspace
        self.proc = None
        self.q = queue.Queue()

    def is_alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def start(self) -> None:
        if self.is_alive():
            return
        self.close()
        if not ENGINE_SCRIPT.is_file():
            raise CoreError("chat_engine.py not found: %s" % ENGINE_SCRIPT)
        env = os.environ.copy()
        env.setdefault("PYTHONUNBUFFERED", "1")
        env.setdefault("PYTHONIOENCODING", "utf-8")
        self.q = queue.Queue()
        try:
            self.proc = subprocess.Popen(
                [sys.executable, str(ENGINE_SCRIPT)],
                cwd=str(self.workspace),
                env=env,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
                creationflags=_creationflags(),
            )
        except Exception as e:  # noqa: BLE001
            raise CoreError("failed to start chat engine: %s" % e) from e
        q = self.q
        threading.Thread(
            target=self._read_stdout, args=(self.proc, q), daemon=True
        ).start()
        threading.Thread(
            target=self._read_stderr, args=(self.proc,), daemon=True
        ).start()

    def _read_stdout(self, proc, q) -> None:
        try:
            assert proc.stdout is not None
            for raw in proc.stdout:
                line = raw.strip()
                if not line:
                    continue
                try:
                    event = json.loads(line)
                except Exception:
                    log("[engine] %s" % line[:500])
                    continue
                q.put(event)
        except Exception:
            pass
        finally:
            q.put({"ev": "__eof__"})

    def _read_stderr(self, proc) -> None:
        try:
            assert proc.stderr is not None
            for raw in proc.stderr:
                line = raw.rstrip()
                if line:
                    log("[engine] %s" % line[:1000])
        except Exception:
            pass

    def send(self, obj) -> None:
        if not self.is_alive():
            raise CoreError("chat engine is not running")
        try:
            self.proc.stdin.write(json.dumps(obj, ensure_ascii=False) + "\n")
            self.proc.stdin.flush()
        except Exception as e:  # noqa: BLE001
            raise CoreError("failed to talk to chat engine: %s" % e) from e

    def next_event(self, timeout=None):
        deadline = time.time() + timeout if timeout is not None else None
        while True:
            try:
                event = self.q.get(timeout=0.5)
            except queue.Empty:
                if not self.is_alive():
                    raise CoreError("chat engine exited")
                if deadline is not None and time.time() > deadline:
                    raise CoreError("timeout waiting for the chat engine")
                continue
            if event.get("ev") == "__eof__":
                raise CoreError("chat engine stopped")
            return event

    def wait_for(self, kinds, timeout: float = LOAD_TIMEOUT):
        deadline = time.time() + timeout if timeout else None
        wanted = set(kinds)
        while True:
            if deadline is not None:
                remaining = deadline - time.time()
                if remaining <= 0:
                    raise CoreError("timeout waiting for the chat engine")
            else:
                remaining = None
            event = self.next_event(remaining)
            kind = event.get("ev")
            if kind in wanted:
                return event
            if kind == "error":
                raise CoreError(event.get("message") or "chat engine error")

    def close(self) -> None:
        proc = self.proc
        self.proc = None
        if proc is None:
            self.q = queue.Queue()
            return
        try:
            if proc.stdin is not None:
                proc.stdin.write('{"cmd":"shutdown"}\n')
                proc.stdin.flush()
                proc.stdin.close()
        except Exception:
            pass
        try:
            proc.wait(timeout=10.0)
        except Exception:
            try:
                proc.terminate()
                proc.wait(timeout=5.0)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
        self.q = queue.Queue()


class Core:
    def __init__(self, workspace: Path):
        self.workspace = Path(workspace).expanduser().resolve()
        if not self.workspace.is_dir():
            raise CoreError("workspace is not a directory: %s" % self.workspace)
        if not ENGINE_SCRIPT.is_file():
            raise CoreError("chat_engine.py not found next to lfcore.py")
        self.engine = None
        self.loaded = None
        self.history = []
        self.system_prompt = None

    # ------------------------------------------------------------------ models
    def _registry_path(self) -> Path:
        return self.workspace / REGISTRY_NAME

    def _load_registry(self):
        path = self._registry_path()
        if not path.is_file():
            return []
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception as e:  # noqa: BLE001
            log("warning: cannot read %s: %s" % (path, e))
            return []
        items = data.get("models") if isinstance(data, dict) else None
        if not isinstance(items, list):
            return []
        result = []
        for item in items:
            if not isinstance(item, dict):
                continue
            raw = str(item.get("path") or "").strip()
            if not raw:
                continue
            result.append({
                "name": str(item.get("name") or "").strip(),
                "path": raw,
                "kind": str(item.get("kind") or "").strip(),
            })
        return result

    def _save_registry(self, entries) -> None:
        path = self._registry_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps({"models": entries}, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

    def _scan_models(self):
        models = []
        seen = set()

        gguf_dir = self.workspace / "models_gguf"
        if gguf_dir.is_dir():
            try:
                entries = sorted(gguf_dir.iterdir(), key=lambda p: p.name.lower())
            except OSError:
                entries = []
            groups = {}
            for item in entries:
                if not item.is_file() or item.suffix.lower() != ".gguf":
                    continue
                try:
                    size = item.stat().st_size
                except OSError:
                    size = 0
                info = _split_info(item.name)
                if info:
                    base, part, total = info
                    key = (base.lower(), total)
                    group = groups.setdefault(
                        key,
                        {"base": base, "total": total, "path": None, "size": 0},
                    )
                    group["size"] += size
                    if part == 1:
                        group["path"] = item
                else:
                    models.append({
                        "name": item.stem,
                        "path": str(item.resolve()),
                        "kind": "gguf",
                        "source": "workspace",
                        "size_mb": round(size / 1048576.0, 1),
                        "available": True,
                        "split_total": None,
                    })
            for group in groups.values():
                if group["path"] is None:
                    continue
                models.append({
                    "name": group["base"],
                    "path": str(group["path"].resolve()),
                    "kind": "gguf",
                    "source": "workspace",
                    "size_mb": round(group["size"] / 1048576.0, 1),
                    "available": True,
                    "split_total": group["total"],
                })

        hf_dir = self.workspace / "models"
        if hf_dir.is_dir():
            try:
                dirs = sorted(hf_dir.iterdir(), key=lambda p: p.name.lower())
            except OSError:
                dirs = []
            for item in dirs:
                if item.is_dir() and (item / "config.json").is_file():
                    models.append({
                        "name": item.name,
                        "path": str(item.resolve()),
                        "kind": "transformers",
                        "source": "workspace",
                        "size_mb": _dir_size_mb(item),
                        "available": True,
                        "split_total": None,
                    })

        for item in models:
            seen.add(item["path"])

        for entry in self._load_registry():
            raw = entry.get("path") or ""
            if not raw:
                continue
            path = Path(raw).expanduser()
            if not path.is_absolute():
                path = self.workspace / path
            try:
                path = path.resolve()
            except OSError:
                path = path.absolute()
            key = str(path)
            if key in seen:
                continue
            kind = entry.get("kind") or _kind_for_path(path)
            if kind not in ("gguf", "transformers"):
                continue
            available = path.exists()
            if available:
                size_mb = _dir_size_mb(path) if path.is_dir() else _file_size_mb(path)
            else:
                size_mb = 0.0
            name = entry.get("name") or (
                path.stem if kind == "gguf" else path.name
            )
            models.append({
                "name": name,
                "path": key,
                "kind": kind,
                "source": "registered",
                "size_mb": size_mb,
                "available": available,
                "split_total": None,
            })
            seen.add(key)

        models.sort(key=lambda m: (m["kind"] != "gguf", m["name"].lower()))

        used = set()
        for item in models:
            base = item["name"]
            candidate = base
            n = 2
            while candidate in used:
                candidate = "%s_%d" % (base, n)
                n += 1
            item["id"] = candidate
            used.add(candidate)
        return models

    def _resolve_model(self, model):
        text = str(model or "").strip()
        if not text:
            raise CoreError("model is empty")
        models = self._scan_models()
        for item in models:
            if text in (item["id"], item["name"], item["path"]):
                return item
        low = text.lower()
        for item in models:
            if low in (item["id"].lower(), item["name"].lower()):
                return item

        path = Path(text).expanduser()
        if not path.is_absolute():
            path = self.workspace / path
        try:
            path = path.resolve()
        except OSError:
            path = path.absolute()
        kind = _kind_for_path(path)
        if kind:
            name = path.stem if kind == "gguf" else path.name
            return {
                "id": name,
                "name": name,
                "path": str(path),
                "kind": kind,
                "source": "external",
                "size_mb": _dir_size_mb(path) if kind == "transformers" else _file_size_mb(path),
                "available": True,
                "split_total": None,
            }

        names = ", ".join(item["id"] for item in models[:30]) or "(none)"
        raise CoreError("model not found: %s. Available: %s" % (text, names))

    def list_models(self):
        models = self._scan_models()
        loaded = None
        if self.loaded:
            loaded_id = None
            loaded_path = self.loaded.get("path")
            for item in models:
                if item["path"] == loaded_path:
                    loaded_id = item["id"]
                    break
            loaded = {
                "id": loaded_id,
                "name": self.loaded.get("name"),
                "path": loaded_path,
                "kind": self.loaded.get("kind"),
                "ctx": self.loaded.get("ctx"),
                "threads": self.loaded.get("threads"),
                "device": self.loaded.get("device"),
            }
        return {
            "workspace": str(self.workspace),
            "loaded": loaded,
            "models": models,
        }

    def _copy_gguf(self, source: Path, name=None):
        dest_dir = self.workspace / "models_gguf"
        dest_dir.mkdir(parents=True, exist_ok=True)
        info = _split_info(source.name)
        if info:
            base, part, total = info
            if part != 1:
                raise CoreError("pass the first shard of the split model")
            found = {}
            try:
                for item in source.parent.iterdir():
                    if not item.is_file():
                        continue
                    si = _split_info(item.name)
                    if si and si[0].lower() == base.lower() and si[2] == total:
                        found[si[1]] = item
            except OSError as e:
                raise CoreError("cannot read model folder: %s" % e) from e
            missing = [i for i in range(1, total + 1) if i not in found]
            if missing:
                raise CoreError("missing split shards: %s" % missing)
            target_base = _safe_filename(name) if name else base
            if target_base.lower().endswith(".gguf"):
                target_base = target_base[:-5]
            targets = []
            for i in range(1, total + 1):
                target = dest_dir / ("%s-%05d-of-%05d.gguf" % (target_base, i, total))
                if target.exists():
                    raise CoreError("target already exists: %s" % target)
                targets.append((found[i], target))
            try:
                for src, target in targets:
                    shutil.copy2(src, target)
            except Exception:
                for _, target in targets:
                    try:
                        target.unlink()
                    except OSError:
                        pass
                raise
            return [target for _, target in targets]

        target_name = _safe_filename(name) if name else source.name
        if not target_name.lower().endswith(".gguf"):
            target_name += ".gguf"
        target = dest_dir / target_name
        if target.exists():
            if target.resolve() == source.resolve():
                return [target]
            raise CoreError("target already exists: %s" % target)
        shutil.copy2(source, target)
        return [target]

    def _copy_hf_dir(self, source: Path, name=None):
        dest_dir = self.workspace / "models"
        dest_dir.mkdir(parents=True, exist_ok=True)
        target_name = _safe_filename(name) if name else source.name
        target = dest_dir / target_name
        if target.exists():
            if target.resolve() == source.resolve():
                return target
            raise CoreError("target already exists: %s" % target)
        try:
            shutil.copytree(
                source,
                target,
                ignore=shutil.ignore_patterns(".git", "__pycache__"),
            )
        except Exception:
            if target.exists():
                shutil.rmtree(target, ignore_errors=True)
            raise
        return target

    def add_local_model(self, path, name=None, copy=False):
        source = Path(str(path)).expanduser()
        if not source.is_absolute():
            source = self.workspace / source
        try:
            source = source.resolve()
        except OSError:
            source = source.absolute()
        if not source.exists():
            raise CoreError("path not found: %s" % source)
        kind = _kind_for_path(source)
        if not kind:
            raise CoreError(
                "unsupported model: expected a .gguf file or a directory with config.json"
            )
        display_name = str(name).strip() if name else None

        if copy:
            if kind == "gguf":
                targets = self._copy_gguf(source, display_name)
            else:
                targets = [self._copy_hf_dir(source, display_name)]
            target_paths = {str(p.resolve()) for p in targets}
            listed = self.list_models()["models"]
            found = [m for m in listed if m["path"] in target_paths]
            return {
                "mode": "copied",
                "paths": [str(p) for p in targets],
                "models": found,
            }

        entry_name = display_name
        if not entry_name:
            if kind == "gguf":
                info = _split_info(source.name)
                entry_name = info[0] if info and info[1] == 1 else source.stem
            else:
                entry_name = source.name
        entries = self._load_registry()
        existing = None
        for entry in entries:
            raw = entry.get("path") or ""
            p = Path(raw).expanduser()
            if not p.is_absolute():
                p = self.workspace / p
            try:
                p = p.resolve()
            except OSError:
                p = p.absolute()
            if p == source:
                existing = entry
                break
        if existing is not None:
            existing["name"] = entry_name
            existing["kind"] = kind
        else:
            entries.append({"name": entry_name, "path": str(source), "kind": kind})
        self._save_registry(entries)
        listed = self.list_models()["models"]
        found = [m for m in listed if m["path"] == str(source)]
        return {
            "mode": "registered",
            "paths": [str(source)],
            "models": found,
        }

    # ------------------------------------------------------------------ engine
    def load_model(self, model, ctx=None, threads=None, device="auto"):
        entry = self._resolve_model(model)
        return self._load_entry(entry, ctx=ctx, threads=threads, device=device)

    def _load_entry(self, entry, ctx=None, threads=None, device="auto"):
        ctx = int(ctx) if ctx is not None else DEFAULT_CTX
        ctx = max(256, ctx)
        threads = int(threads) if threads not in (None, 0, "0") else None
        if threads is not None:
            threads = max(1, threads)
        device = str(device or "auto")
        engine_alive = self.engine is not None and self.engine.is_alive()
        if (
            self.loaded
            and self.loaded.get("path") == entry["path"]
            and self.loaded.get("ctx") == ctx
            and self.loaded.get("threads") == threads
            and self.loaded.get("device") == device
            and engine_alive
        ):
            return self.loaded

        if self.engine is None:
            self.engine = EngineProcess(self.workspace)
        self.engine.start()
        self.loaded = None
        req = {
            "cmd": "load",
            "model": str(entry["path"]),
            "ctx": ctx,
            "device": device,
            "kv_type": "f16",
        }
        if threads is not None:
            req["threads"] = threads
        self.engine.send(req)
        event = self.engine.wait_for(("ready", "error"), timeout=LOAD_TIMEOUT)
        if event.get("ev") == "error":
            raise CoreError(event.get("message") or "model load failed")
        self.history = []
        self.loaded = {
            **entry,
            "ctx": ctx,
            "threads": threads,
            "device": device,
            "backend": event.get("backend"),
            "info": event.get("info"),
        }
        return self.loaded

    def _ensure_loaded(self, model=None):
        if model is not None and str(model).strip():
            entry = self._resolve_model(model)
            if not self.loaded or self.loaded.get("path") != entry["path"]:
                self._load_entry(entry)
            elif self.engine is None or not self.engine.is_alive():
                self._load_entry(
                    entry,
                    ctx=self.loaded.get("ctx"),
                    threads=self.loaded.get("threads"),
                    device=self.loaded.get("device") or "auto",
                )
        else:
            if not self.loaded:
                raise CoreError(
                    "no model loaded; call load_model or pass model to chat"
                )
            if self.engine is None or not self.engine.is_alive():
                self._load_entry(
                    self.loaded,
                    ctx=self.loaded.get("ctx"),
                    threads=self.loaded.get("threads"),
                    device=self.loaded.get("device") or "auto",
                )

    def _trim_history(self, budget: int) -> None:
        if budget <= 0:
            return
        while len(self.history) > 1:
            total = len(self.system_prompt or "")
            total += sum(len(str(m.get("content") or "")) for m in self.history)
            if total <= budget:
                break
            self.history.pop(0)
            if self.history and self.history[0].get("role") == "assistant":
                self.history.pop(0)

    def chat(
        self,
        message,
        model=None,
        system=None,
        max_tokens=None,
        temp=None,
        think=False,
        on_token=None,
        on_reasoning=None,
    ):
        if system is not None:
            self.system_prompt = str(system) if str(system).strip() else None
        self._ensure_loaded(model)

        text = str(message if message is not None else "")
        if not text.strip():
            raise CoreError("message is empty")
        max_tokens = int(max_tokens or DEFAULT_MAX_TOKENS)
        if max_tokens < 1:
            max_tokens = DEFAULT_MAX_TOKENS
        temp = float(DEFAULT_TEMPERATURE if temp is None else temp)

        self.history.append({"role": "user", "content": text})
        ctx = int(self.loaded.get("ctx") or DEFAULT_CTX)
        budget = max(1000, (ctx - max_tokens - 128) * 4)
        self._trim_history(budget)

        messages = []
        if self.system_prompt:
            messages.append({"role": "system", "content": self.system_prompt})
        messages.extend(self.history)

        self.engine.send({
            "cmd": "chat",
            "messages": messages,
            "max_tokens": max_tokens,
            "temp": temp,
            "top_p": 0.95,
            "think": bool(think),
            "web": False,
        })

        parts = []
        reasoning = []
        try:
            while True:
                event = self.engine.next_event(CHAT_EVENT_TIMEOUT)
                kind = event.get("ev")
                if kind == "token":
                    piece = event.get("text") or ""
                    parts.append(piece)
                    if on_token is not None:
                        try:
                            on_token(piece)
                        except Exception:
                            pass
                elif kind == "reasoning":
                    piece = event.get("text") or ""
                    reasoning.append(piece)
                    if on_reasoning is not None:
                        try:
                            on_reasoning(piece)
                        except Exception:
                            pass
                elif kind == "error":
                    raise CoreError(event.get("message") or "chat failed")
                elif kind == "done":
                    break
        except Exception:
            if self.history and self.history[-1].get("role") == "user":
                self.history.pop()
            raise

        answer = "".join(parts)
        self.history.append({"role": "assistant", "content": answer})
        return answer

    def reset_chat(self) -> None:
        self.history = []

    def unload_model(self) -> None:
        if self.engine is not None:
            self.engine.close()
            self.engine = None
        self.loaded = None
        self.history = []

    def close(self) -> None:
        self.unload_model()

    # ------------------------------------------------------------------ HF
    def _run_hf_tool(self, args, timeout=None):
        if not HF_SCRIPT.is_file():
            raise CoreError("hf_tools.py not found: %s" % HF_SCRIPT)
        command = [sys.executable, str(HF_SCRIPT)] + [str(a) for a in args]
        try:
            proc = subprocess.run(
                command,
                cwd=str(self.workspace),
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout,
                creationflags=_creationflags(),
            )
        except subprocess.TimeoutExpired as e:
            raise CoreError("hf_tools timed out") from e
        events = []
        noise = []
        for raw in (proc.stdout or "").splitlines():
            line = raw.strip()
            if not line:
                continue
            try:
                events.append(json.loads(line))
            except Exception:
                noise.append(line)
        if proc.returncode != 0 and not any(
            isinstance(e, dict) and e.get("type") == "error" for e in events
        ):
            message = (proc.stderr or "").strip() or "\n".join(noise)
            if not message:
                message = "exit code %s" % proc.returncode
            raise CoreError("hf_tools failed: %s" % message[-1500:])
        return events

    @staticmethod
    def _hf_error(events):
        for event in events:
            if isinstance(event, dict) and event.get("type") == "error":
                return str(event.get("message") or "hf_tools error")
        return None

    def hf_search(self, query, limit=8):
        query = str(query or "").strip()
        if not query:
            raise CoreError("query is empty")
        try:
            limit = int(limit)
        except (TypeError, ValueError):
            limit = 8
        limit = max(1, min(limit, 12))
        events = self._run_hf_tool(["search", "model", query], timeout=120.0)
        error = self._hf_error(events)
        if error:
            raise CoreError(error)
        items = [e for e in events if isinstance(e, dict) and e.get("type") == "item"]
        return {"query": query, "items": items[:limit]}

    def _hf_files_payload(self, repo):
        repo = str(repo or "").strip()
        if not repo:
            raise CoreError("repo is empty")
        events = self._run_hf_tool(["files", "model", repo], timeout=120.0)
        error = self._hf_error(events)
        if error:
            raise CoreError(error)
        payload = None
        for event in events:
            if isinstance(event, dict) and event.get("type") == "files":
                payload = event
                break
        if not isinstance(payload, dict):
            raise CoreError("hf_tools did not return the file list")
        return payload

    def hf_files(self, repo):
        payload = self._hf_files_payload(repo)
        return {
            "repo": repo,
            "files": payload.get("items") or [],
            "variants": payload.get("variants") or [],
        }

    def hf_download(self, repo, file=None, quant=None):
        repo = str(repo or "").strip()
        if not repo:
            raise CoreError("repo is empty")
        file = str(file).strip() if file else None
        quant = str(quant).strip() if quant else None
        if file and quant:
            raise CoreError("specify either file or quant, not both")

        payload = self._hf_files_payload(repo)
        files = payload.get("items") or []
        variants = payload.get("variants") or []
        names = [str(item.get("name") or "") for item in files if isinstance(item, dict)]
        names = [n for n in names if n]
        gguf_names = [n for n in names if n.lower().endswith(".gguf")]

        selected_files = []
        selected_label = None
        is_gguf = False

        if quant:
            variant = None
            for item in variants:
                if str(item.get("label") or "").lower() == quant.lower():
                    variant = item
                    break
            if variant is None:
                labels = ", ".join(str(v.get("label") or "") for v in variants) or "(none)"
                raise CoreError("quant %s not found; available: %s" % (quant, labels))
            selected_label = str(variant.get("label") or "")
            selected_files = [str(f) for f in (variant.get("files") or [])]
            is_gguf = True
        elif file:
            if file not in names:
                raise CoreError("file not found in repo: %s" % file)
            selected_files = [file]
            is_gguf = file.lower().endswith(".gguf")
        else:
            if variants:
                if len(variants) != 1:
                    labels = ", ".join(str(v.get("label") or "") for v in variants)
                    raise CoreError(
                        "multiple GGUF quants; specify quant or file. Available: %s" % labels
                    )
                variant = variants[0]
                selected_label = str(variant.get("label") or "")
                selected_files = [str(f) for f in (variant.get("files") or [])]
                is_gguf = True
            elif len(gguf_names) == 1:
                selected_files = gguf_names
                is_gguf = True
            elif len(gguf_names) > 1:
                raise CoreError("multiple GGUF files; specify file")
            else:
                selected_files = names
                is_gguf = False

        if not selected_files:
            raise CoreError("no model files selected")

        if is_gguf:
            dest = self.workspace / "models_gguf"
            dest.mkdir(parents=True, exist_ok=True)
            if selected_label:
                args = ["download", "model", repo, "models_gguf", "--quant", selected_label]
            elif len(selected_files) == 1:
                args = ["download", "model", repo, "models_gguf", selected_files[0]]
            else:
                raise CoreError("ambiguous GGUF files; specify file")
            events = self._run_hf_tool(args, timeout=HF_DOWNLOAD_TIMEOUT)
            error = self._hf_error(events)
            if error:
                raise CoreError(error)
            targets = []
            for rel in selected_files:
                src = dest / rel
                if not src.exists():
                    src = dest / Path(rel).name
                if not src.exists():
                    raise CoreError("download did not produce %s" % rel)
                target = dest / Path(rel).name
                if src.resolve() != target.resolve():
                    os.replace(src, target)
                targets.append(str(target.resolve()))
            for item in sorted(
                [p for p in dest.rglob("*") if p.is_dir()],
                key=lambda p: len(p.parts),
                reverse=True,
            ):
                if item == dest:
                    continue
                try:
                    item.rmdir()
                except OSError:
                    pass
            return {
                "repo": repo,
                "kind": "gguf",
                "quant": selected_label,
                "dest": str(dest),
                "files": targets,
            }

        safe_repo = _safe_filename(repo.replace("/", "__"))
        dest = self.workspace / "models" / safe_repo
        dest.mkdir(parents=True, exist_ok=True)
        dest_rel = "models/" + safe_repo
        args = ["download", "model", repo, dest_rel]
        if file:
            args.append(file)
        events = self._run_hf_tool(args, timeout=HF_DOWNLOAD_TIMEOUT)
        error = self._hf_error(events)
        if error:
            raise CoreError(error)
        return {
            "repo": repo,
            "kind": "transformers",
            "quant": None,
            "dest": str(dest),
            "files": selected_files,
        }


# ---------------------------------------------------------------------------- MCP

MCP_TOOLS = [
    {
        "name": "list_models",
        "description": (
            "List local models in the workspace (models_gguf/*.gguf and "
            "models/<name>/ with config.json) plus registered external paths. "
            "Returns JSON: workspace, loaded model, and models (id, name, kind, "
            "path, size_mb, source, available). Use an id or path from here."
        ),
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "add_local_model",
        "description": (
            "Add a model you already have. path must be a .gguf file or a "
            "Transformers model directory containing config.json. By default "
            "the path is registered in local_forge_models.json; with copy=true "
            "the file/directory is copied into models_gguf/ or models/."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "absolute or workspace-relative path"},
                "name": {"type": "string", "description": "optional display name"},
                "copy": {"type": "boolean", "description": "copy into the workspace instead of registering the path"},
            },
            "required": ["path"],
        },
    },
    {
        "name": "hf_search",
        "description": (
            "Search Hugging Face for GGUF models. Returns JSON with items "
            "(id, author, downloads, likes, tags)."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "limit": {"type": "integer", "minimum": 1, "maximum": 12},
            },
            "required": ["query"],
        },
    },
    {
        "name": "hf_files",
        "description": (
            "List files and GGUF quant variants of a Hugging Face model repo. "
            "Use this before hf_download when the repo has several quants."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {"repo": {"type": "string", "description": "e.g. unsloth/Qwen3-4B-GGUF"}},
            "required": ["repo"],
        },
    },
    {
        "name": "hf_download",
        "description": (
            "Download a model from Hugging Face into the workspace. For a GGUF "
            "repo specify quant (a variant label from hf_files) or file; a "
            "single GGUF variant is selected automatically. For a Transformers "
            "repo omit file to download all model files into models/<repo>. "
            "Returns JSON with dest and downloaded files."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "repo": {"type": "string"},
                "quant": {"type": "string", "description": "variant label from hf_files"},
                "file": {"type": "string", "description": "exact path of one file in the repo"},
            },
            "required": ["repo"],
        },
    },
    {
        "name": "load_model",
        "description": (
            "Load a model into the chat engine. model is an id/path from "
            "list_models. ctx defaults to 2048. Loading the same model with the "
            "same settings is a no-op. Switching models clears chat history."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "model": {"type": "string"},
                "ctx": {"type": "integer", "description": "context size, default 2048"},
                "threads": {"type": "integer", "description": "CPU threads, optional"},
                "device": {"type": "string", "enum": ["auto", "cpu", "gpu", "cuda"]},
            },
            "required": ["model"],
        },
    },
    {
        "name": "chat",
        "description": (
            "Chat with the loaded model. The call keeps conversation history; "
            "use reset_chat to start over. If model is given and differs from "
            "the loaded one, it is loaded with defaults first. Returns the "
            "assistant answer as text. system sets a custom prompt for this "
            "and following turns; empty string clears it."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "message": {"type": "string"},
                "model": {"type": "string"},
                "system": {"type": "string"},
                "max_tokens": {"type": "integer"},
                "temp": {"type": "number"},
                "think": {"type": "boolean"},
            },
            "required": ["message"],
        },
    },
    {
        "name": "reset_chat",
        "description": "Clear conversation history; the loaded model and system prompt stay.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "unload_model",
        "description": "Unload the current model and stop the chat engine, freeing memory.",
        "inputSchema": {"type": "object", "properties": {}},
    },
]


def _tool_text(text: str):
    return {"content": [{"type": "text", "text": text}], "isError": False}


def _tool_error(message: str):
    return {"content": [{"type": "text", "text": str(message)}], "isError": True}


def _call_tool(core: Core, name: str, args: dict):
    if not isinstance(args, dict):
        return _tool_error("arguments must be an object")
    if name == "list_models":
        return _tool_text(_json_text(core.list_models()))
    if name == "add_local_model":
        return _tool_text(_json_text(core.add_local_model(
            args.get("path"), args.get("name"), bool(args.get("copy"))
        )))
    if name == "hf_search":
        limit = args.get("limit", 8)
        return _tool_text(_json_text(core.hf_search(args.get("query"), limit)))
    if name == "hf_files":
        return _tool_text(_json_text(core.hf_files(args.get("repo"))))
    if name == "hf_download":
        return _tool_text(_json_text(core.hf_download(
            args.get("repo"), args.get("file"), args.get("quant")
        )))
    if name == "load_model":
        loaded = core.load_model(
            args.get("model"),
            ctx=args.get("ctx"),
            threads=args.get("threads"),
            device=args.get("device") or "auto",
        )
        return _tool_text(_json_text({
            "loaded": {
                "id": loaded.get("id"),
                "name": loaded.get("name"),
                "path": loaded.get("path"),
                "kind": loaded.get("kind"),
                "ctx": loaded.get("ctx"),
                "threads": loaded.get("threads"),
                "device": loaded.get("device"),
                "backend": loaded.get("backend"),
                "info": loaded.get("info"),
            }
        }))
    if name == "chat":
        answer = core.chat(
            args.get("message"),
            model=args.get("model"),
            system=args.get("system"),
            max_tokens=args.get("max_tokens"),
            temp=args.get("temp"),
            think=bool(args.get("think")),
        )
        return _tool_text(answer)
    if name == "reset_chat":
        core.reset_chat()
        return _tool_text("Chat history cleared.")
    if name == "unload_model":
        core.unload_model()
        return _tool_text("Model unloaded.")
    return _tool_error("Unknown tool: %s" % name)


def run_mcp(core: Core) -> None:
    def send(obj):
        sys.stdout.write(json.dumps(obj, ensure_ascii=False, separators=(",", ":")) + "\n")
        sys.stdout.flush()

    for raw in sys.stdin:
        raw = raw.strip()
        if not raw:
            continue
        try:
            msg = json.loads(raw)
        except Exception:
            send({"jsonrpc": "2.0", "error": {"code": -32700, "message": "Parse error"}})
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
                    "serverInfo": {"name": "local-forge-core", "version": CORE_VERSION},
                },
            })
        elif method == "notifications/initialized":
            pass
        elif method == "ping":
            if msg_id is not None:
                send({"jsonrpc": "2.0", "id": msg_id, "result": {}})
        elif method == "tools/list":
            if msg_id is not None:
                send({"jsonrpc": "2.0", "id": msg_id, "result": {"tools": MCP_TOOLS}})
        elif method == "tools/call":
            if msg_id is None:
                continue
            tool_name = str(params.get("name") or "")
            tool_args = params.get("arguments") or {}
            try:
                result = _call_tool(core, tool_name, tool_args)
            except Exception as e:  # noqa: BLE001
                result = _tool_error("%s: %s" % (type(e).__name__, e))
            send({"jsonrpc": "2.0", "id": msg_id, "result": result})
        elif msg_id is not None:
            send({
                "jsonrpc": "2.0",
                "id": msg_id,
                "error": {"code": -32601, "message": "Method not found: %s" % method},
            })


# ---------------------------------------------------------------------------- CLI

def _add_workspace_arg(parser):
    parser.add_argument(
        "--workspace",
        dest="workspace",
        default=argparse.SUPPRESS,
        help="workspace with models_gguf/, models/ and llama_bin/ (default: cwd or LOCAL_FORGE_CORE_WORKSPACE)",
    )


def _print_json(value):
    print(json.dumps(value, ensure_ascii=False, indent=2))


def build_parser():
    parser = argparse.ArgumentParser(
        prog="lfcore.py",
        description="Local Forge Core: headless chat, Hugging Face downloads and model management for mods.",
    )
    parser.add_argument(
        "--workspace",
        default=os.environ.get("LOCAL_FORGE_CORE_WORKSPACE")
        or os.environ.get("LOCAL_FORGE_WORKSPACE")
        or os.getcwd(),
        help="workspace with models_gguf/, models/ and llama_bin/ (default: cwd or LOCAL_FORGE_CORE_WORKSPACE)",
    )
    parser.add_argument("--version", action="version", version="local-forge-core %s" % CORE_VERSION)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("mcp", help="run the MCP stdio server")
    _add_workspace_arg(p)

    p = sub.add_parser("models", help="list models (JSON)")
    _add_workspace_arg(p)

    p = sub.add_parser("chat", help="chat in the terminal (interactive, or one prompt)")
    _add_workspace_arg(p)
    p.add_argument("--model", help="model id or path to load")
    p.add_argument("--ctx", type=int, default=None, help="context size (default 2048)")
    p.add_argument("--threads", type=int, default=None, help="CPU threads")
    p.add_argument("--device", default="auto", help="auto, cpu, gpu or cuda")
    p.add_argument("--system", default=None, help="custom system prompt")
    p.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS)
    p.add_argument("--temp", type=float, default=DEFAULT_TEMPERATURE)
    p.add_argument("--think", action="store_true", help="enable think mode if supported")
    p.add_argument("--reset", action="store_true", help="clear history before the first prompt")
    p.add_argument("prompt", nargs="?", help="one prompt to answer and exit")

    p = sub.add_parser("search", help="search Hugging Face models")
    _add_workspace_arg(p)
    p.add_argument("query")
    p.add_argument("--limit", type=int, default=8)

    p = sub.add_parser("files", help="list files and quant variants of a HF repo")
    _add_workspace_arg(p)
    p.add_argument("repo")

    p = sub.add_parser("download", help="download a model from Hugging Face")
    _add_workspace_arg(p)
    p.add_argument("repo")
    p.add_argument("--file", default=None)
    p.add_argument("--quant", default=None)

    p = sub.add_parser("add", help="add a local model")
    _add_workspace_arg(p)
    p.add_argument("path")
    p.add_argument("--name", default=None)
    p.add_argument("--copy", action="store_true", help="copy into the workspace instead of registering the path")

    return parser


def _chat_cli(core: Core, args) -> int:
    if args.system is not None:
        core.system_prompt = args.system if args.system.strip() else None
    if args.model:
        log("Loading %s ..." % args.model)
        core.load_model(args.model, ctx=args.ctx, threads=args.threads, device=args.device)
    if args.reset:
        core.reset_chat()

    def stream(piece):
        sys.stdout.write(piece)
        sys.stdout.flush()

    if args.prompt is not None:
        streamed = [False]

        def on_token(piece):
            streamed[0] = True
            stream(piece)

        try:
            answer = core.chat(
                args.prompt,
                max_tokens=args.max_tokens,
                temp=args.temp,
                think=args.think,
                on_token=on_token,
            )
        except Exception as e:  # noqa: BLE001
            log("error: %s" % e)
            return 1
        if streamed[0]:
            sys.stdout.write("\n")
        else:
            print(answer)
        return 0

    if core.loaded is None:
        log("error: no model loaded; use --model <id|path>")
        return 1

    print("Local Forge Core chat. Commands: /reset, /models, /model <id>, /exit")
    while True:
        try:
            line = input("> ")
        except EOFError:
            print()
            break
        except KeyboardInterrupt:
            print()
            break
        line = line.strip()
        if not line:
            continue
        if line in ("/exit", "/quit"):
            break
        if line == "/reset":
            core.reset_chat()
            print("Chat history cleared.")
            continue
        if line == "/models":
            _print_json(core.list_models())
            continue
        if line == "/help":
            print("Commands: /reset, /models, /model <id>, /exit")
            continue
        if line.startswith("/model "):
            target = line[len("/model "):].strip()
            if not target:
                print("Usage: /model <id|path>")
                continue
            try:
                loaded = core.load_model(target)
                print("Loaded %s (%s)" % (loaded.get("name"), loaded.get("kind")))
            except Exception as e:  # noqa: BLE001
                log("error: %s" % e)
            continue

        streamed = [False]

        def on_token(piece):
            streamed[0] = True
            stream(piece)

        try:
            answer = core.chat(
                line,
                max_tokens=args.max_tokens,
                temp=args.temp,
                think=args.think,
                on_token=on_token,
            )
        except Exception as e:  # noqa: BLE001
            log("error: %s" % e)
            continue
        if streamed[0]:
            sys.stdout.write("\n")
        else:
            print(answer)
        sys.stdout.flush()
    return 0


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        workspace = Path(args.workspace).expanduser().resolve()
        core = Core(workspace)
    except Exception as e:  # noqa: BLE001
        log("error: %s" % e)
        return 1

    try:
        if args.command == "mcp":
            run_mcp(core)
            return 0
        if args.command == "models":
            _print_json(core.list_models())
            return 0
        if args.command == "search":
            _print_json(core.hf_search(args.query, args.limit))
            return 0
        if args.command == "files":
            _print_json(core.hf_files(args.repo))
            return 0
        if args.command == "download":
            _print_json(core.hf_download(args.repo, args.file, args.quant))
            return 0
        if args.command == "add":
            _print_json(core.add_local_model(args.path, args.name, args.copy))
            return 0
        if args.command == "chat":
            return _chat_cli(core, args)
        parser.error("unknown command")
        return 2
    except KeyboardInterrupt:
        return 130
    except Exception as e:  # noqa: BLE001
        log("error: %s" % e)
        return 1
    finally:
        core.close()


if __name__ == "__main__":
    raise SystemExit(main())

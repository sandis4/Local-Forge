"""Какие модели сейчас загружены в память устройства.

Запускается из GUI (src/loaded.rs) отдельным процессом, чтобы опрос не
тормозил кадры. Смотрит:

* Ollama — через локальный API /api/ps (имя, размер, VRAM, контекст);
* llama-server / llama-cli — модель в командной строке (-m/--model);
* другие запущенные обучения Local Forge (python main.py ... --model).

Свои чат и обучение это окно показывает само, поэтому их процессы
помечаются own=true и в списке не дублируются. Ошибка Ollama не роняет
весь опрос: llama.cpp и обучения всё равно попадут в ответ.
"""

import json
import os
import sys


def _arg(args, flags):
    """Значение флага из командной строки: -m value, --model=value."""
    for i, item in enumerate(args):
        for flag in flags:
            if item == flag and i + 1 < len(args):
                return args[i + 1]
            if item.startswith(flag + "="):
                return item.split("=", 1)[1]
    return None


def _int_arg(args, flags):
    value = _arg(args, flags)
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _basename(value):
    value = (value or "").strip().rstrip("/\\")
    if not value:
        return ""
    return value.replace("\\", "/").rsplit("/", 1)[-1]


def _mb(value):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return round(number / 1e6, 1) if number > 0 else None


def _ollama_ps():
    """Загруженные модели Ollama. None — сервис недоступен."""
    import urllib.request

    host = (os.environ.get("OLLAMA_HOST") or "http://127.0.0.1:11434").strip()
    if not host.startswith(("http://", "https://")):
        host = "http://" + host
    url = host.rstrip("/") + "/api/ps"
    try:
        with urllib.request.urlopen(url, timeout=0.8) as response:
            data = json.loads(response.read().decode("utf-8", "replace"))
    except Exception:
        return None
    models = []
    for item in data.get("models") or []:
        name = str(item.get("name") or item.get("model") or "").strip()
        if not name:
            continue
        models.append({
            "source": "ollama",
            "name": name,
            "pid": None,
            "size_mb": _mb(item.get("size")),
            "vram_mb": _mb(item.get("size_vram")),
            "ctx": item.get("context_length"),
            "port": None,
        })
    return models


def _ancestors(pid, cache, psutil):
    """PID прародителей процесса (для определения «своих» и Ollama)."""
    chain = []
    seen = set()
    for _ in range(16):
        proc = cache.get(pid)
        if proc is None:
            try:
                proc = psutil.Process(pid)
            except Exception:
                break
            cache[pid] = proc
        try:
            pid = proc.ppid()
        except Exception:
            break
        if not pid or pid in seen:
            break
        seen.add(pid)
        chain.append(pid)
    return chain


def _name_of(pid, cache, psutil):
    proc = cache.get(pid)
    if proc is None:
        try:
            proc = psutil.Process(pid)
            cache[pid] = proc
        except Exception:
            return ""
    try:
        return (proc.name() or "").lower()
    except Exception:
        return ""


def collect(self_pid=0):
    result = {"ok": True, "models": [], "error": None}
    try:
        import psutil
    except Exception as exc:  # noqa: BLE001
        result["ok"] = False
        result["error"] = "psutil: %s" % exc
        return result

    me = os.getpid()
    cache = {}
    models = []

    # Ollama: модели из API.
    ollama_models = _ollama_ps()
    if ollama_models:
        models.extend(ollama_models)

    # Процессы, которые принадлежат Ollama (сам сервер, его воркеры).
    ollama_pids = set()
    for proc in psutil.process_iter(["pid", "name"]):
        try:
            if (proc.info.get("name") or "").lower().startswith("ollama"):
                ollama_pids.add(int(proc.info["pid"]))
        except Exception:
            continue

    for proc in psutil.process_iter(["pid", "name", "cmdline"]):
        try:
            pid = int(proc.info["pid"])
            if pid == me:
                continue
            name = (proc.info.get("name") or "").lower()
            args = proc.info.get("cmdline") or []
            low = " ".join(args).lower()
            if "loaded_models.py" in low:
                continue
            chain = _ancestors(pid, cache, psutil)
            # Свои процессы (и их потомки) — это окно само покажет.
            if self_pid and (pid == self_pid or self_pid in chain):
                continue
            # Служебные процессы Ollama: модели уже пришли из /api/ps.
            if pid in ollama_pids or any(a in ollama_pids for a in chain):
                continue
            if any(_name_of(a, cache, psutil).startswith("ollama") for a in chain):
                continue

            model = None
            source = None
            port = None
            ctx = None
            if name.startswith("llama") and not name.startswith("llama_"):
                model = _arg(args, ("--model", "-m"))
                if model:
                    source = "llama.cpp"
                    port = _int_arg(args, ("--port",))
                    ctx = _int_arg(args, ("--ctx-size", "-c"))
            elif name.startswith("python") and "main.py" in low and "--model" in args:
                # Другое окно Local Forge обучает модель.
                model = _arg(args, ("--model",))
                if model:
                    source = "python"
            if not model or not source:
                continue
            try:
                rss = proc.memory_info().rss
            except Exception:
                rss = 0
            models.append({
                "source": source,
                "name": _basename(model) or model,
                "pid": pid,
                "size_mb": round(rss / 1e6, 1) if rss else None,
                "vram_mb": None,
                "ctx": ctx,
                "port": port,
            })
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
        except Exception:
            continue
    # На Windows .venv\Scripts\python.exe — тонкий лаунчер, который
    # перезапускает настоящий python: одна и та же модель встретилась бы
    # дважды. Оставляем процесс-потомок (в нём реальный worker).
    by_pid = {m["pid"]: m for m in models if m.get("pid")}
    drop = set()
    for pid, model in by_pid.items():
        for parent in _ancestors(pid, cache, psutil):
            other = by_pid.get(parent)
            if other and other["name"] == model["name"]:
                drop.add(parent)
    if drop:
        models = [m for m in models if m.get("pid") not in drop]
    result["models"] = models
    return result


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    self_pid = 0
    args = sys.argv[1:]
    if "--self-pid" in args:
        try:
            self_pid = int(args[args.index("--self-pid") + 1])
        except (IndexError, ValueError):
            self_pid = 0
    print(json.dumps(collect(self_pid), ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

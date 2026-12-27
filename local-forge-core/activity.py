"""Дневная активность Local Forge.

Пишет два вида событий в ``%APPDATA%/LocalForge/activity.jsonl``:

* ``tokens``   — сколько токенов сгенерировано и какой моделью;
* ``training`` — сколько секунд шло обучение и на каком устройстве
  (``cpu`` / ``gpu`` / ``mixed``).

Файл — append-only JSON Lines: его пишут и чат-движок, и тренер (иногда
одновременно), а GUI только читает.  Одна строка — один маленький
``os.write`` с ``O_APPEND``; так несколько процессов не затирают записи
друг друга.
"""

from __future__ import annotations

import atexit
import json
import os
import threading
import time
from pathlib import Path

FILE_NAME = "activity.jsonl"

# Устройство, которое реально считало шаги.  В split-режиме (--cpuandgpu)
# заняты и CPU, и GPU, поэтому такие секунды лежат в отдельной корзине.
DEVICE_CPU = "cpu"
DEVICE_GPU = "gpu"
DEVICE_MIXED = "mixed"


def data_dir() -> Path:
    appdata = os.environ.get("APPDATA")
    if appdata:
        return Path(appdata) / "LocalForge"
    xdg = os.environ.get("XDG_CONFIG_HOME")
    if xdg:
        return Path(xdg) / "LocalForge"
    home = os.environ.get("HOME") or os.environ.get("USERPROFILE")
    if home:
        return Path(home) / ".config" / "LocalForge"
    return Path.home() / ".config" / "LocalForge"


def _data_dir() -> Path:
    # Оставлено для совместимости со старыми вызовами/тестами.
    return data_dir()


def _log_path() -> Path:
    return data_dir() / FILE_NAME


def _append(event: dict) -> None:
    try:
        path = _log_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps(event, ensure_ascii=False, separators=(",", ":")) + "\n"
        data = line.encode("utf-8")
        fd = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
        try:
            os.write(fd, data)
        finally:
            os.close(fd)
    except Exception:
        # Статистика не должна ронять чат или обучение.
        pass


def record_tokens(model: str, tokens) -> None:
    """Учесть сгенерированные токены для модели ``model``."""
    try:
        n = int(tokens or 0)
    except (TypeError, ValueError):
        return
    if n <= 0:
        return
    _append({
        "ts": time.time(),
        "kind": "tokens",
        "model": str(model or "model"),
        "tokens": n,
    })


def record_training(device: str, seconds) -> None:
    """Учесть секунды обучения на устройстве ``cpu`` / ``gpu`` / ``mixed``."""
    try:
        secs = float(seconds or 0.0)
    except (TypeError, ValueError):
        return
    if secs <= 0.0:
        return
    _append({
        "ts": time.time(),
        "kind": "training",
        "device": str(device or DEVICE_CPU),
        "seconds": round(secs, 3),
    })


class TrainingTimer:
    """Фоновый счётчик активного времени обучения.

    Секунды копятся, пока тренер не на паузе, и сбрасываются в лог раз в
    ``flush`` секунд (и при остановке).  Поток демонический: если процесс
    убьют, потеряется не больше одного интервала сброса.
    """

    def __init__(self, device: str, paused=None, flush: float = 10.0):
        self.device = dev = str(device or DEVICE_CPU).lower()
        if dev not in (DEVICE_CPU, DEVICE_GPU, DEVICE_MIXED):
            self.device = DEVICE_GPU if ("cuda" in dev or "gpu" in dev) else DEVICE_CPU
        self._paused = paused or (lambda: False)
        self._flush = max(1.0, float(flush))
        self._acc = 0.0
        self._last = time.monotonic()
        self._stop = threading.Event()
        self._thread = None

    def start(self) -> None:
        if self._thread is not None:
            return
        self._last = time.monotonic()
        self._stop.clear()
        self._thread = threading.Thread(
            target=self._run, name="local-forge-activity", daemon=True
        )
        # При неожиданном выходе (исключение в тренере) хотя бы сбросим
        # накопленные секунды, а не потеряем весь интервал.
        atexit.register(self.stop)
        self._thread.start()

    def _tick(self) -> None:
        now = time.monotonic()
        dt = max(0.0, now - self._last)
        self._last = now
        try:
            paused = bool(self._paused())
        except Exception:
            paused = False
        if not paused:
            self._acc += dt

    def _flush_now(self) -> None:
        if self._acc <= 0.0:
            return
        secs, self._acc = self._acc, 0.0
        record_training(self.device, secs)

    def _run(self) -> None:
        while not self._stop.wait(1.0):
            self._tick()
            if self._acc >= self._flush:
                self._flush_now()
        self._tick()
        self._flush_now()

    def stop(self) -> None:
        thread = self._thread
        if thread is None:
            return
        self._stop.set()
        thread.join(timeout=3.0)
        self._thread = None

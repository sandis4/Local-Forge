#!/usr/bin/env python3
"""Detect the NVIDIA GPU and compare the installed driver with NVIDIA's latest.

The result is a single JSON object on stdout.  Used by the Instructions tab in
the GUI; safe to run manually:

    python "Learning on CPU/python/nvidia_check.py"

Windows uses WMI/PowerShell for the PCI device ID and nvidia-smi for the
marketing driver version.  The latest driver comes from NVIDIA's GeForce
Experience lookup endpoint (the same service the NVIDIA driver page uses).
Linux falls back to nvidia-smi and reports that the online lookup is
Windows-only.
"""

from __future__ import annotations

import json
import os
import platform
import re
import shutil
import subprocess
import sys
import urllib.parse
import urllib.request
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import ProxyHandler, Request, build_opener

GFE_URL = (
    "https://gfwsl.geforce.com/nvidia_web_services/"
    "controller.gfeclientcontent.NG.php/"
    "com.nvidia.services.GFEClientContent_NG.getDispDrvrByDevid/"
)
# GFE client version accepted by the lookup endpoint. It is metadata, not the
# installed driver version.
GFE_CLIENT = "3.18.0.94"
OPENER = build_opener(ProxyHandler({}))


def _run(cmd: list[str], timeout: int = 15) -> str:
    try:
        out = subprocess.run(
            cmd, capture_output=True, timeout=timeout, check=False,
            text=True, encoding="utf-8", errors="replace",
        )
        return out.stdout.strip()
    except Exception:
        return ""


def _nvidia_smi() -> tuple[str | None, str | None]:
    exe = shutil.which("nvidia-smi")
    if not exe and os.name == "nt":
        cand = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32" / "nvidia-smi.exe"
        if cand.is_file():
            exe = str(cand)
    if not exe:
        return None, None
    text = _run([exe, "--query-gpu=name,driver_version", "--format=csv,noheader"])
    if not text:
        return None, None
    line = text.splitlines()[0].strip()
    parts = [p.strip() for p in line.split(",")]
    if len(parts) < 2:
        return None, None
    return parts[0], parts[1]


def _windows_gpu_info() -> tuple[bool, list[dict]]:
    script = (
        "$cs=Get-CimInstance Win32_ComputerSystem;"
        "$g=@(Get-CimInstance Win32_VideoController | "
        "Where-Object { $_.PNPDeviceID -like 'PCI\\VEN_10DE*' } | "
        "Select-Object Name,DriverVersion,PNPDeviceID);"
        "[pscustomobject]@{laptop=($cs.PCSystemType -eq 2);gpus=$g} | "
        "ConvertTo-Json -Depth 4 -Compress"
    )
    text = _run(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", script], 20)
    if not text:
        return False, []
    try:
        data = json.loads(text)
    except Exception:
        return False, []
    gpus = data.get("gpus") or []
    if isinstance(gpus, dict):
        gpus = [gpus]
    if not isinstance(gpus, list):
        gpus = []
    return bool(data.get("laptop")), [g for g in gpus if isinstance(g, dict)]


def _version_key(text: str | None) -> tuple[int, ...]:
    if not text:
        return ()
    parts = re.findall(r"\d+", text)
    return tuple(int(p) for p in parts[:4])


def _latest_driver(device_id: str, laptop: bool) -> tuple[dict | None, str | None]:
    if os.name != "nt":
        return None, "онлайн-проверка последней версии сейчас реализована для Windows"
    parts = platform.version().split(".")
    os_c = ".".join(parts[:2]) if len(parts) >= 2 else "10.0"
    os_b = parts[2] if len(parts) >= 3 else ""
    query = {
        "dIDa": [device_id],
        "osC": os_c,
        "osB": os_b,
        "is6": "1" if sys.maxsize > 2**32 else "0",
        "lg": "1033",
        "iLp": "1" if laptop else "0",
        "prvMd": "0",
        "gcV": GFE_CLIENT,
        "gIsB": "0",
        "dch": "1" if float(os_c) >= 10.0 else "0",
        "upCRD": "0",
        "isCRD": "0",
    }
    url = GFE_URL + urllib.parse.quote(
        json.dumps(query, separators=(",", ":")), safe="")
    req = Request(url, headers={
        "User-Agent": "NvBackend/36.0.0.0",
        "Accept": "application/json",
    })
    try:
        with OPENER.open(req, timeout=20) as resp:
            data = json.load(resp)
    except (HTTPError, URLError, TimeoutError, OSError, ValueError) as e:
        return None, f"NVIDIA lookup: {e}"
    attrs = data.get("DriverAttributes") if isinstance(data, dict) else None
    if not isinstance(attrs, dict) or not attrs.get("Version"):
        return None, "NVIDIA lookup: пустой ответ"
    return attrs, None


def main() -> int:
    result: dict = {
        "ok": False,
        "gpu": None,
        "laptop": False,
        "device_id": None,
        "installed": None,
        "latest": None,
        "update_available": None,
        "driver_url": None,
        "release_date": None,
        "source": "NVIDIA GFE API",
        "error": None,
        "latest_error": None,
    }
    try:
        laptop = False
        gpus: list[dict] = []
        if os.name == "nt":
            laptop, gpus = _windows_gpu_info()
        smi_name, smi_driver = _nvidia_smi()
        if not gpus and not smi_name:
            result["error"] = "NVIDIA GPU не найден"
            print(json.dumps(result, ensure_ascii=False))
            return 0

        gpu = gpus[0] if gpus else {}
        pnp = str(gpu.get("PNPDeviceID") or "")
        name = smi_name or str(gpu.get("Name") or "NVIDIA GPU")
        installed = smi_driver or str(gpu.get("DriverVersion") or "") or None
        device = None
        m = re.search(r"DEV_([0-9A-Fa-f]{4})", pnp)
        if m:
            device = m.group(1).upper()
        result.update({
            "ok": True,
            "gpu": name,
            "laptop": bool(laptop),
            "device_id": device,
            "installed": installed,
        })
        if not device:
            result["latest_error"] = "не удалось определить PCI Device ID для поиска драйвера"
            print(json.dumps(result, ensure_ascii=False))
            return 0

        attrs, err = _latest_driver(f"{device}_10DE", bool(laptop))
        if err:
            result["latest_error"] = err
        elif attrs:
            latest = str(attrs.get("Version") or "") or None
            result.update({
                "latest": latest,
                "driver_url": attrs.get("DetailsURL") or attrs.get("DownloadURL") or None,
                "release_date": attrs.get("ReleaseDateTime") or None,
            })
            inst_key = _version_key(installed)
            latest_key = _version_key(latest)
            result["update_available"] = bool(
                not inst_key or not latest_key or latest_key > inst_key)
        print(json.dumps(result, ensure_ascii=False))
    except Exception as e:
        result["error"] = f"{type(e).__name__}: {e}"
        print(json.dumps(result, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    raise SystemExit(main())

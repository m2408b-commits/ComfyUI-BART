import ctypes
import json
import asyncio
import threading
import time
import gc
import os
import shutil
import subprocess
import psutil
import torch
from aiohttp import web
from server import PromptServer

import comfy.model_management

try:
    import pynvml
    pynvml.nvmlInit()
    NVML_AVAILABLE = True
except Exception:
    NVML_AVAILABLE = False

BART_TAG = "𝘽𝘼𝙍𝙏"


def _select_cpu_sensor(rows):
    # Only CPU hardware identifiers, never motherboard/ACPI/GPU temperatures.
    candidates = []
    for row in rows:
        try:
            ident = str(row.get("Identifier", "")).lower()
            label = str(row.get("Name", "")).lower()
            if not any(x in ident for x in ("/intelcpu/", "/amdcpu/", "/cpu/")):
                continue
            if str(row.get("SensorType", "")).lower() != "temperature":
                continue
            value = float(row["Value"])
            if not 0 < value < 130 or "distance" in label or "tjmax" in label:
                continue
            rank = 0 if "package" in label else 1 if "tctl" in label or "tdie" in label else 2 if "core" in label else 3
            if rank < 3:
                candidates.append((rank, value))
        except (ValueError, TypeError, KeyError, AttributeError):
            continue
    if candidates:
        best = min(r for r, v in candidates)
        return round(max(v for r, v in candidates if r == best), 1)
    return None


def _select_cpu_web_sensor(tree):
    # Accept both legacy formatted values and modern raw numeric values.
    candidates = []
    def walk(node, cpu=False, temperature=False):
        if not isinstance(node, dict):
            return
        label = str(node.get("Text", ""))
        ident = str(node.get("HardwareId", node.get("SensorId", ""))).lower()
        image = str(node.get("ImageURL", "")).lower().rsplit("/", 1)[-1]
        if "HardwareId" in node or (image and image not in ("transparent.png", "temperature.png") and image.endswith("cpu.png")):
            cpu = image == "cpu.png" or any(x in ident for x in ("/intelcpu", "/amdcpu", "/cpu/"))
            temperature = False
        if image == "temperature.png" or label.lower() in ("temperatures", "temperature", "teploty"):
            temperature = True
        if cpu and temperature:
            try:
                raw = node.get("RawValue")
                if raw is None:
                    raw = node.get("Value", "")
                if isinstance(raw, str):
                    raw = raw.strip().replace("°C", "").strip().replace(",", ".")
                value = float(raw)
                candidates.append({"Identifier": "/cpu/0", "Name": label, "SensorType": "Temperature", "Value": value})
            except (TypeError, ValueError):
                pass
        for child in node.get("Children", []):
            walk(child, cpu, temperature)
    walk(tree)
    return _select_cpu_sensor(candidates)


def _get_cpu_temp_web():
    # Loopback only, no proxy, no redirect, no external traffic.
    import urllib.request
    class NoRedirect(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, *args, **kwargs):
            return None
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect())
    try:
        with opener.open("http://127.0.0.1:8085/data.json", timeout=2) as response:
            payload = response.read(4 * 1024 * 1024 + 1)
        if len(payload) > 4 * 1024 * 1024:
            return None
        return _select_cpu_web_sensor(json.loads(payload))
    except (OSError, ValueError, TypeError):
        return None


def _get_cpu_temp_uncached():
    if os.name == "nt":
        value = _get_cpu_temp_web()
        if value is not None:
            return value
        # Read existing LHM/OHM WMI providers; no driver installation or elevation.
        for namespace in ("LibreHardwareMonitor", "OpenHardwareMonitor"):
            try:
                script = ("$ErrorActionPreference='Stop'; "
                          "@(Get-CimInstance -Namespace root/" + namespace +
                          " -ClassName Sensor -Filter \"SensorType='Temperature'\" | "
                          "Select-Object Identifier,Name,SensorType,Value) | ConvertTo-Json -Compress")
                out = subprocess.check_output(
                    ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", script],
                    text=True, stderr=subprocess.DEVNULL, timeout=5,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                ).strip()
                rows = json.loads(out) if out else []
                value = _select_cpu_sensor(rows if isinstance(rows, list) else [rows])
                if value is not None:
                    return value
            except (OSError, ValueError, subprocess.SubprocessError):
                pass
    try:
        temps = psutil.sensors_temperatures() if hasattr(psutil, "sensors_temperatures") else {}
        for key in ("coretemp", "k10temp", "zenpower", "cpu_thermal"):
            vals = [e.current for e in temps.get(key, []) if e.current is not None and 0 < e.current < 130]
            if vals:
                return round(max(vals), 1)
    except Exception:
        pass
    return None


# At most one background probe; HTTP stats and sampling never wait for PowerShell.
_cpu_temp_lock = threading.Lock()
_cpu_temp_expires = 0.0
_cpu_temp_value = None
_cpu_temp_busy = False


def _refresh_cpu_temp():
    global _cpu_temp_expires, _cpu_temp_value, _cpu_temp_busy
    value = None
    try:
        value = _get_cpu_temp_uncached()
    finally:
        with _cpu_temp_lock:
            _cpu_temp_value = value
            _cpu_temp_expires = time.monotonic() + (15.0 if value is not None else 60.0)
            _cpu_temp_busy = False


def _get_cpu_temp():
    global _cpu_temp_busy
    with _cpu_temp_lock:
        if not _cpu_temp_busy and time.monotonic() >= _cpu_temp_expires:
            _cpu_temp_busy = True
            try:
                threading.Thread(target=_refresh_cpu_temp, daemon=True, name="BART-CPU-temperature").start()
            except Exception:
                _cpu_temp_busy = False
        return _cpu_temp_value


def _get_cpu_freq_ghz():
    try:
        freq = psutil.cpu_freq()
        if freq and freq.current and freq.current > 0:
            return round(freq.current / 1000.0, 2)
    except Exception:
        pass
    return None


def _get_drive_stats(drive_letter="C:"):
    drv = (drive_letter or "C:").strip()
    if len(drv) == 1 and drv.isalpha():
        path = f"{drv.upper()}:\\"
        label = f"{drv.upper()}:"
    elif len(drv) >= 2 and drv[1] == ":":
        path = f"{drv[:2].upper()}\\"
        label = drv[:2].upper()
    else:
        path = drv
        label = drv

    try:
        usage = shutil.disk_usage(path)
        total_gb = usage.total / (1024 ** 3)
        free_gb = usage.free / (1024 ** 3)
        used_gb = max(0.0, total_gb - free_gb)
        pct = (used_gb / total_gb * 100.0) if total_gb > 0 else 0.0
        return {
            "drive": label,
            "used_gb": round(used_gb, 1),
            "free_gb": round(free_gb, 1),
            "total_gb": round(total_gb, 1),
            "percent": round(pct, 1),
        }
    except Exception:
        return {
            "drive": label,
            "used_gb": 0.0,
            "free_gb": 0.0,
            "total_gb": 0.0,
            "percent": 0.0,
        }


def get_system_stats(drive="C:"):
    cpu_percent = float(psutil.cpu_percent(interval=None))
    cpu_freq_ghz = _get_cpu_freq_ghz()
    cpu_temp = _get_cpu_temp()

    vm = psutil.virtual_memory()
    ram_total = vm.total / (1024 ** 3)
    ram_free = vm.available / (1024 ** 3)
    ram_used = max(0.0, ram_total - ram_free)
    ram_used_pct = float(vm.percent)
    ram_free_pct = round(max(0.0, 100.0 - ram_used_pct), 1)

    vram_used = 0.0
    vram_total = 0.0
    vram_free = 0.0
    vram_percent = 0.0
    gpu_util = 0.0
    gpu_temp = None
    gpu_name = "GPU"

    if NVML_AVAILABLE:
        try:
            handle = pynvml.nvmlDeviceGetHandleByIndex(0)
            mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
            util = pynvml.nvmlDeviceGetUtilizationRates(handle)
            name = pynvml.nvmlDeviceGetName(handle)
            gpu_name = name.decode("utf-8") if isinstance(name, bytes) else str(name)
            vram_used = mem.used / (1024 ** 3)
            vram_total = mem.total / (1024 ** 3)
            vram_free = mem.free / (1024 ** 3)
            vram_percent = (mem.used / mem.total) * 100.0 if mem.total > 0 else 0.0
            gpu_util = float(util.gpu)
            try:
                t = pynvml.nvmlDeviceGetTemperature(handle, pynvml.NVML_TEMPERATURE_GPU)
                gpu_temp = float(t)
            except Exception:
                gpu_temp = None
        except Exception:
            pass
    elif torch.cuda.is_available():
        try:
            free, total = torch.cuda.mem_get_info(0)
            used = total - free
            vram_used = used / (1024 ** 3)
            vram_total = total / (1024 ** 3)
            vram_free = free / (1024 ** 3)
            vram_percent = (used / total) * 100.0 if total > 0 else 0.0
            gpu_name = torch.cuda.get_device_name(0)
        except Exception:
            pass

    disk_stats = _get_drive_stats(drive)

    return {
        "gpu_name": gpu_name,
        "vram_used": round(vram_used, 1),
        "vram_free": round(vram_free, 1),
        "vram_total": round(vram_total, 1),
        "vram_percent": round(vram_percent, 1),
        "gpu_util": round(gpu_util, 1),
        "gpu_temp": gpu_temp,
        "ram_used": round(ram_used, 1),
        "ram_free": round(ram_free, 1),
        "ram_total": round(ram_total, 1),
        "ram_used_percent": round(ram_used_pct, 1),
        "ram_free_percent": ram_free_pct,
        "cpu_percent": round(cpu_percent, 1),
        "cpu_freq_ghz": cpu_freq_ghz,
        "cpu_temp": cpu_temp,
        "disk": disk_stats,
    }


def clean_vram():
    before_free_gb = 0.0
    if torch.cuda.is_available():
        free_b, _ = torch.cuda.mem_get_info(0)
        before_free_gb = free_b / (1024 ** 3)

    gc.collect()
    try:
        comfy.model_management.soft_empty_cache()
    except Exception:
        pass
    if torch.cuda.is_available():
        try:
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
        except Exception:
            pass

    after_free_gb = before_free_gb
    if torch.cuda.is_available():
        free_a, _ = torch.cuda.mem_get_info(0)
        after_free_gb = free_a / (1024 ** 3)

    gained_gb = round(max(0.0, after_free_gb - before_free_gb), 2)
    return {
        "ok": True,
        "target": "vram",
        "gained_gb": gained_gb,
        "message": f"VRAM uvolněno: +{gained_gb:.1f} GB",
    }


def clean_ram():
    vm_before = psutil.virtual_memory()
    before_avail_gb = vm_before.available / (1024 ** 3)

    gc.collect()
    if os.name == "nt":
        try:
            kernel32 = ctypes.windll.kernel32
            handle = kernel32.GetCurrentProcess()
            kernel32.SetProcessWorkingSetSizeEx(handle, ctypes.c_size_t(-1), ctypes.c_size_t(-1), 0)
        except Exception:
            pass
        try:
            # Lehké uvolnění standby/file cache přes EmptyWorkingSet aktuálního procesu
            psapi = ctypes.windll.psapi
            psapi.EmptyWorkingSet(ctypes.windll.kernel32.GetCurrentProcess())
        except Exception:
            pass

    vm_after = psutil.virtual_memory()
    after_avail_gb = vm_after.available / (1024 ** 3)
    gained_gb = round(max(0.0, after_avail_gb - before_avail_gb), 2)
    return {
        "ok": True,
        "target": "ram",
        "gained_gb": gained_gb,
        "message": f"RAM uvolněno: +{gained_gb:.1f} GB",
    }


_stats_request_lock = asyncio.Lock()


@PromptServer.instance.routes.get("/bart/live_monitor/stats")
async def bart_live_monitor_stats(request):
    drive = request.query.get("drive", "C:")
    # System probes may block; never execute them on the HTTP event loop.
    async with _stats_request_lock:
        stats = await asyncio.to_thread(get_system_stats, drive=drive)
    return web.json_response(stats)


@PromptServer.instance.routes.post("/bart/live_monitor/clean")
async def bart_live_monitor_clean(request):
    try:
        body = await request.json()
    except Exception:
        body = {}
    target = str(body.get("target", "both")).lower()

    if target == "vram":
        res = clean_vram()
    elif target == "ram":
        res = clean_ram()
    else:
        r_vram = clean_vram()
        r_ram = clean_ram()
        total_gained = round(r_vram["gained_gb"] + r_ram["gained_gb"], 2)
        res = {
            "ok": True,
            "target": "both",
            "gained_gb": total_gained,
            "message": f"Vyčištěno: VRAM +{r_vram['gained_gb']:.1f} GB, RAM +{r_ram['gained_gb']:.1f} GB",
        }

    async with _stats_request_lock:
        stats = await asyncio.to_thread(get_system_stats, drive=str(body.get("drive", "C:")))
    return web.json_response({**res, "stats": stats})


class BartLiveMonitorGPU:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {}}

    RETURN_TYPES = ()
    FUNCTION = "noop"
    CATEGORY = f"{BART_TAG}/Monitor"

    def noop(self):
        return ()


class BartLiveMonitorRAM:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {}}

    RETURN_TYPES = ()
    FUNCTION = "noop"
    CATEGORY = f"{BART_TAG}/Monitor"

    def noop(self):
        return ()


class BartSystemMonitorAll:
    @classmethod
    def INPUT_TYPES(cls):
        drives = ["C:", "D:", "E:", "F:", "G:", "H:"]
        return {
            "required": {
                "disk_letter": (drives, {"default": "C:"}),
            }
        }

    RETURN_TYPES = ()
    FUNCTION = "noop"
    CATEGORY = f"{BART_TAG}/Monitor"

    def noop(self):
        return ()


NODE_CLASS_MAPPINGS = {
    "BartLiveMonitorGPU": BartLiveMonitorGPU,
    "BartLiveMonitorRAM": BartLiveMonitorRAM,
    "BartSystemMonitorAll": BartSystemMonitorAll,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "BartLiveMonitorGPU": f"GPU & VRAM Monitor {BART_TAG}",
    "BartLiveMonitorRAM": f"RAM Monitor {BART_TAG}",
    "BartSystemMonitorAll": f"Komplet Systém Monitor {BART_TAG}",
}

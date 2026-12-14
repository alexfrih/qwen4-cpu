#!/usr/bin/env python3
"""qwen4-cpu Web Chat Server (Pure Python 3 stdlib, zero external dependencies).

Serves the SOTA 2026 local chat interface, provides zero-key local web search
(/api/search), and transparently proxies streaming OpenAI-compatible requests
(/v1/*, /health) to llama-server or any OpenAI-compatible backend.

Usage:
    python3 webui/server.py --backend http://127.0.0.1:8081 --port 8080 --api-key sk-...
"""
from __future__ import annotations

import argparse
import glob
import http.client
import json
import mimetypes
import os
import pathlib
import platform
import re
import shlex
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

WEBUI_DIR = pathlib.Path(__file__).resolve().parent
REPO_ROOT = WEBUI_DIR.parent
ASSETS_DIR = REPO_ROOT / "assets"

sys.path.insert(0, str(WEBUI_DIR))
import search as local_search  # noqa: E402


_LOAD_LOCK = threading.Lock()
_LOAD_STATE: dict[int, dict[str, float]] = {}
_WIN_CMDLINE_CACHE: dict[int, list[str]] = {}
_HOST_INFO_CACHE: dict[str, Any] | None = None


def _win_find_llama_pids() -> list[int]:
    """Return PIDs of running llama-server.exe processes via Win32 Toolhelp32 (<1 ms, no subprocess)."""
    try:
        import ctypes

        class _PROCESSENTRY32W(ctypes.Structure):
            _fields_ = [
                ("dwSize", ctypes.c_uint32),
                ("cntUsage", ctypes.c_uint32),
                ("th32ProcessID", ctypes.c_uint32),
                ("th32DefaultHeapID", ctypes.c_size_t),
                ("th32ModuleID", ctypes.c_uint32),
                ("cntThreads", ctypes.c_uint32),
                ("th32ParentProcessID", ctypes.c_uint32),
                ("pcPriClassBase", ctypes.c_long),
                ("dwFlags", ctypes.c_uint32),
                ("szExeFile", ctypes.c_wchar * 260),
            ]

        k32 = ctypes.windll.kernel32
        k32.CreateToolhelp32Snapshot.argtypes = [ctypes.c_uint32, ctypes.c_uint32]
        k32.CreateToolhelp32Snapshot.restype = ctypes.c_void_p
        k32.Process32FirstW.argtypes = [ctypes.c_void_p, ctypes.POINTER(_PROCESSENTRY32W)]
        k32.Process32FirstW.restype = ctypes.c_int
        k32.Process32NextW.argtypes = [ctypes.c_void_p, ctypes.POINTER(_PROCESSENTRY32W)]
        k32.Process32NextW.restype = ctypes.c_int
        k32.CloseHandle.argtypes = [ctypes.c_void_p]
        k32.CloseHandle.restype = ctypes.c_int

        snap = k32.CreateToolhelp32Snapshot(0x00000002, 0)
        invalid = ctypes.c_void_p(-1).value
        if not snap or snap == invalid:
            return []
        pids: list[int] = []
        try:
            entry = _PROCESSENTRY32W()
            entry.dwSize = ctypes.sizeof(_PROCESSENTRY32W)
            ok = k32.Process32FirstW(snap, ctypes.byref(entry))
            while ok:
                if entry.szExeFile.lower() == "llama-server.exe":
                    pids.append(int(entry.th32ProcessID))
                ok = k32.Process32NextW(snap, ctypes.byref(entry))
        finally:
            k32.CloseHandle(snap)
        return pids
    except Exception:
        return []


def _win_process_rss_mb(pid: int) -> float | None:
    """Read WorkingSetSize in MiB for a Windows PID via K32GetProcessMemoryInfo (<0.1 ms)."""
    try:
        import ctypes

        class _PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("cb", ctypes.c_uint32),
                ("PageFaultCount", ctypes.c_uint32),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        k32 = ctypes.windll.kernel32
        k32.OpenProcess.argtypes = [ctypes.c_uint32, ctypes.c_int, ctypes.c_uint32]
        k32.OpenProcess.restype = ctypes.c_void_p
        k32.CloseHandle.argtypes = [ctypes.c_void_p]
        k32.CloseHandle.restype = ctypes.c_int
        k32.K32GetProcessMemoryInfo.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(_PROCESS_MEMORY_COUNTERS),
            ctypes.c_uint32,
        ]
        k32.K32GetProcessMemoryInfo.restype = ctypes.c_int

        handle = k32.OpenProcess(0x1000, 0, pid)
        if not handle:
            return None
        try:
            pmc = _PROCESS_MEMORY_COUNTERS()
            pmc.cb = ctypes.sizeof(_PROCESS_MEMORY_COUNTERS)
            if k32.K32GetProcessMemoryInfo(handle, ctypes.byref(pmc), pmc.cb):
                return pmc.WorkingSetSize / (1024.0 * 1024.0)
        finally:
            k32.CloseHandle(handle)
    except Exception:
        return None
    return None


def _http_get_probe(
    base: str,
    path: str,
    headers: dict[str, str] | None = None,
    read_timeout: float = 2.5,
    max_bytes: int = 128_000,
) -> tuple[int, bytes]:
    """Perform a short-timeout GET probe, using a crisp TCP connect timeout on local HTTP."""
    parsed = urllib.parse.urlparse(base)
    hdrs = dict(headers or {})
    if parsed.scheme == "http" and (parsed.hostname or "") in ("127.0.0.1", "localhost", "::1"):
        host = parsed.hostname or "127.0.0.1"
        port = parsed.port or 80
        # On Windows, connect() to a closed loopback port retries SYN for ~2s;
        # a listening local server completes the kernel TCP handshake in <1 ms.
        connect_timeout = 0.45 if platform.system() == "Windows" else min(1.0, read_timeout)
        conn = http.client.HTTPConnection(host, port, timeout=connect_timeout)
        try:
            conn.connect()
            if conn.sock is not None:
                conn.sock.settimeout(read_timeout)
            target = (parsed.path.rstrip("/") + path) or "/"
            conn.request("GET", target, headers=hdrs)
            resp = conn.getresponse()
            return resp.status, resp.read(max_bytes)
        finally:
            try:
                conn.close()
            except Exception:
                pass

    req = urllib.request.Request(f"{base}{path}", headers=hdrs)
    try:
        with urllib.request.urlopen(req, timeout=read_timeout) as resp:
            return resp.status, resp.read(max_bytes)
    except urllib.error.HTTPError as e:
        try:
            body = e.read(max_bytes)
        except Exception:
            body = b""
        return e.code, body


def _detect_host_info() -> dict[str, Any]:
    """Detect local CPU model, core count, AVX-512, RAM, and recommended profile."""
    global _HOST_INFO_CACHE
    if _HOST_INFO_CACHE is not None:
        return _HOST_INFO_CACHE

    cpu_model = platform.processor() or platform.machine() or "CPU"
    cores = os.cpu_count() or 4
    has_avx512 = False
    ram_gb = 0.0

    cpuinfo = pathlib.Path("/proc/cpuinfo")
    if cpuinfo.exists():
        try:
            txt = cpuinfo.read_text(errors="ignore")
            m = re.search(r"^model name\s*:\s*(.+)$", txt, re.M)
            if m:
                cpu_model = " ".join(m.group(1).split())
            if "avx512" in txt:
                has_avx512 = True
        except Exception:
            pass

    meminfo = pathlib.Path("/proc/meminfo")
    if meminfo.exists():
        try:
            txt = meminfo.read_text(errors="ignore")
            m = re.search(r"^MemTotal:\s+(\d+)\s+kB", txt, re.M)
            if m:
                ram_gb = round(int(m.group(1)) / (1024 * 1024), 1)
        except Exception:
            pass
    elif platform.system() == "Darwin":
        try:
            brand = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True, timeout=2).strip()
            if brand:
                cpu_model = brand
        except Exception:
            pass
        try:
            mem_bytes = int(subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True, timeout=2).strip())
            ram_gb = round(mem_bytes / (1024**3), 1)
        except Exception:
            pass
    elif platform.system() == "Windows":
        try:
            import winreg
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as k:
                val, _ = winreg.QueryValueEx(k, "ProcessorNameString")
                if val:
                    cpu_model = " ".join(str(val).split())
        except Exception:
            pass
        try:
            import ctypes
            class _MEMSTAT(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]
            st = _MEMSTAT()
            st.dwLength = ctypes.sizeof(_MEMSTAT)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):
                ram_gb = round(st.ullTotalPhys / (1024**3), 1)
            if ctypes.windll.kernel32.IsProcessorFeaturePresent(41):
                has_avx512 = True
        except Exception:
            pass

    is_win = platform.system() == "Windows"
    base_cmd = "irm https://raw.githubusercontent.com/alexfrih/qwen4-cpu/main/install.ps1 | iex" if is_win else "curl -fsSL https://raw.githubusercontent.com/alexfrih/qwen4-cpu/main/install.sh | bash"
    if ram_gb > 0 and (ram_gb < 15 or (platform.system() == "Darwin" and ram_gb < 20)):
        rec_profile = "Low-RAM (mmap experts + NVMe n-gram, 0 swap)"
        rec_cmd = base_cmd if is_win else (base_cmd + " -s -- --low-ram")
    elif ram_gb > 0 and ram_gb < 22:
        rec_profile = "16 GB RAM (GSQ3-HCQ5-F32R · 8k ctx, 0 swap)"
        rec_cmd = base_cmd
    elif ram_gb > 0 and ram_gb < 28:
        rec_profile = "24 GB RAM (GSQ3-HCQ5-F32R · 16k ctx)"
        rec_cmd = base_cmd
    else:
        rec_profile = "32 GB+ RAM (GSQ3-HCQ5-F32R · 32k ctx)"
        rec_cmd = base_cmd

    _HOST_INFO_CACHE = {
        "cpu_model": cpu_model,
        "cpu_cores": cores,
        "ram_gb": ram_gb,
        "has_avx512": has_avx512,
        "recommended_profile": rec_profile,
        "recommended_cmd": rec_cmd,
    }
    return _HOST_INFO_CACHE


def _storage_kind_for_path(model_path: str) -> str:
    """Detect whether a model path lives on local SSD/NVMe or network mount (SMB/NFS)."""
    mounts = pathlib.Path("/proc/mounts")
    if not mounts.exists() or not model_path:
        return "local"
    try:
        resolved = os.path.realpath(model_path)
        best_len = -1
        best_fs = ""
        for line in mounts.read_text(errors="ignore").splitlines():
            parts = line.split()
            if len(parts) < 3:
                continue
            mp, fstype = parts[1], parts[2].lower()
            if resolved == mp or resolved.startswith(mp.rstrip("/") + "/"):
                if len(mp) > best_len:
                    best_len = len(mp)
                    best_fs = fstype
        if any(net in best_fs for net in ("cifs", "smb", "nfs", "sshfs", "davfs", "9p")):
            return "network"
    except Exception:
        pass
    return "local"


def _model_total_bytes(model_path: str) -> int:
    """Sum bytes across a GGUF file and all split shards (*-00001-of-00002.gguf)."""
    if not model_path or not os.path.exists(model_path):
        return 0
    m = re.match(r"^(.+)-\d{5}-of-(\d{5})\.gguf$", model_path)
    if m:
        pattern = f"{m.group(1)}-*-of-{m.group(2)}.gguf"
        total = 0
        for p in glob.glob(pattern):
            try:
                total += os.path.getsize(p)
            except OSError:
                pass
        if total > 0:
            return total
    try:
        return os.path.getsize(model_path)
    except OSError:
        return 0


def _inspect_local_llama(base_url: str, is_loading: bool) -> dict[str, Any] | None:
    """Inspect a local llama-server process via /proc (Linux) or ps (macOS) for real RSS, mode, and load ETA."""
    parsed = urllib.parse.urlparse(base_url)
    if (parsed.hostname or "") not in ("127.0.0.1", "localhost", "::1"):
        return None
    target_port = str(parsed.port or 80)
    proc_root = pathlib.Path("/proc")

    matched_pid = None
    matched_args: list[str] = []
    rss_mb = 0.0
    cuda_hidden = False

    if proc_root.exists():
        for entry in proc_root.iterdir():
            if not entry.name.isdigit():
                continue
            try:
                raw = (entry / "cmdline").read_bytes()
                if b"llama-server" not in raw:
                    continue
                argv = [a.decode("utf-8", "ignore") for a in raw.split(b"\x00") if a]
                port_val = "8080"
                for i, tok in enumerate(argv):
                    if tok in ("--port", "-p") and i + 1 < len(argv):
                        port_val = argv[i + 1]
                    elif tok.startswith("--port="):
                        port_val = tok.split("=", 1)[1]
                if port_val == target_port:
                    matched_pid = int(entry.name)
                    matched_args = argv
                    break
            except Exception:
                continue
    elif platform.system() == "Darwin":
        try:
            ps_out = subprocess.check_output(["ps", "-axo", "pid=,rss=,command="], text=True, timeout=2)
            for line in ps_out.splitlines():
                if "llama-server" not in line:
                    continue
                parts = line.strip().split(None, 2)
                if len(parts) < 3 or not parts[0].isdigit() or not parts[1].isdigit():
                    continue
                try:
                    argv = shlex.split(parts[2])
                except ValueError:
                    argv = parts[2].split()
                port_val = "8080"
                for i, tok in enumerate(argv):
                    if tok in ("--port", "-p") and i + 1 < len(argv):
                        port_val = argv[i + 1]
                    elif tok.startswith("--port="):
                        port_val = tok.split("=", 1)[1]
                if port_val == target_port:
                    matched_pid = int(parts[0])
                    rss_mb = int(parts[1]) / 1024.0
                    matched_args = argv
                    break
        except Exception:
            return None
    elif platform.system() == "Windows":
        live_pids = _win_find_llama_pids()
        live_set = set(live_pids)
        with _LOAD_LOCK:
            for stale_pid in list(_WIN_CMDLINE_CACHE):
                if stale_pid not in live_set:
                    del _WIN_CMDLINE_CACHE[stale_pid]
            missing_pids = [p for p in live_pids if p not in _WIN_CMDLINE_CACHE]
        if not live_pids:
            return None
        rss_fallback: dict[int, float] = {}
        if missing_pids:
            try:
                ps_cmd = (
                    "Get-CimInstance Win32_Process -Filter \"Name='llama-server.exe'\" "
                    "| Select-Object ProcessId,WorkingSetSize,CommandLine | ConvertTo-Json -Compress"
                )
                raw_json = subprocess.check_output(
                    ["powershell", "-NoProfile", "-Command", ps_cmd],
                    text=True,
                    timeout=3,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                ).strip()
                if raw_json:
                    items = json.loads(raw_json)
                    if isinstance(items, dict):
                        items = [items]
                    with _LOAD_LOCK:
                        for item in items:
                            pid = int(item.get("ProcessId") or 0)
                            cmdline = str(item.get("CommandLine") or "")
                            if not pid or not cmdline:
                                continue
                            try:
                                argv = shlex.split(cmdline, posix=False)
                            except ValueError:
                                argv = cmdline.split()
                            _WIN_CMDLINE_CACHE[pid] = [a.strip('"') for a in argv]
                            rss_fallback[pid] = int(item.get("WorkingSetSize") or 0) / (1024.0 * 1024.0)
            except Exception:
                pass
        with _LOAD_LOCK:
            candidates = [(pid, list(_WIN_CMDLINE_CACHE[pid])) for pid in live_pids if pid in _WIN_CMDLINE_CACHE]
        for pid, argv in candidates:
            port_val = "8080"
            for i, tok in enumerate(argv):
                if tok in ("--port", "-p") and i + 1 < len(argv):
                    port_val = argv[i + 1]
                elif tok.startswith("--port="):
                    port_val = tok.split("=", 1)[1]
            if port_val == target_port:
                matched_pid = pid
                win_rss = _win_process_rss_mb(pid)
                rss_mb = win_rss if win_rss is not None else rss_fallback.get(pid, 0.0)
                matched_args = argv
                break
    else:
        return None

    if matched_pid is None:
        return None

    model_path = ""
    ngl_val = None
    for i, tok in enumerate(matched_args):
        if tok in ("-m", "--model") and i + 1 < len(matched_args):
            model_path = matched_args[i + 1]
        elif tok in ("-ngl", "--n-gpu-layers", "--gpu-layers") and i + 1 < len(matched_args):
            ngl_val = matched_args[i + 1]

    if proc_root.exists():
        # Check CUDA_VISIBLE_DEVICES in process environ too
        try:
            env_raw = (proc_root / str(matched_pid) / "environ").read_bytes()
            for item in env_raw.split(b"\x00"):
                if item.startswith(b"CUDA_VISIBLE_DEVICES="):
                    val = item.split(b"=", 1)[1].strip()
                    if val in (b"", b"-1", b"none"):
                        cuda_hidden = True
        except Exception:
            pass
        try:
            status_txt = (proc_root / str(matched_pid) / "status").read_text(errors="ignore")
            m_rss = re.search(r"^VmRSS:\s+(\d+)\s+kB", status_txt, re.M)
            if m_rss:
                rss_mb = int(m_rss.group(1)) / 1024.0
        except Exception:
            pass

    compute_mode = "cpu" if (ngl_val == "0" or cuda_hidden) else "gpu"

    total_bytes = _model_total_bytes(model_path)
    total_mb = total_bytes / (1024.0 * 1024.0) if total_bytes else 0.0
    storage = _storage_kind_for_path(model_path)
    model_name = os.path.basename(model_path) if model_path else ""

    # Track real loading throughput & ETA while loading
    now = time.monotonic()
    speed_mb_s = None
    eta_sec = None
    elapsed_sec = 0.0
    with _LOAD_LOCK:
        st = _LOAD_STATE.get(matched_pid)
        if st is None:
            st = {"t0": now, "rss0": rss_mb, "last_t": now, "last_rss": rss_mb}
            _LOAD_STATE[matched_pid] = st
        elapsed_sec = max(0.0, now - st["t0"])
        if is_loading and total_mb > 0:
            # Estimate target RSS (~68% of split GGUF when mmap/lazy or ~95% when full RAM)
            target_mb = total_mb * 0.92 if "-lzm" in matched_args and "off" in matched_args else total_mb * 0.68
            if rss_mb > target_mb * 0.96:
                target_mb = max(total_mb, rss_mb * 1.04)
            drss = rss_mb - st["rss0"]
            if elapsed_sec >= 1.5 and drss > 32.0:
                speed_mb_s = round(drss / elapsed_sec, 1)
                rem_mb = max(0.0, target_mb - rss_mb)
                if speed_mb_s > 5.0:
                    eta_sec = int(min(600, rem_mb / speed_mb_s))
            pct = int(min(97, max(2, (rss_mb / max(target_mb, 1.0)) * 100)))
        else:
            pct = 100 if not is_loading else None

    return {
        "pid": matched_pid,
        "compute_mode": compute_mode,
        "storage": storage,
        "model_file": model_name,
        "loaded_gb": round(rss_mb / 1024.0, 2),
        "total_gb": round(total_mb / 1024.0, 2) if total_mb > 0 else None,
        "percent": pct,
        "speed_mb_s": speed_mb_s,
        "eta_sec": eta_sec,
        "elapsed_sec": int(elapsed_sec),
    }


class AppConfig:
    def __init__(
        self,
        backend: str,
        api_key: str,
        model: str,
        ctx_size: int,
        allow_custom_backend: bool,
        searxng_url: str,
    ):
        self.backend = backend.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.ctx_size = ctx_size
        self.allow_custom_backend = allow_custom_backend
        self.searxng_url = searxng_url


def _resolve_backend(handler: BaseHTTPRequestHandler, cfg: AppConfig) -> tuple[str, str]:
    """Return (backend_base_url, api_key) with safe default & optional override."""
    base = cfg.backend
    req_backend = (handler.headers.get("X-Backend-Url") or "").strip().rstrip("/")
    if req_backend and req_backend != "/v1":
        parsed = urllib.parse.urlparse(req_backend)
        if parsed.scheme in ("http", "https") and parsed.hostname:
            is_local = parsed.hostname in ("127.0.0.1", "localhost", "::1")
            if cfg.allow_custom_backend or is_local:
                base = req_backend
                if base.endswith("/v1"):
                    base = base[:-3]
    auth = (handler.headers.get("Authorization") or "").strip()
    if auth:
        return base, auth
    if cfg.api_key:
        return base, f"Bearer {cfg.api_key}"
    return base, ""


def _make_handler(cfg: AppConfig) -> type[BaseHTTPRequestHandler]:
    static_files = {
        "/": (WEBUI_DIR / "index.html", "text/html; charset=utf-8"),
        "/index.html": (WEBUI_DIR / "index.html", "text/html; charset=utf-8"),
        "/styles.css": (WEBUI_DIR / "styles.css", "text/css; charset=utf-8"),
        "/app.js": (WEBUI_DIR / "app.js", "application/javascript; charset=utf-8"),
        "/assets/qwen4-cpu-mark.svg": (ASSETS_DIR / "qwen4-cpu-mark.svg", "image/svg+xml"),
        "/assets/how-it-works.png": (ASSETS_DIR / "how-it-works.png", "image/png"),
        "/fonts/Geist-Variable.woff2": (WEBUI_DIR / "fonts" / "Geist-Variable.woff2", "font/woff2"),
        "/fonts/GeistMono-Variable.woff2": (WEBUI_DIR / "fonts" / "GeistMono-Variable.woff2", "font/woff2"),
    }

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: Any) -> None:
            if os.environ.get("QWEN4_WEBUI_QUIET") == "1":
                return
            sys.stderr.write(f"[webui] {self.address_string()} - {fmt % args}\n")

        def _send_json(self, code: int, payload: dict[str, Any]) -> None:
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(raw)

        def _read_body(self, max_bytes: int = 8_388_608) -> bytes:
            cl = int(self.headers.get("Content-Length") or "0")
            if cl <= 0:
                return b""
            if cl > max_bytes:
                raise ValueError("Payload too large")
            return self.rfile.read(cl)

        def do_OPTIONS(self) -> None:
            self.send_response(204)
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization, X-Backend-Url")
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_GET(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            path = parsed.path

            if path in static_files:
                fpath, ctype = static_files[path]
                if not fpath.exists():
                    self.send_error(404)
                    return
                raw = fpath.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(raw)))
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()
                self.wfile.write(raw)
                return

            if path == "/api/config":
                self._handle_config()
                return

            if path == "/api/health":
                self._handle_health()
                return

            if path.startswith("/v1/") or path in ("/health", "/props", "/slots"):
                self._proxy_request("GET")
                return

            self.send_error(404)

        def do_POST(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            path = parsed.path

            if path == "/api/search":
                self._handle_search()
                return

            if path.startswith("/v1/"):
                self._proxy_request("POST")
                return

            self.send_error(404)

        def _handle_config(self) -> None:
            base, auth = _resolve_backend(self, cfg)
            model_id = cfg.model
            connected = False
            loading = False
            got_http_reply = False
            models: list[str] = []
            latency_ms = None
            ctx_size = cfg.ctx_size
            total_slots = 1
            t0 = time.monotonic()
            hdrs = {"Accept": "application/json"}
            if auth:
                hdrs["Authorization"] = auth
            try:
                status, raw = _http_get_probe(base, "/v1/models", headers=hdrs, read_timeout=2.5)
                got_http_reply = True
                if status == 200:
                    data = json.loads(raw.decode("utf-8", "ignore"))
                    latency_ms = int((time.monotonic() - t0) * 1000)
                    connected = True
                    for item in data.get("data", []):
                        mid = item.get("id")
                        if mid:
                            models.append(mid)
                    if models and not model_id:
                        model_id = models[0]
                elif status == 503 and "loading" in raw[:4096].decode("utf-8", "ignore").lower():
                    loading = True
                    latency_ms = int((time.monotonic() - t0) * 1000)
            except Exception:
                pass

            if not connected and not loading and got_http_reply:
                try:
                    status, raw = _http_get_probe(base, "/health", headers=hdrs, read_timeout=2.0, max_bytes=32_000)
                    if status == 200:
                        connected = True
                        latency_ms = int((time.monotonic() - t0) * 1000)
                    elif status == 503 and "loading" in raw[:4096].decode("utf-8", "ignore").lower():
                        loading = True
                        latency_ms = int((time.monotonic() - t0) * 1000)
                except Exception:
                    pass

            if connected:
                try:
                    status, raw = _http_get_probe(base, "/props", headers=hdrs, read_timeout=1.5, max_bytes=64_000)
                    if status == 200:
                        props = json.loads(raw.decode("utf-8", "ignore"))
                        n_ctx = (props.get("default_generation_settings") or {}).get("n_ctx") or props.get("n_ctx")
                        if isinstance(n_ctx, int) and n_ctx >= 1024:
                            ctx_size = n_ctx
                        slots = props.get("total_slots")
                        if isinstance(slots, int) and slots >= 1:
                            total_slots = slots
                except Exception:
                    pass

            backend_proc = _inspect_local_llama(base, loading)
            self._send_json(200, {
                "connected": connected,
                "loading": loading,
                "latency_ms": latency_ms,
                "default_model": model_id or "qwen4-35b-a3b",
                "models": models or ([model_id] if model_id else ["qwen4-35b-a3b"]),
                "ctx_size": ctx_size,
                "total_slots": total_slots,
                "server_has_key": bool(cfg.api_key),
                "allow_custom_backend": cfg.allow_custom_backend,
                "search_providers": local_search.available_provider_summary(),
                "host_info": _detect_host_info(),
                "backend_info": backend_proc,
            })

        def _handle_health(self) -> None:
            base, auth = _resolve_backend(self, cfg)
            t0 = time.monotonic()
            try:
                hdrs = {}
                if auth:
                    hdrs["Authorization"] = auth
                status, raw = _http_get_probe(base, "/health", headers=hdrs, read_timeout=3.0, max_bytes=32_000)
                body = raw.decode("utf-8", "ignore")
                ms = int((time.monotonic() - t0) * 1000)
                self._send_json(200, {"ok": status == 200, "status": status, "latency_ms": ms, "detail": body[:200]})
            except Exception as e:
                ms = int((time.monotonic() - t0) * 1000)
                self._send_json(200, {"ok": False, "status": 0, "latency_ms": ms, "detail": str(e)})

        def _handle_search(self) -> None:
            try:
                raw = self._read_body(256_000)
                payload = json.loads(raw.decode("utf-8") or "{}")
            except Exception as e:
                self._send_json(400, {"error": f"Invalid JSON: {e}"})
                return

            query = str(payload.get("query") or "").strip()
            if not query:
                self._send_json(400, {"error": "Missing query"})
                return

            max_results = max(1, min(int(payload.get("max_results") or 6), 10))
            fetch_pages = bool(payload.get("fetch_pages", True))
            history = payload.get("history") if isinstance(payload.get("history"), list) else None
            active_urls = payload.get("active_urls") if isinstance(payload.get("active_urls"), list) else None
            searx_url = str(payload.get("searxng_url") or cfg.searxng_url or "").strip() or None
            brave_key = str(payload.get("brave_api_key") or "").strip() or None
            tavily_key = str(payload.get("tavily_api_key") or "").strip() or None

            try:
                result = local_search.web_search(
                    query,
                    max_results=max_results,
                    fetch_pages=fetch_pages,
                    history=history,
                    active_urls=active_urls,
                    searxng_url=searx_url,
                    brave_api_key=brave_key,
                    tavily_api_key=tavily_key,
                )
                self._send_json(200, result)
            except Exception as e:
                self._send_json(502, {"error": f"Search failed: {e}"})

        def _proxy_request(self, method: str) -> None:
            base, auth = _resolve_backend(self, cfg)
            parsed = urllib.parse.urlparse(base)
            conn_cls = http.client.HTTPSConnection if parsed.scheme == "https" else http.client.HTTPConnection
            port = parsed.port or (443 if parsed.scheme == "https" else 80)

            body = b""
            if method == "POST":
                try:
                    body = self._read_body()
                except ValueError as e:
                    self._send_json(413, {"error": str(e)})
                    return

            target_path = (parsed.path.rstrip("/") + self.path) or "/"
            fwd_headers = {
                "Host": parsed.netloc,
                "Accept": self.headers.get("Accept") or "*/*",
            }
            if self.headers.get("Content-Type"):
                fwd_headers["Content-Type"] = self.headers["Content-Type"]
            if auth:
                fwd_headers["Authorization"] = auth
            if body:
                fwd_headers["Content-Length"] = str(len(body))

            conn = conn_cls(parsed.hostname, port, timeout=600)
            try:
                conn.request(method, target_path, body=body if method == "POST" else None, headers=fwd_headers)
                resp = conn.getresponse()
                ctype = resp.getheader("Content-Type") or "application/octet-stream"
                is_stream = "text/event-stream" in ctype.lower()

                if is_stream:
                    self.send_response(resp.status)
                    self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("X-Accel-Buffering", "no")
                    self.send_header("Connection", "close")
                    self.end_headers()
                    self.close_connection = True
                    while True:
                        chunk = resp.read1(1024) if hasattr(resp, "read1") else resp.read(256)
                        if not chunk:
                            break
                        try:
                            self.wfile.write(chunk)
                            self.wfile.flush()
                        except (BrokenPipeError, ConnectionResetError):
                            break
                else:
                    data = resp.read()
                    self.send_response(resp.status)
                    self.send_header("Content-Type", ctype)
                    self.send_header("Content-Length", str(len(data)))
                    self.send_header("Cache-Control", "no-store")
                    self.end_headers()
                    self.wfile.write(data)
            except (ConnectionRefusedError, TimeoutError, OSError) as e:
                self._send_json(502, {
                    "error": {
                        "message": f"Cannot reach LLM backend at {base}: {e}",
                        "type": "backend_unreachable",
                    }
                })
            finally:
                try:
                    conn.close()
                except Exception:
                    pass

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser(description="qwen4-cpu SOTA 2026 Web Chat + Local Web Search")
    parser.add_argument("--host", default=os.environ.get("QWEN4_WEBUI_HOST", "0.0.0.0"), help="Bind host")
    parser.add_argument("--port", type=int, default=int(os.environ.get("QWEN4_WEBUI_PORT", "8080")), help="Bind port")
    parser.add_argument("--backend", default=os.environ.get("QWEN4_BACKEND_URL", "http://127.0.0.1:8081"), help="Upstream llama-server URL")
    parser.add_argument("--api-key", default=os.environ.get("QWEN4_API_KEY", ""), help="Optional upstream API key")
    parser.add_argument("--model", default=os.environ.get("QWEN4_MODEL", "qwen4-35b-a3b"), help="Default model alias")
    parser.add_argument("--ctx-size", type=int, default=int(os.environ.get("QWEN4_CTX_SIZE", "32768")), help="Context window size")
    parser.add_argument("--searxng-url", default=os.environ.get("SEARXNG_URL", ""), help="Optional local SearXNG URL")
    parser.add_argument("--allow-custom-backend", action="store_true", help="Allow overriding backend URL from browser settings")
    args = parser.parse_args()

    cfg = AppConfig(
        backend=args.backend,
        api_key=args.api_key,
        model=args.model,
        ctx_size=args.ctx_size,
        allow_custom_backend=args.allow_custom_backend or os.environ.get("QWEN4_ALLOW_CUSTOM_BACKEND") == "1",
        searxng_url=args.searxng_url,
    )

    mimetypes.init()
    httpd = ThreadingHTTPServer((args.host, args.port), _make_handler(cfg))
    httpd.daemon_threads = True
    print(f"[qwen4-webui] Listening on http://{args.host}:{args.port} -> backend {cfg.backend}", flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()


if __name__ == "__main__":
    main()

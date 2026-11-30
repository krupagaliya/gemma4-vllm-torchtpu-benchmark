"""TPU detection, vLLM-TorchTPU server lifecycle, XProf triggers, and memory polling."""

from __future__ import annotations

import glob
import json
import os
import re
import shlex
import signal
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

TPU_ENV_KEYS = (
    "COLAB_TPU_ADDR",
    "TPU_NAME",
    "TPU_ACCELERATOR_TYPE",
    "TPU_CHIPS_PER_HOST_BOUNDS",
    "TPU_WORKER_HOSTNAMES",
    "TPU_WORKER_ID",
)
_HBM_RE = re.compile(r"([0-9]+(?:\.[0-9]+)?)\s*(GiB|GB|MiB|MB)\s*/\s*[0-9]+", re.IGNORECASE)


# --- TPU helpers ---

def tpu_info_text(timeout: float = 10.0) -> str:
    try:
        return subprocess.check_output(["tpu-info"], text=True, stderr=subprocess.STDOUT, timeout=timeout)
    except (OSError, subprocess.SubprocessError):
        return ""


def tpu_hbm_used_mb() -> float | None:
    text = tpu_info_text(timeout=5.0)
    readings = []
    for match in _HBM_RE.finditer(text):
        val = float(match.group(1))
        if match.group(2).lower() in ("gib", "gb"):
            val *= 1024.0
        readings.append(val)
    return max(readings) if readings else None


def detect_tpu() -> dict[str, str]:
    """Check that a Cloud TPU is attached and pick matching v5e or v6e configs."""
    env_text = " ".join(os.environ.get(k, "") for k in TPU_ENV_KEYS)
    devs = [p.removeprefix("/dev/") for pat in ("/dev/accel*", "/dev/vfio/*") for p in glob.glob(pat)]
    info = tpu_info_text()

    has_tpu = (
        any(os.environ.get(k) for k in TPU_ENV_KEYS)
        or any(d.startswith(("accel", "vfio")) for d in devs)
        or "tpu" in info.lower()
    )
    if not has_tpu:
        raise RuntimeError(
            "No TPU detected. In Colab, go to Runtime -> Change runtime type -> v5e-1 TPU (or v6e-1 TPU)."
        )

    blob = f"{env_text} {' '.join(devs)} {info}".lower()
    chip = "v6e" if "v6" in blob else "v5e"
    if chip == "v6e":
        return {
            "chip": "v6e",
            "name": "TPU v6e-1",
            "smoke_config": "configs/tpu_v6e.json",
            "full_config": "configs/tpu_v6e.json",
            "output": "results/tpu_v6e",
        }
    return {
        "chip": "v5e",
        "name": "TPU v5e-1",
        "smoke_config": "configs/tpu_v5e_smoke.json",
        "full_config": "configs/tpu_v5e_full.json",
        "output": "results/tpu_v5e_smoke",
    }


# --- vLLM-TorchTPU server management ---

def build_serve_command(
    spec: dict[str, Any],
    host: str,
    port: int,
    profile_dir: Path | None = None,
) -> list[str]:
    max_model_len = int(spec["max_model_len"])
    cmd = [
        "vllm", "serve", spec["model"],
        "--host", host,
        "--port", str(port),
        "--max-model-len", str(max_model_len),
        "--gpu-memory-utilization", str(spec.get("gpu_memory_utilization", 0.9)),
        "--max-num-seqs", str(int(spec["max_num_seqs"])),
        "--tensor-parallel-size", str(int(spec.get("tensor_parallel_size", 1))),
        "--limit-mm-per-prompt", json.dumps({"image": 0, "audio": 0}),
        "--generation-config", "vllm",
    ]

    if spec.get("dtype") and spec["dtype"] != "auto":
        cmd.extend(["--dtype", str(spec["dtype"])])
    if spec.get("quantization"):
        cmd.extend(["--quantization", str(spec["quantization"])])
    if spec.get("kv_cache_dtype") and spec["kv_cache_dtype"] != "auto":
        cmd.extend(["--kv-cache-dtype", str(spec["kv_cache_dtype"])])
    if spec.get("trust_remote_code", True):
        cmd.append("--trust-remote-code")

    cmd.append("--enable-prefix-caching" if spec.get("prefix_caching", True) else "--disable-prefix-caching")

    if spec.get("chunked_prefill", True):
        cmd.append("--enable-chunked-prefill")
        batched = int(spec.get("max_num_batched_tokens") or 512)
    else:
        cmd.append("--disable-chunked-prefill")
        batched = max(int(spec.get("max_num_batched_tokens") or max_model_len), max_model_len)
    cmd.extend(["--max-num-batched-tokens", str(batched)])

    if spec.get("async_scheduling", True):
        cmd.append("--async-scheduling")
    if spec.get("compilation_config"):
        cmd.extend(["--compilation-config", json.dumps(spec["compilation_config"])])

    prof_target = profile_dir or spec.get("profiler_dir")
    if prof_target:
        prof_path = Path(os.path.expanduser(str(prof_target))).resolve()
        prof_path.mkdir(parents=True, exist_ok=True)
        cmd.extend([
            "--profiler-config",
            json.dumps({"profiler": "torch", "torch_profiler_dir": str(prof_path), "ignore_frontend": True}),
        ])

    cmd.extend(str(arg) for arg in spec.get("extra_args") or [])
    return cmd


def _server_env(spec: dict[str, Any]) -> dict[str, str]:
    env = os.environ.copy()
    env.setdefault("TOKENIZERS_PARALLELISM", "false")
    env.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "0")
    env.setdefault("HF_HUB_DISABLE_XET", "1")
    for key, val in (spec.get("env") or {}).items():
        env[str(key)] = os.path.expanduser(str(val))
    return env


def _http(url: str, method: str = "GET", payload: dict[str, Any] | None = None, timeout: float = 5.0) -> tuple[int, str]:
    data = json.dumps(payload).encode() if payload is not None else (b"" if method == "POST" else None)
    headers = {"Content-Type": "application/json"} if payload is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, resp.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read().decode("utf-8", "replace")
    except Exception as exc:
        return 0, str(exc)


def start_profile(base_url: str, prefix: str | None = None) -> bool:
    payload = {"profile_prefix": prefix} if prefix else None
    status, body = _http(base_url.rstrip("/") + "/start_profile", method="POST", payload=payload, timeout=30.0)
    if status != 200:
        print(f"  [xprof] /start_profile failed ({status}): {body[:200]}", flush=True)
        return False
    return True


def stop_profile(base_url: str) -> bool:
    status, body = _http(base_url.rstrip("/") + "/stop_profile", method="POST", timeout=30.0)
    if status != 200:
        print(f"  [xprof] /stop_profile failed ({status}): {body[:200]}", flush=True)
        return False
    return True


def _tail(path: Path, n: int = 40) -> str:
    if not path.exists():
        return "(no server log)"
    return "\n".join(path.read_text(encoding="utf-8", errors="replace").splitlines()[-n:])


def start_server(
    spec: dict[str, Any],
    host: str,
    port: int,
    log_path: Path,
    timeout_s: float = 1800.0,
    profile_dir: Path | None = None,
) -> tuple[subprocess.Popen[str], float, list[str]]:
    raw_cmd = build_serve_command(spec, host, port, profile_dir=profile_dir)
    launcher = shlex.split(os.environ["VLLM_LAUNCHER"]) if os.environ.get("VLLM_LAUNCHER") else [sys.executable, "-m", "vllm.entrypoints.cli.main"]
    cmd = launcher + raw_cmd[1:]

    log_path.parent.mkdir(parents=True, exist_ok=True)
    print("Starting:", " ".join(cmd), flush=True)
    with open(log_path, "w", encoding="utf-8") as log_file:
        proc = subprocess.Popen(
            cmd,
            stdout=log_file,
            stderr=subprocess.STDOUT,
            env=_server_env(spec),
            start_new_session=True,
            text=True,
        )

    started = time.perf_counter()
    deadline = started + timeout_s
    last_print = 0.0
    models_url = f"http://{host}:{port}/v1/models"
    try:
        while time.perf_counter() < deadline:
            if proc.poll() is not None:
                raise RuntimeError(f"vLLM exited with code {proc.returncode}.\n{_tail(log_path)}")
            status, body = _http(models_url, timeout=2.0)
            if status == 200 and spec["model"] in body:
                ready_s = time.perf_counter() - started
                print(f"Server ready in {ready_s:.1f}s. Log: {log_path}", flush=True)
                return proc, ready_s, cmd
            now = time.perf_counter()
            if now - last_print > 15:
                print(f"  waiting for {spec['model']} ({now - started:.0f}s)", flush=True)
                last_print = now
            time.sleep(2)
        raise TimeoutError(f"Server not ready after {timeout_s:.0f}s.\n{_tail(log_path)}")
    except Exception:
        stop_server(proc)
        raise


def stop_server(proc: subprocess.Popen[str] | None) -> None:
    if proc is None or proc.poll() is not None:
        return
    try:
        os.killpg(proc.pid, signal.SIGTERM)
        proc.wait(timeout=30)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait(timeout=15)
        except ProcessLookupError:
            pass
    except ProcessLookupError:
        pass


def log_highlights(log_path: Path) -> list[str]:
    if not log_path.exists():
        return []
    keys = ("kv cache", "maximum concurrency", "available kv", "chunked prefill", "prefix caching", "compile", "xla")
    lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
    return [line.strip() for line in lines if any(k in line.lower() for k in keys)][-30:]


# --- Memory & vLLM /metrics polling ---

def scrape_metrics(base_url: str) -> dict[str, float]:
    status, text = _http(base_url.rstrip("/") + "/metrics", timeout=2.0)
    if status != 200:
        return {}
    out: dict[str, float] = {}
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        name, sep, _ = line.partition("{")
        if not sep:
            name, _, raw = line.partition(" ")
        else:
            raw = line.rsplit(" ", 1)[-1]
        try:
            out[name.strip()] = float(raw.strip())
        except ValueError:
            continue
    return out


def _pick_metric(metrics: dict[str, float], needle: str) -> float | None:
    hits = [v for k, v in metrics.items() if needle in k]
    return max(hits) if hits else None


class MemoryWatch:
    """Polls vLLM /metrics (KV cache & prefix hits) and TPU HBM in the background."""

    def __init__(self, base_url: str, interval: float = 0.5) -> None:
        self.base_url = base_url
        self.interval = interval
        self.peak_hbm_mb: float | None = None
        self.peak_kv_pct: float | None = None
        self._start_m: dict[str, float] = {}
        self._end_m: dict[str, float] = {}
        self._poll_hbm = True
        self._ticks = 0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def __enter__(self) -> "MemoryWatch":
        self._start_m = scrape_metrics(self.base_url)
        first_hbm = tpu_hbm_used_mb()
        if first_hbm is None:
            self._poll_hbm = False
        else:
            self.peak_hbm_mb = first_hbm
        self._sample_kv()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=5)
        self._sample_kv()
        if self._poll_hbm:
            self._sample_hbm()
        self._end_m = scrape_metrics(self.base_url)

    def _loop(self) -> None:
        while not self._stop.wait(self.interval):
            self._ticks += 1
            self._sample_kv()
            if self._poll_hbm and self._ticks % 4 == 0:
                self._sample_hbm()

    def _sample_kv(self) -> None:
        kv = _pick_metric(scrape_metrics(self.base_url), "cache_usage_perc")
        if kv is not None:
            self.peak_kv_pct = kv if self.peak_kv_pct is None else max(self.peak_kv_pct, kv)

    def _sample_hbm(self) -> None:
        used = tpu_hbm_used_mb()
        if used is not None:
            self.peak_hbm_mb = used if self.peak_hbm_mb is None else max(self.peak_hbm_mb, used)

    def as_dict(self) -> dict[str, Any]:
        def delta(needle: str) -> float | None:
            a, b = _pick_metric(self._start_m, needle), _pick_metric(self._end_m, needle)
            return None if (a is None or b is None) else b - a

        return {
            "peak_hbm_mb": self.peak_hbm_mb,
            "peak_kv_cache_pct": self.peak_kv_pct,
            "prefix_cache_hits": delta("prefix_cache_hits"),
            "prefix_cache_queries": delta("prefix_cache_queries"),
        }

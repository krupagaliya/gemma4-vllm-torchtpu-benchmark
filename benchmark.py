#!/usr/bin/env python3
"""Gemma 4 serving benchmark for vLLM-TorchTPU (v5e / v6e).

Run a full experiment matrix (starts and stops vLLM automatically):
    python benchmark.py --config configs/tpu_v5e_smoke.json

Benchmark a server that is already running:
    python benchmark.py --no-launch --workloads short_short,rag --concurrency 1,4,8
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import os
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from plot import write_plots
from server import (
    MemoryWatch,
    log_highlights,
    start_profile,
    start_server,
    stop_profile,
    stop_server,
)

# --- Workloads ---

SHORT_QUESTIONS = [
    "Explain what a KV cache stores, in plain language.",
    "Why does a static batch wait for the longest request in the batch?",
    "What is time to first token, and what usually dominates it?",
    "How is inter-token latency different from time to first token?",
    "What does automatic prefix caching reuse across requests?",
    "When does chunked prefill help a request that just arrived?",
    "Why does a TPU compile a graph before the first real token?",
    "What is HBM, and why does the KV cache live there?",
    "How does continuous batching differ from waiting for a full batch?",
    "Why can a short request finish while a long request is still decoding?",
    "What does temperature 0 change about a benchmark run?",
    "Why fix the output length when comparing two servers?",
]

RAG_PREFIX = """
You are answering from the operations note below. Use only this note.

Operations note: Serving Gemma 4 on a single Cloud TPU.

Weights are loaded once into HBM. The KV cache grows with every live token across
all active requests. Continuous batching frees a finished request's KV pages
immediately instead of holding padding until the longest request completes.

Time to first token (TTFT) measures the wait from sending the prompt to receiving
the first streamed token, including queueing, prefill, and any uncached XLA compile.
Inter-token latency (ITL) is the gap between consecutive decode tokens. Throughput
is total output tokens divided by wall-clock makespan from first send to last token.

Automatic prefix caching reuses KV pages for identical prompt prefixes, cutting TTFT
on repeated system prompts or shared retrieved documents. Chunked prefill splits long
prompts into max_num_batched_tokens slices so decode steps keep progressing without
stalling behind a single massive prefill.

Pre-compiling hot token shapes via compile_sizes and persisting VLLM_XLA_CACHE_PATH
keeps live requests from triggering unexpected XLA recompilations. For text-only
serving, disable image and audio inputs and disable thinking mode so the full token
budget goes to visible output tokens.

End of operations note.
""".strip()

_PASSAGE = (
    "A serving step reads KV pages for active requests and writes one new token "
    "for each running sequence. Pages belonging to finished requests return to "
    "the free pool before the next step. "
)


_LONG_SEQ = itertools.count(1)


def build_prompts(workload: str, n: int, max_tokens: int | None = None) -> tuple[list[str], int]:
    questions = [SHORT_QUESTIONS[i % len(SHORT_QUESTIONS)] for i in range(n)]
    if workload == "short_short":
        return questions, max_tokens or 64
    if workload == "rag":
        return [f"{RAG_PREFIX}\n\nQuestion: {q}" for q in questions], max_tokens or 96
    if workload == "long_short":
        # ~950 words (~1,200 tokens): forces multi-chunk prefill at 512 while fitting in 2048 context.
        # Each prompt starts with a unique ID so automatic prefix caching cannot skip its prefill.
        repeats = 950 // len(_PASSAGE.split()) + 1
        long_doc = (_PASSAGE * repeats).strip()
        prompts = [
            f"Document #{next(_LONG_SEQ)}. {long_doc}\n\nUsing only the passage above, answer briefly.\n\n{q}"
            for q in questions
        ]
        return prompts, max_tokens or 64
    raise KeyError(f"Unknown workload {workload!r}. Expected short_short, long_short, or rag.")


# --- Streaming OpenAI client ---

def stream_chat(
    base_url: str,
    model: str,
    prompt: str,
    max_tokens: int,
    timeout_s: float = 600.0,
    request_id: str = "",
) -> dict[str, Any]:
    url = base_url.rstrip("/") + "/v1/chat/completions"
    body = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
        "ignore_eos": True,  # Keep output length fixed across runs.
        "chat_template_kwargs": {"enable_thinking": False},
    }).encode()

    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
        method="POST",
    )
    record: dict[str, Any] = {
        "request_id": request_id,
        "start_s": time.perf_counter(),
        "end_s": None,
        "token_times": [],
        "text": "",
        "output_tokens": 0,
        "prompt_tokens": 0,
        "error": None,
    }
    pieces: list[str] = []
    buf = ""
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            while True:
                raw = resp.read(4096)
                if not raw:
                    break
                buf += raw.decode("utf-8", "replace")
                while "\n" in buf:
                    line, buf = buf.split("\n", 1)
                    line = line.strip()
                    if not line.startswith("data:"):
                        continue
                    payload = line[5:].strip()
                    if payload == "[DONE]":
                        continue
                    try:
                        event = json.loads(payload)
                    except json.JSONDecodeError:
                        continue
                    usage = event.get("usage") or {}
                    if usage.get("completion_tokens"):
                        record["output_tokens"] = int(usage["completion_tokens"])
                    if usage.get("prompt_tokens"):
                        record["prompt_tokens"] = int(usage["prompt_tokens"])
                    choices = event.get("choices") or []
                    if choices:
                        text = (choices[0].get("delta") or {}).get("content") or ""
                        if text:
                            record["token_times"].append(time.perf_counter())
                            pieces.append(text)
    except urllib.error.HTTPError as exc:
        record["error"] = f"HTTP {exc.code}: {exc.read().decode('utf-8', 'replace')[:400]}"
    except Exception as exc:
        record["error"] = f"{type(exc).__name__}: {exc}"

    record["end_s"] = time.perf_counter()
    record["text"] = "".join(pieces)
    if record["output_tokens"] <= 0 and record["token_times"] and not record["error"]:
        record["output_tokens"] = len(record["token_times"])
    return record


def run_load(
    base_url: str,
    model: str,
    prompts: list[str],
    max_tokens: int,
    concurrency: int,
    arrival: str = "closed",
) -> list[dict[str, Any]]:
    n = len(prompts)
    if n == 0:
        return []
    workers = n if arrival == "burst" else max(1, min(concurrency, n))
    results: list[dict[str, Any] | None] = [None] * n

    def send(idx: int) -> None:
        results[idx] = stream_chat(base_url, model, prompts[idx], max_tokens, request_id=str(idx))

    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(send, range(n)))
    return [r for r in results if r is not None]


# --- Metrics ---

def percentile(values: list[float], p: float) -> float | None:
    if not values:
        return None
    xs = sorted(values)
    rank = (p / 100.0) * (len(xs) - 1)
    lo = int(rank)
    hi = min(lo + 1, len(xs) - 1)
    return xs[lo] + (rank - lo) * (xs[hi] - xs[lo])


def request_latencies(record: dict[str, Any]) -> dict[str, Any]:
    times: list[float] = record.get("token_times") or []
    if not times:
        return {"ttft_s": None, "itls_s": [], "tpot_s": None, "e2e_s": None}
    start, end = record["start_s"], record["end_s"]
    out_tokens = int(record.get("output_tokens") or len(times))
    return {
        "ttft_s": times[0] - start,
        "itls_s": [times[i] - times[i - 1] for i in range(1, len(times))],
        "tpot_s": (end - times[0]) / (out_tokens - 1) if out_tokens > 1 else None,
        "e2e_s": end - start,
    }


def summarize(records: list[dict[str, Any]]) -> dict[str, Any]:
    ok = [r for r in records if not r.get("error")]
    errors = [r for r in records if r.get("error")]
    ttfts, itls, tpots, e2es = [], [], [], []
    out_tokens = prompt_tokens = 0

    for r in ok:
        lat = request_latencies(r)
        if lat["ttft_s"] is not None:
            ttfts.append(lat["ttft_s"])
        itls.extend(lat["itls_s"])
        if lat["tpot_s"] is not None:
            tpots.append(lat["tpot_s"])
        if lat["e2e_s"] is not None:
            e2es.append(lat["e2e_s"])
        out_tokens += int(r.get("output_tokens") or 0)
        prompt_tokens += int(r.get("prompt_tokens") or 0)

    duration = (max(r["end_s"] for r in ok) - min(r["start_s"] for r in ok)) if ok else None
    tok_s = out_tokens / duration if (duration and duration > 0) else None
    req_s = len(ok) / duration if (duration and duration > 0) else None
    req0 = next((r for r in ok if str(r.get("request_id")) == "0"), None)
    req0_ttft = request_latencies(req0)["ttft_s"] if req0 else None

    ms = lambda vals, q: None if (v := percentile(vals, q)) is None else v * 1000.0
    return {
        "num_ok": len(ok),
        "num_error": len(errors),
        "ttft_p50_ms": ms(ttfts, 50),
        "ttft_p90_ms": ms(ttfts, 90),
        "ttft_p99_ms": ms(ttfts, 99),
        "itl_p50_ms": ms(itls, 50),
        "itl_p90_ms": ms(itls, 90),
        "itl_p99_ms": ms(itls, 99),
        "tpot_p50_ms": ms(tpots, 50),
        "tpot_p99_ms": ms(tpots, 99),
        "e2e_p50_ms": ms(e2es, 50),
        "e2e_p99_ms": ms(e2es, 99),
        "request0_ttft_ms": None if req0_ttft is None else req0_ttft * 1000.0,
        "output_tokens": out_tokens,
        "prompt_tokens": prompt_tokens,
        "duration_s": duration,
        "output_tok_s": tok_s,
        "request_s": req_s,
    }


def saturation_concurrency(rows: list[dict[str, Any]], min_gain: float = 1.10) -> int | None:
    """First concurrency where throughput improves by less than 10% over the previous step."""
    ordered = sorted((r for r in rows if r.get("output_tok_s")), key=lambda r: int(r["concurrency"]))
    prev = None
    for row in ordered:
        rate = float(row["output_tok_s"])
        if prev is not None and rate < prev * min_gain:
            return int(row["concurrency"])
        prev = rate
    return None


# --- Matrix runner ---

SUMMARY_FIELDS = [
    "tag", "server", "model", "dtype", "quantization", "kv_cache_dtype",
    "workload", "concurrency", "arrival", "prefix_caching", "chunked_prefill",
    "num_ok", "num_error",
    "ttft_p50_ms", "ttft_p90_ms", "ttft_p99_ms",
    "itl_p50_ms", "itl_p90_ms", "itl_p99_ms",
    "tpot_p50_ms", "tpot_p99_ms", "e2e_p50_ms", "e2e_p99_ms", "request0_ttft_ms",
    "output_tokens", "prompt_tokens", "duration_s", "output_tok_s", "request_s",
    "peak_hbm_mb", "peak_kv_cache_pct", "prefix_cache_hits", "prefix_cache_queries",
    "server_ready_s",
]


def _expand_runs(runs: list[dict[str, Any]], servers: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    expanded = []
    for run in runs:
        if run["server"] not in servers:
            raise KeyError(f"Unknown server {run['server']!r} in config.")
        concurrencies = run.get("concurrency", [1])
        if isinstance(concurrencies, int):
            concurrencies = [concurrencies]
        for c in concurrencies:
            c = int(c)
            item = dict(run)
            item["concurrency"] = c
            item["tag"] = run.get("tag", "sweep")
            item["arrival"] = run.get("arrival", "closed")
            item["warmup_requests"] = int(run.get("warmup_requests", 0))
            item["profile"] = bool(run.get("profile", False))
            if item["arrival"] == "burst":
                item["num_requests"] = c
            else:
                # Run at least 2 waves at high concurrency so closed-loop runs measure steady state.
                min_n = c if item["tag"] in ("cold", "xprof") else c * 2
                item["num_requests"] = max(int(run.get("num_requests", max(8, min_n))), min_n)
            expanded.append(item)
    return expanded


def run_matrix(config: dict[str, Any] | str | Path, output_dir: str | Path, launch: bool | None = None) -> Path:
    if not isinstance(config, dict):
        config = json.loads(Path(config).read_text(encoding="utf-8"))

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    do_launch = config.get("launch", True) if launch is None else launch
    host = config.get("host", "127.0.0.1")
    port = int(config.get("port", 8000))
    base_url = config.get("base_url", f"http://{host}:{port}")
    timeout_s = float(config.get("startup_timeout_s", 1800))

    servers = {s["name"]: s for s in config.get("servers", [])}
    runs = _expand_runs(config.get("runs", []), servers)
    profiled_servers = {r["server"] for r in runs if r["profile"]}

    summary_rows: list[dict[str, Any]] = []
    server_notes: list[dict[str, Any]] = []
    req_path = out / "requests.jsonl"
    req_path.write_text("", encoding="utf-8")

    proc = None
    current_server = None
    completed = False
    try:
        for run in runs:
            spec = servers[run["server"]]
            if do_launch and current_server != spec["name"]:
                stop_server(proc)
                proc = None
                log_path = out / f"server_{spec['name']}.log"
                prof_dir = out / "xprof" / spec["name"] if spec["name"] in profiled_servers else None
                proc, ready_s, cmd = start_server(spec, host, port, log_path, timeout_s, profile_dir=prof_dir)
                current_server = spec["name"]
                server_notes.append({
                    "name": spec["name"],
                    "model": spec["model"],
                    "ready_s": ready_s,
                    "command": cmd,
                    "profiler_dir": str(prof_dir) if prof_dir else None,
                    "log_highlights": log_highlights(log_path),
                })

            ready_s = server_notes[-1]["ready_s"] if (server_notes and server_notes[-1]["name"] == spec["name"]) else None
            row, records = _run_cell(run, spec, base_url, ready_s)
            summary_rows.append(row)

            ttft = f"{row['ttft_p50_ms']:.0f}" if isinstance(row.get("ttft_p50_ms"), float) else "-"
            itl = f"{row['itl_p50_ms']:.1f}" if isinstance(row.get("itl_p50_ms"), float) else "-"
            rate = f"{row['output_tok_s']:.1f}" if isinstance(row.get("output_tok_s"), float) else "-"
            print(f"  ok={row['num_ok']} err={row['num_error']} ttft_p50={ttft} ms  itl_p50={itl} ms  tok/s={rate}", flush=True)

            with req_path.open("a", encoding="utf-8") as handle:
                for rec in records:
                    handle.write(json.dumps(rec) + "\n")

            if row["num_ok"] == 0:
                raise RuntimeError(f"{row['tag']} {row['workload']} c={row['concurrency']} had 0 successful requests.")
        completed = True
    finally:
        if do_launch:
            stop_server(proc)
        if summary_rows:
            _write_csv(out / "summary.csv", summary_rows)
            (out / "servers.json").write_text(json.dumps(server_notes, indent=2), encoding="utf-8")
            print(f"Saved {out / 'summary.csv'}", flush=True)
            try:
                for p in write_plots(out):
                    print(f"Saved {p}", flush=True)
            except Exception as exc:
                print(f"Plots skipped: {exc}", flush=True)

    if completed:
        by_workload: dict[str, list[dict[str, Any]]] = {}
        for row in summary_rows:
            if row["tag"] == "sweep":
                by_workload.setdefault(row["workload"], []).append(row)
        for workload, group in by_workload.items():
            sat = saturation_concurrency(group)
            msg = f"gained <10% at c={sat}" if sat else "still climbing at max concurrency"
            print(f"Saturation ({workload}): {msg}", flush=True)
        xprof_dir = out / "xprof"
        if xprof_dir.exists():
            traces = list(xprof_dir.rglob("*.xplane.pb"))
            if traces:
                print(f"XProf traces ({len(traces)} files) saved under {xprof_dir}", flush=True)
    return out


def _run_cell(
    run: dict[str, Any],
    spec: dict[str, Any],
    base_url: str,
    ready_s: float | None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    workload, c, n = run["workload"], int(run["concurrency"]), int(run["num_requests"])
    max_tokens = run.get("max_tokens")

    if run["warmup_requests"]:
        # Warm up at the target concurrency with short decodes so XLA compiles the batch shape first.
        warm_n = max(run["warmup_requests"], c) if run["arrival"] == "closed" else run["warmup_requests"]
        warm_prompts, _ = build_prompts(workload, warm_n, max_tokens)
        print(f"Warmup {warm_n} {workload} (c={min(c, warm_n)}) on {spec['name']}", flush=True)
        run_load(base_url, spec["model"], warm_prompts, min(16, max_tokens or 16), min(c, warm_n), "closed")

    prompts, budget = build_prompts(workload, n, max_tokens)
    flag = " [xprof]" if run["profile"] else ""
    print(f"Run {run['tag']} {workload} c={c} n={n} arrival={run['arrival']} server={spec['name']}{flag}", flush=True)

    profiling = start_profile(base_url, f"{spec['name']}_{workload}_c{c}") if run["profile"] else False
    try:
        with MemoryWatch(base_url) as watch:
            records = run_load(base_url, spec["model"], prompts, budget, c, run["arrival"])
            mem = watch.as_dict()
    finally:
        if profiling:
            stop_profile(base_url)

    for i, rec in enumerate(records):
        rec.update({
            "request_id": str(i),
            "tag": run["tag"],
            "server": spec["name"],
            "model": spec["model"],
            "workload": workload,
            "concurrency": c,
            "text": (rec.get("text") or "")[:240],
        })

    row = {
        "tag": run["tag"],
        "server": spec["name"],
        "model": spec["model"],
        "dtype": spec.get("dtype") or "auto",
        "quantization": spec.get("quantization") or "none",
        "kv_cache_dtype": spec.get("kv_cache_dtype") or "auto",
        "workload": workload,
        "concurrency": c,
        "arrival": run["arrival"],
        "prefix_caching": int(bool(spec.get("prefix_caching", True))),
        "chunked_prefill": int(bool(spec.get("chunked_prefill", True))),
        "server_ready_s": ready_s,
    }
    row.update(summarize(records))
    row.update(mem)
    return row, records


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fmt = lambda v: f"{v:.4f}" if isinstance(v, float) else ("" if v is None else v)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=SUMMARY_FIELDS, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: fmt(row.get(k)) for k in SUMMARY_FIELDS})


def main() -> None:
    os.environ.setdefault("MPLBACKEND", "Agg")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", help="Path to a TPU matrix JSON file.")
    parser.add_argument("--output", help="Output directory for CSV, JSONL, plots, and XProf traces.")
    parser.add_argument("--no-launch", action="store_true", help="Benchmark an already running vLLM server.")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--model", default="google/gemma-4-E2B-it")
    parser.add_argument("--workloads", default="short_short,long_short,rag")
    parser.add_argument("--concurrency", default="1,4,8")
    parser.add_argument("--num-requests", type=int, default=12)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--arrival", choices=("closed", "burst"), default="closed")
    parser.add_argument("--max-tokens", type=int)
    parser.add_argument("--tag", default="sweep")
    parser.add_argument("--profile", action="store_true", help="Call /start_profile and /stop_profile.")
    args = parser.parse_args()

    if args.config:
        out = args.output or str(Path("results") / Path(args.config).stem)
        run_matrix(args.config, out, launch=not args.no_launch)
        return

    concurrencies = [int(x) for x in args.concurrency.split(",") if x.strip()]
    runs = [
        {
            "server": "external",
            "tag": args.tag,
            "workload": w.strip(),
            "concurrency": concurrencies,
            "num_requests": args.num_requests,
            "warmup_requests": args.warmup,
            "arrival": args.arrival,
            "profile": args.profile,
            **({"max_tokens": args.max_tokens} if args.max_tokens else {}),
        }
        for w in args.workloads.split(",") if w.strip()
    ]
    cfg = {
        "launch": False,
        "base_url": args.base_url,
        "servers": [{"name": "external", "model": args.model, "dtype": "bfloat16", "max_model_len": 2048, "max_num_seqs": max(concurrencies or [1])}],
        "runs": runs,
    }
    run_matrix(cfg, args.output or "results/manual", launch=False)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Plot benchmark results from a run directory (`summary.csv` + `requests.jsonl`).

Usage:
    python plot.py results/tpu_v5e_smoke
"""

from __future__ import annotations

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

WORKLOAD_COLORS = {"short_short": "#1A73E8", "long_short": "#B06000", "rag": "#188038"}
WORKLOAD_LABELS = {"short_short": "Short / short", "long_short": "Long context", "rag": "RAG prefix"}
_STR_COLS = {"server", "model", "workload", "tag", "arrival", "dtype", "quantization", "kv_cache_dtype"}
_INT_COLS = {"prefix_caching", "chunked_prefill", "concurrency", "num_ok", "num_error", "output_tokens", "prompt_tokens"}


def load_summary(path: Path) -> list[dict[str, Any]]:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        for k, v in list(row.items()):
            if v == "" or v is None:
                row[k] = None
            elif k not in _STR_COLS:
                try:
                    num = float(v)
                    row[k] = int(num) if k in _INT_COLS else num
                except ValueError:
                    pass
    return rows


def load_requests(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _style(ax, ylabel: str, title: str) -> None:
    ax.set_title(title, fontsize=13, pad=10)
    ax.set_ylabel(ylabel, fontsize=11)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def _label_bars(ax, rects, values: list[float]) -> None:
    top = max(values) if values else 1
    ax.set_ylim(0, top * 1.28)
    for rect, val in zip(rects, values):
        ax.text(
            rect.get_x() + rect.get_width() / 2,
            rect.get_height() + top * 0.03,
            f"{val:.1f}",
            ha="center", va="bottom", fontsize=9, fontweight="bold",
        )


def write_plots(output_dir: str | Path) -> list[Path]:
    out = Path(output_dir)
    summary_path = out / "summary.csv"
    if not summary_path.exists():
        return []

    import matplotlib.pyplot as plt

    rows = load_summary(summary_path)
    requests = load_requests(out / "requests.jsonl")
    plot_dir = out / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)

    charts = (
        ("throughput_vs_concurrency.png", _plot_throughput(plt, rows)),
        ("ttft_vs_concurrency.png", _plot_latency(plt, rows, "ttft_p50_ms", "ttft_p99_ms", "TTFT")),
        ("itl_vs_concurrency.png", _plot_latency(plt, rows, "itl_p50_ms", "itl_p99_ms", "ITL")),
        ("prefix_caching.png", _plot_prefix(plt, rows)),
        ("chunked_prefill.png", _plot_chunked(plt, rows)),
        ("precision_bf16_vs_fp8.png", _plot_precision(plt, rows)),
        ("cold_start_ttft.png", _plot_cold(plt, requests)),
        ("tpu_memory.png", _plot_memory(plt, rows)),
    )

    written = []
    for name, fig in charts:
        if fig is None:
            continue
        path = plot_dir / name
        fig.savefig(path, dpi=140, bbox_inches="tight")
        plt.close(fig)
        written.append(path)
    return written


def _sweep_rows(rows: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        if r.get("tag") == "sweep" and (r.get("num_ok") or 0) > 0:
            grouped[r["workload"]].append(r)
    for group in grouped.values():
        group.sort(key=lambda r: r["concurrency"])
    return grouped


def _plot_throughput(plt, rows):
    grouped = _sweep_rows(rows)
    if not grouped:
        return None
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    for w, group in grouped.items():
        ax.plot(
            [r["concurrency"] for r in group],
            [r["output_tok_s"] or 0 for r in group],
            marker="o", linewidth=2,
            color=WORKLOAD_COLORS.get(w, "#5F6368"),
            label=WORKLOAD_LABELS.get(w, w),
        )
    ax.set_xlabel("Concurrent streams")
    _style(ax, "Output tokens / s", "Throughput scaling")
    ax.legend(frameon=False)
    fig.tight_layout()
    return fig


def _plot_latency(plt, rows, p50_key: str, p99_key: str, title: str):
    grouped = _sweep_rows(rows)
    if not grouped:
        return None
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), sharex=True)
    for ax, key, label in ((axes[0], p50_key, "p50"), (axes[1], p99_key, "p99")):
        for w, group in grouped.items():
            ax.plot(
                [r["concurrency"] for r in group],
                [r[key] or 0 for r in group],
                marker="o", linewidth=2,
                color=WORKLOAD_COLORS.get(w, "#5F6368"),
                label=WORKLOAD_LABELS.get(w, w),
            )
        ax.set_xlabel("Concurrent streams")
        _style(ax, "ms", f"{title} {label}")
        ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    return fig


def _plot_prefix(plt, rows):
    sel = [r for r in rows if r.get("tag") == "apc" and r.get("ttft_p50_ms") is not None]
    if len({r.get("prefix_caching") for r in sel}) < 2:
        return None
    concs = sorted({int(r["concurrency"]) for r in sel})
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    w = 0.36
    for offset, flag, color, label in ((-w / 2, 1, "#1A73E8", "Prefix caching on"), (w / 2, 0, "#5F6368", "Prefix caching off")):
        vals = [next((r["ttft_p50_ms"] for r in sel if r["concurrency"] == c and r["prefix_caching"] == flag), 0) for c in concs]
        ax.bar([i + offset for i in range(len(concs))], vals, width=w, color=color, label=label)
    ax.set_xticks(range(len(concs)))
    ax.set_xticklabels([str(c) for c in concs])
    ax.set_xlabel("Concurrent streams")
    _style(ax, "TTFT p50 (ms)", "RAG prefix caching: on vs off")
    ax.legend(frameon=False)
    fig.tight_layout()
    return fig


def _plot_chunked(plt, rows):
    sel = [r for r in rows if r.get("tag") == "chunked" and r.get("ttft_p50_ms") is not None]
    if len({r.get("chunked_prefill") for r in sel}) < 2:
        return None
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.2))
    labels, ttft, rate, colors = [], [], [], []
    for flag, label, color in ((1, "Chunked prefill", "#1A73E8"), (0, "Whole prefill", "#B06000")):
        row = next((r for r in sel if r["chunked_prefill"] == flag), None)
        if row:
            labels.append(label)
            ttft.append(row["ttft_p50_ms"])
            rate.append(row["output_tok_s"] or 0)
            colors.append(color)
    _label_bars(axes[0], axes[0].bar(labels, ttft, color=colors, width=0.58), ttft)
    _style(axes[0], "TTFT p50 (ms)", "Burst of long prompts")
    _label_bars(axes[1], axes[1].bar(labels, rate, color=colors, width=0.58), rate)
    _style(axes[1], "Output tokens / s", "Same burst, throughput")
    fig.tight_layout()
    return fig


def _plot_precision(plt, rows):
    sel = [r for r in rows if r.get("tag") == "precision" and r.get("output_tok_s") is not None]
    servers = list(dict.fromkeys(str(r["server"]) for r in sel))
    if len(servers) < 2:
        return None
    keys = sorted({(str(r["workload"]), int(r["concurrency"])) for r in sel})
    palette = ["#1A73E8", "#188038", "#B06000", "#5F6368"]
    w = 0.72 / len(servers)

    panels = [
        ("output_tok_s", 1.0, "Output tokens / s", "BF16 vs FP8 throughput"),
        ("ttft_p50_ms", 1.0, "TTFT p50 (ms)", "BF16 vs FP8 TTFT"),
    ]
    if any(r.get("peak_kv_cache_pct") is not None for r in sel):
        panels.append(("peak_kv_cache_pct", 100.0, "Peak KV cache (%)", "BF16 vs FP8 KV occupancy"))

    fig, axes = plt.subplots(1, len(panels), figsize=(5.2 * len(panels), 4.4))
    for ax, (metric, scale, ylabel, title) in zip(axes, panels):
        for idx, srv in enumerate(servers):
            offset = (idx - (len(servers) - 1) / 2) * w
            vals = [
                next(((r.get(metric) or 0) * scale for r in sel if r["server"] == srv and r["workload"] == wl and r["concurrency"] == c), 0)
                for wl, c in keys
            ]
            ax.bar([i + offset for i in range(len(keys))], vals, width=w, color=palette[idx % len(palette)], label=srv)
        ax.set_xticks(range(len(keys)))
        ax.set_xticklabels([f"{wl}\nc={c}" for wl, c in keys], fontsize=9)
        _style(ax, ylabel, title)
        ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    return fig


def _plot_cold(plt, requests):
    cold = sorted(
        (r for r in requests if r.get("tag") == "cold" and not r.get("error") and r.get("token_times")),
        key=lambda r: int(r.get("request_id") or 0),
    )
    if len(cold) < 2:
        return None
    ttft = [(r["token_times"][0] - r["start_s"]) * 1000.0 for r in cold]
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    ax.bar([str(i) for i in range(len(ttft))], ttft, color=["#B06000"] + ["#1A73E8"] * (len(ttft) - 1), width=0.7)
    ax.set_xlabel("Request index after startup")
    _style(ax, "TTFT (ms)", "Cold-start request vs steady state")
    fig.tight_layout()
    return fig


def _plot_memory(plt, rows):
    """Plot peak KV-cache occupancy (%) per server, which reflects real memory savings (e.g. FP8 KV)."""
    use_kv = any(r.get("peak_kv_cache_pct") is not None for r in rows)
    key = "peak_kv_cache_pct" if use_kv else "peak_hbm_mb"
    peaks: dict[str, float] = {}
    for r in rows:
        if r.get(key) is not None:
            srv = str(r["server"])
            peaks[srv] = max(peaks.get(srv, 0.0), float(r[key]))
    if not peaks:
        return None
    labels = list(peaks)
    vals = [peaks[s] * 100.0 if use_kv else peaks[s] / 1024.0 for s in labels]
    colors = ["#188038" if "fp8" in s.lower() else "#1A73E8" for s in labels]
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    _label_bars(ax, ax.bar(labels, vals, color=colors, width=0.58), vals)
    _style(
        ax,
        "Peak KV cache (%)" if use_kv else "Peak TPU HBM (GiB)",
        "Peak KV-cache occupancy per server" if use_kv else "Peak TPU HBM per server",
    )
    ax.tick_params(axis="x", labelrotation=15)
    fig.tight_layout()
    return fig


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit("Usage: python plot.py <results_dir>")
    for path in write_plots(sys.argv[1]):
        print("Saved", path)

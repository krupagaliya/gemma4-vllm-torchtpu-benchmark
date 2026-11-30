# Gemma 4 + vLLM-TorchTPU Benchmark

Reproducible serving benchmark and plotting harness for [`google/gemma-4-E2B-it`](https://huggingface.co/google/gemma-4-E2B-it) on Google Cloud TPUs (**v5e-1** and **v6e-1**) using **`vllm-torchtpu`**.

## Project layout

```
benchmark.py                             # Workloads, streaming client, metrics, matrix runner, CLI
server.py                                # TPU detection, vllm serve lifecycle, XProf triggers, HBM/metrics watcher
plot.py                                  # Generates PNG plots from summary.csv and requests.jsonl
configs/
  tpu_v5e_smoke.json                     # Fast Colab v5e-1 smoke test (c=1,4,8 + APC + chunked prefill)
  tpu_v5e_full.json                      # Full v5e-1 matrix (c=1..64 + APC + chunked + FP8 KV + XProf)
  tpu_v6e.json                           # Full v6e-1 matrix (32 GB HBM, 8192 context)
docs/
  zero-to-serving.md                     # Setup, XProf profiling, and production flag guide
notebooks/
  gemma4_serving_benchmark_colab.ipynb   # Google Colab TPU v5e notebook
```

## Quickstart

### Google Colab (TPU v5e-1)

Open `notebooks/gemma4_serving_benchmark_colab.ipynb`, pick **Runtime → Change runtime type → v5e-1 TPU**, add your `HF_TOKEN` secret, and run top to bottom.

### Command line

```bash
# Smoke benchmark on TPU v5e-1
python benchmark.py --config configs/tpu_v5e_smoke.json

# Full suite (concurrency 1..64, APC, chunked prefill, BF16 vs FP8 KV, XProf traces)
python benchmark.py --config configs/tpu_v5e_full.json

# Regenerate plots from an existing results folder
python plot.py results/tpu_v5e_full
```

Against an already running `vllm serve` instance:

```bash
python benchmark.py \
  --no-launch \
  --base-url http://127.0.0.1:8000 \
  --workloads short_short,long_short,rag \
  --concurrency 1,4,8,16,32,64 \
  --num-requests 64 \
  --output results/manual
```

## What each run writes

- `summary.csv` — TTFT (p50/p90/p99), ITL (p50/p90/p99), TPOT, E2E, output tok/s, TPU HBM, KV-cache %, prefix-cache hits, and server ready time.
- `requests.jsonl` — per-request timestamps and token counts.
- `servers.json` & `server_*.log` — exact commands, compile/startup time, and KV-cache logs.
- `plots/*.png` — throughput scaling, TTFT, ITL, prefix caching, chunked prefill, BF16 vs FP8, cold start, and TPU memory charts.
- `xprof/` — XPlane (`*.xplane.pb`) traces for XProf when profiling runs are enabled.

See [`docs/zero-to-serving.md`](docs/zero-to-serving.md) for the Cloud TPU setup guide, XProf walkthrough, and recommended `vllm-torchtpu` production flags.

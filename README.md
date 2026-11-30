# Gemma 4 + vLLM-TorchTPU Benchmark

Reproducible serving benchmark, plotting harness, and zero-to-serving guide for [`google/gemma-4-E2B-it`](https://huggingface.co/google/gemma-4-E2B-it) on Google Cloud TPUs (**v5e-1** and **v6e-1**) using **`vllm-torchtpu`**.

---

## Benchmark Results (Google Colab TPU v5e-1)

All numbers below come from [`results/tpu_v5e_full/summary.csv`](results/tpu_v5e_full/summary.csv) and [`results/tpu_v5e_smoke/summary.csv`](results/tpu_v5e_smoke/summary.csv).

**Test setup:**
- **Hardware:** Single-chip Google Cloud **TPU v5e-1** (16 GB HBM) via Google Colab
- **Server:** `vllm-torchtpu`, `google/gemma-4-E2B-it`, `bfloat16`, `max_model_len=2048`, `max_num_seqs=64`, `max_num_batched_tokens=512`, `--async-scheduling`, `--limit-mm-per-prompt '{"image": 0, "audio": 0}'`, `compile_sizes=[16, 32, 64, 128, 256, 512]`
- **Client:** Streaming `/v1/chat/completions`, `temperature=0`, `ignore_eos=True`, thinking disabled
- **Workloads:**
  - `short_short`: ~21 prompt tokens → 64 output tokens
  - `long_short`: ~1,058 unique prompt tokens → 64 output tokens (unique prefix per request so prefix caching cannot skip prefill)
  - `rag`: ~307 shared-prefix prompt tokens → 96 output tokens

---

### 1. Concurrency Scaling (1 → 64 Streams)

| Workload | Concurrency | TTFT p50 (ms) | TTFT p99 (ms) | TPOT p50 (ms/tok) | Throughput (tok/s) | Peak KV (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `short_short` | 1 | 106.6 | 108.8 | 5.09 | 149.6 | 0.1% |
| `short_short` | 4 | 117.5 | 434.6 | 5.22 | 548.3 | 0.3% |
| `short_short` | 8 | 125.4 | 138.3 | 5.40 | 1,090.6 | 0.6% |
| `short_short` | 16 | 347.8 | 412.0 | 5.82 | 1,463.7 | 1.2% |
| `short_short` | 32 | 198.2 | 580.2 | 6.49 | 2,463.3 | 2.4% |
| `short_short` | 64 | 302.3 | 398.9 | 8.07 | **4,792.8** | 4.8% |
| `long_short` | 1 | 142.7 | 146.1 | 5.14 | 136.9 | 0.6% |
| `long_short` | 4 | 210.5 | 245.3 | 5.32 | 463.1 | 1.8% |
| `long_short` | 8 | 276.4 | 396.4 | 6.02 | 765.8 | 3.4% |
| `long_short` | 16 | 345.1 | 696.8 | 8.13 | 1,125.2 | 6.9% |
| `long_short` | 32 | 388.4 | 1,673.0 | 14.25 | 1,268.5 | 13.3% |
| `long_short` | 64 | 1,678.1 | 2,722.3 | 14.33 | **1,464.2** | 13.3% |
| `rag` | 1 | 107.9 | 111.3 | 5.60 | 149.9 | 0.3% |
| `rag` | 4 | 123.0 | 129.8 | 5.75 | 572.2 | 0.7% |
| `rag` | 8 | 132.9 | 141.6 | 5.93 | 1,097.0 | 1.3% |
| `rag` | 16 | 164.2 | 173.2 | 6.33 | 1,998.3 | 2.4% |
| `rag` | 32 | 216.5 | 225.2 | 7.13 | 3,411.5 | 2.5% |
| `rag` | 64 | 286.1 | 341.7 | 8.92 | **5,287.3** | 9.1% |

**Key takeaways:**
- **`long_short` hits prefill-compute saturation between `c=16` and `c=32`** (`1,125 → 1,268 → 1,464 tok/s`), with TTFT jumping to `1.68 s` p50 (`2.72 s` p99) at `c=64`.
- **`short_short` and `rag` scale cleanly all the way to `c=64`**, reaching **4,793 tok/s** and **5,287 tok/s** respectively while keeping TTFT p50 under `305 ms` and TPOT under `9 ms/tok`.

![Throughput vs Concurrency](results/tpu_v5e_full/plots/throughput_vs_concurrency.png)
![TTFT vs Concurrency](results/tpu_v5e_full/plots/ttft_vs_concurrency.png)

---

### 2. Automatic Prefix Caching (`rag`)

| Concurrency | Prefix Caching | TTFT p50 (ms) | TTFT p99 (ms) | Throughput (tok/s) | Peak KV (%) |
| ---: | --- | ---: | ---: | ---: | ---: |
| 1 | Off | 116.7 | 128.0 | 147.8 | 0.3% |
| 1 | On | **108.0** (-7%) | **109.6** (-14%) | 149.9 | 0.3% |
| 8 | Off | 172.7 | 199.6 | 1,028.0 | 1.8% |
| 8 | On | **150.6** (-13%) | **155.7** (-22%) | 1,024.3 | **1.2%** |
| 32 | Off | 358.6 | 550.9 | 2,537.6 | 9.3% |
| 32 | On | **218.7** (-39%) | **237.4** (-57%) | **3,381.0** (+33%) | **2.5%** (3.7× lower) |

At `c=32`, Automatic Prefix Caching cuts median TTFT by **39%**, p99 TTFT by **57%**, boosts throughput by **+33%**, and reduces peak KV-cache occupancy by **3.7×**.

![Prefix Caching Impact](results/tpu_v5e_full/plots/prefix_caching.png)

---

### 3. Chunked Prefill Under Burst Load (`long_short`, 16-request burst)

| Mode | TTFT p50 (ms) | TTFT p99 (ms) | E2E p50 (ms) | Throughput (tok/s) |
| --- | ---: | ---: | ---: | ---: |
| Whole prefill (`--disable-chunked-prefill`) | 1,318.6 | 1,373.4 | 1,694.0 | 585.9 |
| Chunked prefill (`max_num_batched_tokens=512`) | **567.0** (2.33× faster) | **715.0** (-48%) | **965.5** (-43%) | **951.3** (+62%) |

Splitting long prefills into 512-token chunks lets decode steps interleave during bursts, cutting burst TTFT by more than half while increasing throughput by **+62%**.

![Chunked Prefill Impact](results/tpu_v5e_full/plots/chunked_prefill.png)

---

### 4. BF16 vs. FP8 KV Cache (`--kv-cache-dtype fp8`)

| Workload | Concurrency | Server | TTFT p50 (ms) | Throughput (tok/s) | Peak KV (%) |
| --- | ---: | --- | ---: | ---: | ---: |
| `short_short` | 8 | `bf16_cached` | 133.5 | **1,078.0** | 0.6% |
| `short_short` | 8 | `fp8_kv_cached` | 132.2 | 936.6 | 0.6% |
| `short_short` | 32 | `bf16_cached` | **199.3** | **3,314.2** | 2.4% |
| `short_short` | 32 | `fp8_kv_cached` | 475.5 | 2,012.3 | 2.4% |
| `rag` | 8 | `bf16_cached` | **138.6** | **1,091.5** | 1.3% |
| `rag` | 8 | `fp8_kv_cached` | 189.4 | 1,000.4 | 1.4% |
| `rag` | 32 | `bf16_cached` | 225.2 | **3,382.9** | 2.5% |
| `rag` | 32 | `fp8_kv_cached` | **210.2** | 3,162.1 | 3.9% |

**Hardware insight:** TPU v5e does not have native FP8 MXU/attention hardware (unlike TPU v6e/v7x). Because Gemma 4 E2B at 2048 context uses under 14% of the KV pool in BF16, `--kv-cache-dtype fp8` adds quantize/dequantize overhead on v5e without relieving an active memory bottleneck. **Recommendation:** Keep **BF16 KV cache** on v5e unless serving longer contexts/larger models that hit KV limits; use FP8 on **v6e / v7x** where FP8 is natively accelerated.

![BF16 vs FP8 KV Cache](results/tpu_v5e_full/plots/precision_bf16_vs_fp8.png)

---

### 5. Cold Start, XLA Compilation Cache & XProf Profiling

- **Request 0 cold-start penalty:** `657.6 ms` TTFT on request 0 vs. **`107.0 ms`** steady-state p50 (**6.1× faster** after warmup).
- **XLA disk cache speedup (`VLLM_XLA_CACHE_PATH`):** First cold compile in `tpu_v5e_smoke` took **`462.1 s`**; subsequent warm-cache starts in `tpu_v5e_full` dropped to **`262.1 s`** (~1.8× faster, and down to `~112 s` on hot restarts with unchanged shapes).
- **XProf overhead isolation:** Capturing TPU hardware XPlane traces (`*.xplane.pb`) via `--profiler-config` on a dedicated `bf16_profile` server (`long_short c=4`) reduced throughput from `463.1` to `347.9 tok/s` (-25%), confirming why profiling should always run separately from timed benchmark sweeps.

![Cold Start TTFT](results/tpu_v5e_full/plots/cold_start_ttft.png)

---

## Project Layout

```
benchmark.py                             # Workloads, streaming client, metrics, matrix runner, CLI
server.py                                # TPU detection, vllm serve lifecycle, XProf triggers, HBM/metrics watcher
plot.py                                  # Generates PNG plots from summary.csv and requests.jsonl
configs/
  tpu_v5e_smoke.json                     # Fast Colab v5e-1 smoke test (c=1,4,8 + APC + chunked prefill)
  tpu_v5e_full.json                      # Full v5e-1 matrix (c=1..64 + APC + chunked + FP8 KV + XProf)
  tpu_v6e.json                           # Full v6e-1 matrix (32 GB HBM, 8192 context)
results/
  tpu_v5e_full/                          # Full v5e-1 summary.csv and plots/*.png
  tpu_v5e_smoke/                         # Smoke v5e-1 summary.csv and plots/*.png
docs/
  zero-to-serving.md                     # Setup, XProf profiling, and production flag guide
notebooks/
  gemma4_serving_benchmark_colab.ipynb   # Google Colab TPU v5e notebook
```

---

## Quickstart

### Google Colab (TPU v5e-1)

Open [`notebooks/gemma4_serving_benchmark_colab.ipynb`](notebooks/gemma4_serving_benchmark_colab.ipynb), select **Runtime → Change runtime type → v5e-1 TPU**, add your `HF_TOKEN` secret, and run top to bottom.

### Command Line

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

See [`docs/zero-to-serving.md`](docs/zero-to-serving.md) for the Cloud TPU setup guide, XProf walkthrough, and recommended `vllm-torchtpu` production flags.

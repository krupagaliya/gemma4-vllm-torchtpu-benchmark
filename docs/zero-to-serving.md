# Zero to Serving: Gemma 4 on Cloud TPU with vLLM-TorchTPU

Guide for running `google/gemma-4-E2B-it` with `vllm-torchtpu` on Google Colab **TPU v5e-1** (and Cloud TPU **v5e / v6e** VMs), benchmarking concurrency scaling, profiling XLA compilation bottlenecks with **XProf**, and tuning flags for production.

---

## 1. TPU sizing (v5e vs v6e)

| Chip | HBM / chip | `max_model_len` | `max_num_batched_tokens` | `compile_sizes` |
| --- | --- | --- | --- | --- |
| **TPU v5e-1** | 16 GB | `2048` | `512` | `[64, 128, 256, 512]` |
| **TPU v6e-1** | 32 GB | `8192` | `2048` | `[64, 128, 256, 512, 1024, 2048]` |

`vllm-torchtpu` treats TPU v7x as CI-validated, v6e as supported, and v5e as experimental. On v5e's 16 GB HBM, keeping context at `2048` and disabling unused multimodal inputs leaves enough KV-cache headroom to test high concurrency cleanly.

---

## 2. Environment setup

### Google Colab (TPU v5e-1)

1. Select **Runtime → Change runtime type → v5e-1 TPU**.
2. Install `vllm-torchtpu` into an isolated Python 3.12 virtualenv (no runtime restart needed):

```bash
apt-get install -y libibverbs1
pip install -q uv
uv venv /content/venv312 --python 3.12 --clear
uv pip install --python /content/venv312/bin/python \
  --index-strategy unsafe-best-match \
  --extra-index-url https://download.pytorch.org/whl/cpu \
  vllm-torchtpu
```

3. Verify TorchTPU loads and point the harness at the venv's `vllm` binary:

```bash
/content/venv312/bin/python -c "import vllm, torch_tpu; print(vllm.__version__)"
export VLLM_LAUNCHER=/content/venv312/bin/vllm
```

### Cloud TPU VM (persistent deployment)

```bash
gcloud compute tpus tpu-vm create gemma4-v5e \
  --zone=us-west1-c \
  --accelerator-type=v5litepod-1 \
  --version=v2-alpha-tpuv5-lite

gcloud compute tpus tpu-vm ssh gemma4-v5e --zone=us-west1-c
```

On the VM:

```bash
export HF_TOKEN="<your-hf-token>"
python3.12 -m venv ~/venv312 && source ~/venv312/bin/activate
pip install vllm-torchtpu matplotlib
```

---

## 3. Recommended `vllm serve` commands

Always persist compilation caches so server restarts skip full XLA recompilation:

```bash
export VLLM_XLA_CACHE_PATH=~/vllm_torchtpu_cache/xla
export VLLM_CACHE_ROOT=~/vllm_torchtpu_cache/vllm
export TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT=~/vllm_torchtpu_cache/tier3
export VLLM_XLA_CHECK_RECOMPILATION=1
```

### High-throughput serving (TPU v5e-1)

```bash
vllm serve google/gemma-4-E2B-it \
  --host 0.0.0.0 --port 8000 \
  --dtype bfloat16 \
  --kv-cache-dtype fp8 \
  --max-model-len 2048 \
  --gpu-memory-utilization 0.90 \
  --max-num-seqs 64 \
  --max-num-batched-tokens 512 \
  --enable-prefix-caching \
  --enable-chunked-prefill \
  --async-scheduling \
  --limit-mm-per-prompt '{"image": 0, "audio": 0}' \
  --compilation-config '{"compile_sizes": [64, 128, 256, 512]}'
```

### Low-latency single-stream serving (TPU v5e-1)

```bash
vllm serve google/gemma-4-E2B-it \
  --host 0.0.0.0 --port 8000 \
  --dtype bfloat16 \
  --max-model-len 2048 \
  --gpu-memory-utilization 0.90 \
  --max-num-seqs 8 \
  --max-num-batched-tokens 2048 \
  --disable-chunked-prefill \
  --enable-prefix-caching \
  --async-scheduling \
  --limit-mm-per-prompt '{"image": 0, "audio": 0}' \
  --compilation-config '{"compile_sizes": [1, 8, 64, 256, 1024, 2048]}'
```

---

## 4. Flag reference

- **`--enable-prefix-caching` / `--disable-prefix-caching`**: Reuses KV pages for shared system prompts or RAG documents. Cuts TTFT; check `prefix_cache_hits` on `/metrics`.
- **`--enable-chunked-prefill` / `--disable-chunked-prefill`**: Splits long prompts into `max_num_batched_tokens` slices so decode steps interleave during bursts. Disabling it requires `--max-num-batched-tokens >= max_model_len`.
- **`--kv-cache-dtype fp8`**: Halves KV-cache HBM usage on both v5e and v6e, increasing concurrency headroom.
- **`--quantization fp8`** (or an FP8 checkpoint): Accelerates compute natively on v6e/v7x MXUs; on v5e (BF16/INT8 MXU), FP8 primarily saves HBM capacity and bandwidth.
- **`--async-scheduling`**: Overlaps CPU scheduling with TPU execution to remove inter-step idle gaps.
- **`--limit-mm-per-prompt '{"image": 0, "audio": 0}'`**: Keeps text-only serving from reserving vision/audio buffers in HBM.

---

## 5. Benchmarking & XProf profiling

```bash
# Smoke run (v5e-1)
python benchmark.py --config configs/tpu_v5e_smoke.json

# Full matrix: concurrency 1..64, APC, chunked prefill, BF16 vs FP8 KV, and XProf capture
python benchmark.py --config configs/tpu_v5e_full.json
```

### How XProf capture works

Profiling adds host overhead, so `configs/tpu_v5e_full.json` runs it on a separate `bf16_profile` server (which reuses `VLLM_XLA_CACHE_PATH` for fast startup) using:

```bash
--profiler-config '{"profiler": "torch", "torch_profiler_dir": "./xprof", "ignore_frontend": true}'
```

During the profiled cell, `benchmark.py` calls `POST /start_profile` before sending requests and `POST /stop_profile` afterward. This writes TPU XPlane hardware traces (`*.xplane.pb`) and Chrome traces (`*.pt.trace.json.gz`).

Inspect the traces locally:

```bash
pip install xprof
xprof --logdir results/tpu_v5e_full/xprof
```

What to check in XProf:
1. **Unexpected XLA compiles mid-serving**: Long TPU timeline gaps mean a batch token size missed `compile_sizes`. Add that bucket size and verify `VLLM_XLA_CHECK_RECOMPILATION=1` stays silent.
2. **Host stalls between steps**: Check CPU scheduling/tokenization gaps and confirm `--async-scheduling` is enabled.
3. **Decode ITL spikes during long prompts**: Lower `--max-num-batched-tokens` so prefill chunks stay short enough for decode steps to interleave smoothly.

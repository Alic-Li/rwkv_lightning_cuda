# Benchmark

[中文](benchmark.zh-CN.md)

The HTTP comparison uses the [benchmark scripts](../test/benchmark/src) with the prompt `"User: Please describe the history and development of artificial intelligence in brief.\nAssistant:"`, 64 generated tokens per row and the best run at each batch size. See the [HTTP results](../test/benchmark/result) and the separate [long-generation MTP test](#mtp-decode).

| Column | Meaning |
| --- | --- |
| E2E latency | Wall time of a non-streaming CUDA batch or a group of concurrent irwkv requests |
| TTFT | Time to the first SSE chunk for a CUDA batch, or mean time across concurrent irwkv requests |
| Throughput | Generated tokens / E2E wall time |
| Decode | Decode-only speed reported by `/v1/server/status` |

## RTX PRO 6000 Blackwell vs irwkv

We reran CUDA on an NVIDIA RTX PRO 6000 Blackwell 96 GB using `benchmark_8060.py`. The [irwkv](https://github.com/rwkv-org/irwkv/commit/1f0bd68709f11219669550903a6bcb63dd6be256) baseline comes from the earlier `benchmark_8059.py` run. CUDA uses one batch request and irwkv uses concurrent requests. See CUDA [`results_8060.json`](../test/benchmark/result/results_8060.json) and irwkv [`results_8059.json`](../test/benchmark/result/results_8059.json).

- On 2026-12-15 we built [`90e85e1`](https://github.com/Alic-Li/rwkv_lightning_cuda/commit/90e85e159bc81f004d7d43418fe1f32cc03d5031) in Release mode with CUDA 13.5 for SM 120 and ran it with driver 620.73.04. RWKV-7 G1l 7.2B 20261031 used BF16 source weights, FP16 inference, FP16 WKV, GPU embeddings and no MTP. Another service held GPU memory. One-second samples showed no GPU compute activity from that service.
- Server options were `--chunk-load --chunk-size 2048 --decode-batch-size 256 --cmix-sparse no-fc --prefix-cache-capacity vram:0G,ram:0G`. After one warmup at batch 4, CUDA ran three non-streaming trials per batch up to 32 and two at larger sizes. Streaming used two trials per batch. Each mode reports its highest-throughput trial. TTFT comes from the selected streaming trial.
- Each batch group has a linear throughput axis in tokens per second (TPS) starting at zero. Compare bars against the scale above their group. Latency uses seconds for end-to-end time and milliseconds for TTFT.

![HTTP throughput and long-generation CUDA decode throughput](../assets/throughput.svg)
![End-to-end latency and time to first token](../assets/latency.svg)

| Batch / Concurrency | E2E latency (s) ↓ CUDA / irwkv | TTFT (ms) ↓ CUDA / irwkv | Throughput (tok/s) ↑ CUDA / irwkv | Throughput gain ↑ |
| ---: | ---: | ---: | ---: | ---: |
| 1 | **0.466** / 0.672 | **13.4** / 16.2 | **137.5** / 95.2 | **+44.4%** |
| 8 | **0.545** / 0.698 | **20.9** / 35.7 | **939.7** / 733.5 | **+28.1%** |
| 16 | **0.683** / 0.737 | **21.2** / 44.4 | **1,499.0** / 1,389.6 | **+7.9%** |
| 32 | **0.718** / 0.756 | **34.1** / 62.1 | **2,851.2** / 2,707.4 | **+5.3%** |
| 64 | **0.795** / 0.869 | **55.0** / 99.6 | **5,150.5** / 4,714.6 | **+9.2%** |
| 128 | **0.978** / 1.111 | **109.3** / 173.1 | **8,380.2** / 7,375.4 | **+13.6%** |
| 256 | **1.426** / 1.936 | **208.7** / 294.8 | **11,492.1** / 8,461.7 | **+35.8%** |

At batch 256 the selected non-streaming CUDA request reached **11,492.1 tok/s** end to end. The server reported **13,376.1 tok/s** for decode alone.

<a id="mtp-decode"></a>

## CUDA decode with MTP on long generations

[FP16 per-request data](../test/benchmark/result/mtp_cuda.jsonl) · [W8A16 per-request data](../test/benchmark/result/mtp_cuda_w8a16.jsonl) · [README table](../README.md#mtp-benchmark) · [Runner and prompts](../test/benchmark/src/benchmark_mtp.py)

Measured on 2026-12-25 on an idle NVIDIA RTX PRO 6000 Blackwell 96 GB (`nvidia-smi pmon` confirmed `infernix-serve` SM/MEM=0%). Both modes used G1n 7.2B 20261212 with FP16 WKV, GPU embeddings, `--cmix-sparse no-fc` and no prefix cache.

- Two local processes served plain and speculative decode. The runner submitted non-streaming batch requests serially. The MTP server used `RWKV7-G1n-7.2B-MTP-Agent/mtp.safetensors` with the default adaptive W8/sparse MTP settings (`--mtp-k 6 --mtp-min-confidence 0.4 --mtp-copy-match 4`, multi-batch clamped to `min(k, 3)`) plus `--mtp-max-batch-size 128 --mtp-stats`. All reported batches fit within the default MTP limit of 32.
- Each mode warmed up for 48 tokens per row at each batch size. Two measured rounds generated 1,024 tokens per row with `top_k=1`, no stop tokens and zero repetition penalties. Each pair used the same prompts, cycling through eight English and Chinese writing, coding and technical tasks. Round two advanced the prompt offset by one and reversed the mode order. Small batches covered a subset of the prompts.
- For each mode, divide total generated tokens by total `[decode-request]` seconds across both rounds. Timing includes scheduling, shrinking batches and state export. It excludes prefill, HTTP transfer and warmup. Speedup is MTP throughput divided by plain throughput. The fast paths can generate different text. Prompt mix and draft acceptance affect the result.
- Each row records initial batch size (`batch`), prompt index (`offset`), MTP switch (`mtp`, 0 or 1), total generated `tokens`, decode `seconds`, HTTP wall time in seconds (`wall`) and draft tokens accepted across all segments (`accepted`).
- `full_tokens` and `full_seconds` sum steady-state `[decode-window]` records at the initial batch size. Use them to calculate full-batch throughput separately. The README and main chart use the entire decode request. On FP16 at batch 32, for example, MTP reached **4,456.9 tok/s** in full-batch windows and averaged **3,948.3 tok/s** over the entire decode.

### G1n 7.2B W8A16 + Agent-MTP (Batch 1–32)

Paired idle-GPU W8A16 comparison using the same script ([raw data](../test/benchmark/result/mtp_cuda_w8a16.jsonl)):

| Initial batch | Plain (tok/s) | MTP (tok/s) | Speedup | Change | MTP full-batch (tok/s) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 235.3 | **424.1** | 1.802× | +80.22% | 425.5 |
| 2 | 441.5 | **749.9** | 1.698× | +69.84% | 788.3 |
| 4 | 834.2 | **1,332.2** | 1.597× | +59.71% | 1,472.2 |
| 8 | 1,552.4 | **2,157.4** | 1.390× | +38.97% | 2,471.8 |
| 16 | 2,920.0 | **3,466.7** | 1.187× | +18.72% | 3,979.3 |
| 24 | **4,111.4** | 3,876.0 | 0.943× | -5.73% | 4,275.6 |
| 32 | **5,226.2** | 4,544.4 | 0.870× | -13.05% | 5,078.5 |

At `batch ≤ 16`, W8A16 + Agent-MTP delivers the highest absolute throughput (**424.1 tok/s** at batch 1, **3,466.7 tok/s** at batch 16). At `batch ≥ 24`, fixed `K=3` multi-batch verification runs `4×B` rows (96 / 128 rows, past `sparse_max_rows=32`), so plain W8A16 is faster (**5,226.2 tok/s** at batch 32).

Run from the repository root with a fresh output directory and enough VRAM for both servers. The default sweep covers batches 1, 2, 4, 8, 16, 24 and 32 (omitting `--mtp-k` uses the engine's adaptive defaults).

```bash
python3 test/benchmark/src/benchmark_mtp.py \
  --server build/rwkv_lighting_cuda --vocab assets/rwkv_vocab_v20230424.txt \
  --model /path/to/rwkv7-g1n-7.2b-20261212-ctx65536.pth \
  --mtp /path/to/RWKV7-G1n-7.2B-MTP-Agent/mtp.safetensors --out /tmp/rwkv-mtp-run
```

<a id="mtp-g1n"></a>

## Single-stream MTP on quantized G1n 7.2B models (CUDA)

Measured on 2026-12-16 with an RTX PRO 6000 Blackwell and CUDA 13.5. All three archives and the draft weights came from G1n 7.2B 20261212. Rates are in tok/s. Each row highlights its fastest setting and compares it with MTP disabled on the same archive.

| Head | MTP off | K=1 | K=2 | K=3 | Best speedup |
| --- | ---: | ---: | ---: | ---: | ---: |
| SB6 W4 | 255.0 | **320.2** | 296.2 | 286.9 | 1.256× |
| SB6 W6 | 195.1 | 250.7 | **266.4** | 243.7 | 1.365× |
| W8A16 | 182.4 | 254.8 | **276.8** | 268.6 | 1.518× |

Each configuration started in a fresh process and warmed up for 128 tokens. Three sequential prompts on science in Chinese, an English field guide and Python programming generated 1024 tokens each. Throughput divides 3072 by the sum of the three `[decode-request]` times, excluding warmup and prefill. Settings were batch 1, chunk 128, GPU embeddings, FP16 WKV, `--cmix-sparse off`, prefix caching disabled, `top_k=1`, `alpha_presence=alpha_frequency=0.2` and an empty stop list. W8 reused the tuning cache.

On these prompts W4 peaked at K=1 and W6 and W8 at K=2. Hardware, batch size and prompts affect acceptance and throughput. Follow the [run guide](run.md#mtp) to vary the archive and K. For ROCm, start with the [quantized MTP tests](../hip/doc/quantization/w8a16.md#mtp-quant).

<a id="mtp-adaptive"></a>

## Adaptive speculation and W8/sparse drafter (CUDA & ROCm/HIP)

Measured on 2026-12-25 with confidence early-stopping (`--mtp-min-confidence 0.4`), 4-gram copying (`--mtp-copy-match 4`), cross-request single-row `Lease` reuse, draft and variable-width verification CUDA/HIP Graphs, W8A16 drafter weights (`RWKV_MTP_W8`, default on) and sparse FFN down-projection (`RWKV_MTP_SPARSE`, default on).

![Adaptive and W8/sparse MTP speedup on CUDA and ROCm/HIP](../assets/mtp_speedup.svg)

### CUDA: NVIDIA RTX PRO 6000 Blackwell (`speed160.jsonl`, G1n 7.2B W8A16 + Agent-MTP)

Single-stream greedy decode (`RWKV_GPU_EMBEDDING=1`, `--cmix-sparse no-fc`, FP16 WKV, prefill excluded) using `RWKV-Agent-Lab/rwkv7-g1n-mtp-speed-eval` (`speed160.jsonl`: 120 coding-agent prompts + 40 Chinese multi-turn chats) and `RWKV7-G1n-7.2B-MTP-Agent/mtp.safetensors`:

| Subset | Arm | tok/s | vs `off` | vs K=3 | tokens/pass | same text |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `agent` (120) | `off` | 235.3 | 1.00× | — | 1.00 | 120/120 |
| `agent` (120) | `ours` (K=3 FP16) | 432.5 | 1.84× | 1.00× | 2.62 | 106/120 |
| `agent` (120) | `ours_adaptive` (patch only) | 482.4 | 2.05× | +11.5% | 3.16 | 101/120 |
| `agent` (120) | `ours_k3_opt` (K=3 + W8 + sparse + Graph) | 476.4 | 2.02× | +10.2% | 2.62 | 101/120 |
| `agent` (120) | **`ours_opt` (adaptive + W8 + sparse + Graph)** | **569.1** | **2.42×** | **+31.6%** | **3.16** | **102/120** |
| `zh` (40) | `off` | 235.9 | 1.00× | — | 1.00 | 40/40 |
| `zh` (40) | `ours` (K=3 FP16) | 420.2 | 1.78× | 1.00× | 2.54 | 13/40 |
| `zh` (40) | `ours_adaptive` (patch only) | 427.5 | 1.81× | +1.7% | 2.59 | 14/40 |
| `zh` (40) | **`ours_opt` (adaptive + W8 + sparse + Graph)** | **476.3** | **2.02×** | **+13.4%** | **2.56** | **19/40** |

> Note: the last 6 `zh` rows of `ours_k3_opt` hit brief GPU throttling (150/160 cumulative was 470.7 tok/s) and are omitted from `zh` comparison. On `public.jsonl`, the baseline `ours` arm also measured Spec-Bench **1.50×** (471 clean prompts; 1.54× raw) and SPEED-Bench **1.59×** (240 clean prompts; 1.63× raw). Greedy exact-match differences come from `T=1` GEMV vs `T>1` MMA FP16 rounding and sparse FFN `atomicAdd` order, matching the upstream RTX 4090 reference (`110/120`, `14/40`).

**`[mtp-trace]` draft latency (RTX PRO 6000, total draft `17,155.5 ms (16.6%) -> 8,239.0 ms (8.8%)`, 2.08× faster)**:

| Depth | `ours_adaptive` (FP16 dense) | `ours_opt` (W8 + sparse) | `ours_opt_dense20` (W8 dense) |
| --- | ---: | ---: | ---: |
| `d=1` | 0.518 ms | **0.265 ms** | 0.307 ms |
| `d=2` | 0.951 ms | **0.448 ms** | 0.498 ms |
| `d=3` | 1.340 ms | **0.634 ms** | 0.714 ms |
| `d=4` | 1.838 ms | **0.872 ms** | 1.426 ms |
| `d=5` | 2.197 ms | **1.017 ms** | 1.139 ms |
| `d=6` | 2.554 ms | **1.212 ms** | 1.328 ms |

Verification scaled smoothly on RTX PRO 6000 (`v1=4.12 / v2=4.49 / v3=4.65 / v4=4.76 / v5=4.91 / v6=5.03 / v7=5.17 / v9=5.30 ms`) with no 5-row step.

### ROCm/HIP: AMD Instinct MI250X `gfx90a` (first 40 `agent` prompts, G1l 7.2B FP16 + OpenMOSE MTP)

ROCm/HIP 7.16, `HIP_VISIBLE_DEVICES=0`, `RWKV_HIP_GPU_EMB=1`, `RWKV_HIP_GRAPH_LOG=1`:

| Arm | tok/s | vs `off` | tokens/pass | Draft share | `d=1` / `d=2` / `d=3` | same text |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `off` | 96.8 | 1.00× | 1.00 | — | — | 40/40 |
| `k3_opt` (K=3 + sparse + Graph) | 136.2 | 1.41× | 1.91 | 13.2% | — / — / 1.846 ms | 36/40 |
| `adaptive_opt` (FP16 draft, K=6) | 177.6 | 1.83× | 2.71 | 7.8% (`3,382.5 ms`) | 0.904 / 1.424 / 1.947 ms | 34/40 |
| **`adaptive_w8` (W8 draft + sparse)\*** | **188.2** | **1.94×** | **2.63** | **4.3% (`1,577.6 ms`)** | **0.462 / 0.824 / 1.171 ms** | **34/40** |

> \*`adaptive_w8` used `bench.py`'s default `--k 3` (with `min_confidence=0.4`, `copy_match=4`), avoiding the MI250X `verify_rows=5..7` step (`v4=11.97 ms -> v5=15.97 ms`). All `verify_rows=1..9` graphs captured cleanly with `disabled=0`. W8 drafting cut draft latency by **2.14×**.

### Regression tests (default `K=6 min_confidence=0.4 copy_match=4 w8=on sparse=on`)

| Backend & base model | `rwkv_mtp_attention_test` | `rwkv_mtp_test` | `rwkv_mtp_batch_test` |
| --- | --- | --- | --- |
| CUDA · G1n W8A16 | `4.53e-4` PASS | `55 accepted, 2.36e-3` PASS | `172 accepted, 1.79e-3` PASS |
| CUDA · G1n FP16 | `4.53e-4` PASS | `61 accepted, 1.96e-3` PASS | `160 accepted, 2.21e-3` PASS |
| ROCm/HIP · G1l FP16 | `4.53e-4` PASS | `31 accepted, 3.58e-3` PASS | `119 accepted, 4.58e-3` PASS |

## RTX 4060 Ti 16 GB (mainstream card reference)

A consumer-card reference point with the same model and scripts.

- **Hardware**: NVIDIA GeForce RTX 4060 Ti 16 GB (128-bit, 288 GB/s), default
  165 W power limit, driver 615.78.08. SM ran at ~2.8 GHz, memory at 8751 MHz.
- **⚠️ Unlocked compute**: this card runs the
  [gpu-unlock-ada](https://github.com/JustAResearcher/gpu-unlock-ada) kernel
  module (`gpu_unlock` loaded). A stock 4060 Ti may be slower; do not compare
  these numbers with stock cards without saying so.
- **Software**: release `v1.8.12` (`linux-x64-cuda13.2`), server started with
  `--decode-batch-size 256`, other flags default.
- **Model**: RWKV-7 7.2B (`rwkv7-g1l-7.2b-20261031`)

### BF16 (same config as the PRO 6000 run)

BF16 weights use 14.2 GB, so only ~1.5 GB is left for prefill buffers and one
batch request is capped at **bsz 16**.

| Batch | E2E latency (s) | Throughput (tok/s) | Decode (tok/s) | vs PRO 6000 |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 2.440 | 26.2 | 26.3 | 18.9% |
| 8 | 2.806 | 182.5 | 183.7 | 19.1% |
| 16 | 3.637 | 281.5 | 284.3 | 18.8% |

TTFT was not measured: on v1.8.12 a bsz 17–22 request hung forever (see the
prefill admission fix in the same change), which stopped the script before
its streaming step.

### W8A16 (recommended on 16 GB)

These are historical RTX 4060 Ti measurements. The current three-format comparison is maintained in the [unified quantization report](../quant/VALIDATION.md).

`rwkv_quantize --format w8a16` shrinks the weights to 7.7 GB (7.8 GB resident),
which lifts one batch request to **bsz 138** and nearly doubles single-row
decode, since decode is bandwidth bound on this card.

| Batch | E2E latency (s) | TTFT (ms) | Throughput (tok/s) | Decode (tok/s) | vs PRO 6000 BF16 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1.330 | 4.3 | 48.1 | 48.3 | 34.7% |
| 8 | 1.597 | 17.6 | 320.6 | 324.6 | 33.6% |
| 16 | 1.858 | 32.8 | 551.2 | 561.9 | 36.9% |
| 32 | 2.267 | 62.6 | 903.5 | 929.6 | 32.3% |
| 64 | 2.734 | 121.3 | 1,498.1 | 1,564.9 | 29.6% |
| 128 | 4.038 | 240.3 | 2,028.6 | 2,147.7 | 25.6% |

bsz 256 exceeds the per-request limit and is rejected.

Concurrent single-row requests (`benchmark_8060_concurrent.py`):

| Concurrency | `/v1/batch/completions` (tok/s) | P50 / P90 latency (s) | `/v1/chat/completions` (tok/s) | P90 latency (s) |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 47.7 | 1.34 / 1.34 | 47.1 | 1.36 |
| 8 | 306.5 | 1.67 / 1.67 | 295.6 | 1.73 |
| 16 | 529.5 | 1.93 / 1.93 | 504.8 | 2.03 |
| 32 | 871.7 | 2.33 / 2.35 | 808.1 | 2.53 |
| 64 | 1,459.4 | 2.77 / 2.79 | 1,283.2 | 3.19 |
| 128 | 1,414.5 | 3.94 / 4.07 | 1,213.5 | 6.71 |
| 256 | 1,605.2 | 7.66 / 10.17 | 1,396.4 | 11.66 |

All 256 concurrent requests succeed, but throughput stops scaling past 64:
prefill admission only reserves VRAM for ~95 rows at a time, so the rest
queue. On this card VRAM, not compute, is the limit.

Raw data: [`test/benchmark/result/rtx4060ti`](../test/benchmark/result/rtx4060ti).

## RTX 5070 Ti Laptop 12 GB (mobile Blackwell reference)

Reference results on a 12 GB mobile Blackwell GPU with `v1.8.17` (after merging the CUDA inference optimizations), using the same model and scripts.

- **Hardware**: NVIDIA GeForce RTX 5070 Ti Laptop GPU 12 GB (192-bit GDDR7, 672 GB/s),
  140 W power limit, Windows 11, driver 581.80. SM ran at ~2.86 GHz, memory at 9001 MHz (~124–138 W under load).
- **Software**: `v1.8.17` (`windows-x64-cuda13.0`, `sm_120`), `RWKV_CUDA_GRAPH=1`, server started with
  `--decode-batch-size 256`, other flags default (default prefix cache `vram:0G,ram:2G`).
- **Model**: RWKV-7 7.2B (`rwkv7-g1l-7.2b-20261031`)

### W8A16 (recommended on 12 GB)

BF16 weights take 13.4 GB and do not fit in 12 GB VRAM. `rwkv_quantize --format w8a16` shrinks weights to
7.16 GB (~9.5 GB total GPU memory used with desktop), capping a single batch request at **bsz 63**.

| Batch | E2E latency (s) | TTFT (ms) | Throughput (tok/s) | Decode (tok/s) | vs PRO 6000 BF16 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.655 | 5.1 | 97.7 | 98.5 | 70.4% |
| 8 | 0.997 | 21.9 | 513.8 | 532.1 | 53.9% |
| 16 | 1.188 | 35.4 | 862.0 | 888.2 | 57.7% |
| 32 | 1.550 | 70.4 | 1,321.5 | 1,380.4 | 47.3% |
| 48 | 1.856 | 116.1 | 1,655.5 | 1,741.6 | — |

bsz 64 exceeds the per-request admission limit (`Max bsz=63`) and is rejected.

Concurrent single-row requests (`benchmark_8060_concurrent.py`):

| Concurrency | `/v1/batch/completions` (tok/s) | P50 / P90 latency (s) | `/v1/chat/completions` (tok/s) | P90 latency (s) |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 90.1 | 0.71 / 0.71 | 96.4 | 0.66 |
| 8 | 552.8 | 0.92 / 0.92 | 479.4 | 1.07 |
| 16 | 905.3 | 1.13 / 1.13 | 751.8 | 1.36 |
| 32 | 1,303.0 | 1.54 / 1.57 | 1,034.4 | 1.98 |
| 64 | 1,245.6 | 1.95 / 3.27 | 1,089.2 | 3.75 |
| 128 | 1,233.4 | 3.85 / 5.63 | 1,081.7 | 7.53 |
| 256 | 1,353.7 | 7.08 / 10.64 | 846.3 | 18.31 |

All 256 concurrent requests succeed, but throughput plateaus past 32: on 12 GB VRAM, prefill admission reserves memory for ~48–63 rows at once while remaining requests queue. As on the 4060 Ti, high-concurrency scaling is VRAM-bound rather than compute-bound, while single-row speed reaches **2.03×** and bsz 32 throughput reaches **1.46×** the unlocked RTX 4060 Ti.

Raw data: [`test/benchmark/result/rtx5070ti_laptop`](../test/benchmark/result/rtx5070ti_laptop).

## Continuous batching server throughput

Measured on 2026-10-16 using an RTX PRO 6000 Blackwell, `rwkv7-g1k-7.2b-20260930-ctx25600.pth`, FP16 state, `--cmix-sparse off --chunk-size 128` and 64 active-row slots. The baseline was commit `d09ea70`. Each row generated 256 tokens. Values are median end-to-end throughput across three runs.

| Request pattern | Baseline tok/s | Continuous batching tok/s | Ratio |
|---|---:|---:|---:|
| One single-row request | 106.3 | 106.2 | 1.00× |
| Eight concurrent single-row requests | 120.2 | 783.5 | 6.52× |
| 32 concurrent single-row requests | 122.5 | 2883.4 | 23.53× |
| One 64-row request | 5435.3 | 5370.6 | 0.99× |

See [continuous batching](continuous-batching.md) for the benchmark command and scheduler settings.

<div align="center">
  <img src="assets/banner.png" alt="RWKV Lightning CUDA — Inference · State Tuning · Quantization · Web UI" width="820">

  [![CI and Release](https://github.com/Alic-Li/rwkv_lightning_cuda/actions/workflows/ci.yml/badge.svg)](https://github.com/Alic-Li/rwkv_lightning_cuda/actions/workflows/ci.yml)
  ![C++17](https://img.shields.io/badge/C%2B%2B-17-00599C?logo=cplusplus&logoColor=white)
  ![CUDA](https://img.shields.io/badge/CUDA-12.9%20%C2%B7%2013.2-76B900?logo=nvidia&logoColor=white)
  ![ROCm](https://img.shields.io/badge/ROCm-7.2.5-ed1c24?logo=amd&logoColor=white&style=flat&height=20)
  [![Release](https://img.shields.io/github/v/tag/Alic-Li/rwkv_lightning_cuda?sort=semver&label=release)](https://github.com/Alic-Li/rwkv_lightning_cuda/releases)
</div>

# RWKV Lightning CUDA

[中文说明](README_zh.md)
[知乎文章](https://zhuanlan.zhihu.com/p/2084593015339991309)

RWKV-7 serving and parameter-efficient training with native C++17 GPU backends. The inference server loads supported BlinkDL `.pth` checkpoints directly and provides OpenAI-compatible chat, native batch generation, and SSE streaming. The release includes a Go router and a launcher with a Web UI.

- **Serving** — FP16, W8A16 and SB6 W4/W6 inference on CUDA and HIP. The scheduler combines concurrent requests, interleaves chunked prefill with decode, and uses available GPU memory for prefill admission. Base-model and MiSS/NoRA adapter rows can share a decode batch. [Scheduler details](docs/continuous-batching.md)
- **CUDA Graph** — the current CUDA backend enables graph capture by default for eligible single-token CUDA forwards. Set `RWKV_CUDA_GRAPH=0` to disable capture and replay. Capture requires a reusable shape and buffers and is skipped during profiling or active adapter execution. [CUDA backend](cuda/modeling_rwkv7/forward/forward.cu)
- **OpenMOSE MTP** supports batched decode (1–128 active rows) on CUDA and [ROCm/HIP](docs/run.md#mtp-hip) for the shared G1l, G1m and G1n 7.2B architecture. Pair PTH, W4, W6 or W8 with draft weights trained on the matching base checkpoint. Enable with `--mtp-path`. Defaults are `--mtp-max-batch-size 32 --mtp-k 6 --mtp-min-confidence 0.4 --mtp-copy-match 4` (packed multi-batch clamps to `min(k, 3)`), with W8A16 drafter quantization, sparse FFN and variable-width CUDA/HIP Graphs enabled by default on CUDA SM≥80 and HIP `gfx90a`. [Run and benchmark](docs/run.md#mtp) · [Architecture and implementation](docs/mtp.md)
- **[MTP fine-tuning on CUDA](src/mtp_train/README.md)** loads existing draft weights with `--mtp-init` and freezes the main model. A starting point for fine-tuning is `--lr 2e-5 --lr-final 2e-6 --warmup-steps 10`.
- **AMD ROCm/HIP** — select the backend at build time with `-DRWKV_GPU_BACKEND=HIP`. The repository documents MI250 (`gfx90a`) inference and includes HIP BF16 training kernels for NoRA, MiSS, and State Tuning. Linux/Windows release bundles cover CUDA and Vulkan. [HIP build and validation](hip/doc/README.md)
- **Vulkan inference** builds with `-DRWKV_GPU_BACKEND=VULKAN`. See [build and CMix settings](vulkan/README.md). HTTP comparisons with [CUDA on RTX PRO 6000](vulkan/doc/HTTP_7B_pro6000.md) and [HIP on Radeon Pro W7900](vulkan/doc/HTTP_7B_w7900.md) report default and dense runs separately.

## Inference, PEFT, and online RL

The **standalone inference server** uses an FP16 or quantized backend. Upload a MiSS or NoRA inference adapter and select it per request with `adapter_id`. Requests can also select an `adapter_version` and supply an `adapter_scale`. The shared base weights stay frozen. [MiSS adapters](src/miss/README.md) · [NoRA adapters](src/nora/README.md)

The **PEFT and online RL servers** (`rwkv_miss_tune_server`, `rwkv_state_tune_server`, `rwkv_nora_tune_server`) share a separate BF16 model backbone between rollout and gradient updates. Each process runs both on its GPU worker and publishes versioned actor snapshots with a shared prefix-cache pool. Publishing within one process avoids cross-process NCCL or CUDA IPC weight transfers. BF16 model execution retains FP32 accumulation, recurrent WKV state, and optimizer state where required. The optional Python client computes GRPO or Dr.GRPO advantages and sends signed advantages to the server. [Training backbone](src/training/README.md) · [Online RL guide](docs/online-rl.md)

MiSS and NoRA both expose `--rank` and `--alpha` in the training CLI and the online RL server. Fresh runs default to rank 16 and alpha equal to rank. MiSS supports a distinct alpha. NoRA-init requires alpha to equal rank, and the inference loader enforces that requirement for NoRA packages. An online RL server initialized from an adapter package can infer omitted settings from its metadata. [Training CLI](src/app/tune_modules/options.cpp) · [Online RL server](src/online_rl/server_modules/options.cpp) · [Adapter loader](src/miss/adapter.cpp)

## Prefix caching and session state

- **Automatic tiered prefix cache** — the inference and online RL servers reserve VRAM and RAM pools via `--prefix-cache-capacity "vram:0G,ram:2G"` by default. Matching token prefixes can be reused without a `session_id`. Set either tier to zero to disable that tier. When both tiers are enabled, evicted VRAM snapshots move to RAM and RAM hits can promote to VRAM. Online RL policy versions share the pool while keeping their entries isolated. [Inference scheduler](docs/continuous-batching.md) · [Online RL cache](docs/online-rl.md)
- **Explicit session state persistence** — the inference API saves and resumes recurrent conversation state by `session_id` across L1 VRAM, L2 RAM, and L3 SQLite. Load a compatible `.pth` state and select it with `state_id` to start a conversation or initialize multiple branches from a common state. [HTTP API](docs/http-api.md)

## Benchmark

On an RTX PRO 6000 Blackwell, RWKV-7 G1l 7.2B delivered **44.4%** higher HTTP throughput at batch 1 than the published [irwkv](https://github.com/rwkv-org/irwkv/commit/1f0bd68709f11219669550903a6bcb63dd6be256) baseline. CUDA reached **11,492 tok/s** end to end at batch 256. The benchmark also covers the 16 GB RTX 4060 Ti.

Each batch group has its own linear tokens-per-second (TPS) axis starting at zero. Read the scale above each group.

![HTTP throughput and long-generation CUDA decode throughput](assets/throughput.svg)

Full tables, TTFT/latency charts, test conditions and raw data: [benchmark](docs/benchmark.md).

<a id="mtp-benchmark"></a>

### CUDA MTP speedup on long generations

RWKV-7 G1n 7.2B ran on an RTX PRO 6000 Blackwell with FP16 inference, FP16 WKV, `RWKV7-G1n-7.2B-MTP-Agent/mtp.safetensors`, and default adaptive W8/sparse MTP (`--mtp-k 6 --mtp-min-confidence 0.4 --mtp-copy-match 4`, multi-batch clamped to `min(k, 3)`). Each mode generated 1,024 tokens per row twice. Throughput is total tokens divided by total decode time, including the tail as rows finish and excluding warmup and prefill.

| Initial batch | Plain (tok/s) | MTP (tok/s) | Speedup | Change |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 145.3 | 248.5 | 1.710× | +71.04% |
| 2 | 274.6 | 453.1 | 1.650× | +65.01% |
| 4 | 520.7 | 758.6 | 1.457× | +45.69% |
| 8 | 981.2 | 1,358.8 | 1.385× | +38.48% |
| 16 | 1,639.0 | 2,304.4 | 1.406× | +40.60% |
| 24 | 2,349.1 | 3,167.5 | 1.348× | +34.84% |
| 32 | 3,082.0 | 3,948.3 | 1.281× | +28.11% |

MTP improved throughput at every batch size tested with these prompts. The gain was **71.04%** at batch 1 and **28.11%** at batch 32 (**4,456.9 tok/s** in full-batch steady-state windows). With a **W8A16** base model, MTP reached **424.1 tok/s (+80.2%)** at batch 1 and **3,466.7 tok/s (+18.7%)** at batch 16, while plain W8A16 was faster at batch ≥24 (4,111–5,226 tok/s); see [raw data](test/benchmark/result/mtp_cuda_w8a16.jsonl).

[Method and reproduction](docs/benchmark.md#mtp-decode) · [FP16 raw data](test/benchmark/result/mtp_cuda.jsonl) · [W8A16 raw data](test/benchmark/result/mtp_cuda_w8a16.jsonl)

#### Adaptive speculation and W8/sparse drafter speedup (CUDA & ROCm/HIP)

With confidence early-stopping, 4-gram prompt/reply copying, W8A16 drafter weights, sparse FFN down-projection and variable-width verify/draft Graphs, per-call draft latency dropped by more than **2×** on both backends (RTX PRO 6000 **2.08×**, MI250X **2.14×**).

![Adaptive and W8/sparse MTP speedup on CUDA and ROCm/HIP](assets/mtp_speedup.svg)

| Backend & GPU | Model & dataset | MTP off | K=3 FP16 | Optimized | vs off | vs K=3 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| CUDA (RTX PRO 6000) | G1n 7.2B W8A16 · `agent` (120) | 235.3 tok/s | 432.5 tok/s | **569.1 tok/s** | **2.42×** | **+31.6%** |
| CUDA (RTX PRO 6000) | G1n 7.2B W8A16 · `zh` (40) | 235.9 tok/s | 420.2 tok/s | **476.3 tok/s** | **2.02×** | **+13.4%** |
| ROCm/HIP (MI250X) | G1l 7.2B FP16 · `agent40` (40) | 96.8 tok/s | 136.2 tok/s | **188.2 tok/s** | **1.94×** | **+38.2%** |

[Full tables, trace breakdown and reproduction](docs/benchmark.md#mtp-adaptive)

### Ecosystem Comparison

The throughput row compares the CUDA retest on 2026-12-15 with the published irwkv baseline on an RTX PRO 6000 Blackwell. Albatross publishes separate CUDA kernel and model benchmarks. [Benchmark protocol and results](docs/benchmark.md)

| Dimension | rwkv_lightning_cuda | irwkv (vLLM-based) | Albatross | transformers-rwkv |
| --- | --- | --- | --- | --- |
| Runtime and deployment | C++17 GPU server with ready-to-run standalone binaries, bundled runtime libraries, and a Web UI launcher. Development workflows can use Python or PyTorch as needed. **Built on the core Albatross inference implementation**. | Python, vLLM, pinned PyTorch and FlashRWKV2 dependencies. Source installation and an optional Rust frontend. | PyTorch/CUDA implementations and a standalone C++/CUDA variant. | Transformers and PyTorch model library for inference and training. |
| Measured throughput | Up to **+44.4%** HTTP throughput at batch 1. At batch 256, **11,492 tok/s end to end** and **13,376 tok/s decode**. | Published baseline, **8,462 tok/s end to end** at batch 256. | Project microbenchmarks at fixed batch and sequence sizes. | Reference model execution. |
| Quantization and VRAM | Native W8A16 and SB6 W4/W6 on CUDA and HIP. | The documented RWKV path uses BF16 weights with configurable recurrent-state precision. | Optimized floating-point CUDA examples. | PyTorch dtype and device selection. |
| Weight format | Direct BlinkDL `.pth` loading and native `.rwkvq` archives. | Canonical Transformers safetensors, tokenizer, and configs. | Official `.pth`. | Transformers checkpoints and safetensors. |
| Hardware and OS | NVIDIA CUDA release targets `sm_75`, `80`, `86`, `87`, `89`, `90`, `100`, `120` on Linux/Windows. AMD ROCm/HIP source builds on Linux and Windows with the corresponding toolchain. The repository documents runtime validation on Linux. HIP is distributed as source because the ROCm runtime bundle is large. | Documented NVIDIA CUDA deployment on Linux only. | NVIDIA CUDA implementations. | PyTorch devices, with accelerated kernels dependent on the selected backend. |
| Scheduling and execution | Continuous batching, interleaved chunked prefill, VRAM-adaptive admission, eligible CUDA Graph decode, and requst level cache/loading mixed base/adapter batches. | vLLM continuous batching, chunked prefill, CUDA Graphs, and structured outputs with grammar backends such as xgrammar and llguidance. | Explicit batch execution, fused kernels, and CUDA Graph variants. | Transformers generation and caller-managed batching. |
| Prefix cache and state | Automatic VRAM/RAM prefix reuse, plus explicit VRAM/RAM/SQLite session state and `.pth` initialization. | Opt-in state-aligned prefix sharing with copy-on-write and recurrent continuation. | Recurrent-state APIs in inference examples. | Recurrent cache and continuation through the model API. |
| PEFT and online RL | Dedicated online RL servers for MiSS, NoRA-init, and State Tuning. Rollout and gradient updates share an in-process BF16 backend. The server publishes versioned actor snapshots with a shared prefix-cache pool and accepts signed GRPO or Dr.GRPO advantages from the client. | PEFT LoRA/NoRA serving and checkpoint updates from external trainers via NCCL or IPC. | Inference examples and CUDA kernels. | Transformers training and PEFT workflows. |
| Multi-GPU and APIs | Weighted replica routing, session affinity, and state fan-out through the Go router. OpenAI-compatible chat and native batch/session APIs. | Two-stage pipeline parallelism and vLLM data-parallel replicas. OpenAI-compatible Chat/Responses, reasoning parsing, and RWKV tool-call parsing. | In-process demos and APIs. | Python model and generation APIs. |

- *Good infrastructure earns adoption through users’ own choices. Comparisons should be objective and comprehensive, avoid cherry-picking or deliberate misrepresentation, and respect the work of other projects.*

## Quick Start

### Prebuilt Binaries

Download and extract a Linux or Windows CUDA archive from [GitHub Releases](https://github.com/Alic-Li/rwkv_lightning_cuda/releases). Keep its bundled libraries and vocabulary with the executable. Running the server requires a compatible NVIDIA driver and model weights. Python and PyTorch are unnecessary for serving.

From the extracted directory on Linux:

```bash
./rwkv_lighting_cuda --model-path /path/to/model.pth \
  --vocab-path ./rwkv_vocab_v20230424.txt --host 127.0.0.1 --port 8000
curl -sS http://127.0.0.1:8000/v1/server/status
```

On Windows, run `.\rwkv_lighting_cuda.exe` with the same options and Windows paths. To configure and launch a server from the Web UI, open the bundled `rwkv_launcher` or `rwkv_launcher.exe`. [Launcher guide](RWKV_Lightning_CUDA_Launcher/README.en.md)

### Build from Source

On Ubuntu 24.04, install the host development dependencies for a source build:

```bash
sudo apt install -y build-essential cmake ninja-build pkg-config uuid-dev zlib1g-dev libssl-dev libsqlite3-dev libjsoncpp-dev
```

If your system does not provide a suitable Drogon package, build it from source:

```bash
git clone --branch v1.9.14 --recurse-submodules https://github.com/drogonframework/drogon.git
cmake -S drogon -B drogon/build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build drogon/build -j
sudo cmake --install drogon/build
```

From the RWKV Lightning CUDA repository, configure and bundle the CUDA targets:

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES="75;80;86;87;89;90;100;120"
cmake --build build -j --config Release --target bundle_all
```

For the complete toolchain and dependency setup, including Windows and AMD ROCm, see the [build guide](docs/build.md). NCCL development libraries are needed when enabling the optional NCCL data-parallel training targets.

## Documentation

For a walkthrough from installation to inference and fine-tuning, see the [RWKV community tutorial (Chinese)](https://www.rwkv.cn/tutorials/intermediate/rwkv_lightning). The guides below describe this repository's implementation. [中文文档](README_zh.md#中文文档)

| Task | Guides |
|---|---|
| Install and serve | [Build](docs/build.md) · [Windows setup](docs/windows-build-run.md) · [AMD ROCm/HIP](hip/doc/README.md) · [Run the server](docs/run.md) |
| Use the API | [HTTP examples](docs/http-api.md) · [Endpoint reference](rwkv_lightning_api_doc.en.md) |
| Deploy multiple backends | [Launcher](RWKV_Lightning_CUDA_Launcher/README.en.md) · [Router](RWKV_Lightning_CUDA_router/README.md) · [Continuous batching](docs/continuous-batching.md) |
| Quantize and benchmark | [W8A16 and SB6 W4/W6](quant/README.md) · [G1n quantized MTP results](docs/benchmark.md#mtp-g1n) · [Benchmarks](docs/benchmark.md) |
| Fine-tune and deploy | [State](src/state_tuning/README.md) · [MiSS](src/miss/README.md) · [NoRA](src/nora/README.md) · [Merge adapters](docs/peft-weight-merge.md) |
| Train with multiple GPUs or online RL | [NCCL/RCCL data parallelism](src/training/NCCL_DP.en.md) · [Online RL](docs/online-rl.md) |
| Develop and release | [Source layout](src/README.en.md) · [BF16 training backend and dataset format](src/training/README.md) · [Release workflow](docs/releasing.md) |

## CI / Release

GitHub Actions builds Linux and Windows CUDA packages on PRs and `main` against
a CUDA 12.9 / 13.2 matrix. Bump the root [`VERSION`](VERSION) file on `main` to
publish a new Release with Linux/Windows binaries and SHA-256 checksums; see
[the release guide](docs/releasing.md) for the workflow.

## Project layout

- `include/rwkv/`: public headers grouped into `common`, `io`, `runtime`, `inference`, and `server` APIs.
- `cuda/rwkv7_fast_v4.cu` and `hip/rwkv7_fast_v4.hip` are the model backend entry points. Each uses the modules in its sibling `modeling_rwkv7/` directory.
- `src/inference/`: tokenization, sampling, and generation orchestration.
- `src/io/`: PTH archive and tensor readers.
- Both backends share [quantized formats and export](quant/modeling/). [CUDA](quant/gemmv/) and [HIP](hip/quant/) provide separate W4, W6 and W8 projections.
- `src/server/`: HTTP API, model routing, admission control, and state storage.
- `src/app/`: executable entry points.
- `assets/`: runtime data files such as the tokenizer vocabulary, plus the README banner image.
- `cmake/`: dependency, compiler-option, and packaging modules.

The root `CMakeLists.txt` only selects the GPU backend and composes these modules. Target definitions live next to their corresponding source trees in `src/CMakeLists.txt`, `tools/CMakeLists.txt`, and `test/CMakeLists.txt`.

## Continuous batching

The server merges concurrent requests into one persistent GPU decode scheduler, with independent row sampling; base and MiSS/NoRA adapter rows share one batch. `--decode-batch-size` caps active decode rows (default 64); `--chunk-size` controls interleaved prefill chunks. See the [scheduler notes](docs/continuous-batching.md) and [`tools/bench_continuous_http.py`](tools/bench_continuous_http.py) for configuration and benchmarking.

## Acknowledgments

This project builds on and draws from the following projects.

- [Albatross](https://github.com/BlinkDL/Albatross)
- [RWKV-CUDA](https://github.com/BlinkDL/RWKV-CUDA)
- [Rapid-Sampling](https://github.com/Triang-jyed-driung/Rapid-Sampling)
- [Drogon](https://github.com/drogonframework/drogon)
- [RWKV7-MTP-Exp by OpenMOSE](https://huggingface.co/OpenMOSE/RWKV7-MTP-Exp)
- [RWKV-Infer-Next by OpenMOSE](https://github.com/OpenMOSE/RWKV-Infer-Next)

We also thank the RWKV community for its help and AMD for sponsoring cloud compute and GPUs.

*If I have seen further, it is by standing on the shoulders of giants.* — Isaac Newton

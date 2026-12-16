# HIP backend

English | [简体中文](README.zh-CN.md)

This directory contains the ROCm/HIP port of the inference backend and its GPU kernels.
Configure it with:

```sh
cmake -S . -B build-hip -G Ninja -DRWKV_GPU_BACKEND=HIP -DCMAKE_BUILD_TYPE=Release
cmake --build build-hip -j
ctest --test-dir build-hip --output-on-failure
```

The CUDA backend remains the default. HIP sources are kept separate so backend-specific
kernel tuning can evolve without changing the CUDA implementation.

The port's warp-oriented kernels are currently validated with the native 32-lane
wavefront mode on `gfx1100`; other AMD architectures require correctness testing.

[OpenMOSE MTP setup and tests](../../../docs/run.md#mtp-hip) · [HIP implementation](../../../docs/mtp.md#hip)

## MI250 inference

From the repository root, build the server and select a model, logical device and port.
The launcher passes `--prefix-cache-capacity "vram:32G,ram:0G"` to each instance.
Set `RWKV_HIP_BUILD_DIR` to use a custom build directory.

FP16 G1l defaults to sparse FFN down projection for 1–12 physical rows, covering ordinary BSZ 1–8
and single-sequence MTP K=1–8. Count rows after bucketing or padding. Multi-row adapters retain
their existing path. Use `--cmix-sparse off` for dense FFN at all sizes.

On a shared MI250, we took prefixes of actual FFN activations from a fixed 32-token input across all 32 G1l 7.2B layers.
We alternated 80 pairs per layer and shape, then averaged the per-layer medians. At 12, 13 and 14 rows, sparse down projection
took about 214, 226 and 236 µs versus 229, 232 and 230 µs for dense ReLU² plus down projection. The crossover varies with
positive activation density, GEMM selection and contention. The 16-row dense path uses a separate hipBLASLt configuration.
These timings cover activation and down projection only. Measure end-to-end throughput separately.

```sh
cmake -S . -B build-hip -G Ninja -DRWKV_GPU_BACKEND=HIP -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH=/opt/rocm -DCMAKE_HIP_COMPILER=/opt/rocm/llvm/bin/clang++ \
  -DCMAKE_HIP_COMPILER_ROCM_ROOT=/opt/rocm -DCMAKE_HIP_ARCHITECTURES=gfx90a \
  -DRWKV7_STATE_TUNING=OFF
cmake --build build-hip --target rwkv_lighting_cuda -j6
HIP_VISIBLE_DEVICES=0 ./hip/scripts/run_inference.sh --model-path /path/to/model.pth --port 8100
```

For runtime adapters on MI250, set `RWKV_HIP_ADAPTER_OPT=1` when starting the server.
This enables asynchronous decode, adapter-aware HIP graphs and fused projections.
Supported rank-64 NoRA weights can use a second packed layout, doubling their GPU and
staging footprint. Set `RWKV_HIP_PACK64=0` to keep one layout. The GPU and staging
limits are controlled by `RWKV_ADAPTER_GPU_MIB` and `RWKV_ADAPTER_STAGING_MIB`.

## MI250 / CDNA2 & CDNA3 BF16 NoRA SFT Training

On CDNA2 (`gfx90a`, MI250/MI250X) and CDNA3 (`gfx942`, MI300X), the HIP BF16 training backend automatically enables:
- **Wave64 zero-LDS / zero-barrier reductions** (`is_wave64_device()`) with automatic fallback to wave32 on RDNA (`gfx1100`),
- **Optimized WKV7 forward/backward** (reduced barriers, double-buffered recompute, single-pass `64×65` padded LDS transpose with early `pref[t-1]` prefetch, dual-accumulator FMA, `kWkvCheckpointInterval=4` for 8 MB L2 residency, and 4-wave parallel gradient reductions),
- **128-bit (`uint4` `Bf16x8` / `float4`) vectorized elementwise, LayerNorm, mix/mix6, online-softmax CE, NoRA, and AdamW kernels**,
- **hipBLASLt Top-8 auto-tuning** with `(M % 8 == 0)` alignment guard (`--gemm-mode auto`),
- **`stride=1` LPT micro-batching**, **1-step async CPU batch prefetch**, **optional chunked BF16 gradient AllReduce** for multi-node DP, and **streaming ZIP64 checkpoints (>4 GiB)**.

### Build (ROCm + RCCL)

Use ROCm Clang for both `CXX` and `HIP` compilers (avoids CMake feature-table mismatches with newer system GCC) and set `CMAKE_HIP_ARCHITECTURES` to your target (`gfx90a` for MI250, `gfx942` for MI300X):

```sh
cmake -S . -B build-hip -G Ninja -DRWKV_GPU_BACKEND=HIP -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH=/opt/rocm \
  -DCMAKE_CXX_COMPILER=/opt/rocm/llvm/bin/clang++ \
  -DCMAKE_HIP_COMPILER=/opt/rocm/llvm/bin/clang++ \
  -DCMAKE_HIP_COMPILER_ROCM_ROOT=/opt/rocm \
  -DCMAKE_HIP_ARCHITECTURES=gfx90a \
  -DRWKV_NCCL_DP=ON
cmake --build build-hip --target \
  rwkv_nora_tune_dp rwkv_nora_tune rwkv_peft_weight_merge rwkv_bf16_training_test -j
```

### Recommended ROCm Runtime Environment

```sh
export LD_LIBRARY_PATH="/opt/rocm/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
unset ROCR_VISIBLE_DEVICES HIP_VISIBLE_DEVICES CUDA_VISIBLE_DEVICES GPU_DEVICE_ORDINAL
export HSA_XNACK=0
export HSA_NO_SCRATCH_RECLAIM=1
export HSA_FORCE_FINE_GRAIN_PCIE=1
export HIP_FORCE_DEV_KERNARG=1
export GPU_MAX_HW_QUEUES=2
```

### Single-Node 8-GCD MI250 NoRA SFT Launch

```sh
./build-hip/rwkv_nora_tune_dp \
  --model /path/to/rwkv7-13.3b.pth \
  --vocab ./assets/rwkv_vocab_v20230424.txt \
  --data /path/to/train_bucketed.jsonl \
  --output ./out/nora-13p3b-r64 \
  --devices 0,1,2,3,4,5,6,7 \
  --targets all --rank 64 --alpha 64 \
  --ctx 32768 --chunk 32768 \
  --batch-size 64 --micro-bsz 2 \
  --lr 0.00002 --lr-final 0.000002 --warmup-steps 20 \
  --save-every 100 --gemm-mode auto
```

### Multi-Node 16-GCD MI250 DP Launch (TCP Rendezvous)

Run the same command on each node with `RWKV_DP_NODE_RANK=0` (master) and `1..N-1` (workers). FP32 gradient AllReduce is the default (`RWKV_DP_BF16_ALLREDUCE=0`) to preserve full precision for small-rank gradients; set `RWKV_DP_BF16_ALLREDUCE=1` on bandwidth-limited Ethernet links to opt in to 32 MiB chunked BF16 gradient AllReduce.

```sh
export RWKV_DP_NUM_NODES=2
export RWKV_DP_NODE_RANK=0                 # 0 on master, 1 on worker
export RWKV_DP_MASTER_ADDR=192.168.40.248:29500
export RWKV_DP_BF16_ALLREDUCE=0            # default 0 (FP32); set 1 for chunked BF16 AllReduce
export NCCL_SOCKET_IFNAME=eth0             # match your high-speed NIC
export NCCL_IB_DISABLE=1                   # remove if InfiniBand / RoCE is configured

./build-hip/rwkv_nora_tune_dp \
  --model /path/to/rwkv7-13.3b.pth \
  --vocab ./assets/rwkv_vocab_v20230424.txt \
  --data /path/to/train_bucketed.jsonl \
  --output ./out/nora-13p3b-r64-16gcd \
  --devices 0,1,2,3,4,5,6,7 \
  --targets all --rank 64 --alpha 64 \
  --ctx 32768 --chunk 32768 \
  --batch-size 128 --micro-bsz 2 \
  --lr 0.00002 --lr-final 0.000002 --warmup-steps 20 \
  --save-every 100 --gemm-mode auto
```

### SFT Performance Tuning Tips

- **`--gemm-mode auto`**: Required to unlock hipBLASLt BF16 MFMA + Top-8 auto-tuning and tensor-core NoRA projections (`--gemm-mode bf16` pins fixed 32-row tiles for bitwise consistency and is much slower).
- **`--nora-fast-bf16` (`RWKV_NORA_FAST_BF16=1`, opt-in)**: Uses a single-BF16 NoRA latent with FP32 GEMM accumulation instead of `[hi|lo]` `2×rank` doubling — halves FLOPs on 4/6 NoRA GEMMs per target, removes `split_latent`/`accum_grad` kernels, and saves ~1.1 GiB VRAM on 13.3B `rank=64`. Default is off to preserve `1e-5` FP32 parity; verified on 16× MI250 13.3B (`|Δloss| <= 0.0001`, up to `+4.9%–6.2%` steady-state speedup).
- **Async Layer-Bucketed AllReduce Overlap (`RWKV_DP_ASYNC_ALLREDUCE=1`, opt-in; default `0`)**: Uses a dedicated non-blocking RCCL communication stream (`GPU_MAX_HW_QUEUES=2`) to overlap 4-layer gradient AllReduce buckets behind backward compute. Default is `0` because on 1 Gbps Ethernet topologies with long-context batches, concurrent RCCL kernels can contend with MFMA GEMMs for CUs; enable `=1` on IB/RoCE or communication-bound short-sequence workloads.
- **Selective Top-K Layer Activation Cache (`RWKV_SELECTIVE_CACHE_LAYERS=auto|N`)**: Automatically caches top layers' forward activations in leftover VRAM (always reserving `>= 6 GiB` headroom) to skip recompute GEMMs on single-chunk `stride=1` SFT batches. Set `RWKV_SELECTIVE_CACHE_LAYERS=0` to disable.
- **`--chunk` & `--micro-bsz`**: On 64 GB MI250 GCDs, set `--chunk` equal to `--ctx` (up to `32768`) when VRAM allows, and choose `--micro-bsz` (typically `2` for 13.3B `32k` or `4` for 7.2B `20k–32k`) so local micro-batches stay in the `x_stride=1` layer-input cache without spilling to `x_stride=2`.
- **Length-bucketed JSONL**: Pre-bucketing training JSONL rows by token length (e.g., 128-row buckets shuffled at bucket granularity) minimizes intra-step rank imbalance in DP.
- **VRAM headroom**: Adjust `RWKV_VRAM_RESERVE_MIB` (default ~3.5 GiB) if RCCL requires extra buffer space on very large multi-node topologies.
- **Verification & offline merge**: Run `./build-hip/rwkv_bf16_training_test` after building on a new GPU architecture, and merge exported BF16 adapters for inference with `./build-hip/rwkv_peft_weight_merge --method nora ...`.

## State tuning

`RWKV7_STATE_TUNING=ON` (the default) also builds `rwkv_state_tune` on HIP.
The [model training directory](../../model_train/bf16/) owns HIP model and block
forward/backward execution and WKV tape sizing. The [kernel directory](../../bf16/)
contains the BF16 operators, WKV state passing, and MiSS and NoRA kernels.
New reduction kernels explicitly use 32-lane shuffle subgroups; the existing
inference kernels still require architecture-specific validation beyond gfx1100.

```sh
./build-hip/rwkv_state_tune \
  --model /path/to/model.pth \
  --data /path/to/train.jsonl \
  --output ./build-hip/state-smoke-7b \
  --chunk-load --ctx 64 --chunk 32 --max-steps 2 --save-every 1
```

State, MiSS and NoRA training CLIs use the independent [BF16 backbone](../../../src/training/README.md).
Weight loading always streams through bounded staging buffers. `--chunk` controls
activation recomputation and carries recurrent gradients across boundaries.
State exports contain BF16 tensors; master parameters and optimizer state are FP32.

`rwkv_bf16_training_test` covers WKV finite differences and chunk adjoints,
normalization backward and cross-entropy gradients. It uses HIP in a HIP build;
CUDA results do not establish HIP correctness. The legacy FP16 training sidecar
and `rwkv_state_tuning_cuda_test` have been removed.

HIP inference accepts W8A16 and SB6 W4/W6 `.rwkvq` archives as well as BF16 PTH
weights. Quantized projection weights remain compressed on device. W8A16 on gfx1100
uses vectorized GEMV and native RDNA3 WMMA with FP32 accumulation. See
[quantized inference support](../quantization/w8a16.md) for formats, tests,
commands and measured limitations. State tuning still requires FP16/BF16 frozen
weights and rejects quantized projections.

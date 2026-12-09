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

## MI250 inference

From the repository root, build the server and select a model, logical device and port.
The launcher passes `--prefix-cache-capacity "vram:32G,ram:0G"` to each instance.
Set `RWKV_HIP_BUILD_DIR` to use a custom build directory.

With floating-point weights, the default `--cmix-sparse no-fc` uses the sparse FFN
down projection for a single decode row (`B = T = 1`). Multiple decode rows and
multi-token prefill use the dense projection. Use `--cmix-sparse off` for dense FFN at all sizes.

```sh
cmake -S . -B build-hip -G Ninja -DRWKV_GPU_BACKEND=HIP -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH=/opt/rocm -DCMAKE_HIP_COMPILER=/opt/rocm/llvm/bin/clang++ \
  -DCMAKE_HIP_COMPILER_ROCM_ROOT=/opt/rocm -DCMAKE_HIP_ARCHITECTURES=gfx90a \
  -DRWKV7_STATE_TUNING=OFF
cmake --build build-hip --target rwkv_lighting_cuda -j6
HIP_VISIBLE_DEVICES=0 ./hip/scripts/run_inference.sh --model-path /path/to/model.pth --port 8100
```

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

HIP inference now accepts W8A16 `.rwkvq` archives as well as BF16 PTH
weights. Quantized projection weights remain compressed on device; gfx1100
uses vectorized GEMV and native RDNA3 WMMA with FP32 accumulation. See
[quantized inference support](../quantization/w8a16.md) for formats, tests,
commands and measured limitations. State tuning still requires FP16/BF16 frozen
weights and rejects quantized projections.

# Vulkan Backend

Full-featured native Vulkan compute inference backend mirroring `hip/`'s layout and decoupling, so upper layers (`src/inference/*`, `src/server/*`, `src/miss/adapter.cpp`, `quant/modeling/rwkv_quantized.cpp`) run unchanged via `RWKV_USE_VULKAN` and `rwkv/vulkan/runtime_compat.hpp`.

Seeded from `AIGCPP/mossimage.cpp/vulkan/` (Apache-2.0, see [NOTICE](NOTICE) and root [LICENSE](../LICENSE)). Bundled Khronos Vulkan headers in `third_party/include/` are Apache-2.0.

## Build & Test

```sh
cmake -S . -B build-vulkan -G Ninja -DRWKV_GPU_BACKEND=VULKAN -DCMAKE_BUILD_TYPE=Release -DRWKV7_STATE_TUNING=OFF
cmake --build build-vulkan -j$(nproc)
ctest --test-dir build-vulkan --output-on-failure
# Verify Tier 2 portable Vulkan 1.3 CoopMat1 fallback (disables VK_NV_cooperative_matrix2):
RWKV_VULKAN_DISABLE_COOP2=1 ctest --test-dir build-vulkan --output-on-failure
# Verify Tier 3 universal Vulkan 1.2 non-cooperative-matrix fallback:
RWKV_VULKAN_DISABLE_COOP=1 ctest --test-dir build-vulkan --output-on-failure
```

- Requires `glslc` (compiles GLSL `.comp` shaders to embedded `.spv.inc` SPIR-V arrays) and Vulkan headers (`vulkan/vulkan_core.h`, found from `VULKAN_SDK`, `/usr/include`, or `vulkan/third_party/include`).
- Loads `libvulkan.so.1` dynamically at runtime via `dlopen` (no hard link dependency on Vulkan loader).
- Automatically prefers discrete GPUs and excludes integrated GPUs when a discrete GPU is present.

Four optional tests cover FP16 KN and low-rank projections, W8A16 projections, one-step WKV decode and repeated prefill. The projection checks exercise shape and Split-K changes, three workspace sizes, aligned and offset outputs, partial tiles, empty rank groups and the value residual. The decode test compares state and outputs across batch sizes, including indexed and unaligned state. The prefill test compares logits, shift, WKV state and elapsed counters after each chunk against fresh workspaces. Pass a real model to it.

```sh
cmake --build build-vulkan --target rwkv_vulkan_fp16_projection_test rwkv_vulkan_w8a16_projection_test rwkv_vulkan_wkv_decode_test rwkv_vulkan_prefill_replay_test
./build-vulkan/rwkv_vulkan_fp16_projection_test
./build-vulkan/rwkv_vulkan_w8a16_projection_test
./build-vulkan/rwkv_vulkan_wkv_decode_test
./build-vulkan/rwkv_vulkan_prefill_replay_test /path/to/model.pth
./build-vulkan/rwkv_vulkan_prefill_replay_test /path/to/model.rwkvq
```

## Benchmarks

See the [2.9B Vulkan and CUDA HTTP comparison](doc/HTTP_E2E.md) for first text latency, end-to-end throughput, concurrent requests and sampling results. The [HTTP client](test/bench_http.py) checks token counts and completion reasons. [Wave 43](doc/WAVE43.md) covers model-only decode and numerical validation.

See [Wave 28 decode measurements](doc/WAVE28.md), [Wave 27 decode measurements](doc/WAVE27.md), [Wave 26 decode measurements](doc/WAVE26.md), [Wave 25 decode measurements](doc/WAVE25.md), [Wave 24 decode measurements](doc/WAVE24.md), [Wave 23 small-batch decode](doc/WAVE23.md), [Wave 22 decode measurements](doc/WAVE22.md), [Wave 21 decode measurements](doc/WAVE21.md) and [Wave 20 prefill and numerical checks](doc/WAVE20.md).

Both `rwkv_model_bench` and `rwkv_prefill_bench` build with `-DRWKV_GPU_BACKEND=VULKAN`:

```sh
./build-vulkan/rwkv_model_bench /path/to/model.pth --cmix-sparse off --batches 1,4,8,16,32,64,128 --prefill-tokens 128
./build-vulkan/rwkv_model_bench /path/to/model.rwkvq --cmix-sparse off --batches 1,4,8,16,32,64,128 --prefill-tokens 128
./build-vulkan/rwkv_prefill_bench /path/to/model.pth --cmix-sparse off
```

## Optimization Architecture

- **3-Tier Runtime Compatibility Architecture (Linear / GEMM / GEMV, FP16 & W8A16)**:
  - **Tier 1 — NVIDIA Blackwell/Hopper `VK_NV_cooperative_matrix2`** (`coop_mat2=1`): single-path `gl_CooperativeMatrixClampModeConstantNV` workgroup-scope tensor-addressing GEMMs (`gemm_f16_cm2_{32x64,32x128,64x64,64x128,128x64,128x128,128x128_bk32}`), floor wave-quantization Split-K, fused Split-K 3-way RKV (`gemm_f16_cm2_3way_{32x64,32x128,64x64,64x128,128x128}` + `gemv_f16_reduce_3way`), CM2 low-rank (`linear_wagv_rank_{in,out}_cm2`), and opt-in W8A16 CM2 (`w8a16_gemm_cm2[_3way]`, enabled via `RWKV_VULKAN_W8_CM2=1`).
  - **Tier 2 — Portable Vulkan 1.3 `VK_KHR_cooperative_matrix`** (`require_subgroup_32=true`, forced via `RWKV_VULKAN_DISABLE_COOP2=1`): 2-stage double-buffered `shared uvec4` tiles (`64x64x32`, `64x128x32`, `128x128x32`) with `fast_k32` incremental-pointer `LDG -> HMMA -> STS` software pipelining, L2 CTA swizzling (`BAND=8`), Split-K with vectorized reducers (`gemv_f16_reduce`, `quant_reduce`), fused 3-way R/K/V dispatch (`gemm_f16_coop_nt_3way`, `w8a16_gemm_coop_3way`), the default fused W8A16 `i8x2_to_h2` CoopMat1 path, and SB6 W4/W6 `asym_gemm_coop`.
  - **Tier 3 — Universal Vulkan 1.2 non-coop fallback** (when cooperative matrix is unavailable or `RWKV_VULKAN_DISABLE_COOP=1`): portable subgroup-size GEMV (`gemv_f16_{nk,kn,nk_3way}`, `w8a16_gemv[_3way]` with `uvec4` 16B loads, exact `i8x2_to_h2`, and `M_ROWS=1/4` spec constants) and tiled `64x64x32` register-blocked GEMMs (`gemm_f16_tiled`, `w8a16_gemm`).
  - **W8A16 decode** uses one subgroup per 16×16 tile or eight per 32×64 or 64×64 tile for aligned NK projections with K divisible by 32 and N divisible by 64. Single and 3-way RKV variants share one shader. The single projection keeps the existing Split-K plan.
  - **Fused `ffn_key + ReLU²`**: `RELU_SQ` specialization constant applied in FP32 epilogue (skipped when adapters are attached).
  - **Fused low-rank (`wag`/`wagv`)**: `linear_wagv_rank_in_cm2` / `linear_wagv_rank_out_cm2` (Tier 1) and `linear_wagv_rank_{in,out}_coop` (Tensor Core) with Split-K (`linear_wagv_rank_in_reduce`) and fused `PREACT` (`tanh`/`sigmoid`), plus vectorized `linear_wagv_rank_{in,out}_f16` for small batches.
  - **Head fusion**: FP16 `head` projects directly to FP32 logits via `rwkv7_v3a_linear_f16_orig_f32out_launch`.
- **Kernel Fusions & Vectorization**:
  - **3-in-1 fused decode WKV7**: `rwkv7_wkv_fp16_one_fused` fuses `tmix_kk_a_gate` + WKV7 `T=1` + `tmix_lnx_rkvres_xg` (16B `uvec4` state staging into bank-padded SMEM, exact FP16 FMA order and `rotator1` dither).
  - **Prefill WKV7 `SPLIT_V` pipelining**: `rwkv7_wkv_fp16_v2` uses subgroup shuffle for the first dot product and a 512-byte shared array for packed B/K/W/R coefficients when `SPLIT_V && gl_SubgroupSize == 32`. Other shapes keep the portable workgroup path. The long-sequence W0 addition explicitly rounds to FP16.
  - **Residual fusion** consumes eligible four-way FP32 Split-K results from FP16 and W8A16 projections with 8–128 rows in add + layer norm, including the decode mix variants. The reduction tree and intermediate FP16 rounding match the standalone reduction.
  - **Shift updates** for uniform prefill run inside the two mix kernels. The invocation reading the previous shift replaces it with the final token when state updates are enabled.
  - **Fused norm+mix**: `add_layer_norm_tmix_mix6_f16` enabled for `T == 1 && B <= 512`; single-read register-cached `uvec4`/`uvec2` vector paths across normalization, mixing, and `rwkv7_elementwise` (specialized by `SPEC_OP`).
  - **SB6 W4/W6**: fused `asym_gemm_coop` (`vulkan1.3`) preserving exact IEEE binary16 bit-level rounding.
- **Runtime & Submission Overhead**:
  - Single-submit **Vulkan command-buffer graph replay** for `T == 1` decode (`prep_cmd` updates `d_tokens`/`d_slot_indices` via `vkCmdUpdateBuffer` in the same `vkQueueSubmit` as the reusable graph cmdbuf; lazy per-graph persistent `param_buf`).
  - Synchronous `B == 1, T == 128` prefill with GPU token embedding can reuse one command buffer per workspace after warmup. Adapter, verification and external embedding paths remain eager. Profiling disables graph capture.
  - Double-buffered `RwkvVkStream` (`pool[2]`, `cmd[2]`, `fence[2]`), `bound_pipeline` tracking, `VkPipelineCache`, zero-alloc pointer-keyed `fast_pipelines` cache, `kFlushDispatchThreshold = 4096`.
  - Non-stalling async H2D via `vkCmdUpdateBuffer` (`<= 64 KiB`, 4B-aligned) and a 64 MiB ring-buffered staging buffer.
  - Compute-only barriers between compute dispatches (`dispatch_no_barrier` / `memory_barrier` supported); `COMPUTE|TRANSFER` barriers scoped to transfer commands.
  - Single shared `VkInstance` with `vkDeviceWaitIdle`, explicit `vkUnmapMemory`, `g_state_alive` guards, and LIFO `std::atexit` teardown registered after pipeline/CM2 compilation so `VkDevice`/`VkInstance` destroy cleanly before driver/NVVM static destructors.

## Runtime Environment Variables

| Variable | Default | Purpose |
| --- | --- | --- |
| `RWKV_VULKAN_DEVICE` | auto (first discrete GPU) | Select explicit Vulkan device index |
| `RWKV_VULKAN_ALLOW_INTEGRATED` | `0` | Set `1` to allow integrated GPUs even when discrete GPUs exist |
| `RWKV_VULKAN_DISABLE_COOP2` | `0` | Set `1` to disable Tier 1 `VK_NV_cooperative_matrix2` and use Tier 2 `VK_KHR_cooperative_matrix` |
| `RWKV_VULKAN_DISABLE_COOP` | `0` | Set `1` to disable all cooperative-matrix paths (`coop_mat2` & `coop_f16`) and force Tier 3 Vulkan 1.2 fallbacks |
| `RWKV_VULKAN_LR_CM2` | `1` | Enable `VK_NV_cooperative_matrix2` low-rank `wag`/`wagv` projections (`0` falls back to CoopMat1) |
| `RWKV_VULKAN_W8_CM2` | `0` | Opt-in `VK_NV_cooperative_matrix2` W8A16 path (`0` uses faster default CoopMat1 `i8x2_to_h2` path) |
| `RWKV_W8A16_DEQUANT_MIN_M` | `0` | Diagnostic override for eligible projections at or above this row count. Unpack to FP16, project to FP32, then apply scales. |
| `RWKV_VULKAN_GRAPHS` | `1` | Enable graph replay for decode and eligible 128-token prefill chunks |
| `RWKV_VULKAN_PROFILE` | `0` | Set `1` for per-pipeline GPU timestamp profiling (`VkQueryPool`, auto-disables graphs, dumps top 30 on exit) |
| `RWKV_VULKAN_ASYNC_DECODE` | `1` | Enable asynchronous decode submissions |
| `RWKV_VULKAN_DISABLE_DECODE_POLL` | `0` | Set `1` for blocking waits. On discrete NVIDIA GPUs under Linux, immediate synchronous decode can poll a stable graph's fence for up to 100 µs after sleeping. Explicit async calls keep the ordinary wait. See [measurements](doc/WAVE38.md). |
| `RWKV_VULKAN_SPARSE_PARTIALS` | auto (`1` for `rows==1`, `0` for `rows>=2`) | Control tile-parallel sparse FFN partials (`0` disables all, `1` enables `rows <= 8`) |
| `RWKV_VULKAN_SPARSE_MAX_ROWS` | `1` | Maximum batch rows using sparse FFN on Vulkan (clamped to `default_cmix_nofc_max_rows(C)`) |
| `RWKV_VULKAN_GPU_EMB` | `1` | Keep preprocessed `emb+ln0` FP16 table resident on GPU when VRAM permits |
| `RWKV_VULKAN_VARLEN` | `1` | Enable packed varlen hybrid prefill+decode forward |

## Layout

- `include/rwkv/vulkan/` — CUDA-compatible runtime shim & `half`/`half2` (`runtime_compat.hpp`), W8A16 API (`w8a16.hpp`), internal dispatch/pipeline cache (`vk_dispatch.hpp`), dynamic loader (`vk_api.h`)
- `modeling_rwkv7/include/` — internal RWKV7 Vulkan headers (`*.vk.hpp`, `forward.hpp`, `backend_impl.hpp`, `weights.hpp`, `linear.hpp`, `adapter_*.hpp`, `mtp_*.hpp`)
- `modeling_rwkv7/backend/` — `vk_api.cpp`, `runtime_compat.cpp` (64 MiB BDA slab allocator, batched command-buffer streams, staging buffer, pipeline cache), `lifecycle.cpp`
- `modeling_rwkv7/forward/` — `forward.cpp` (prefill, decode, indexed decode, varlen hybrid forward)
- `modeling_rwkv7/weights/` — `load.cpp` (`.pth` BF16 and `.rwkvq` W8A16/SB6 loaders)
- `modeling_rwkv7/state/` — `generation_state.cpp` + `device_copies.comp`
- `modeling_rwkv7/linear/` — `dispatch.cpp` (FP16 / W8A16 / SB6 dispatch)
- `modeling_rwkv7/kernels/`
  - `tensor/` — `transform.cpp`, `elementwise.cpp` + GLSL shaders (`byte_fill`, `bf16_to_f16`, `emb_ln0_bf16_to_f16`, `gather_emb_f16`, `rwkv7_elementwise`, etc.)
  - `normalization/` — `layer_norm.cpp` + fused add/LN/mix shaders
  - `mixing/` — `time_channel_mix.cpp`, `sparse_ffn.cpp` + RWKV7 mix/GroupNorm/sparse FFN shaders
  - `wkv/` — `rwkv7_wkv_fp16_v2.cpp`, `rwkv7_wkv_fp32_v2.cpp` (64-lane/head coalesced `uvec4` staging + `SPLIT_V` prefill mode, fused `rwkv7_wkv_fp16_one_fused`, exact `rotator1` dither)
  - `linear/` — `projection.cpp` + Tier 1 `VK_NV_cooperative_matrix2` GEMMs (`gemm_f16_cm2_{32x64,32x128,64x64,64x128,128x64,128x128,128x128_bk32}`, `gemm_f16_cm2_3way_{32x64,32x128,64x64,64x128,128x128}`, `linear_wagv_rank_{in,out}_cm2`), Tier 2 `VK_KHR_cooperative_matrix` GEMMs (`gemm_f16_coop_{nt,nn}[_64x128|_128]`, `gemm_f16_coop_nt_3way`), Tier 3 Vulkan 1.2 `gemm_f16_tiled`, subgroup GEMV (`gemv_f16_{nk,kn,nk_3way}`), Split-K reducers (`gemv_f16_reduce`, `gemv_f16_reduce_3way`), and fused WAGV low-rank shaders (`linear_wagv_rank_{in,out}_{f16,coop}`, `linear_wagv_rank_in_reduce`)
- `modeling_rwkv7/adapters/` — `table.cpp`, `miss/miss_kernels.cpp`, `nora/nora_kernels.cpp` + shaders
- `modeling_rwkv7/mtp/` — OpenMOSE MTP (`weights.cpp`, `kernels.cpp`, `attention.cpp`, `drafter.cpp`, `speculative_decode.cpp` + 14 shaders)
- `quant/` — W8A16 (`rwkv_quantized.cpp`, opt-in CM2 `w8a16_gemm_cm2[_3way]`, default coopmat `w8a16_gemm_coop[_64x64|_small|_narrow|_3way]`, `w8a16_gemv[_3way]`, `w8a16_gemm`, `quant_reduce`) and SB6 W4/W6 (`rwkv_asym_a16.{cpp,vk.hpp}`, `asym_gemm_coop`, `asym_linear`)
- `sampling.{h,cpp}` + `shaders/sampling/` — Albatross GPU sampling (pure Vulkan 1.2 16-way radix top-k/top-p)
- `rwkv7_fast_v4.cpp` — `ModelBackend` entry points
- `third_party/include/` — pure Khronos Vulkan C headers (`vulkan/`, `vk_video/`, Apache-2.0)
- `test/` — optional projection and model replay tests
- `doc/` — backend handoff and benchmark reports

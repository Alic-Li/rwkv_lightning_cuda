# Vulkan Backend Handoff Document (for GPT 6.3 Astra)

> **Date**: 2026-12-27 (post-Wave 19, all tests green)  
> **Repo**: `/home/alic-li/rwkv_lightning_cuda`  
> **Primary Scope**: `/home/alic-li/rwkv_lightning_cuda/vulkan/` (decoupled native Vulkan backend mirroring `hip/`)

---

## 1. Mission, Hard Constraints & Decoupling Rules

### Goal
Continue **cleaning up legacy/dead code** and **iteratively optimizing the native Vulkan inference runtime** to match or exceed CUDA performance (especially `W8A16 b=16/32`, `FP16 b=64/128`, and `FP16 prefill 1024`), while:
1. **Prioritizing numerical accuracy** (exact greedy & logits parity vs CUDA).
2. **Strictly preserving all 3 runtime compatibility tiers** — **NEVER** replace portable fallback paths with vendor-specific fast paths.
3. **Keeping changes decoupled under `./vulkan/`** following `./hip/`'s file layout and conventions. Do **NOT** touch upper inference/server layers (`src/inference/*`, `src/server/*`, `src/miss/*`) unless strictly required.

### Current Git Diff Outside `vulkan/`
Only 12 minimal CMake/header/test hook diffs exist outside `vulkan/` (`78 insertions(+), 18 deletions(-)`), already verified with both Vulkan and CUDA builds:
- `CMakeLists.txt`, `cmake/RwkvDependencies.cmake`, `cmake/RwkvOptions.cmake`
- `include/rwkv/runtime/rwkv_gpu_runtime.hpp`, `quant/gemmv/rwkv_w8a16.cuh`
- `src/CMakeLists.txt`, `tools/CMakeLists.txt`, `test/CMakeLists.txt`
- `test/inference/varlen_parity_test.cpp`, `test/kernels/{cuda_non4096_kernels_test,mtp_attention_test,sb6_kernels_test}.cpp`
- Untracked: `LICENSE` (Apache-2.0, copied alongside `vulkan/NOTICE` from `AIGCPP/mossimage.cpp/vulkan/`) and `vulkan/`.

### Hardware & Environment Constraints
- **GPU**: Strictly use discrete **NVIDIA RTX PRO 6000 Blackwell Workstation Edition** (`pci=0000:01:00.0`, 96 GiB GDDR7, 1,792 GB/s, 188 SMs, 96 MiB L2, `api=1.4.357`, `glslc 2026.4`, `smem=49152 B`, `coop_mat2=1`, `cm2_wg=256`, `cm2_dim=1024`, driver `620.73.04`).
- **AMD iGPU**: **NEVER** use the integrated AMD GPU (low compute, used for rendering).
- **External service**: `infernix-serve` (~26 GiB resident VRAM) is running on the GPU — **NEVER kill it**. Always run `nvidia-smi` before and after benchmarks to confirm `0%` GPU utilization.
- **2.9B FP16 test model**: `/home/alic-li/RWKV-Duplex/models/rwkv7-g1m-2.9b-dsh-zh-v3-merged.pth` (keep intact).
- **Temp files**: `/tmp/vk_bench_w8.rwkvq` was already cleaned up after Wave 19; regenerate it with `rwkv_quantize` when benchmarking/testing W8A16 (command in Section 4), and clean it up again when finishing.

### Reference Repositories
- `https://github.com/ggml-org/llama.cpp/tree/master/ggml/src/ggml-vulkan` (especially `mul_mm_cm2.comp`)
- `https://github.com/cryscan/web-rwkv`
- `https://github.com/etasnadi/VulkanCooperativeMatrixAttention`
- `https://github.com/RWKV-APP/rwkv-mobile`

---

## 2. Current Architecture & 3-Tier Compatibility Contract

| Tier | Extension / Env Toggle | Key Shaders & Role |
| --- | --- | --- |
| **Tier 1** *(default on Blackwell)* | `VK_NV_cooperative_matrix2` (`coop_mat2=1`, disable via `RWKV_VULKAN_DISABLE_COOP2=1`) | Single-path `gl_CooperativeMatrixClampModeConstantNV` workgroup-scope tensor-addressing GEMMs: `gemm_f16_cm2_{32x64,32x128,64x64,64x128,128x64,128x128,128x128_bk32}`; floor wave-quantization Split-K; fused Split-K 3-way RKV (`gemm_f16_cm2_3way_{32x64,32x128,64x64,64x128,128x128}` + single-dispatch `gemv_f16_reduce_3way`); CM2 low-rank (`linear_wagv_rank_{in,out}_cm2`); opt-in W8A16 CM2 (`w8a16_gemm_cm2[_3way]`, enabled via `RWKV_VULKAN_W8_CM2=1`, default `0`). |
| **Tier 2** *(portable Vulkan 1.3)* | `VK_KHR_cooperative_matrix` (`coop_f16=1`, forced via `RWKV_VULKAN_DISABLE_COOP2=1`) | 2-stage double-buffered `shared uvec4` tiles with `LDG -> HMMA -> STS`: `gemm_f16_coop_{nt,nn}[_64x128|_128]`, `gemm_f16_coop_nt_3way`, `linear_wagv_rank_{in,out}_coop`; **default fast W8A16** `i8x2_to_h2` CoopMat1 path (`w8a16_gemm_coop[_64x64|_small|_3way]`); SB6 W4/W6 `asym_gemm_coop`. |
| **Tier 3** *(universal Vulkan 1.2)* | No coop matrix (forced via `RWKV_VULKAN_DISABLE_COOP=1`) | Subgroup-size-portable `uvec4` 16B GEMV (`gemv_f16_{nk,kn,nk_3way}`, `w8a16_gemv[_3way]` with exact `i8x2_to_h2` + 2× K-unroll, `M_ROWS=1/4`); tiled `64x64x32` GEMMs (`gemm_f16_tiled`, `w8a16_gemm`); pure Vulkan 1.2 sampling & WKV7 SMEM fallback. |

### Runtime Infrastructure Highlights
- **Single-submit Vulkan decode graph replay** (`RWKV_VULKAN_GRAPHS=1`, default ON; auto-disabled under `RWKV_VULKAN_PROFILE=1`).
- **Double-buffered `RwkvVkStream`** (`pool[2]`, `cmd[2]`, `fence[2]`), `bound_pipeline` tracking, `VkPipelineCache`, pointer-keyed `fast_pipelines` cache, `kFlushDispatchThreshold = 4096`.
- **Async H2D** via `vkCmdUpdateBuffer` (`<= 64 KiB`) + 64 MiB ring staging buffer.
- **Exact GPU timestamp profiler**: `RWKV_VULKAN_PROFILE=1` (inserts `ALL_COMMANDS` barriers around each dispatch for clean per-kernel timing, dumps top 30 on exit).
- **LIFO NVVM teardown fix** (`vulkan/modeling_rwkv7/backend/runtime_compat.cpp`): idempotent `GlobalState::shutdown()` registered via `std::call_once` + `std::atexit` right after first pipeline creation AND first `"cm2"` pipeline creation, ensuring `VkDevice`/`VkInstance` destroy before NVIDIA NVVM's lazy static destructors (`0` NVVM errors across 20/20 runs in Wave 19).

### Key Files Map
- `vulkan/README.md` — up-to-date overview, build/test commands, env vars, directory layout
- `vulkan/include/rwkv/vulkan/{vk_api.h,vk_dispatch.hpp,runtime_compat.hpp,w8a16.hpp}` — dynamic loader, `DeviceCaps` (including `coop_mat2`, `cm2_max_wg_size`, `cm2_max_dim`, `coop2_disabled_by_env()`), CUDA-compat shim, W8A16 API
- `vulkan/modeling_rwkv7/CMakeLists.txt` — all `.comp -> .spv.inc` build rules
- `vulkan/modeling_rwkv7/backend/runtime_compat.cpp` — BDA slab allocator, streams, graph replay, profiler, `VK_NV_cooperative_matrix2` init, `atexit` NVVM teardown
- `vulkan/modeling_rwkv7/forward/forward.cpp` — prefill, decode, indexed decode, varlen forward
- `vulkan/modeling_rwkv7/linear/dispatch.cpp` — FP16 / W8A16 / SB6 linear & 3-way RKV dispatch
- `vulkan/modeling_rwkv7/kernels/linear/projection.cpp` — FP16 tile/wave planner (`make_linear_plan`, `compute_splits`), CM2/Coop1/Tiled/GEMV & low-rank launchers
- `vulkan/modeling_rwkv7/kernels/linear/shaders/` — all FP16 linear & low-rank GLSL shaders
- `vulkan/modeling_rwkv7/kernels/wkv/shaders/{rwkv7_wkv_fp16_one_fused,rwkv7_wkv_fp16_v2}.comp` — 3-in-1 fused `T=1` WKV7 & `SPLIT_V` zero-barrier `subgroupShuffle` prefill WKV7
- `vulkan/quant/{rwkv_quantized.cpp,shaders/}` — W8A16 & SB6 W4/W6 kernels and launchers

---

## 3. Verified Wave 19 Baseline & Performance vs CUDA

### Verification Status (All Green at Wave 19)
- **Builds**: `build-vulkan` 37/37 clean (0 errors/warnings); CUDA target `rwkv_lighting_cuda` exit 0.
- **Teardown**: **20/20** Wave 19 runs exited `rc=0` with **zero** `NVVM compilation failed` messages or crashes.
- **3-Tier CTest (63/63 pass)**:
  - Tier 1 (default `coop_mat2=1`): **21/21 pass, 3 skip**
  - Tier 2 (`RWKV_VULKAN_DISABLE_COOP2=1`): **21/21 pass, 3 skip** (7.98s)
  - Tier 3 (`RWKV_VULKAN_DISABLE_COOP=1`): **21/21 pass, 3 skip** (8.01s)
- **2.9B Parity vs CUDA (8/8 `rc=0`)**:
  - Greedy (3 prompts × 64 tok × 6 modes): **17/18 exact 64/64** (`fp16_dense`, `fp16_sparse`, `fp32_wkv32`, `DISABLE_COOP2=1`, `DISABLE_COOP=1` all **3/3 `[64/64, 64/64, 64/64]`**; `w8a16` **2/3 `[33/64, 64/64, 64/64]`**).
  - Multi-batch logits (235 rows × 65536): `fp16_dense` **234/235** (`max_abs 0.027..0.132`, `mean 0.0042..0.0084`, sole flip `b=34 row=15` is an exact CUDA tie `cu_gap=0.00000`); `w8a16` **235/235** (`max_abs 0.031..0.125`, `mean 0.0036..0.0087`).

### 2.9B Vulkan (Wave 19) vs CUDA Reference Table

| Mode / Batch | Vulkan W19 (ms / tok/s) | CUDA (ms) | % CUDA | Vulkan p128 (ms) | CUDA p128 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| **FP16 dense b=1** | **4.67 / 214.2** | 3.96 | **84.8%** | 10.64 *(W18: 10.51)* | 9.57 |
| FP16 dense b=4 | 6.11 / 654.3 *(W18: 5.47)* | 4.29 | 70.2% *(W18: 78.5%)* | 20.55 | 14.29 |
| **FP16 dense b=8** | **5.54 / 1,443.5** | 4.33 | **78.1%** | 40.34 | 21.10 |
| **FP16 dense b=16** | **5.93 / 2,697.7** | 4.47 | **75.4%** | 62.46 | 40.20 |
| **FP16 dense b=32** | **6.29 / 5,085.8** | 4.72 | **75.0%** | 123.54 | 74.31 |
| **FP16 dense b=64** | **7.07 / 9,054.7** | 5.23 | **74.0%** | *(428.75 spike)* | 153.31 |
| **FP16 dense b=128** | **9.14 / 14,007.1** *(W18: **8.76 / 14,605**)* | 6.35 | **69.5%** *(W18: **72.5%**)* | 497.51 | 303.68 |
| **FP16 dense b=256** | **13.34 / 19,195.8** | - | - | *(W18: 994.30)* | - |
| **FP16 sparse b=1** | **3.68 / 271.9** | 3.09 | **84.0%** | - | - |
| FP16 sparse b=4 | 6.18 / 647.2 *(W18: 5.54)* | 3.51 | 56.8% *(W18: 63.3%)* | - | - |
| **FP16 sparse b=8** | **5.64 / 1,417.6** | 3.64 | **64.5%** | - | - |
| **FP16 sparse b=16** | **6.04 / 2,648.6** | 4.07 | **67.4%** | - | - |
| **FP16 sparse b=32** | **6.49 / 4,928.6** | 4.65 | **71.6%** | - | - |
| **FP16 sparse b=64** | **7.22 / 8,869.7** | 5.25 | **72.8%** | - | - |
| **FP16 sparse b=128** | **9.05 / 14,140.2** | 6.46 | **71.4%** | - | - |
| **W8A16 b=1** | **2.65 / 377.3** | 2.44 | **92.1%** | 11.54 | 9.21 |
| **W8A16 b=4** | **3.12 / 1,280.9** | 2.83 | **90.6%** | 20.42 | 16.24 |
| W8A16 b=8 | 4.21 / 1,901.5 | 2.89 | 68.7% | 30.06 | 26.39 |
| **W8A16 b=16** | **5.99 / 2,671.3** | 3.03 | **50.6%** | 56.24 | 49.41 |
| **W8A16 b=32** | **6.66 / 4,808.3** | 3.57 | **53.6%** | 145.50 *(W18: 112.56)* | 91.11 |
| **W8A16 b=64** | **6.95 / 9,202.9** | 4.55 | **65.4%** | 226.03 | 182.91 |
| **W8A16 b=128** | **9.65 / 13,263.1** | 5.89 | **61.0%** | **458.90 (104.8%!)** | 480.93 |
| **W8A16 b=256** | **12.08 / 21,200.0** | - | - | **943.43** | - |
| **FP16 prefill 1024** | **88.68 / 11,547.7** *(W18: **87.81 / 11,662**)* | 82.80 | **93.3–94.2%** | - | - |
| **W8A16 prefill 1024** | **93.28 / 10,977.8** | 76.17 | **81.7%** | - | - |

### CUDA `FP16 b=128` Per-Phase Reference (ungraphed `6.91 ms`)
`att_rkv_3way 1.13ms`, `att_output 0.56ms`, `ffn_key 1.30ms`, `ffn_value 1.40ms`, `att_lowrank 0.54ms`, `att_lowrank_out 0.31ms`, `wkv_fused 1.04ms`, `norms/mix 0.36ms`, `head 0.23ms`.

### Wave 19 `RWKV_VULKAN_PROFILE=1` All-Time Low Totals
*(Note: decode-only `rwkv_model_bench` runs 1 prefill(32 rows) + 13 decode steps; divide 32-layer decode kernels with `cnt=416` by 13 for ms/step. `prefill_bench` runs 1 warmup + 3 timed = 4 prefills of 1024 tok in 8×128 chunks.)*
- **`FP16_prefill_1024` (`371.18 ms`, dispatches=`22004`)**: `128x64_nn` 58.70, `128x64_nt_rsq` 58.39, `wkv_fp16_v2_splitv` **57.52** *(1.22× faster than W18)*, `3way_128x128` 55.80, `128x64_nt` 25.01, `rank_in_cm2` 17.69, `rank_out_coop_preact` 11.86, `add_ln_f16` 10.37, `gemv_f16_reduce_f16` 10.09 (cnt=2048), `bf16_to_f16` 7.69, `tmix_lnx_rkvres_xg` 7.20, `gemv_f16_nk_f32_m1` 6.93.
- **`FP16_b1` (`88.71 ms`)**: `kn_f16_m1` 15.99 (`1.23 ms/s`), `nk_f16_m1_rsq` 15.15 (`1.17 ms/s`), `nk_3way_m1` 12.03 (`0.93 ms/s`), `bf16_to_f16` 7.73, `nk_f16_m1` 5.62, `bf16_transpose` 3.62, `rank_in_m1` 3.05, `wkv_one_fused` 2.94, `nk_f32_m1` 2.94, `rank_out_m1` 2.92, `add_ln_tmix_mix6` 2.79, `gemv_f16_reduce_f16` **2.30** *(2.48× faster than W14)*.
- **`FP16_b128` (`257.85 ms`, dispatches=`7462`)**: `128x128_bk32_{nt,nt_rsq,nn}` (prefill) 33.03/28.76/27.54, `128x64_nn` 25.83 (`1.99 ms/s`), `3way_128x128` 24.20 (`1.86 ms/s`), `128x64_nt_rsq` 23.06 (`1.77 ms/s`), `wkv_one_fused` 16.01 (`1.23 ms/s`), `128x64_nt` 11.40 (`0.88 ms/s`), `rank_out_coop_preact` 8.41 (`0.60 ms/s`), `bf16_to_f16` 7.73, `rank_in_cm2` 7.36 (`0.57 ms/s`), `wkv_fp16_v2` **6.33** *(-14.2%)*.
- **`FP16_b256` (`424.56 ms`)**: `128x128_bk32_{nt,nt_rsq,nn}` (prefill) 61.31/57.30/55.82, `wkv_one_fused` 37.91, `128x128_nn` 35.71, `128x128_nt_rsq` 33.36, `3way_128x128` **24.98** *(1.51× faster than W18)*, `128x128_nt` 18.05, `rank_out_coop_preact` 12.46, `wkv_fp16_v2` **11.76** *(-13.9%)*, `rank_in_cm2_{preact,}` 8.72/8.12.
- **`W8_b256` (`371.94 ms`)**: `w8_coop_nk` 169.09, `w8_coop_nk_rsq` 74.74, `wkv_one_fused` 36.65, `rank_out_coop_preact` 13.25, `wkv_fp16_v2` **11.82** *(-13.5%)*, `quant_reduce` 10.39, `rank_in_cm2_{preact,}` 8.94/8.47, `tmix_mix6` 6.65, `tmix_lnx_rkvres_xg` 5.92, `add_ln_f16` 4.19, `tmix_kk_a_gate` 4.06.

### Extra Verified A/B Data (Do Not Re-Test)
- **`RWKV_VULKAN_W8_CM2=1` vs `0` (default)**: default `0` beats CM2 W8A16 everywhere (`b=8: 4.09 vs 6.21`, `b=16: 5.93 vs 6.41`, `b=32: 6.51 vs 6.93`, `b=64: 6.91 vs 8.38`, `b=128: 9.69 vs 11.57`, `b=256: 12.14 vs 18.23`, `prefill 1024: 93.38 vs 95.48 ms`).
- **`RWKV_VULKAN_GRAPHS=1` vs `0`**: graphs save `0.43–0.68 ms/step` (`b=1: 4.80 vs 5.47 ms`, `b=32: 7.04 vs 7.64 ms`, `b=128: 9.99 vs 10.41 ms`).

---

## 4. Build, 3-Tier Test, Parity & Benchmark Commands

```sh
# 1. Check GPU idle (NEVER touch AMD iGPU or kill infernix-serve)
nvidia-smi --query-gpu=name,pci.bus_id,utilization.gpu,power.draw,clocks.sm,memory.used --format=csv

# 2. Build Vulkan & CUDA regression
cmake --build /home/alic-li/rwkv_lightning_cuda/build-vulkan -j$(nproc)
cmake --build /home/alic-li/rwkv_lightning_cuda/build --target rwkv_lighting_cuda -j$(nproc)

# 3. Run 3-tier CTest (expect 21/21 pass, 3 skip on ALL 3 tiers)
ctest --test-dir /home/alic-li/rwkv_lightning_cuda/build-vulkan --output-on-failure
RWKV_VULKAN_DISABLE_COOP2=1 ctest --test-dir /home/alic-li/rwkv_lightning_cuda/build-vulkan --output-on-failure
RWKV_VULKAN_DISABLE_COOP=1  ctest --test-dir /home/alic-li/rwkv_lightning_cuda/build-vulkan --output-on-failure

# 4. Generate temporary W8A16 2.9B model (delete when done!)
./build-vulkan/rwkv_quantize --format w8a16 --threads $(nproc) \
  /home/alic-li/RWKV-Duplex/models/rwkv7-g1m-2.9b-dsh-zh-v3-merged.pth /tmp/vk_bench_w8.rwkvq

# 5. Benchmarks
F16=/home/alic-li/RWKV-Duplex/models/rwkv7-g1m-2.9b-dsh-zh-v3-merged.pth
W8=/tmp/vk_bench_w8.rwkvq
./build-vulkan/rwkv_model_bench "$F16" --cmix-sparse off --batches 1,4,8,16,32,64,128,256 --prefill-tokens 128
./build-vulkan/rwkv_model_bench "$F16" --cmix-sparse no-fc --batches 1,4,8,16,32,64,128
./build-vulkan/rwkv_model_bench "$W8"  --cmix-sparse off --batches 1,4,8,16,32,64,128,256 --prefill-tokens 128
./build-vulkan/rwkv_prefill_bench "$F16" --cmix-sparse off
./build-vulkan/rwkv_prefill_bench "$W8"  --cmix-sparse off

# 6. Exact per-kernel GPU timestamp profile
RWKV_VULKAN_PROFILE=1 ./build-vulkan/rwkv_model_bench "$F16" --cmix-sparse off --batches 128
```

*(Note: verify `vulkan/modeling_rwkv7/kernels/linear/shaders/*.comp` with `glslc --target-env=vulkan1.{2,3} -O` and `spirv-val` before rebuilding.)*

---

## 5. Priority 1 — Code Cleanup Checklist (Audit & Prune First)

Before adding more optimizations, clean up dead/legacy files left over from the initial `mossimage.cpp/vulkan/` seed and superseded waves. Always confirm zero references via `git grep <name> vulkan/` first, then rebuild and run **all 3 CTest tiers**.

1. **Unreferenced `mossimage.cpp/vulkan/` seed shaders**:
   - `vulkan/modeling_rwkv7/kernels/linear/shaders/{attention_coop,attention_plain,gemm_bf16_coop,gemm_coop,gemm_plain,qk_norm_rope,row_scale}.comp`
   - `vulkan/quant/shaders/{gemm_int8_coop,gemm_int8_plain,rotate_quantize}.comp`
2. **Superseded Wave 1–18 shaders / CMake targets / pipeline cache slots to audit**:
   - `vulkan/modeling_rwkv7/kernels/linear/shaders/gemm_f16_coop_{nn,nt}_{16x32,32x64}.comp` (unused since Wave 12; `Coop16x32`/`Coop32x64` enum values in `projection.cpp` may be dead — double-check strided/Coop1 paths!)
   - `vulkan/modeling_rwkv7/kernels/linear/shaders/linear_rank_in_f16_smalln.comp` (replaced by CoopMat/CM2)
   - `vulkan/quant/shaders/w8a16_gemm_coop_128.comp` (check if still wired or dead)
   - `linear_wagv_rank_out_cm2_64x64` (kept in CMake/cache but disabled for `M >= 48` because it was 1.63× slower than CoopMat1)
   - `w8a16_dequant_nk.comp` / `w8a16_scale_f32_to_f16.comp` (only referenced by `RWKV_W8A16_DEQUANT_MIN_M`, which lost to Coop1 — decide whether to keep as debug knob or delete)
   - `Rkv3WayPC` in `gemm_f16_coop_nt_3way.comp` / `gemv_f16_nk_3way.comp`: currently carries `splits`/`partial` padding fields only used by CM2 (keep structs identical at 96 B, or document clearly).
   - Check `vulkan/modeling_rwkv7/backend/runtime_compat.cpp` and `projection.cpp` for any unused helpers or redundant spec-const combinations.

---

## 6. Priority 2 — High-ROI Optimization Roadmap

### Gap A: `W8A16 b=16/32` (`5.99/6.66 ms` vs CUDA `3.03/3.57 ms`, 50.6–53.6% CUDA) — **BIGGEST Remaining Gap**
- **Why**: `select_w8_tile()` switches from `w8a16_gemv` (`M <= 12`) to `w8a16_gemm_coop_small` (`32x64`, `BK=32`, 128T) at `M=16`, making W8A16 **slower than FP16** (`5.93/6.29 ms`) despite half the weight bytes!
- **Next steps**:
  1. Run `RWKV_VULKAN_PROFILE=1` on `W8 b=16` and `W8 b=32` (not profiled in Wave 19).
  2. Add a fused **W8A16 `32x64` or `16x64` 3-way RKV** kernel (currently `w8a16_gemm_coop_3way` is `64x64`, wasting 75% M-padding at `M=16`!).
  3. Test extending `w8a16_gemv` to `M <= 16` (or `M_ROWS=8`) and/or adding a **double-buffered `BK=64` `32x128` Coop1 W8A16** tile with exact `i8x2_to_h2`.

### Gap B: `FP16 dense b=128` (`8.76–9.14 ms` vs CUDA `6.35 ms`, ~2.4 ms gap) & `FP16 b=64` (`7.07 ms` vs `5.23 ms`)
- Cold-DRAM non-zero micro-benchmarks proved individual CM2 GEMMs already match/beat CUDA (`ffn_val_128`: `40.46 us` vs CUDA `43.75 us`; `att_out_128`: `12.21 us` vs CUDA `17.5 us`; `ffn_key_128`: `44.84 us`).
- **Remaining ~2.4 ms overhead breakdown & targets**:
  1. **Barrier overhead (~450–500 full compute barriers/step)**: test **`VK_KHR_synchronization2`** (`vkCmdPipelineBarrier2` with tighter scope/access flags) and batch disjoint dispatches via `dispatch_no_barrier` (e.g., independent `rank_in` / `norms` / `elementwise` / `shift_state`).
  2. **`att_lowrank_out` (`0.60 ms` vs CUDA `0.31 ms`)**: profile and tighten `linear_wagv_rank_out_coop` (or test fused CM2 low-rank without global loads inside `coopMatPerElementNV` by staging `v_res` in shared memory or splitting residual epilogue).
  3. **`wkv_fp16_one_fused` (`1.23 ms` vs CUDA `1.04 ms`)**: check occupancy, register count, and `sg=32` `subgroupShuffle` / barrier elimination in `rwkv7_wkv_fp16_one_fused.comp` (keep portable fallback for `sg != 32`).
  4. **Split-K reduction (`gemv_f16_reduce` + `gemv_f16_reduce_3way`)**: measure exact cost at `b=128` and test multi-element unroll or fused epilogue/cooperative reduction where profitable.

### Gap C: `FP16 prefill_bench 1024` (`87.81–88.68 ms` vs CUDA `82.80 ms` — **only ~5 ms behind CUDA!**)
- Top non-GEMM prefill costs:
  1. `wkv_fp16_v2_splitv`: `57.52 ms / 4 = 14.38 ms` (only `80 WGs` on 188 SMs for `B=1, H=40`!). Test **4-way V split** (`gy=4, local_size_x=16`? Caution: sub-warp — better: 4-way K/V or chunk-parallel / `T=128` pipelining) to double SM occupancy from 80 -> 160 WGs.
  2. Remaining elementwise/norm/mix (`add_ln_f16` 10.37, `tmix_lnx_rkvres_xg` 7.20, `tmix_mix6` 6.74, `update_shift_state_last` 6.01, `tmix_kk_a_gate` 5.10, `elementwise_add_vec` 4.99, `cmix_mix` 4.99 -> ~45 ms total / 4 = ~11 ms per 1024-tok prefill!): fuse prefill `add_ln + tmix_mix6`, `add_ln + cmix_mix`, and cut barriers!

### Gap D: `FP16 b=1/4` (`4.67/5.47 ms` vs CUDA `3.96/4.29 ms`)
- `gemv_f16_kn_f16_m1` (`1.23 ms/s`) currently uses 8B `f16vec4` loads — test 16B `uvec4` loads (keep `COLS_PER_WG=512, local_size_x=128`).
- Check `gemv_f16_nk` & `gemv_f16_kn` `b=4` (`m_cnt==4`) register pressure and variance (`5.47 vs 6.11 ms` across runs).

### Minor Accuracy Follow-Up
- W8A16 greedy prompt #1 consistently diverges at token 34 (`33/64`), while prompts #2/#3 are `64/64` and 235-row logits match **235/235 argmax** (FP16 is 234/235 solely on CUDA exact tie `cu_gap=0.00000`). Likely a near-tie FP32 accumulation order flip in `quant_reduce` or `linear_wagv_rank_in_cm2` (test `RWKV_VULKAN_LR_CM2=0` to isolate).

---

## 7. Hard-Won Pitfalls — DO NOT REPEAT

1. **CM2 `16x64` tiles (`BM=16, BN=64, BK=64, WG=128`)**: Compile cleanly and return `VK_SUCCESS` on RTX PRO 6000 Blackwell (`driver 620.73.04`), yet **SILENTLY OUTPUT ALL ZEROS**. Never use `BM=16` in CM2.
2. **Multi-path `gl_CooperativeMatrixClampModeUndefinedNV` branching in CM2 shaders**: Causes **1.4×–2.9× slowdown** across ALL tiles because NVVM loses TMA/workgroup-scope pipelining. Always keep CM2 shaders **single-path `gl_CooperativeMatrixClampModeConstantNV`**.
3. **Blackwell 188-SM wave quantization for `WG=256` CM2 tiles (1 CTA/SM)**: `ceil_div(188, 80) = 3 -> 240 WGs` triggers 2 waves (+35–60% slower!). Always use **floor division** `188 / base_wgs` for `WG=256` CM2 tiles (`160 WGs` = 1 wave).
4. **Zero-filled buffers in micro-benchmarks**: Blackwell hardware compresses all-zero DRAM pages, giving fake TB/s numbers. Always fill cold-DRAM micro-bench weight buffers with **non-zero incompressible FP16 data** and rotate across **>5× L2 (>500 MiB)**.
5. **`RWKV_W8A16_DEQUANT_F16_MIN_M` / `RWKV_W8A16_DEQUANT_MIN_M` and W8A16 CM2 (`OpCooperativeMatrixConvertNV`)**: Both lost decisively to default fused CoopMat1 `i8x2_to_h2`.
6. **`linear_wagv_rank_out_cm2_64x64` at `M >= 48`**: 1.63× slower than CoopMat1 due to global loads inside `coopMatPerElementNV`.
7. **`gemv_f16_kn.comp` `COLS_PER_WG=128`**: Regressed `FP16 b=1/4`; keep `COLS_PER_WG=512, local_size_x=128`.
8. **`atexit` NVVM teardown hooks**: Do NOT remove the `std::call_once` `std::atexit(&atexit_shutdown_vulkan)` registrations (especially the `"cm2"` trigger) in `runtime_compat.cpp`, or CM2 exits will crash with `NVVM compilation failed: pure virtual method called` (`rc=134`).
9. **W8A16 `b=256` Split-K target**: Capping Coop1 `64x128` `kTargetWgs` from `280` down to `188` and extending `w8a16_gemm_coop_3way` to `M <= 256` regressed `W8 b=256` from `12.08 -> 13.55 ms` (profile `371.94 -> 379.82 ms`). Keep `kTargetWgs=280` and `coop_3way M<=128`.

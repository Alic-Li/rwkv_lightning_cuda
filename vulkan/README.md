# Vulkan Backend

Full-featured native Vulkan compute inference backend mirroring `hip/`'s layout and decoupling, so upper layers (`src/inference/*`, `src/server/*`, `src/miss/adapter.cpp`, `quant/modeling/rwkv_quantized.cpp`) run unchanged via `RWKV_USE_VULKAN` and `rwkv/vulkan/runtime_compat.hpp`.

Seeded from `AIGCPP/mossimage.cpp/vulkan/` (Apache-2.0, see [NOTICE](NOTICE) and root [LICENSE](../LICENSE)). Bundled Khronos Vulkan headers in `third_party/include/` are Apache-2.0.

## Standalone inference bundle

See [release packages](../docs/releasing.md#vulkan-x64-inference-packages) for Linux and Windows x64.
For a local build, configure as below with Drogon and SQLite available, then run
`cmake --build build-vulkan --config Release --target bundle_rwkv_lighting_cuda`.
Place one `.pth` or `.rwkvq` file under `build-vulkan/bundle/` and run `start.sh` or `start.cmd` there.
Linux bundles include the Vulkan loader when available at build time. Windows uses the system loader.
Both require a compatible Vulkan driver.

macOS on Apple Silicon requires KosmicKrisp. The bundle includes the loader and driver.
For local builds the backend looks for `libkosmickrisp_icd.json` under
`/usr/local/share/vulkan/icd.d` and `/opt/homebrew/share/vulkan/icd.d`. Set
`VK_DRIVER_FILES` to the full manifest path for a custom install. Check for
`driver=KosmicKrisp` in the startup log. See the [M5 W8A16 measurements](doc/apple-m5-w8a16.md)
for the workload, accuracy checks and timings.

## Apple Silicon W8A16 projections

The native Vulkan backend can share device slabs with Metal. Check the
startup line for `metal_matmul=1(mpp)`, `metal_matmul=1(simdgroup)` or
`metal_matmul=0`. This reports the available pipeline. Individual projections
can still run on Vulkan. macOS builds use Objective-C++ and the Metal and
Foundation frameworks. Shaders compile at runtime, so the standalone Metal
compiler is unnecessary.

* `auto` selects Metal 4 MPP on Apple GPU family 10 with a compatible SDK,
  runtime and shared heap import. The M5 policy uses it from 48 projection
  rows (batch × tokens). Smaller decode batches keep Vulkan graph replay.
  The simdgroup fallback starts at 128 rows in auto mode. This fallback
  threshold is provisional on older Apple GPUs.
* `RWKV_VULKAN_METAL_MATMUL_MODE=mpp` or `simdgroup` selects a specific
  pipeline from eight rows for crossover tests. If the requested pipeline
  is unavailable, the backend uses Vulkan.
* `RWKV_VULKAN_DISABLE_METAL_MATMUL=1` takes precedence. It and
  `RWKV_VULKAN_METAL_MATMUL_MODE=off` skip extension enablement, shared
  heaps and Metal compilation. Combine with `RWKV_VULKAN_DISABLE_VK14=1`
  to test the pure Vulkan 1.2 path on a Mac.

KosmicKrisp 1.4.370 advertises import of `MTLHeap` for device-address buffers.
The allocator places a shared `MTLBuffer` at offset zero and imports its heap
through `VK_EXT_external_memory_metal`. Vulkan and Metal use the same bytes.
An unsupported import or an operand outside a shared slab selects the
existing Vulkan kernels. Explicit Split-K requests also stay on Vulkan.

For eligible W8 forwards the backend runs eagerly. It waits for the stream's
Vulkan work before each Metal batch and waits for Metal completion before
resuming Vulkan. Any projection encountered inside an existing Vulkan capture
records Vulkan commands. R/K/V share one Metal submission. Contiguous W8
forwards from 128 rows can include FP16 rank-in in that submission. Dense
FFN key and value share a second submission with a buffer barrier. Sparse
pre-activation FFN still uses the Vulkan value kernel. See the
[measurements and numerical comparison](doc/apple-m5-w8a16.md) before
selecting an override.

## Vulkan API selection

The backend checks the loader and each physical device at startup. When both
support Vulkan 1.4 it requests the supported features, resolves
`vkCmdPipelineBarrier2` per device and uses storage-buffer barriers between
compute dispatches. Transfer barriers retain their broader scopes. On older
drivers the standard Tier 3 shaders and barriers work with Vulkan 1.2.
Tier 2 uses SPIR-V 1.5 and can request full 32-lane subgroups through
`VK_EXT_subgroup_size_control` on Vulkan 1.2 or core Vulkan 1.3.

The startup field `api` reports the physical device version. `vk14` reports
the active runtime path, `sync2` the resolved barrier function, `fma16` the
enabled optional `VK_KHR_shader_fma` FP16 feature and `hints` the availability
of shader expect/assume with maintenance4. W8 dots accumulate in FP32 in
both modes. A Vulkan 1.4 shader handles complete unsplit 64×64 W8 tiles when
the device and compiler support it. CMake probes `glslc` and retains the 1.2
shader if the newer target or GLSL extension is unavailable.

Set `RWKV_VULKAN_DISABLE_VK14=1` before starting the process for a strict
Vulkan 1.2 comparison. This retains Tier 2 on capable devices and excludes
Tier 1 CM2 shaders, which require Vulkan 1.3.
To select Tier 3 independently of the API version, set
`RWKV_VULKAN_DISABLE_COOP=1`.

```sh
RWKV_VULKAN_DISABLE_METAL_MATMUL=1 ./build-vulkan/rwkv_model_bench "$MODEL" --cmix-sparse off --batches 1,8,32,64
RWKV_VULKAN_DISABLE_METAL_MATMUL=1 RWKV_VULKAN_DISABLE_VK14=1 ./build-vulkan/rwkv_model_bench "$MODEL" --cmix-sparse off --batches 1,8,32,64
```

## Build & Test

```sh
cmake -S . -B build-vulkan -G Ninja -DRWKV_GPU_BACKEND=VULKAN -DCMAKE_BUILD_TYPE=Release -DRWKV7_STATE_TUNING=OFF
cmake --build build-vulkan -j$(nproc)
ctest --test-dir build-vulkan --output-on-failure
# Verify Tier 2 portable CoopMat1 fallback (disables VK_NV_cooperative_matrix2):
RWKV_VULKAN_DISABLE_COOP2=1 ctest --test-dir build-vulkan --output-on-failure
# Verify the Vulkan 1.2 API and shader fallback:
RWKV_VULKAN_DISABLE_VK14=1 ctest --test-dir build-vulkan --output-on-failure
# Verify Tier 3 independent of the runtime API:
RWKV_VULKAN_DISABLE_COOP=1 ctest --test-dir build-vulkan --output-on-failure
```

- Requires `glslc` (compiles GLSL `.comp` shaders to embedded `.spv.inc` SPIR-V arrays) and Vulkan headers (`vulkan/vulkan_core.h`, found from `VULKAN_SDK`, `/usr/include`, or `vulkan/third_party/include`).
- Loads `libvulkan.so.1` / `vulkan-1.dll` dynamically at runtime (no hard link dependency on Vulkan loader).
- Automatically prefers discrete GPUs and excludes integrated GPUs when a discrete GPU is present (override with `RWKV_VULKAN_ALLOW_INTEGRATED=1`).
- **Integrated / UMA GPU support (Windows WDDM & Linux APUs)**: when running on an integrated GPU (such as AMD Radeon 780M `gfx1103` or Intel Arc iGPUs), BDA allocations and `cudaMemGetInfo` automatically span both the BIOS `DEVICE_LOCAL` UMA carveout and the shared GPU system memory pool (`RWKV_VULKAN_SHARED_MEM`, preferring uncached write-combined `USWC` heaps for GPU compute bandwidth). `.pth` checkpoints automatically stream in 32 MiB chunks to avoid duplicating multi-GiB weights in unified RAM, synchronous H2D transfers write directly into host-coherent slabs without staging round-trips, `HOST_CACHED` coherent staging accelerates CPU D2H readbacks, and Split-K workgroup targets scale down for integrated CU counts to avoid redundant FP32 partial DRAM traffic.

The allocator returns a shared slab to Vulkan when its last allocation is freed.
The allocator test checks that live neighbors survive partial frees and that
repeated bursts return backing memory to baseline while reusing slab slots.

Optional tests cover FP16 and W8A16 projections, TimeMix, ChannelMix, WKV decode and repeated prefill. The projection checks exercise shape and Split-K changes, three workspace sizes, aligned and offset outputs, partial tiles, empty rank groups and the value residual. The decode test compares state and outputs across batch sizes, including indexed and unaligned state. The prefill test compares logits, shift, WKV state and elapsed counters after each chunk against fresh workspaces. Pass a real model to it.

```sh
cmake --build build-vulkan --target rwkv_vulkan_memory_policy_test rwkv_vulkan_allocator_test
./build-vulkan/rwkv_vulkan_memory_policy_test
./build-vulkan/rwkv_vulkan_allocator_test
cmake --build build-vulkan --target rwkv_vulkan_fp16_projection_test rwkv_vulkan_w8a16_projection_test rwkv_vulkan_wkv_decode_test rwkv_vulkan_prefill_replay_test rwkv_vulkan_tmix_decode_test rwkv_vulkan_cmix_decode_test
# Verify low-rank projection coverage on devices with subgroups wider than 32 lanes.
./build-vulkan/rwkv_vulkan_fp16_projection_test --rank-in-only
./build-vulkan/rwkv_vulkan_fp16_projection_test
./build-vulkan/rwkv_vulkan_w8a16_projection_test
./build-vulkan/rwkv_vulkan_wkv_decode_test
./build-vulkan/rwkv_vulkan_tmix_decode_test
# --policy-only also works on a host without a GPU.
./build-vulkan/rwkv_vulkan_cmix_decode_test --policy-only
./build-vulkan/rwkv_vulkan_cmix_decode_test
./build-vulkan/rwkv_vulkan_prefill_replay_test /path/to/model.pth
./build-vulkan/rwkv_vulkan_prefill_replay_test /path/to/model.rwkvq
# Optional extended FP16 test. Requires sufficient VRAM for 256 rows and several GiB of host RAM.
./build-vulkan/rwkv_vulkan_prefill_replay_test /path/to/model.pth --state-sweep
# Compare 52 full-vocabulary decode outputs across the large projection tiles
./build-vulkan/rwkv_vulkan_prefill_replay_test /path/to/model.pth --wide-sweep
# Hash three full-vocabulary outputs per batch from 32 through 129
./build-vulkan/rwkv_vulkan_prefill_replay_test /path/to/model.pth --mid-sweep
# Hash six consecutive full-vocabulary outputs for each batch from 7 through 33
./build-vulkan/rwkv_vulkan_prefill_replay_test /path/to/model.pth --ffn-sweep
# Rotate active decode slots and hash all logits and final state tensors
./build-vulkan/rwkv_vulkan_prefill_replay_test /path/to/model.pth --indexed-sweep
# Fixed batch (1 to 256 rows). The optional step count defaults to 360.
./build-vulkan/rwkv_vulkan_prefill_replay_test /path/to/model.pth --decode-soak 128
# Use a longer run to expose late stalls. Compare digests at identical batch and step counts.
./build-vulkan/rwkv_vulkan_prefill_replay_test /path/to/model.pth --decode-soak 256 1080
# The soak test defaults to off. Measure the default model's sparse routing separately.
./build-vulkan/rwkv_vulkan_prefill_replay_test /path/to/model.pth --decode-soak 1 1080 no-fc
# Load once and run each batch from 1 through 16 with fresh state.
RWKV_VULKAN_GEMV_CACHE=1 RWKV_VULKAN_GEMM_CACHE=1 \
  ./build-vulkan/rwkv_vulkan_prefill_replay_test /path/to/model.pth --decode-soak 1-16 1080 no-fc
```

## ChannelMix sparsity

`--cmix-sparse off` disables all main-model FFN zero skipping, including compact GEMV and all-zero column reuse. The three optional weight caches are independent and disabled by default. MTP draft inference has a separate `RWKV_MTP_SPARSE` control. Leave MTP disabled for ordinary decode measurements.

The default `no-fc` (server alias `on`) uses the [same row limits as CUDA](../include/rwkv/runtime/cmix_policy.hpp). The count is the current projection's rows, including padding in a variable-length batch. A request count or the server's slot capacity alone cannot determine the path.

| Value projection | Inclusive row limit |
| --- | --- |
| FP16 | 4 for C ≤ 1024, 8 for C = 2048, otherwise 12. Multiples of 2560 with F divisible by 1024 use 32. |
| W8A16 | Same base 4/8/12. From C = 2560 the measured per-layer limits extend it to 12–64 rows on the two known 32-layer shapes, or 32 on other shapes. `RWKV_CMIX_SPARSE_2560=0` raises the extension threshold to C = 4096. |
| SB6 W4/W6 | Always dense. |

Vulkan uses the shared W8 tables, without CUDA's device-specific tune cache. Sparse kernels require subgroup ballot, C divisible by 256 and F divisible by 128 (256 for W8). Unsupported shapes stay dense. With sparsity enabled, the W8 value matrix is stored once in KN layout, also used by dense layers above their thresholds. The portable sparse kernels work without NVIDIA CM2. The compact CM2 path additionally requires finite weights. Floating-point reduction order can change generated text.

On non-cooperative GPUs, eligible W8 layers use sparse pre-activations through 64 rows.
On eligible 32-lane Tier 3 devices, aligned KN projections can read 16 bytes
per thread. From 32 rows the value projection can skip the partial buffer entirely. At 128 or
more rows and at least 2048 channels, aligned layers can skip zero entries in
the squared key tensor while retaining the dense key epilogue. Set
`RWKV_VULKAN_CMIX_MAX_ROWS` to override the automatic policy.

## Benchmarks

[Wave G](doc/WAVE_G_FINAL.md) records the Xid 13 investigation, NVIDIA command buffer workaround and Release verification. On discrete NVIDIA CM2 devices, leave `RWKV_VULKAN_SIMULTANEOUS_USE` unset to use the workaround.

[Wave B](doc/WAVE_B.md) compares default-weight FP16 decode with CUDA on the RTX PRO 6000 Blackwell. It covers 7.2B and 2.9B through B256 and reports the numerical effect of the new FFN split default.

The [RTX PRO 6000 report](doc/HTTP_7B_pro6000.md) compares Vulkan with CUDA on g1n 7.2B. The [Radeon Pro W7900 report](doc/HTTP_7B_w7900.md) compares Vulkan with HIP on g1l 7.2B. Both separate `no-fc` and `off` on the same GPU and report end-to-end latency, throughput, sampling and independent requests.

Older 7.2B Vulkan runs could skip zeros even with `off`. The 2.9B W8 comparison used `off` on both servers. These older results do not reflect current default performance.

<details>
<summary>Earlier measurements and kernel experiments</summary>

[Wave 65](doc/WAVE65.md) tunes the Tier 1 FP16 FFN value multiply without extra weight storage. With dense FFN on the 7.2B checkpoint and RTX PRO 6000 Blackwell, B97, B112 and B128 gained 4.7–4.8% over Wave 64. B128 reached 8,869 tok/s versus 9,610 on CUDA. B96 reached 97.8% of CUDA throughput with a small p95 increase. Use `--mid-sweep` to check every batch from 32 through 129.

[Wave 64](doc/WAVE64.md) tunes Tier 1 FP16 feed-forward projections on the 7.2B checkpoint without extra weight storage. On RTX PRO 6000 Blackwell with dense FFN, sustained throughput improved 1.6–2.0% at B129 and B160 and 2.6–2.7% at B193 and B224. B224 reached 10,154 tok/s versus 13,172 on CUDA. All six measured large batches remain below CUDA.

[Wave 63](doc/WAVE63.md) tunes the Tier 1 FP16 FFN at 8–64 decode rows. On the 7.2B checkpoint and RTX PRO 6000 Blackwell, Vulkan led CUDA by 4.6–8.1% across B17–32 with ordinary weights and `no-fc`. With dense FFN and ordinary weights, B48 and B64 remained 1.9% and 0.9% behind CUDA. The optional 4 GiB transpose cache brought B64 to 5,580 tok/s versus 5,538 on CUDA.

[Wave 62](doc/WAVE62.md) tunes the Tier 1 FP16 RKV and FFN value projections at 129–160 and 193–256 rows. With ordinary weights and dense FFN on the 7.2B checkpoint and RTX PRO 6000 Blackwell, B224 improved from 9,533 to 9,989 tok/s and B256 from 11,039 to 11,398 tok/s. CUDA reached 13,312 and 13,746 tok/s. The new schedules require no extra weight cache. Use `--wide-sweep` to check large-batch outputs.

[Wave 61](doc/WAVE61.md) groups WKV heads at B8–15 and specializes the low-rank projections at B8. With `RWKV_VULKAN_GEMM_CACHE=1` and `no-fc`, the 7.2B model on RTX PRO 6000 Blackwell reached 1,088 tok/s at B8 and 1,232 tok/s at B9. CUDA measured 1,079 and 1,196 tok/s. B8 is close to parity. The new schedules use the existing cache and apply only to ordinary Tier 1 FP16 decode.

[Wave 60](doc/WAVE60.md) adds an independent projection cache for Tier 1 FP16 decode at B8–16. With `RWKV_VULKAN_GEMM_CACHE=1` and `no-fc`, B12 rose from 1,392 to 1,547 tok/s on the same 7.2B model and RTX PRO 6000 Blackwell. CUDA reached 1,558 tok/s. The cache costs 6,529 MiB on this checkpoint.

[Wave 59](doc/WAVE59.md) adds an optional lossless weight cache for Tier 1 FP16 decode at B1–7. With `RWKV_VULKAN_GEMV_CACHE=1` and `no-fc`, the 7.2B model on RTX PRO 6000 Blackwell sustained 186.0 tok/s at B1 and 1,041.5 tok/s at B7. CUDA measured 151.3 and 951.4 tok/s. The cache uses an extra 6.38 GiB on this model. The full logit comparisons matched the previous Vulkan build byte for byte.

[Wave 58](doc/WAVE58.md) fuses existing two-part FP32 reductions into the next normalization at B97–128 and B256 for the 4096-wide Tier 1 FP16 decode path. An opt-in split at B129–255 can change token selection. With this option and ordinary weights, B192 on the 7.2B checkpoint and RTX PRO 6000 Blackwell rose from 9,090 to 10,133 tok/s. CUDA reached 12,088 tok/s.

[Wave 57](doc/WAVE57.md) tunes the Tier 1 FFN and RKV projections at 161–256 rows. On the 7.2B checkpoint and RTX PRO 6000 Blackwell, B256 sustained 11,061 tok/s with ordinary FP16 weights and 11,347 tok/s with the optional 4 GiB cache. CUDA reached 13,841 tok/s. All three runs used `--cmix-sparse off`.

[Wave 56](doc/WAVE56.md) tunes the Tier 1 FFN value and FP32 vocabulary output projections above 128 rows. On the 7.2B checkpoint and RTX PRO 6000 Blackwell, sustained throughput with ordinary weights and `--cmix-sparse off` improved 6.0% at B129 and 4.5% at B160. CUDA still led at both sizes.

[Wave 55](doc/WAVE55.md) tunes Tier 1 FP16 projections at B33–96. On the 7.2B model with the optional 4 GiB FFN transpose cache, two B64 runs sustained 5,575–5,576 tok/s with `--cmix-sparse off`. CUDA measured about 5,538 tok/s. CUDA still led at B80 and B96.

[Wave 54](doc/WAVE54.md) widens the Tier 1 WAG and WAGV input tile at 16–32 and 128–256 rows and processes the FFN key in a single row tile at 193–224 rows. Both changes target FP16 models with 4096 channels and preserve the original Split-K partitions.

[Wave 53](doc/WAVE53.md) tunes the 4096-wide Tier 1 projections at B8–64 and B97–256. On the 7.2B model and RTX PRO 6000 Blackwell, sustained throughput with `off` led CUDA at B8, B16 and B24 and was within 1% at B32. CUDA led at B8 with `no-fc` and at B64 and above with `off`. The optional FFN transpose cache costs 4 GiB on this model.

[Wave 52](doc/WAVE52.md) extends FP16 FFN weight reuse to B17–32. On the 7.2B checkpoint and RTX PRO 6000 Blackwell, B1 with `no-fc` and B17 with `off` were within 0.1% of CUDA in sustained throughput. CUDA still led at B8 with `no-fc` and at B32 with `off`. See the individual reports for tail latency, test inputs and precision comparisons.

[Wave 51](doc/WAVE51.md) covers B1 TimeMix prefetch. [Wave 50](doc/WAVE50.md) covers weight reuse for B8–16 and compares both FFN modes with CUDA on the 7.2B checkpoint.

[Wave 49](doc/WAVE49.md) measures activation compaction, the single-row sparse reduction and low-rank output at small batches. See the separate `off` and `no-fc` comparisons. At the time both modes processed exact zeros with data-dependent memory traffic.

[Wave 48](doc/WAVE48.md) covers FFN weight reuse for exact zero inputs at B1–7, overlapping projections, indexed decode and CUDA comparisons. Current builds require `no-fc` for this optimization.

[Wave 47](doc/WAVE47.md) measures the FFN projection changes and the B256 slowdown beyond 360 steps. [Wave 46](doc/WAVE46.md) covers clamped tensor addressing, wider RKV tiles and sustained decode. [Wave 45](doc/WAVE45.md) covers the low-rank input optimization and full state regression. [Wave 44](doc/WAVE44.md) compares FP16 Vulkan and CUDA on the G1n 7.2B checkpoint.

The [HTTP client](test/bench_http.py) checks token counts and completion reasons. [Wave 43](doc/WAVE43.md) covers model-only decode and numerical validation.

See [Wave 28 decode measurements](doc/WAVE28.md), [Wave 27 decode measurements](doc/WAVE27.md), [Wave 26 decode measurements](doc/WAVE26.md), [Wave 25 decode measurements](doc/WAVE25.md), [Wave 24 decode measurements](doc/WAVE24.md), [Wave 23 small-batch decode](doc/WAVE23.md), [Wave 22 decode measurements](doc/WAVE22.md), [Wave 21 decode measurements](doc/WAVE21.md) and [Wave 20 prefill and numerical checks](doc/WAVE20.md).

</details>

Both `rwkv_model_bench` and `rwkv_prefill_bench` build with `-DRWKV_GPU_BACKEND=VULKAN`:

```sh
./build-vulkan/rwkv_model_bench /path/to/model.pth --cmix-sparse off --batches 1,4,8,16,32,64,128 --prefill-tokens 128
./build-vulkan/rwkv_model_bench /path/to/model.rwkvq --cmix-sparse off --batches 1,4,8,16,32,64,128 --prefill-tokens 128
./build-vulkan/rwkv_prefill_bench /path/to/model.pth --cmix-sparse off
```

## Optimization Architecture

See [AMD RDNA measurements](doc/AMD_RDNA.md) for the W7900 decode and
prefill tables, KHR tile selection and the Tier 3 fallback. Devices with
a default subgroup of 64 can use wave32 pipelines when compute subgroup
size control supports 32 lanes.

- **3-Tier Runtime Compatibility Architecture (Linear / GEMM / GEMV, FP16 & W8A16)**:
  - **Tier 1** uses workgroup-scope `VK_NV_cooperative_matrix2` where supported. The [projection dispatcher](modeling_rwkv7/kernels/linear/projection.cpp) selects matrix tiles, three-way RKV, low-rank projections and Split-K counts. [CMake](modeling_rwkv7/CMakeLists.txt) lists the compiled variants. W8A16 CM2 is opt-in via `RWKV_VULKAN_W8_CM2=1`.
  - **Tier 2 — Portable Vulkan 1.2+ `VK_KHR_cooperative_matrix`** (`require_subgroup_32=true`, forced via `RWKV_VULKAN_DISABLE_COOP2=1`): 2-stage double-buffered `shared uvec4` tiles (`64x64x32`, `64x128x32`, `128x128x32`) with `fast_k32` incremental-pointer `LDG -> HMMA -> STS` software pipelining, L2 CTA swizzling (`BAND=8`), Split-K with vectorized reducers (`gemv_f16_reduce`, `quant_reduce`), fused 3-way R/K/V dispatch (`gemm_f16_coop_nt_3way`, `w8a16_gemm_coop_3way`), the default fused W8A16 `i8x2_to_h2` CoopMat1 path, and SB6 W4/W6 `asym_gemm_coop`.
  - **Tier 3 — Non-cooperative compute with a Vulkan 1.2 baseline** (when cooperative matrix is unavailable or `RWKV_VULKAN_DISABLE_COOP=1`): portable subgroup-size GEMV (`gemv_f16_{nk,kn,nk_3way}`, `w8a16_gemv[_3way]` with `uvec4` 16B loads, exact `i8x2_to_h2`, and `M_ROWS=1/4` spec constants) and tiled `64x64x32` register-blocked GEMMs (`gemm_f16_tiled`, `w8a16_gemm`).
    - Devices with 32-lane subgroups, half arithmetic and storage, at least 128 threads per workgroup and 8 KiB of shared memory are eligible for tiled WAG(V) and blocked W8 projections, including grouped R/K/V. W8 additionally requires int8 arithmetic and storage. The blocked kernels use 8, 12, 16, 24, 32, 40, 48 or 64 rows. W8 Split-K uses GEMM/GEMV targets of 80/64 workgroups on integrated GPUs and stops splitting GEMM at 40 blocks. Apple Tier 3 retains 128/128 and a 120-block cutoff. Discrete GPUs use 280/188 (280/280 on tiled Tier 3) and a 120-block cutoff. K and workspace limits still apply.
    - The 8-row WAG(V) output kernel preserves FP32 activation precision for aligned batches of 16, 24 and 32 with supported ranks, subgroup shuffle and arithmetic, 256 threads and 144 bytes of push constants. Other shapes retain the existing paths.
  - **W8A16 decode** on NVIDIA switches from NK GEMV to KHR at 5 rows when both dimensions are at least 3072, or 9 rows for smaller projections. For K divisible by 32 and N divisible by 64, [the wide kernel](quant/shaders/w8a16_gemm_coop_wide.comp) handles KN and larger NK grids, including grouped R/K/V through 256 rows. Split-K uses the physical grid and the available FP32 workspace. See [Wave C measurements](doc/WAVE_C_W8A16.md).
  - **Fused `ffn_key + ReLU²`**: `RELU_SQ` specialization constant applied in FP32 epilogue (skipped when adapters are attached).
  - **Fused low-rank (`wag`/`wagv`)**: `linear_wagv_rank_in_cm2` / `linear_wagv_rank_out_cm2` (Tier 1) and `linear_wagv_rank_{in,out}_coop` (Tensor Core) with Split-K (`linear_wagv_rank_in_reduce`) and fused `PREACT` (`tanh`/`sigmoid`), plus vectorized `linear_wagv_rank_{in,out}_f16` for small batches.
  - **Head fusion**: FP16 `head` projects directly to FP32 logits via `rwkv7_v3a_linear_f16_orig_f32out_launch`.
- **Kernel Fusions & Vectorization**:
  - **3-in-1 fused decode WKV7**: `rwkv7_wkv_fp16_one_fused` fuses `tmix_kk_a_gate` + WKV7 `T=1` + `tmix_lnx_rkvres_xg` (16B `uvec4` state staging into bank-padded SMEM, exact FP16 FMA order and `rotator1` dither).
  - **Prefill WKV7 `SPLIT_V` pipelining**: `rwkv7_wkv_fp16_v2` uses subgroup shuffle for the first dot product and a 512-byte shared array for packed B/K/W/R coefficients when `SPLIT_V && gl_SubgroupSize == 32`. Other shapes keep the portable workgroup path. The long-sequence W0 addition explicitly rounds to FP16.
  - **Residual fusion** lets add + layer norm consume two, four or five FP32 partial planes on eligible paths. [SplitKResidual](modeling_rwkv7/include/split_k.hpp) tracks the workspace address and plane count. Each reduction preserves the standalone addition order and intermediate FP16 rounding.
  - **Shift updates** for uniform prefill run inside the two mix kernels. The invocation reading the previous shift replaces it with the final token when state updates are enabled.
  - **Fused norm+mix**: `add_layer_norm_tmix_mix6_f16` enabled for `T == 1 && B <= 512`; single-read register-cached `uvec4`/`uvec2` vector paths across normalization, mixing, and `rwkv7_elementwise` (specialized by `SPEC_OP`).
  - **SB6 W4/W6**: fused `asym_gemm_coop` (`vulkan1.2`) preserving exact IEEE binary16 bit-level rounding.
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
| `RWKV_VULKAN_SHARED_MEM` | `auto` (`1` on integrated/UMA, `0` on discrete) | Allow BDA slabs and `cudaMemGetInfo` budget queries to spill past small BIOS UMA carveouts into shared GPU system memory (`0`/`1`/`auto`) |
| `RWKV_PTH_CHUNK_LOAD` | `auto` (`1` on integrated/UMA, `0` on discrete) | Stream `.pth` tensors in 32 MiB chunks during weight load instead of reading the entire archive into host RAM at once (`--chunk-load` CLI flag always enables streaming) |
| `RWKV_VULKAN_METAL_MATMUL_MODE` | `auto` | Apple only. Select `auto`, `mpp`, `simdgroup` or `off` as described above. |
| `RWKV_VULKAN_DISABLE_METAL_MATMUL` | `0` | Set `1` for pure Vulkan on Apple Silicon. |
| `RWKV_VULKAN_DISABLE_VK14` | `0` | Set `1` to cap the runtime at Vulkan 1.2 and disable synchronization2 and 1.4 shaders |
| `RWKV_VULKAN_DISABLE_COOP2` | `0` | Set `1` to disable Tier 1 `VK_NV_cooperative_matrix2` and use Tier 2 `VK_KHR_cooperative_matrix` |
| `RWKV_VULKAN_DISABLE_COOP` | `0` | Set `1` to disable all cooperative-matrix paths (`coop_mat2` & `coop_f16`) and force Tier 3 without capping the API version |
| `RWKV_VULKAN_FFN_SPLIT_K` | `2` | Tier 1 decode uses two K partitions for eligible dense 16384 → 4096 FFN value projections at B129–255 with either weight layout. Set `1` before startup to restore the previous FP32 summation order for those batches. See [accuracy](doc/WAVE_B.md#accuracy). |
| `RWKV_VULKAN_GEMM_CACHE` | `0` | Set `1` before loading a 4096-wide FP16 PTH model for Tier 1 B8–16 decode. The loader checks for room for the cache plus a 4 GiB reserve. Can be enabled together with the B1–7 cache. See [eligibility](doc/WAVE60.md) and [measurements](doc/WAVE61.md). |
| `RWKV_VULKAN_GEMV_CACHE` | `0` | Set `1` before loading a 4096-wide FP16 PTH model for Tier 1 B1–7 decode. Keeps the original weights for fallback. Requires room for the cache plus a 4 GiB reserve. See [eligibility and measurements](doc/WAVE59.md). |
| `RWKV_VULKAN_FFN_TRANSPOSE` | `0` | Set `1` before loading the 4096-wide FP16 PTH model to cache transposed FFN value weights for Tier 1 decode at B33–256. Uses an extra 128 MiB per layer. See [memory requirements](doc/WAVE53.md#optional-ffn-cache) and [dispatch](doc/WAVE55.md#dispatch). |
| `RWKV_VULKAN_LR_CM2` | `1` | Enable `VK_NV_cooperative_matrix2` low-rank `wag`/`wagv` projections (`0` falls back to CoopMat1) |
| `RWKV_VULKAN_W8_CM2` | `0` | Opt-in `VK_NV_cooperative_matrix2` W8A16 path (`0` uses faster default CoopMat1 `i8x2_to_h2` path) |
| `RWKV_W8A16_DEQUANT_MIN_M` | `0` | Diagnostic override for eligible projections at or above this row count. Unpack to FP16, project to FP32, then apply scales. |
| `RWKV_VULKAN_GRAPHS` | `1` | Enable graph replay for decode and eligible 128-token prefill chunks |
| `RWKV_VULKAN_PROFILE` | `0` | Set `1` for per-pipeline GPU timestamp profiling (`VkQueryPool`, auto-disables graphs, dumps top 30 on exit) |
| `RWKV_VULKAN_ASYNC_DECODE` | `1` | Enable asynchronous decode submissions |
| `RWKV_VULKAN_DECODE_POLL` | `0` | Opt into [predictive sleep and up to 100 µs of polling](doc/WAVE38.md) for synchronous decode on Linux with discrete NVIDIA GPUs. `RWKV_VULKAN_DISABLE_DECODE_POLL=1` overrides it. Async serving uses ordinary waits. |
| `RWKV_VULKAN_SIMULTANEOUS_USE` | automatic | Defaults to `1` on discrete NVIDIA devices using CM2, otherwise `0`. Applies to eager and captured compute. Explicit `1` also works on other discrete NVIDIA tiers. Explicit `0` restores the recording mode that triggered [Xid 13](doc/WAVE_G_FINAL.md) on driver 620.73.04. |
| `RWKV_VULKAN_SPARSE_PARTIALS` | auto | FP16 tile-parallel reduction on supported shapes through B8. Set `0` to use single-pass sparse kernels. |
| `RWKV_VULKAN_SPARSE_MAX_ROWS` | unset | Optional lower cap on the shared per-layer limits. Zero disables sparse routing. This cannot override `--cmix-sparse off`. |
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
  - `linear/` — [projection dispatch](modeling_rwkv7/kernels/linear/projection.cpp), [optional packed weights](modeling_rwkv7/kernels/linear/packed_projection.cpp), [CM2 multiply](modeling_rwkv7/kernels/linear/shaders/cm2_product.glsl), portable GEMM and GEMV, Split-K reducers and low-rank shaders
- `modeling_rwkv7/adapters/` — `table.cpp`, `miss/miss_kernels.cpp`, `nora/nora_kernels.cpp` + shaders
- `modeling_rwkv7/mtp/` — OpenMOSE MTP (`weights.cpp`, `kernels.cpp`, `attention.cpp`, `drafter.cpp`, `speculative_decode.cpp` + 14 shaders)
- `quant/` — W8A16 (`rwkv_quantized.cpp`, opt-in CM2 `w8a16_gemm_cm2[_3way]`, default coopmat `w8a16_gemm_coop[_64x64|_small|_narrow|_wide|_3way]`, `w8a16_gemv[_3way]`, `w8a16_gemm`, `quant_reduce`) and SB6 W4/W6 (`rwkv_asym_a16.{cpp,vk.hpp}`, `asym_gemm_coop`, `asym_linear`)
- `sampling.{h,cpp}` + `shaders/sampling/` — Albatross GPU sampling (pure Vulkan 1.2 16-way radix top-k/top-p)
- `rwkv7_fast_v4.cpp` — `ModelBackend` entry points
- `third_party/include/` — pure Khronos Vulkan C headers (`vulkan/`, `vk_video/`, Apache-2.0)
- `test/` — projection, mixing, state and replay tests, plus [completion benchmarks](test/bench_http.py) and [batch streaming latency](test/bench_stream.py)
- `doc/` — backend handoff and benchmark reports

# Wave 61 · Grouped WKV and low-rank projections for cached decode

2026-12-28 · RTX PRO 6000 Blackwell Workstation Edition · driver 620.73.04 · Release · CUDA SM 120

## Scope

Set `RWKV_VULKAN_GEMM_CACHE=1` before loading the 7.2B FP16 checkpoint. On this GPU the [Wave 60 cache](WAVE60.md) adds 6,529 MiB of weights. Model allocations total 20,675 MiB with this cache, 27,207 MiB with both it and the [B1–7 cache](WAVE59.md), and 14,146 MiB by default. Allow additional room for state and workspace. This change adds no model buffers or switches.

The [ordinary forward pass](../modeling_rwkv7/forward/forward.cpp) passes the attention projection type to the low-rank and recurrent kernels. The new schedules require the packed GEMM projection to be active. Indexed state, adapters, verification, prefill, quantized projections, other model widths, uncached runs and Tiers 2 and 3 retain their schedules. B16 retains the single-head column kernel.

## Kernel changes

- **B8 WKV.** A 256-thread workgroup processes eight heads. One 32-lane subgroup owns a head. Each lane updates two adjacent columns. The [shader](../modeling_rwkv7/kernels/wkv/shaders/rwkv7_wkv_fp16_one_fused.comp) keeps even and odd K accumulations independent, then restores the original two sets of 32 columns for normalization. Shared coefficients and outputs are private to each head. Subgroup barriers suffice here. Misaligned state or V addresses fall back to scalar columns.
- **B9–15 WKV.** A 256-thread group processes four heads. Two subgroups own the two halves of one head and combine only their own partials. Each lane stores an updated pair of state entries during the recurrence, before GroupNorm. The [dispatcher](../modeling_rwkv7/kernels/wkv/rwkv7_wkv_fp16_v2.cpp) checks subgroup width and operations, workgroup size, shared memory, direct push constants and 64 heads per sequence. All grouped grids divide the head count exactly.
- **B8 low-rank input.** The [input shader](../modeling_rwkv7/kernels/linear/shaders/linear_wagv_rank_in_f16.comp) processes two full four-row tiles. A subgroup shares each aligned vector of eight weights across four dot products. It keeps the original K order and FP32 subgroup reduction. The [host code](../modeling_rwkv7/kernels/linear/projection.cpp) checks the 4,096-wide input and alignment before selecting this specialization.
- **B8 low-rank output.** The [output shader](../modeling_rwkv7/kernels/linear/shaders/linear_wagv_rank_out_f16.comp) assigns the long gate projection to the first grid slice and uses two columns per subgroup for long ranks. It stores each of the eight elements of an input vector in a separate 64-float row in shared memory. Adjacent lanes read adjacent values for each dot-product component. Short ranks retain their eight-lane reduction. All four pre-existing low-rank SPIR-V modules were byte-identical to the previous build.

## Sustained decode

The [soak test](../test/prefill_replay_test.cpp) used `/mnt/nvme0n1/rwkv7-g1n-7.2b-20261212-ctx65536.pth`, MT19937 seed 1380668983, 32 prompt tokens per sequence, 12 warmups and 1,080 timed synchronous calls with changing token IDs. Model loading, prefill, input generation, sampling and final readback were outside the timer. Graph replay was on. Throughput is batch size divided by mean step time. Runs were serialized. All entries used `no-fc`.

The two Vulkan columns use only the GEMM cache. Wave 60 and CUDA measurements are the same-machine [controls](WAVE60.md#sustained-decode). Each cell represents one run. CUDA used the same timing loop with the CUDA runtime. B16 is a control.

| Batch | Wave 60 tok/s | Wave 61 tok/s | Gain | CUDA tok/s | vs CUDA | Mean ms | p95 ms |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | 999.90 | 1,088.37 | +8.85% | 1,079.18 | +0.85% | 7.35042 | 7.45236 |
| 9 | 1,132.55 | 1,232.21 | +8.80% | 1,195.87 | +3.04% | 7.30397 | 7.40763 |
| 10 | 1,314.73 | 1,369.63 | +4.18% | 1,318.01 | +3.92% | 7.30125 | 7.44479 |
| 11 | 1,441.11 | 1,492.76 | +3.58% | 1,437.64 | +3.83% | 7.36888 | 7.45901 |
| 12 | 1,547.47 | 1,616.82 | +4.48% | 1,558.47 | +3.74% | 7.42196 | 7.55078 |
| 13 | 1,633.75 | 1,741.81 | +6.61% | 1,358.45 | +28.22% | 7.4635 | 7.55158 |
| 14 | 1,744.50 | 1,853.09 | +6.22% | 1,460.16 | +26.91% | 7.55496 | 7.63574 |
| 15 | 1,830.80 | 1,947.83 | +6.39% | 1,558.97 | +24.94% | 7.70089 | 7.83557 |
| 16 | 2,045.14 | 2,048.39 | +0.16% | 1,675.08 | +22.29% | 7.81101 | 7.90808 |

**B8 is near parity.** Grouped WKV alone reached 1,060.57 tok/s. Three additional runs with the new low-rank shaders reached 1,089.98, 1,090.47 and 1,088.53 tok/s. Three fresh CUDA runs reached 1,079.21, 1,079.00 and 1,079.21 tok/s. The additional Vulkan runs preceded the final restriction to cached ordinary decode and used the same B8 shaders. Without caching, testing the low-rank prototype yielded 961.99 tok/s versus 964.13 for the original route. The final build with both caches disabled reached 962.06 tok/s.

**Both caches enabled.** A temporary harness called the same soak function for each batch in ascending order on one loaded model. The test now accepts `--decode-soak 1-16 1080 no-fc` to reproduce this loop. Each size started with fresh state and the same RNG seed. CUDA controls for B1–7 came from [Wave 59](WAVE59.md#sustained-decode). All 16 final digests matched their respective earlier Vulkan controls. The range CLI was checked separately with only the GEMM cache at B8–9, yielding 1,089.36 and 1,230.26 tok/s and the same final digests.

| Batch | Vulkan tok/s | CUDA tok/s | vs CUDA | Mean ms | p95 ms |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 185.51 | 151.30 | +22.61% | 5.39042 | 5.43735 |
| 2 | 344.72 | 290.24 | +18.77% | 5.80183 | 5.91591 |
| 3 | 495.42 | 427.89 | +15.78% | 6.05546 | 6.22966 |
| 4 | 654.29 | 561.82 | +16.46% | 6.11346 | 6.20866 |
| 5 | 781.41 | 694.38 | +12.53% | 6.3987 | 6.56633 |
| 6 | 917.61 | 823.55 | +11.42% | 6.53871 | 6.64912 |
| 7 | 1,032.64 | 951.43 | +8.54% | 6.77876 | 6.97929 |
| 8 | 1,080.59 | 1,079.18 | +0.13% | 7.40334 | 7.59538 |
| 9 | 1,228.33 | 1,195.87 | +2.71% | 7.327 | 7.5354 |
| 10 | 1,364.43 | 1,318.01 | +3.52% | 7.32909 | 7.52734 |
| 11 | 1,481.53 | 1,437.64 | +3.05% | 7.42477 | 7.6157 |
| 12 | 1,605.73 | 1,558.47 | +3.03% | 7.47326 | 7.71151 |
| 13 | 1,732.95 | 1,358.45 | +27.57% | 7.50166 | 7.60281 |
| 14 | 1,838.84 | 1,460.16 | +25.93% | 7.6135 | 7.81067 |
| 15 | 1,925.06 | 1,558.97 | +23.48% | 7.79197 | 8.0258 |
| 16 | 2,025.15 | 1,675.08 | +20.90% | 7.90063 | 8.13826 |

A separate short experiment tried grouped WKV at B17–256 with the FFN transpose cache and `off`. It used eight warmups and the median of 28 fixed-input steps. At B64 the original kernel took 11.45–11.49 ms, the four-head column kernel 11.55 ms and the eight-head pair kernel 11.68 ms. The larger grids showed no consistent improvement. The [larger-batch gaps](WAVE58.md) remain open.

## Precision and compatibility

The [WKV test](../test/wkv_decode_test.cpp) now compares 136 cases per tier, including B7–16 with 64 heads and separate unaligned state and V cases at B8. It compares outputs and recurrent state against independent rows of a B65 launch and checks unused slots. The [FP16 projection test](../test/fp16_projection_test.cpp) covers B8 rank-in at ranks 128, 128, 480 and 96 with guards, the two-column output against an independent grid, and an in-place value residual.

For each batch B8–16, SHA-256 of the final logits, shifts, WKV and elapsed counters matched Wave 60 after the sustained run. At B8, another diagnostic compared the first 96 bits of the SHA-256 of logits and shifts after prefill and after each of 1,092 decode calls, plus WKV at the final step. All comparisons matched.

For both `off` and `no-fc`, the [Wave 60 full-vocabulary test](WAVE60.md#accuracy) read 2,112 rows of 65,536 FP32 logits across B7–17. Each file matched the previous Vulkan output byte for byte. SHA-256 was `b8bbe470ce90798f6ab123def15f03b068507fb9c6369ed4623efd64c6bd8766`. The table covers only the 1,472 rows at B8–15 in each run. Inputs were fixed. A tie means either backend gave equal scores to the two competing choices.

| Comparison | Mean cosine | Min cosine | RMS difference | Max difference | Top-1 differences | Ties among differences |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Vulkan vs CUDA A, no-fc | 0.9999997117 | 0.99999365 | 0.0076642 | 0.217205 | 6 | 1 |
| Vulkan vs CUDA B, no-fc | 0.9999997135 | 0.99999717 | 0.0076365 | 0.217205 | 7 | 4 |
| CUDA A vs CUDA B, no-fc | 0.9999998235 | 0.99999755 | 0.0055544 | 0.218750 | 1 | 1 |
| Vulkan vs CUDA, off | 0.9999997943 | 0.99999466 | 0.0065687 | 0.217205 | 7 | 3 |

At B8, the 128 rows had identical top-1 selections on Vulkan and both CUDA runs with `no-fc`. The three additional B8 CUDA `no-fc` runs produced different final digests. The [CUDA sparse FFN](../../cuda/modeling_rwkv7/kernels/mixing/sparse_ffn.cu) uses half-pair atomic additions on this path. The order of floating-point atomic operations [can differ between runs](https://developer.nvidia.com/blog/controlling-floating-point-determinism-in-nvidia-cccl/). In the two short CUDA runs, logits differed on all 800 rows at B8–12 and matched exactly on all 672 rows at B13–15. This agrees with the [sparse dispatch threshold](../../include/rwkv/runtime/rwkv7_fast_v4_common.hpp) for this model. The within-Vulkan comparisons use the previous Vulkan build as the exact reference.

With both caches requested, the indexed sweep matched the [previous digest](WAVE59.md#correctness) across 3,324 active rows and 11 state snapshots. All 191 shaders passed SPIR-V validation for Vulkan 1.3. The WKV and low-rank modules also passed for Vulkan 1.2. WKV and FP16 projection tests passed on all three tiers. CTest passed 21 runnable tests on each tier, with the MiSS and two MTP model tests skipped. Prefill replay, sync modes and W8A16 projections passed. The build retained the existing linker warning about libcrypto.so.3 and libcrypto.so.4.

## Reproduction

```sh
model=/mnt/nvme0n1/rwkv7-g1n-7.2b-20261212-ctx65536.pth
cmake --build build-vulkan --target rwkv_vulkan_wkv_decode_test rwkv_vulkan_fp16_projection_test rwkv_vulkan_prefill_replay_test
build-vulkan/rwkv_vulkan_wkv_decode_test
build-vulkan/rwkv_vulkan_fp16_projection_test
export RWKV_VULKAN_GEMM_CACHE=1
for b in 8 9 10 11 12 13 14 15 16; do
  build-vulkan/rwkv_vulkan_prefill_replay_test "$model" --decode-soak "$b" 1080 no-fc
done
export RWKV_VULKAN_GEMV_CACHE=1
build-vulkan/rwkv_vulkan_prefill_replay_test "$model" --decode-soak 1-16 1080 no-fc
build-vulkan/rwkv_vulkan_prefill_replay_test "$model" --indexed-sweep
```

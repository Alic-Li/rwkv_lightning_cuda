# Wave 57 · FP16 decode at 161–256 rows

2026-12-28 · RTX PRO 6000 Blackwell Workstation Edition · driver 620.73.04 · Release · CUDA SM 120

With ordinary weights and dense FP16 FFN, B256 reached 11,061.4 tok/s (79.9% of CUDA). The optional cache reached 11,347.1 tok/s (82.0%). CUDA still led across all four sustained batch sizes.

## Projection changes

The [Tier 1 selector](../modeling_rwkv7/kernels/linear/projection.cpp) keeps the logical projection plan and all Split-K boundaries. The changes are restricted to FP16 cooperative matrix 2 projections with 256-thread workgroups and the indicated dimensions. They leave model buffers, temporary storage and the two fallback tiers unchanged. The row count M stays dynamic. The same shapes in prefill can use these kernels.

- **FFN value at 161–192 rows.** For the direct K × N projection with K = 16,384 and N = 4,096, the [shader](../modeling_rwkv7/kernels/linear/shaders/gemm_f16_cm2.comp) computes WᵀXᵀ in a 64 × 96 FP32 accumulator. A transposed store writes the ordinary 96 × 64 output tile. The views share the original buffers, including the last partial row tile. Constant clamping applies to both loads and the store. The 128-element K step visits the original dot products in order. This route uses one partition and FP16 output. The optional N × K cache retains its existing path.
- **Three-way RKV at 193–256 rows.** The [128 × 160 shader](../modeling_rwkv7/kernels/linear/shaders/gemm_f16_cm2_3way.comp) fixes K and N at 4,096 and the partition count at one. The selector checks all three values. The 156 workgroups still cover two row tiles, 26 column tiles and three projections. The final column tile holds 96 valid columns.
- **FFN key at 225–256 rows.** With K = 4,096 and N = 16,384, the [new build](../modeling_rwkv7/CMakeLists.txt) uses 128 × 192 × 64 and two row tiles. Doubling the column width reduces the grid from 342 workgroups to 172 on this 188-SM GPU. The last column tile holds 64 valid entries. The existing activation runs on FP32 accumulators before conversion to FP16. A device with a maximum cooperative dimension below 192 keeps the previous plan.

The [Khronos GLSL extension](https://docs.vulkan.org/glslext/latest/glslext/nv/GLSL_NV_cooperative_matrix2.html) describes tensor views and addressing. The transposed multiply revisits an [earlier experiment](WAVE47.md) with a different range of M, fixed K and N, full tensor slices and the current graph recording flags.

## Kernel selection

The measurements below compare individual experiments on this GPU. Model step times use the fixed-input protocol. Isolated projections used synthetic inputs and rotating weight addresses.

- At B192 the fastest 128-thread KN value variant tested took 216.17 µs, versus 166.41 µs for a 256-thread variant in [Wave 56](WAVE56.md#choosing-kernels). Additional trials changed the K step and packed activation or weight layouts. None justified a new persistent buffer.
- Two independent RKV and rank-in dispatches with the existing barrier placement took 123.17 µs together at B224. The fastest combined shader tested took 139.51 µs. The existing dispatches remain separate.
- At B176 the original step took 20.765 ms. Fixing the dimensions and using full tensor slices brought it to 20.565 ms. Reversing the operands as well brought it to 20.419 ms. At B224 a separate transposed 64 × 96 × 128 output tile slowed the step from 23.660 to 24.208 ms. That variant was dropped.
- At B255, fixing the dimensions and partition count in RKV alone brought the step from 25.401 to 25.160 ms. Adding the wider FFN key brought it to 24.733 ms. A second combination with adjacent row tiles and different addressing measured 24.932 ms.

## Sustained decode

The [Wave 49 protocol](WAVE49.md#sustained-decode) uses a 32-token prompt per sequence, 12 warmups and 1,080 synchronous decode steps with changing token IDs on a single advancing state. Each step produces all 65,536 logits. Both backends use FP16, graph replay, ordinary weights, `--cmix-sparse off` and no MTP. Sampling, input generation, load time and final readback are excluded. Throughput uses mean step time.

| Batch | Wave 56 tok/s | Wave 57 tok/s | Change | CUDA tok/s | Vulkan / CUDA | Vulkan mean ms | Old P95 ms | New P95 ms | CUDA P95 ms |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 192 | 9,021.2 | 9,089.8 | +0.76% | 12,087.8 | 75.2% | 21.123 | 21.459 | 21.299 | 15.926 |
| 224 | 9,539.5 | 9,535.4 | -0.04% | 13,342.4 | 71.5% | 23.491 | 23.687 | 23.720 | 16.833 |
| 255 | 10,173.6 | 10,282.2 | +1.07% | 13,948.8 | 73.7% | 24.800 | 25.283 | 25.018 | 18.342 |
| 256 | 10,856.6 | 11,061.4 | +1.89% | 13,840.9 | 79.9% | 23.144 | 23.824 | 23.245 | 18.557 |

Each entry represents one run. B192 and B256 have fresh controls. B224 and B255 use the [Wave 56 measurements](WAVE56.md#sustained-decode), including the B224 CUDA result from Wave 54. Small differences, especially those below 1%, can vary between runs. The measurements cover model calls on this GPU.

B224 changed by −0.04% in the first comparison. A repeat with both binaries in this round measured 9,582.8 → 9,565.2 tok/s (-0.18%), with P95 of 23.523 → 23.533 ms.

With the [optional FFN transpose cache](WAVE53.md#optional-ffn-cache), B256 sustained 11,347.1 tok/s (82.0% of CUDA), with a mean of 22.561 ms and P95 of 22.685 ms. This costs an additional 4 GiB on this checkpoint. The option remains off by default.

## Fixed inputs

The [fixed-input sweep](WAVE49.md#fixed-input-sweep) uses the median of 60 calls after 12 warmups, with the same IDs and evolving state. Times are in milliseconds. The ascending controls come from [Wave 56](WAVE56.md#fixed-inputs) and the CUDA column from [Wave 53](WAVE53.md#fixed-inputs). The descending runs used separate processes for the previous and current binaries. B160 follows the same route in both builds and indicates run-to-run variation. A dash indicates a missing measurement.

| Batch | Old ↑ | New ↑ | Old ↓ | New ↓ | CUDA |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 160 | 18.972 | 18.810 | 18.974 | 18.992 | 14.611 |
| 161 | 20.206 | 19.805 | 20.194 | 19.884 | — |
| 176 | 20.765 | 20.428 | 20.710 | 20.461 | 14.838 |
| 192 | 21.309 | 21.077 | 21.196 | 21.009 | 16.319 |
| 193 | 22.521 | 22.300 | 22.396 | 22.317 | 15.500 |
| 208 | 23.052 | 22.853 | — | — | 16.035 |
| 224 | 23.660 | 23.495 | 23.438 | 23.367 | 16.900 |
| 225 | — | 23.731 | 24.008 | 23.701 | — |
| 240 | 24.873 | 24.355 | 24.541 | 24.208 | 17.784 |
| 255 | 25.401 | 24.817 | 25.040 | 24.638 | 18.431 |
| 256 | 23.779 | 23.201 | 23.391 | 23.048 | 18.563 |

## Verification

- The [standalone FP16 test](../test/fp16_projection_test.cpp) now places exactly representable nonzero inputs at both ends of K as well as across its midpoint. It covers B176 and B240 in addition to the dispatch boundaries. FFN key, FFN value, RKV and attention are compared to CPU references for every column, including a guard row.
- The [Wave 56 input sequence](WAVE56.md#accuracy-and-compatibility) covers B128, 129, 144, 159, 160, 161, 176, 192, 193, 224, 225, 255 and 256. Four changing decode steps at each size produce 9,608 rows of 65,536 FP32 logits. Ordinary and cached Vulkan outputs matched the previous build byte for byte. SHA-256 remained `0de2308277bae1ca184ba40ba52601ee6cc0269032bf7e4c0851bb7ad69d7867`.
- Against CUDA all compared values were finite. Mean row cosine was 0.99999932 and minimum cosine was 0.99945702. Top-1 matched on 9,573 rows. Seven of the 35 differences involved a tie on at least one backend. This is the same result as Wave 56.
- A temporary build of the [indexed sweep](../test/prefill_replay_test.cpp) used the batch list `{161, 193, 225}` in both builds. Each step rotates the assignment of sequences to slots within a state of capacity B + 2. All 6,948 logit rows and three final state snapshots contributed to the same digest, `7e855ca0b1b614b84f743dace570fdcae829c27fe62e16680c75e4484b632ded`. The standard indexed test retains its original list for historical comparisons.
- The ordinary state sweep reproduced `1fd53912f26a002ab83b35dbb5dc1477d28a5554c197b09880a2a59d85230f1c` on 10,832 logit rows and 39 complete state snapshots. Each sustained run reproduced its corresponding previous Vulkan digest. The sustained test reads only the final logits, shift, WKV state and elapsed counters.
- All 183 shader modules passed `spirv-val --target-env vulkan1.3`. Each tier passed its standalone FP16 test and 21 runnable CTests. One MiSS test and two MTP tests lacked fixtures. All tiers were exercised on the same NVIDIA card using [capability overrides](../README.md#build--test). AMD and Intel devices remain untested.
- The regular replay test passed 21 bitwise comparisons, 36 decode comparisons and three final state comparisons. The W8A16 test passed 4,008 projections, 108 paired GEMV comparisons and 17 residual comparisons.

## Reproduction

The checkpoint SHA-256 is `af28887bda33f82a7432e0fcdadd63a9c67ff2690936dc967696c9873cece974`. The CUDA benchmark uses the same timing loop linked against the CUDA runtime backend. The following commands use the [Vulkan Release build](../README.md#build--test).

```sh
model=/mnt/nvme0n1/rwkv7-g1n-7.2b-20261212-ctx65536.pth
cmake --build build-vulkan -j12
cmake --build build-vulkan -j12 --target rwkv_vulkan_fp16_projection_test rwkv_vulkan_prefill_replay_test rwkv_vulkan_w8a16_projection_test
unset RWKV_VULKAN_DISABLE_COOP2 RWKV_VULKAN_DISABLE_COOP RWKV_VULKAN_FFN_TRANSPOSE
test_bin=./build-vulkan/rwkv_vulkan_prefill_replay_test
./build-vulkan/rwkv_vulkan_fp16_projection_test
./build-vulkan/rwkv_vulkan_w8a16_projection_test
"$test_bin" "$model"
"$test_bin" "$model" --state-sweep
for batch in 192 255 224 256; do
  "$test_bin" "$model" --decode-soak "$batch" 1080 off
done
RWKV_VULKAN_FFN_TRANSPOSE=1 "$test_bin" "$model" --decode-soak 256 1080 off
```

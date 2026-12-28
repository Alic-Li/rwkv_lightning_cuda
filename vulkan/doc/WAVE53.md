# Wave 53 · FP16 decode projections and an optional FFN cache

2026-12-28 · NVIDIA RTX PRO 6000 Blackwell Workstation Edition · driver 620.73.04 · Release · CUDA SM 120

With `--cmix-sparse off` on both backends, Vulkan led CUDA by 12.5% at B8, 9.1% at B16 and 1.5% at B24 in sustained decode. B32 was within 1% in both tests, with opposite winners. B8 with `no-fc` reached 89.5% of CUDA. At B64, throughput reached 96.2%, with P95 latency of 12.196 ms on Vulkan and 11.566 ms on CUDA. The largest gaps in the short sweep were at 193–255 rows.

## Default path

The [Wave 52 trace](WAVE52.md#remaining-costs) put the FFN key and fused RKV projections at over half the traced time at B8 and B12. This round changes the physical grid of the [CM2 kernels](../modeling_rwkv7/kernels/linear/projection.cpp). The logical grid still determines the Split-K partition count and FP32 workspace. Tier 2 KHR and Tier 3 non-cooperative dispatch stay unchanged.

| Operation | Rows | Tile M × N × K | Notes |
| :--- | ---: | :--- | :--- |
| FFN key with ReLU² | 8–64 | 32 × 96 × 128 | 171 column groups |
| Attention output | 8–64 | 32 × 96 × 128 | 43 column groups per split |
| Fused RKV | 8–32 | 32 × 96 × 128 | 43 column groups per projection |
| Fused RKV | 33–64 | 64 × 96 × 128 | One row tile |
| Attention output | 97–128, 193–255 | 64 × 96 × 128 | Two or four row tiles |
| FFN value | 97–128 | 96 × 96 × 64 | Group both row tiles by weight tile |

The 128-wide K steps use [local tensor slices](../modeling_rwkv7/kernels/linear/shaders/cm2_product.glsl). At K = 4096 the logical grid has 64 steps of 64 elements. Any split count from one to four leaves even numbers of logical steps per partition, including 22, 22 and 20 for three splits. Both the start and length of each partition are therefore divisible by 128. The last M and N tiles use constant clamping. The FFN value tile at B97–128 uses the original K step and a one-column band in [the shader](../modeling_rwkv7/kernels/linear/shaders/gemm_f16_cm2.comp) so adjacent workgroup IDs can read the same weights. The NT variant retains its eight-column band.

For tile selection, the [Khronos flexible dimensions query](https://docs.vulkan.org/refpages/latest/refpages/source/VkCooperativeMatrixFlexibleDimensionsPropertiesNV.html) reported M/N/K granularities of 32/32/16 for the 256-thread workgroup on this card. The [llama.cpp CM2 kernel](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-vulkan/vulkan-shaders/mul_mm_cm2.comp) served as a reference for experiments with loop unrolling and output orientation. Selection used the full model. For example, a 32 × 128 × 128 tile looked promising at B8, but widening the column tile from 96 to 128 also drops the FFN key grid from 171 groups to 128.

## Optional FFN cache

Set `RWKV_VULKAN_FFN_TRANSPOSE=1` before loading the FP16 PTH. The [loader](../modeling_rwkv7/weights/load.cpp) keeps the original K × N weights and uses the existing FP16 device transpose to create N × K copies. This requires 128 MiB per layer for K = 16384 and N = 4096. Model buffers on this checkpoint grew from 14,146 to 18,242 MiB. At B128 this bought 5.0% more throughput over the new default. At B256 the gain over Wave 48 was 1.5%. The option defaults to off.

- The loader checks CM2 support, 256-thread workgroups and the weight dimensions. After the ordinary weights and embedding table, the free-memory estimate must exceed the cache size plus 4 GiB. Otherwise it skips the cache. Check for `load_model ffn_value_nk_mib=4096` to confirm allocation. Leave space for the recurrent states and workspaces specific to the workload.
- [Forward](../modeling_rwkv7/forward/forward.cpp) supplies the copy to ordinary single-token and indexed decode without adapters. [Dispatch](../modeling_rwkv7/linear/dispatch.cpp) selects it for 97–256 rows. It uses a 64 × 96 × 128 tile through 255 rows and a 128 × 96 × 64 tile at 256. Smaller batches and multi-token prefill retain the original weight layout.
- A rotating-weight projection benchmark at B128 measured 125.52 µs for the old FFN value projection, 119.16 µs for the new default and 100.89 µs with the cache. At B224 the old and cached projections took 214.77 and 167.82 µs. At B256 the difference narrowed to 151.46 and 142.86 µs. These are isolated kernel times on synthetic data.

## Sustained decode

The [Wave 49 protocol](WAVE49.md#sustained-decode) uses a 32-token prompt, 12 warmups and 1,080 synchronous steps with changing inputs. Each call advances the same state and produces all 65,536 logits. Throughput uses mean step time. Sampling, model loading and CPU readback are excluded. MTP is off and graphs are enabled on both backends.

| FFN mode | Batch | Cache | Prior Vulkan tok/s | Vulkan tok/s | CUDA tok/s | Vulkan mean ms | Vulkan P95 ms | Vulkan / CUDA |
| :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| no-fc | 8 | off | 905.6 | 965.4 | 1,079.1 | 8.287 | 8.375 | 89.5% |
| off | 8 | off | 906.8 | 963.0 | 855.7 | 8.307 | 8.452 | 112.5% |
| off | 16 | off | 1,713.6 | 1,827.3 | 1,675.5 | 8.756 | 8.829 | 109.1% |
| off | 24 | off | 2,374.7 | 2,416.8 | 2,382.0 | 9.931 | 10.074 | 101.5% |
| off | 32 | off | 3,076.0 | 3,141.6 | 3,126.4 | 10.186 | 10.244 | 100.5% |
| off | 64 | off | 5,111.6 | 5,329.5 | 5,538.4 | 12.009 | 12.196 | 96.2% |
| off | 128 | off | 8,404.0 | 8,490.3 | 9,621.0 | 15.076 | 15.284 | 88.2% |
| off | 128 | on | 8,404.0 | 8,912.7 | 9,621.0 | 14.361 | 14.528 | 92.6% |
| off | 256 | on | 10,855.9 | 11,023.1 | 13,753.2 | 23.224 | 23.442 | 80.1% |

B24, B32 and B64 use new CUDA measurements. B24 and B64 also use a fresh Wave 52 Vulkan control. The remaining controls use the matching routes in [Wave 50](WAVE50.md#sustained-decode), [Wave 52](WAVE52.md#sustained-decode) and [Wave 48](WAVE48.md). Each cell represents one run. The cached B128 and B256 measurements and the uncached B128 measurement used builds with the same projection code for the exercised shapes, before the final small-batch changes.

At B8, Vulkan uses the same weight reuse under both settings. CUDA can select a separate sparse FFN with `no-fc`. Both backends can exploit exact zeros with `off`. Throughput can change with token distribution and recurrent state.

## Fixed inputs

The [short sweep](WAVE49.md#fixed-input-sweep) uses 12 warmups and 60 measured steps per batch, with fixed decode IDs and evolving state. Both backends use `off`. The new default column averages the process medians from ascending and descending batch order. Each other figure is a single process median. The first two columns of timings use the original FFN weight layout. A dash indicates an unmeasured configuration.

| Batch | Wave 52 ms | Default ms | Cache ms | CUDA ms |
| ---: | ---: | ---: | ---: | ---: |
| 8 | 8.854 | 8.426 | — | 9.350 |
| 12 | 9.181 | 8.734 | — | 9.472 |
| 16 | 9.423 | 8.878 | — | 9.549 |
| 17 | — | 9.818 | — | — |
| 24 | 10.151 | 9.946 | — | 10.070 |
| 32 | 10.417 | 10.245 | — | 10.181 |
| 33 | 11.525 | 11.200 | — | 10.683 |
| 48 | 12.117 | 11.533 | — | 11.097 |
| 64 | 12.482 | 12.032 | — | 11.560 |
| 97 | — | 14.112 | — | 12.561 |
| 112 | 14.638 | 14.497 | 13.780 | 12.863 |
| 128 | 15.180 | 14.997 | 14.272 | 13.304 |
| 144 | 19.309 | — | 18.031 | 14.061 |
| 160 | 19.842 | — | 18.627 | 14.611 |
| 176 | 20.792 | — | 19.747 | 14.838 |
| 192 | 21.346 | — | 20.343 | 16.319 |
| 193 | — | 23.122 | — | 15.500 |
| 208 | 23.958 | — | 22.491 | 16.035 |
| 224 | 24.672 | 24.450 | 23.108 | 16.900 |
| 240 | 25.378 | — | 23.803 | 17.784 |
| 255 | 25.966 | 25.700 | 24.410 | 18.431 |
| 256 | 23.639 | 23.554 | 23.227 | 18.563 |

### Excluded trials

The B8–16 FFN value experiments also tried conditional loads for nonzero channels. A 16 × 16 × 128 candidate did well on synthetic inputs but took 8.533, 8.960 and 9.238 ms at B8, B12 and B16 in the full model. All three were slower than the selected path. A separate 16 × 32 × 64 prototype loaded only half its weight vectors due to an unroll error in the experimental generator. Its measurements were discarded. Neither experiment changed the runtime.

## Reproduction

```sh
model=/mnt/nvme0n1/rwkv7-g1n-7.2b-20261212-ctx65536.pth
cmake --build build-vulkan -j12 --target rwkv_vulkan_fp16_projection_test rwkv_vulkan_prefill_replay_test
./build-vulkan/rwkv_vulkan_fp16_projection_test
test_bin=./build-vulkan/rwkv_vulkan_prefill_replay_test
unset RWKV_VULKAN_FFN_TRANSPOSE
"$test_bin" "$model" --decode-soak 8 1080 no-fc
for b in 8 16 24 32 64 128; do
  "$test_bin" "$model" --decode-soak "$b" 1080 off
done
export RWKV_VULKAN_FFN_TRANSPOSE=1
"$test_bin" "$model" --indexed-sweep
"$test_bin" "$model" --state-sweep
for b in 128 256; do
  "$test_bin" "$model" --decode-soak "$b" 1080 off
done
unset RWKV_VULKAN_FFN_TRANSPOSE
```

## Validation

- The [projection test](../test/fp16_projection_test.cpp) compares the dense FP16 outputs and the entire FP32 workspace for KN and NK layouts, including unused guard space. It runs with and without workspace at B97, 128, 129, 160, 192, 193, 224, 255 and 256. The attention regression limits the workspace to three splits at B8 and B33 and checks each partial around the two split boundaries at K = 1408 and 2816.
- With the optional cache enabled, the [state sweep](../test/prefill_replay_test.cpp) matched [Wave 48](WAVE48.md#validation) for 10,832 full-vocabulary rows and 39 complete state snapshots, SHA-256 `1fd53912f26a002ab83b35dbb5dc1477d28a5554c197b09880a2a59d85230f1c`. The indexed test matched [Wave 52](WAVE52.md#validation) on 3,324 rows and 11 states, SHA-256 `e8e0ffb16158340ca5c861a1ef9932fc0df7c4b47fb91317e116bef694b96729`.
- The [Wave 45 comparisons](WAVE45.md#validation) matched byte for byte with 3,140 full-vocabulary rows on the default route and 2,468 with the cache enabled. The latter includes B112, B160 and B224. The separate B1–16 comparison with `no-fc` reproduced the [Wave 50](WAVE50.md#validation) digest on 1,632 rows. The standalone WKV test matched 124 states and outputs.
- The 1,080-step final logits, shift, WKV state and elapsed counters matched previous Vulkan digests at B8 in both modes, at B16, B24, B32, B64 and B128 with `off`, and at B128 and B256 with the optional cache. The long tests read back only the final step. These comparisons use Vulkan as the bitwise reference. CUDA can differ numerically, as shown in [Wave 50](WAVE50.md#validation) and [Wave 52](WAVE52.md#validation).
- Ordinary replay passed 21 bitwise checks, 36 comparisons across synchronization modes and three final state checks. W8A16 passed 4,008 projections, 108 paired GEMVs and 17 residual tests.
- All 176 SPIR-V modules in the active Ninja build passed `spirv-val --target-env vulkan1.3`. The standalone FP16 projection test and 21 runnable CTest cases passed on each of the [three tiers](../README.md#build--test). The MiSS model and two MTP tests lacked fixtures. All three runs used the same NVIDIA card. AMD and Intel hardware remain untested.

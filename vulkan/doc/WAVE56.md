# Wave 56 · FP16 decode above 128 rows

2026-12-28 · RTX PRO 6000 Blackwell Workstation Edition · driver 620.73.04 · Release · CUDA SM 120

The largest gain in the sustained test was at B129. With ordinary weights, throughput improved 6.0% and P95 fell from 19.185 to 17.999 ms. CUDA still led across the large batches measured here. The B129 improvement reduces the gap after B128 while preserving the original FP32 reduction order.

## Locating the jump

In the [Wave 55](WAVE55.md) build, adding one row at B128 increased median step time from 14.968 to 18.929 ms with ordinary K × N weights. A GPU timestamp run isolated the largest change in the FFN value projection. The B128 plan uses two K partitions. At B129 the planner switches to a single partition and the old shader launches 128 workgroups. Multiplying the 86.05 µs difference by 32 layers gives 2.75 ms. The following timings include the effects of profiling barriers and disabled graph replay. The main benchmarks below run with graphs.

| Projection | B128 µs | B129 µs |
| --- | ---: | ---: |
| FFN value multiply per layer | 141.79 | 227.84 |
| FFN key with ReLU² per layer | 106.64 | 120.77 |
| Three-way RKV per layer | 84.59 | 95.83 |
| Attention output per layer | 40.43 | 54.76 |
| Fused WKV per layer | 49.83 | 49.59 |
| Vocabulary head per step | 372.96 | 567.66 |

The timestamp run used `RWKV_VULKAN_PROFILE=1`, three warmups and ten samples. Split-K reductions are separate dispatches and excluded from the multiply rows. The [NVIDIA cooperative matrix benchmark](https://github.com/jeffbolznv/vk_cooperative_matrix_perf) and [Vulkanised presentation](https://www.vulkan.org/user/pages/09.events/vulkanised-2025/T47-Jeff-Bolz-NVIDIA.pdf#page=9) informed local experiments with workgroup tiles and tensor views. Selection used the full model on this card.

## Tier 1 dispatch

The [host](../modeling_rwkv7/kernels/linear/projection.cpp) selects [CM2 shader variants](../modeling_rwkv7/kernels/linear/shaders/gemm_f16_cm2.comp) only for matching 4096-channel projections. The physical tile changes follow the existing Split-K decision. The new paths require a single partition. FP32 accumulation, constant-clamped tensor addressing, final output types, state layout and workspace sizes stay the same. The KHR and non-cooperative implementations are unchanged.

- **FFN value, M = 129–160.** A 32 × 128 × 128 tile gives five row groups and 32 column groups. Both weight layouts now launch 160 groups. Previously the ordinary layout used 128 and the optional transpose used 129. The ordinary version fixes K = 16384 and N = 4096, keeps the activation tile local and slices the full weight at each K step. The transposed version uses local tiles for both inputs. Both retain dynamic M. At M = 161 this tile would require 192 groups on a device with 188 SMs. The original 161–192 route stays in place.
- **FFN value, M = 193–255.** The ordinary 128 × 64 × 64 kernel gets the same fixed K, N and partition count. The 256-row path still uses two K partitions. The optional cache continues to use its previous shader above 160 rows.
- **FP32 vocabulary output, M = 129–192.** The 65,536-column head reuses the 160 × 96 × 64 shader through M = 160 when the device supports that height. One row tile replaces two. The last column tile has 64 valid columns. At 161–192 rows, or if the maximum CM2 dimension is below 160, two 96 × 128 × 64 tiles cover the rows. Adjacent workgroup IDs process the two halves of a weight tile. The shader stores the FP32 accumulator directly.

These changes add no model buffers. The [optional cache](WAVE53.md#optional-ffn-cache) still costs 4 GiB for this checkpoint and defaults to off. The projection selector sees the number of matrix rows, so matching prefill projections can also use the new paths. Multi-token prefill retains ordinary FFN weights.

## Sustained decode

The [Wave 49 protocol](WAVE49.md#sustained-decode) uses 32 prompt tokens per sequence, 12 warmups and 1,080 synchronous calls with changing token IDs on a single advancing state. The model produces the full vocabulary every step. Both backends use FP16, graph replay, `--cmix-sparse off` and no MTP. Throughput uses mean step time. Sampling, input generation, loading and readback are excluded. The table uses ordinary weights.

| Batch | Wave 55 tok/s | Wave 56 tok/s | Change | CUDA tok/s | Vulkan / CUDA | Vulkan mean ms | Vulkan P95 ms | CUDA P95 ms |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 129 | 6,795.3 | 7,200.4 | +6.0% | 9,436.3 | 76.3% | 17.916 | 17.999 | 13.709 |
| 160 | 8,041.9 | 8,401.1 | +4.5% | 10,920.5 | 76.9% | 19.045 | 19.112 | 14.675 |
| 224 | 9,363.3 | 9,539.5 | +1.9% | 13,342.4 | 71.5% | 23.481 | 23.687 | 16.833 |
| 255 | 9,938.2 | 10,173.6 | +2.4% | 13,948.8 | 72.9% | 25.065 | 25.283 | 18.342 |

The B224 controls use [Wave 54](WAVE54.md#sustained-decode), which has the same B224 decode route as Wave 55. Other entries use new measurements. Each cell represents one run. The numbers describe model calls on this GPU. Service throughput, sampling and `no-fc` behavior are outside this test.

With the optional transpose cache, B129 reached 7,434.0 tok/s (78.8% of CUDA) and B160 reached 8,702.0 tok/s (79.7% of CUDA). P95 was 17.529 ms and 18.593 ms respectively. At B160 the previous cached build measured 8,602.7 tok/s, so the change at the same memory cost was +1.2%.

## Fixed inputs

For the [fixed-input sweep](WAVE49.md#fixed-input-sweep) each batch used 12 warmups and the median of 60 calls with fixed IDs and evolving state. Each cell is a single process median in milliseconds. The CUDA controls are from [Wave 53](WAVE53.md#fixed-inputs). A dash indicates an unmeasured combination. B128 and B256 use the same decode paths on both Vulkan builds and give an indication of run-to-run variation.

| Batch | Wave 55 | Wave 56 | Wave 55 cached | Wave 56 cached | CUDA |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 14.968 | 15.053 | 14.334 | — | 13.304 |
| 129 | 18.929 | 17.856 | 17.612 | 17.305 | — |
| 144 | 19.323 | 18.375 | 18.083 | 17.813 | 14.061 |
| 160 | 19.813 | 18.972 | 18.596 | 18.364 | 14.611 |
| 176 | 20.746 | 20.765 | 19.746 | 19.603 | 14.838 |
| 192 | 21.320 | 21.309 | 20.392 | 20.173 | 16.319 |
| 193 | 22.533 | 22.521 | 21.431 | — | 15.500 |
| 208 | 23.189 | 23.052 | 22.021 | — | 16.035 |
| 224 | 23.908 | 23.660 | 22.628 | 22.506 | 16.900 |
| 240 | 25.163 | 24.873 | 23.865 | — | 17.784 |
| 255 | 25.754 | 25.401 | 24.512 | — | 18.431 |
| 256 | 23.573 | 23.779 | 23.254 | 23.121 | 18.563 |

## Choosing kernels

- The isolated 32 × 128 × 128 FFN value tile with fixed K and N measured 157.95 µs at M = 160 with rotating weight addresses. Applying this grid above M = 160 would add a sixth row tile. With ordinary local addressing, the 32 × 128 × 128 candidate measured 165.47 µs at M = 160 and 305.77 µs at M = 192. These tests use synthetic buffers. They do not reproduce the full model's memory and power behavior.
- Changing attention output along with the transposed FFN value increased median step time at B160 from 18.456 to 18.561 ms. The attention grid is unchanged. The FFN path at 161–192 also stays unchanged. Fixing its dimensions in a separate build gave 20.768 and 21.342 ms at B176 and B192 versus 20.746 and 21.320 ms on the control.
- At B224 and B255, a fixed ordinary FFN value kernel with two consecutive K steps per loop iteration measured 23.633 and 25.382 ms. Keeping the original loop and fixing only the dimensions and partition count measured 23.539 and 25.307 ms. The simpler loop remains in the runtime.
- For the vocabulary output at B160, a synthetic projection measured 415.91 µs with the 160-row tile and 553.64 µs with the original 128-row tile. Changing only the head saved 0.105 ms per full B160 step. At B176 and B192 the full-step difference on the final build was less than 0.1%. At B193, B224, B255 and B256 an alternative 128 × 128 tile with local operand addressing and a single column per band slowed the model by 0.084–0.140 ms. The original shader stays active there.

## Accuracy and compatibility

- The [projection test](../test/fp16_projection_test.cpp) checks all 65,536 vocabulary columns and a guard row at M = 128, 129, 159, 160, 161, 192, 193, 255 and 256. An exactly representable term at the final K position distinguishes FP32 output from rounding to FP16. The FFN tests cover both sides of the tile changes, compare direct and workspace paths and check the optional transposed copy against the original weights.
- The [full-vocabulary comparison](WAVE55.md#validation) used B128, 129, 144, 159, 160, 161, 176, 192, 193, 224, 225, 255 and 256 in order. Each size started with a fresh state, two prompt tokens per sequence and four changing decode inputs. The same MT19937 stream seeded with 1380668983 supplied IDs modulo 65,536. The final build with ordinary and cached weights reproduced the previous Vulkan outputs byte for byte on 9,608 rows of FP32 logits, SHA-256 `0de2308277bae1ca184ba40ba52601ee6cc0269032bf7e4c0851bb7ad69d7867`.
- All compared logits were finite. Against CUDA, mean row cosine was 0.99999932 and minimum cosine was 0.99945702. Argmax agreed on 9,573 of 9,608 rows. Seven of the 35 differences were ties on at least one backend. The same differences were present before these changes.
- With the cache enabled, the [indexed and ordinary sweeps](../test/prefill_replay_test.cpp) matched the [earlier digests](WAVE53.md#validation), covering 3,324 and 10,832 logit rows and 11 and 39 complete state snapshots. The 1,080-step checks matched the prior Vulkan digest for each batch. These checks include the last logits, shift tensors, WKV state and elapsed counters. They read back only the final step.
- The regular replay test passed 21 bitwise comparisons, 36 decode comparisons and three state comparisons. W8A16 passed 4,008 projections, 108 paired GEMVs and 17 residual tests. All 181 active shader modules passed `spirv-val --target-env vulkan1.3`.
- Each tier passed the standalone FP16 projection test and all 21 runnable CTests. One MiSS and two MTP cases lacked fixtures. The [tier overrides](../README.md#build--test) exercised fallbacks on the same NVIDIA card. AMD and Intel GPUs remain untested.

## Reproduce

Use the [Release build](../README.md#build--test). The CUDA comparison linked the same timing loop to the CUDA backend.

```sh
model=/mnt/nvme0n1/rwkv7-g1n-7.2b-20261212-ctx65536.pth
cmake --build build-vulkan -j12 --target rwkv_vulkan_fp16_projection_test rwkv_vulkan_prefill_replay_test
test_bin=./build-vulkan/rwkv_vulkan_prefill_replay_test
unset RWKV_VULKAN_DISABLE_COOP2 RWKV_VULKAN_DISABLE_COOP RWKV_VULKAN_FFN_TRANSPOSE
./build-vulkan/rwkv_vulkan_fp16_projection_test
for batch in 129 160 224 255; do
  "$test_bin" "$model" --decode-soak "$batch" 1080 off
done
export RWKV_VULKAN_FFN_TRANSPOSE=1
for batch in 129 160; do
  "$test_bin" "$model" --decode-soak "$batch" 1080 off
done
"$test_bin" "$model" --indexed-sweep
"$test_bin" "$model" --state-sweep
unset RWKV_VULKAN_FFN_TRANSPOSE
```

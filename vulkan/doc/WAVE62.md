# Wave 62 · Large-batch RKV and FFN value projections

2026-12-28 · RTX PRO 6000 Blackwell Workstation Edition · driver 620.73.04 · Release · CUDA SM 120

## What changed

The [Tier 1 dispatcher](../modeling_rwkv7/kernels/linear/projection.cpp) uses the existing 256-thread cooperative matrix path. There are no additional model buffers, workspace requirements or runtime switches. The schedules are selected by projection shape, including matching shapes during prefill. The other two tiers keep their previous kernels.

The [shared multiply](../modeling_rwkv7/kernels/linear/shaders/cm2_product.glsl) can put the weights on the left of the multiplication. The accumulator then holds a transposed tile. A [cooperative matrix tensor view](https://github.khronos.org/Vulkan-Site/features/latest/features/proposals/VK_NV_cooperative_matrix2.html) transposes the store into the original row-major buffer. The same store convention applies to FP16 outputs and FP32 partials. The K loop still traverses each partition in ascending order.

- **RKV, 4,096 channels.** For 129–160 rows, each of the three projections now launches 43 groups of 160 × 96 instead of 52 groups of 96 × 160. One row tile covers every input and each weight belongs to one group. For 193–256 rows the existing 128 × 160 grid uses the transposed product. Both require a single partition and a device dimension limit of at least 160. The 161–192 grid showed no consistent gain from swapping the operands.
- **FFN value, 16,384 × 4,096 K × N weights.** The first dispatch covers all full 96-row tiles with 64 groups along N. At B129–160 this gives one 96-row tile, followed by a second dispatch with 64 × 64 tiles to handle the last 33–64 rows. At B193–224 the first dispatch covers 192 rows. The second covers the final 1–32 rows with 32 × 128 tiles. They write disjoint output ranges and share the original output synchronization. Both read K in units of 128 and compute the complete dot products. At B160, the median of 50 fixed-input calls dropped from 18.67–18.75 to 18.32 ms. On the same RKV build at B224, a short fixed-input test dropped from 22.73–22.83 to 21.91 ms. Extending that schedule to B255 took 27.44 ms versus 24.12–24.22 ms, so the schedule ends at 224.
- **Two-part FFN value.** At 193–256 rows with two K partitions, the KN projection now uses a transposed product and fixed K, N and split count. It writes two FP32 planes in the original layout. The default two-part path starts at 256 in this range. At 193–255 it requires the existing [opt-in setting](WAVE58.md) and sufficient workspace. This optimization leaves the split decision and reduction order unchanged. The optional cached N × K weights keep their existing kernels.

## Sustained decode

The [soak test](../test/prefill_replay_test.cpp) used the same checkpoint on both backends with ordinary FP16 weights, graph replay, dense FFN and no MTP. Each run starts with 32 prompt tokens per row, takes 12 warmup steps, then times 1,080 synchronous steps with changing input IDs on the same evolving state. MT19937 seed 1380668983 fixes the input sequence. Throughput uses mean step time. Loading, prefill, sampling, input generation and final readback are outside the timer. GPU runs are serialized.

| Batch | Wave 61 tok/s | Wave 62 tok/s | Change | CUDA tok/s | Vulkan / CUDA | Vulkan mean ms | Vulkan P95 ms | CUDA P95 ms |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 129 | 7,181.8 | 7,472.3 | +4.04% | 9,433.5 | 79.21% | 17.2637 | 17.4801 | 13.7085 |
| 160 | 8,391.0 | 8,746.4 | +4.24% | 10,948.3 | 79.89% | 18.2933 | 18.5201 | 14.6418 |
| 224 | 9,532.5 | 9,988.7 | +4.79% | 13,311.9 | 75.04% | 22.4253 | 22.6397 | 16.8876 |
| 256 | 11,039.0 | 11,397.6 | +3.25% | 13,746.1 | 82.92% | 22.4609 | 22.537 | 18.677 |

The B224 and B256 measurements used the combined build before adding the separate B129–160 FFN schedule. The B129 and B160 measurements include that schedule. All four sustained runs reproduced the Wave 61 digest for the final logits, shift, WKV state and elapsed counters. CUDA remains faster at each of these batch sizes. These results use dense FFN and do not compare directly to the [cached small-batch measurements](WAVE61.md#sustained-decode) with `no-fc`.

## Boundary checks

A separate comparison held the input tokens fixed while the state advanced. Each number is the median of 60 steps following 12 warmups on a 32-token prompt. These rows used the same combined build as the B224 soak. B161 and B192 check the shared multiply on the existing 96 × 64 transposed FFN value path. Differences below 1% may reflect run variation.

| Batch | Previous ms | New ms |
| ---: | ---: | ---: |
| 161 | 19.889 | 19.744 |
| 192 | 21.094 | 20.994 |
| 193 | 22.317 | 21.161 |
| 208 | 22.907 | 21.753 |
| 224 | 23.514 | 22.330 |
| 225 | 23.900 | 23.357 |
| 240 | 24.465 | 23.915 |
| 255 | 24.950 | 24.413 |
| 256 | 23.166 | 22.341 |

## Accuracy and compatibility

The new [wide sweep](../test/prefill_replay_test.cpp) replays the [Wave 56 sequence](WAVE56.md#accuracy-and-compatibility). For each of 13 batch sizes the test creates a new state, prefills two tokens per row, then decodes four changing inputs. The stream uses MT19937 seed 1380668983 and advances across batches. The test validates the output shape and checks every FP32 value for finiteness. It hashes each of the 52 output buffers, then hashes the ordered concatenation of their digests. It needs no logit dump on disk.

| Mode | Wide sweep SHA-256 |
| --- | --- |
| Vulkan default | `42db8a8bf9e1d3e47a2742547c348375c8d15f710988177fa7c106d8b30598ab` |
| Vulkan with the optional two-way split | `2020f2aa145fac992d8ac3a3114063ce0c415fb78718976a8fe806c5ec3f1802` |
| CUDA reference | `d503a5df1aa3c4d4870d0a2c12616972c8ddac685fe1684b26c284aec48eeda2` |

An independent host comparison captured the raw output buffers. Across 9,608 rows of 65,536 logits, the Vulkan default matched Wave 61 byte for byte. Concatenating the raw outputs reproduced SHA-256 `0de2308277bae1ca184ba40ba52601ee6cc0269032bf7e4c0851bb7ad69d7867`. The cached N × K weight run reproduced the default digest. Enabling the two-way split reproduced the [previous split digest](WAVE58.md#accuracy). The following comparisons use CUDA as the reference.

| Mode | Mean cosine | Minimum cosine | RMS difference | Maximum absolute difference | Top-1 changes |
| --- | ---: | ---: | ---: | ---: | ---: |
| Default | 0.9999993152 | 0.99945702 | 0.0089761 | 0.335484 | 35 |
| Optional split | 0.9999992698 | 0.99940912 | 0.0089350 | 0.295883 | 31 |

The [projection test](../test/fp16_projection_test.cpp) now uses different input coefficients for R, K and V, with exact reference values at both ends of K. It also exercises partially filled FFN tiles at 208 and 223 rows and verifies the unused output and workspace guards.

All 193 shader modules passed `spirv-val --target-env vulkan1.3`. Recompiling the 33 previous CM2 projection shaders with the same compiler produced byte-identical SPIR-V for 31. The two changed modules were the 128 × 160 RKV projection and the 96 × 64 transposed FFN value projection. Two modules were added.

All three tiers ran on the same GPU using the default environment, `RWKV_VULKAN_DISABLE_COOP2=1` and `RWKV_VULKAN_DISABLE_COOP=1`. Each passed the WKV and FP16 projection tests and 21 CTests. Three optional MiSS and MTP tests skipped per tier. The checkpoint replay matched 21 logits and state snapshots, 36 decode outputs and three final states. The W8A16 projection suite passed. The indexed replay with rotating slots reproduced the previous digest `c7e0499502e1482d7dce41b4d65b70e3e4261742321af94da1635e8f27ece5a3` for 3,324 active rows and 11 final state snapshots. The system linker warned that libtrantor's libcrypto.so.3 dependency might conflict with libcrypto.so.4.

## Reproduce

Use the [Release build](../README.md#build--test) with optional Vulkan caches and split overrides unset. The extra tests require sufficient host and device memory for 256 sequences.

```sh
model=/mnt/nvme0n1/rwkv7-g1n-7.2b-20261212-ctx65536.pth
cmake --build build-vulkan -j14 --target rwkv_vulkan_prefill_replay_test rwkv_vulkan_fp16_projection_test
probe=build-vulkan/rwkv_vulkan_prefill_replay_test
build-vulkan/rwkv_vulkan_fp16_projection_test
RWKV_VULKAN_FFN_SPLIT_K=2 build-vulkan/rwkv_vulkan_fp16_projection_test
"$probe" "$model" --wide-sweep
RWKV_VULKAN_FFN_TRANSPOSE=1 "$probe" "$model" --wide-sweep
RWKV_VULKAN_FFN_SPLIT_K=2 "$probe" "$model" --wide-sweep
"$probe" "$model" --indexed-sweep
for batch in 129 160 224 256
do
    "$probe" "$model" --decode-soak "$batch" 1080 off
done
```

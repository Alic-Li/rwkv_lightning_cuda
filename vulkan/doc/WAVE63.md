# Wave 63 · Dense FP16 decode at B8–64

2026-12-28 · NVIDIA RTX PRO 6000 Blackwell Workstation Edition · driver 620.73.04 · Release · CUDA SM 120

## Changes

The [forward loop](../modeling_rwkv7/forward/forward.cpp) uses the existing Tier 1 projection plan for a 4,096-wide model with 16,384 FFN channels. At B8–32 the plan divides K into five intervals of length 3,328, 3,328, 3,328, 3,328 and 3,072. At B33–64 it uses two intervals of 8,192 each. All changes keep those boundaries. No new model buffers, workspace reservations or environment variables are needed.

- At B17–32 the [offset pass](../modeling_rwkv7/kernels/linear/shaders/ffn_value_offsets.comp) scans two packed FP16 activations per lane across the batch. Each half has its own magnitude mask. A column containing only positive and negative zeros may reuse weight row zero. Even the smallest subnormal keeps its own weight row. This optimization still requires finite weights, an aligned disjoint output for the 64 KiB offset table and a compatible subgroup. The table takes 256 groups of 32 lanes. B8–16 keeps the previous four-element scan with 64 groups of 64 lanes.
- The [gather kernel](../modeling_rwkv7/kernels/linear/shaders/gemm_f16_coop_nn_offsets.comp) keeps 16 × 32 × 128 tiles at B8–16. At B17–32 it uses 32 × 32 × 64 tiles. Narrowing the output tile from 64 to 32 columns doubles the number of groups per split to 128. Each lane stages eight weight vectors per iteration, down from sixteen. Shared memory per workgroup falls from 13,824 to 9,728 bytes. The same 16-wide matrix operations run in the same K order.
- The [projection](../modeling_rwkv7/kernels/linear/projection.cpp) can pass the two or five contiguous FP32 planes to [TimeMix](../modeling_rwkv7/kernels/normalization/layer_norm.cpp). That removes 31 separate reductions per decode step on this 32-layer checkpoint. At B16 with the optional GEMM cache, the standalone reduction remains faster and stays enabled. The last layer still materializes its output. The consumer reads the planes before any other projection can reuse the workspace. It [adds them in sequence](../modeling_rwkv7/kernels/normalization/shaders/residual.glsl), rounds to FP16, then performs the residual addition. The aligned 4,096-channel path prefetches the shift and coefficients. A generic path handles unaligned buffers or small push-constant limits.

Deferral requires ordinary single-token decode with dense FP16 FFN value, no adapters, Tier 1 with 256-thread workgroups and a matching split count. The projection can still fall back to its ordinary output if the workspace or alignment differs. For B33–64 the same two-plane layout works with ordinary K × N weights and the [optional N × K cache](WAVE55.md). Indexed decode, prefill and the two lower tiers retain their existing schedules.

## Controls

The tile search used the [NVIDIA cooperative matrix presentation](https://www.vulkan.org/user/pages/09.events/vulkanised-2025/T47-Jeff-Bolz-NVIDIA.pdf#page=5) and [Khronos tensor layout examples](https://docs.vulkan.org/features/latest/features/proposals/VK_NV_cooperative_matrix2.html) as references. Direct tensor loads, tensor stores and subgroup barriers were also measured. The smaller tile with the original barriers worked well across B17, 20, 24, 28 and 32. Extending the gather to B33–64 cost at least 0.8 ms per step on average across the three short tests at B33, 48 and 64. Those batches keep their original value kernels.

A discarded version used a loop with a GLSL `precise` accumulator. The generated prefetch module carried `NoContraction` on four dot products and 30 multiplies as well as the sums. The B17 state digest differed at the first step. Writing out the five terms without the qualifier reproduced the baseline. In a separate GPU check, sequential FP32 addition followed by FP16 conversion matched the standalone reduction on all 5,242,880 random inputs. Pairing the first four planes changed 741 half results.

## Sustained decode

The [soak test](../test/prefill_replay_test.cpp) used the 7.2B checkpoint below, one new state per batch, 32 prompt tokens per sequence, 12 warmups and 1,080 timed synchronous steps with changing inputs. MT19937 restarted at seed 1380668983 per batch. Throughput is batch size divided by mean step time. The timer excludes loading, prefill, token generation, sampling and final readback. GPU runs were serialized with graph replay enabled. CUDA used the same loop linked to its runtime.

### Dense FFN with ordinary weights

All columns used `off`. Each throughput cell represents one process with the same model. The first intermediate build changes only the output tile. The second also fuses the five-plane sum. The final build adds the packed zero test at B17–32. B8 and B16 only change the sum. The B17–32 measurements precede the schedule changes at B8–16 and B33–64. Their dispatches and shader binaries are the same in the final build. Mean and p95 are for the final Vulkan run. Small differences between individual timings can be noise.

| Batch | Wave 62 tok/s | Tile | Tile + sum | Wave 63 tok/s | Gain | CUDA tok/s | vs CUDA | Mean ms | p95 ms |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | 962.2 | — | — | 973.6 | +1.19% | 854.8 | +13.90% | 8.2165 | 8.2936 |
| 16 | 1,848.1 | — | — | 1,869.2 | +1.14% | 1,673.9 | +11.67% | 8.5598 | 8.6414 |
| 17 | 1,775.8 | 1,835.8 | 1,851.1 | 1,861.3 | +4.82% | 1,722.8 | +8.04% | 9.1333 | 9.2355 |
| 24 | 2,438.0 | 2,528.4 | 2,550.4 | 2,555.8 | +4.83% | 2,379.7 | +7.40% | 9.3903 | 9.5087 |
| 32 | 3,154.8 | 3,276.9 | 3,307.3 | 3,306.0 | +4.79% | 3,126.9 | +5.73% | 9.6792 | 9.8175 |

### Two-plane FFN

The ordinary-weight runs each measured B48 followed by B64 in one process. A second Vulkan run set `RWKV_VULKAN_FFN_TRANSPOSE=1`. The commands below run the two batch sizes separately. The cache adds 4,096 MiB on this checkpoint. The CUDA process was restarted for each batch. All runs used `off`.

| Batch | Wave 62 tok/s | Wave 63 tok/s | Gain | With transpose | CUDA tok/s | Default vs CUDA | Transpose vs CUDA |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 48 | 4,220.3 | 4,269.0 | +1.15% | 4,301.4 | 4,351.6 | −1.90% | −1.15% |
| 64 | 5,423.2 | 5,489.7 | +1.23% | 5,580.1 | 5,537.9 | −0.87% | +0.76% |

### Sparse mode comparison

The `no-fc` setting gives CUDA its small-batch sparse FFN path through B12. Vulkan uses dense FFN throughout this range with the default sparse threshold. The Vulkan B8–16 run used `RWKV_VULKAN_GEMM_CACHE=1`, adding 6,529 MiB to the 14,146 MiB of model allocations. The baseline and CUDA values are from the [same-machine Wave 61 tests](WAVE61.md#sustained-decode). Their processes restarted per batch. The new measurements ran in ascending order with one model load.

| Batch | Wave 61 tok/s | Wave 63 tok/s | Gain | CUDA tok/s | vs CUDA | Mean ms | p95 ms |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | 1,088.4 | 1,097.5 | +0.84% | 1,079.2 | +1.70% | 7.2892 | 7.4399 |
| 9 | 1,232.2 | 1,241.1 | +0.72% | 1,195.9 | +3.78% | 7.2518 | 7.4291 |
| 10 | 1,369.6 | 1,385.8 | +1.18% | 1,318.0 | +5.14% | 7.2163 | 7.3977 |
| 11 | 1,492.8 | 1,502.0 | +0.62% | 1,437.6 | +4.48% | 7.3236 | 7.5664 |
| 12 | 1,616.8 | 1,629.5 | +0.79% | 1,558.5 | +4.56% | 7.3640 | 7.5833 |
| 13 | 1,741.8 | 1,749.7 | +0.45% | 1,358.5 | +28.80% | 7.4301 | 7.6227 |
| 14 | 1,853.1 | 1,859.1 | +0.32% | 1,460.2 | +27.32% | 7.5305 | 7.7322 |
| 15 | 1,947.8 | 1,951.3 | +0.18% | 1,559.0 | +25.17% | 7.6870 | 7.9836 |
| 16 | 2,048.4 | 2,027.9 | -1.00% | 1,675.1 | +21.06% | 7.8901 | 8.1151 |

We compared the offset pass and reduction independently on the cached path. In a 208-step changing-input trial at B8, the original four-element scan plus the fused sum took 7.256 ms at the median. The two-element scan plus the same sum took 7.423 and 7.426 ms. At B16, the original schedule took 7.846 and 7.854 ms. Adding the fused sum took 7.906 ms. The final build keeps the original B16 schedule with the GEMM cache. A separate 1,080-step comparison with a fresh process per run measured 2,043.3 tok/s on the final build and 2,040.8 tok/s on Wave 62. Treat B16 as a tie between Vulkan versions.

B17–32 used ordinary weights and `no-fc` on both backends. Each process covered eight consecutive batch sizes in ascending order, with 360 timed steps per batch. The CUDA and Vulkan executables linked the same test driver to their respective runtimes.

| Batch | Vulkan tok/s | CUDA tok/s | vs CUDA | Vulkan p95 ms | CUDA p95 ms |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 17 | 1,861.3 | 1,722.6 | +8.05% | 9.187 | 9.888 |
| 18 | 1,943.9 | 1,819.0 | +6.87% | 9.463 | 9.903 |
| 19 | 2,046.6 | 1,916.3 | +6.80% | 9.548 | 9.928 |
| 20 | 2,139.6 | 2,011.2 | +6.38% | 9.591 | 9.951 |
| 21 | 2,244.2 | 2,108.1 | +6.46% | 9.574 | 9.971 |
| 22 | 2,338.2 | 2,203.1 | +6.13% | 9.606 | 9.993 |
| 23 | 2,439.3 | 2,299.1 | +6.10% | 9.652 | 10.012 |
| 24 | 2,544.7 | 2,378.3 | +7.00% | 9.600 | 10.099 |
| 25 | 2,653.9 | 2,486.7 | +6.72% | 9.493 | 10.068 |
| 26 | 2,736.1 | 2,581.3 | +6.00% | 9.692 | 10.081 |
| 27 | 2,841.8 | 2,672.6 | +6.33% | 9.603 | 10.117 |
| 28 | 2,939.0 | 2,765.7 | +6.26% | 9.587 | 10.140 |
| 29 | 3,020.9 | 2,862.3 | +5.54% | 9.756 | 10.139 |
| 30 | 3,105.8 | 2,955.4 | +5.09% | 9.838 | 10.159 |
| 31 | 3,197.8 | 3,047.3 | +4.94% | 9.897 | 10.189 |
| 32 | 3,283.0 | 3,137.5 | +4.64% | 9.939 | 10.215 |

## Numerical checks

The new `--ffn-sweep` covers B7 through B33 in ascending order. It uses one MT19937 stream seeded with 1380668983, a fresh state at each batch size, a 32-token prompt per row and six changing decode inputs. Each call hashes the entire FP32 vocabulary before the next replay. The two neighboring batches exercise both sides of the new paths.

- The aggregate of the per-step digests was `25d0bf108e22779afafe709885c0b45c77e258e70d649a9318d7ea8f8b906a27`. The earlier `--wide-sweep` retained the [Wave 62](WAVE62.md) digest.
- A separate host capture compared the 810 MiB of raw logits between Wave 62 and the first combined B8–32 build. The final build reproduced the original per-step digest after narrowing the offset optimization and enabling two-plane fusion at B33–64. All 3,240 rows of 65,536 floats matched byte for byte. SHA-256 of the concatenated raw bytes was `3b949a0209f38921b19a272e44287cabe61908dd3f2d94f0aca37bc42f6c3987`.
- A second capture compared the two-plane implementation with Wave 62 using the same seed and token counts at B32, 33, 34, 40, 47, 48, 49, 56, 63, 64 and 65. All 3,186 output rows matched byte for byte. SHA-256 was `b9a057d9c3b2a5c03dd4988ec268ff8181d3faf1404c2049710b0e5c3152d760`.
- For the B7–33 inputs with dense FFN on CUDA, the mean row cosine was 0.9999997805 and the minimum was 0.9999737368. RMS error was 0.0063654 and the largest absolute difference was 0.223076. Argmax differed on 9 rows, including 4 ties on CUDA. All outputs were finite. These differences are unchanged from Wave 62.
- The 1,080-step runs matched their baseline digests for final logits, shift state, WKV state and elapsed counters. This includes all nine GEMM-cache batches and the B48 and B64 transpose-cache runs.
- The [projection test](../test/fp16_projection_test.cpp) checks the deferred address, guards and all five planes against the ordinary projection across B8–32. The [TimeMix test](../test/tmix_decode_test.cpp) checks cancellation, aligned and unaligned inputs, output guards and two consecutive updates of the shift state.

All three tiers ran on the same NVIDIA GPU, using the two existing capability overrides for fallback tests. Each passed all 21 runnable CTest cases. The MiSS model and both MTP cases were skipped. All tiers passed the FP16 projection checks and 92 TimeMix, 230 ChannelMix and 136 WKV comparisons. Standard replay passed 21 bitwise checks, 36 sync-mode output comparisons and three final states. W8A16 passed 4,008 projections, 108 paired GEMV comparisons and 17 residual checks.

All 194 generated modules passed `spirv-val --target-env vulkan1.3`. Of those, 189 were already present byte for byte in the Wave 62 library. Changes are confined to the three TimeMix modules, the new offset pass and the 32-row gather.

## Reproduce

Use a [Release build](../README.md#build--test) and start with optional caches and split overrides unset.

```sh
model=/mnt/nvme0n1/rwkv7-g1n-7.2b-20261212-ctx65536.pth
cmake --build build-vulkan -j12 --target rwkv_vulkan_prefill_replay_test rwkv_vulkan_fp16_projection_test rwkv_vulkan_tmix_decode_test
./build-vulkan/rwkv_vulkan_fp16_projection_test
./build-vulkan/rwkv_vulkan_tmix_decode_test
test_bin=./build-vulkan/rwkv_vulkan_prefill_replay_test
"$test_bin" "$model" --ffn-sweep
"$test_bin" "$model" --wide-sweep
for b in 8 16 17 24 32
do
  "$test_bin" "$model" --decode-soak "$b" 1080 off
done
for b in 48 64
do
  "$test_bin" "$model" --decode-soak "$b" 1080 off
  RWKV_VULKAN_FFN_TRANSPOSE=1 "$test_bin" "$model" --decode-soak "$b" 1080 off
done
RWKV_VULKAN_GEMM_CACHE=1 "$test_bin" "$model" --decode-soak 8-16 1080 no-fc
"$test_bin" "$model" --decode-soak 17-24 360 no-fc
"$test_bin" "$model" --decode-soak 25-32 360 no-fc
```

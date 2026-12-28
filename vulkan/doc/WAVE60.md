# Wave 60 · Lossless projections for 8–16 decode rows

2026-12-28 · RTX PRO 6000 Blackwell Workstation Edition · driver 620.73.04 · Release · CUDA SM 120

## Using the cache

Set `RWKV_VULKAN_GEMM_CACHE=1` before loading the 7.2B PTH model. This is a separate option from the [B1–7 cache](WAVE59.md). Both are off by default. The loader reports 14,146 MiB without either cache, 20,675 MiB with the new one and 27,207 MiB with both. These numbers cover model allocations. State, workspaces and other applications need additional memory.

The [loader](../modeling_rwkv7/weights/load.cpp) checks the Tier 1 capabilities, including FP16 cooperative matrices, 32-lane subgroups and support for 256-thread CM2 workgroups. It checks the 4096 × 16384 × 65536 model dimensions (channels, FFN width, vocabulary), each source tensor's shape, FP16 storage and alignment. Before each optional allocation it checks for room for the entire cache and 4 GiB of headroom. With both switches set, GEMV gets first priority. The new allocation is confirmed by `load_model packed_gemm_mib=6529`.

The [forward loop](../modeling_rwkv7/forward/forward.cpp) uses cached RKV, FFN key and vocabulary projections for ordinary and indexed single-token FP16 decode at B8–16. Ordinary decode also uses the cached attention output projection. Indexed attention keeps the existing reduction. Adapters, verification, prefill, quantized models and Tiers 2 and 3 keep their existing routes.

## Implementation

- The [packing shader](../modeling_rwkv7/kernels/linear/shaders/pack_gemv_f16.comp) and [multiply shader](../modeling_rwkv7/kernels/linear/shaders/gemm_f16_nk_packed.comp) use the same 16 × 16 FP16 subgroup matrix B type. The [Khronos GLSL specification](https://raw.githubusercontent.com/KhronosGroup/GLSL/main/extensions/khr/GLSL_KHR_cooperative_matrix.txt) leaves the distribution of elements across invocations to the implementation. Loading the fragment on the device avoids hard-coding the lane mapping. The cache is private to the loaded model on that device.
- A 64 × 16 tile consists of four fragments. A lane encodes four vectors of eight FP16 values into three 16-byte loads using the [Wave 59 representation](WAVE59.md#representation-and-arithmetic). Every weight must pass the bit mask and an exact FP16 round trip. A failed check or unsupported fragment length selects the original weights for all 16 columns. Adjacent workgroups within a band of 64 read consecutive tiles at each K step.
- The multiply restores each pair of FP16 values before the matrix operation. It keeps the original order of the 16-wide K steps. Ordinary attention writes four FP32 planes covering consecutive K intervals of 1,024, then reuses the existing pairwise reduction in normalization. The FFN key retains its original activation and rounding point. The ordinary and indexed vocabulary projections keep their FP32 and FP16 outputs respectively.
- Private scratch padding makes full 16-row activation loads safe. Each multiplication computes rows independently and stores only the requested rows. At B8 the additional space is 384 KiB in ordinary decode and 320 KiB in indexed decode.
- In a rejected prototype the inverse scale was applied to the FP32 accumulator. The short logit comparison passed, but B8 shift state first differed at decode step 312 and logits at step 345. Restoring the original operands before multiplication removed the mismatch. On B8, using FP32 conversions to restore pairs took 8.308 ms per step over 1,080 steps. Paired FP16 multiplication took 8.008 ms in the same experiment.

## Sustained decode

All three backends ran on the same GPU with `/mnt/nvme0n1/rwkv7-g1n-7.2b-20261212-ctx65536.pth`. The [soak test](../test/prefill_replay_test.cpp) uses MT19937 seed 1380668983, a 32-token prompt per sequence, 12 warmups and 1,080 timed synchronous steps with changing inputs. Graphs were enabled. The CUDA executable used the same loop linked to the CUDA runtime backend. Each entry is one serialized run. Throughput uses batch size divided by mean step time and excludes loading, prompt processing, sampling and the final readback. Differences below 1% may reflect run-to-run variation.

All runs selected `no-fc`. Vulkan's default sparse threshold is one row, so B8–16 use the dense FFN route with exact-zero weight reuse. CUDA can use its sparse implementation through B12. Only the new cache was enabled for the cached column.

| Batch | Wave 59 tok/s | Cached tok/s | Gain | CUDA tok/s | vs CUDA | Cached mean ms | Cached p95 ms |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | 963.29 | 999.90 | +3.80% | 1,079.18 | -7.35% | 8.00076 | 8.11571 |
| 9 | 1,069.39 | 1,132.55 | +5.91% | 1,195.87 | -5.29% | 7.94664 | 8.06495 |
| 10 | 1,181.15 | 1,314.73 | +11.31% | 1,318.01 | -0.25% | 7.6061 | 7.70105 |
| 11 | 1,295.92 | 1,441.11 | +11.20% | 1,437.64 | +0.24% | 7.633 | 7.7219 |
| 12 | 1,391.62 | 1,547.47 | +11.20% | 1,558.47 | -0.71% | 7.75459 | 7.86007 |
| 13 | 1,511.11 | 1,633.75 | +8.12% | 1,358.45 | +20.27% | 7.95714 | 8.06027 |
| 14 | 1,618.10 | 1,744.50 | +7.81% | 1,460.16 | +19.47% | 8.02523 | 8.1228 |
| 15 | 1,724.11 | 1,830.80 | +6.19% | 1,558.97 | +17.44% | 8.19315 | 8.28758 |
| 16 | 1,848.13 | 2,045.14 | +10.66% | 1,675.08 | +22.09% | 7.82341 | 7.94058 |

## Accuracy

The [projection test](../test/fp16_projection_test.cpp) adds 36 bytewise comparisons at B8–16 against ordinary FP16 kernels. It checks all four attention partials, RKV, ReLU² and the FP32 vocabulary output, including guards. The weights include subnormal and signed-zero inputs, failures at different positions in the tile and a fallback on the last column. The test checks the fallback flags for infinity and NaN separately. All 21 B1–7 cache comparisons still pass.

A separate full-vocabulary run enabled both caches and used one MT19937 generator seeded with 1380668983. It processed B7 through B17 in order, starting each size from fresh state with 32 random prompt tokens per sequence. Each of 16 changing decode steps wrote all 65,536 FP32 logits per row. All 2,112 rows per mode matched the uncached build byte for byte, including the adjacent batch sizes. SHA-256 was `b8bbe470ce90798f6ab123def15f03b068507fb9c6369ed4623efd64c6bd8766` for both FFN settings.

The following comparisons cover the 1,728 affected rows per mode. All logits were finite. The differences from CUDA are unchanged by caching. A tie means either backend gave equal scores to the two competing choices. The test uses fixed inputs and does not measure generated text quality.

| FFN | Mean cosine | Min cosine | RMS difference | Max difference | Top-1 differences | Ties among differences |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| no-fc | 0.9999997290 | 0.99999730 | 0.0073726 | 0.288727 | 7 | 3 |
| off | 0.9999997916 | 0.99999466 | 0.0065106 | 0.217205 | 8 | 4 |

For B8, a separate diagnostic run checked the first 96 bits of SHA-256 for logits and shifts after prefill and after each of 1,092 decode calls, plus WKV at the last step. Every comparison matched the control.

All nine sustained runs matched the corresponding Wave 59 SHA-256 digest of final logits, shifts, WKV state and elapsed counters. A separate attempt to fold the five FFN value partials into the next layer's TimeMix normalization reached 1,011 tok/s at B8 and 1,145 tok/s at B9 but changed both long-run digests. That change was discarded.

The [indexed sweep](../test/prefill_replay_test.cpp) with both caches enabled matched the [Wave 59 digest](WAVE59.md#correctness) for 3,324 active rows and 11 complete state snapshots. A temporary variant swept B7–17 in order with 12 steps per size and two extra state slots. Its 1,584 active rows and 11 final states produced `fbfb88218ea93e6d0d37b6b8f3bdc9dfde0472c04dee7d002388ea768c4522fc` on the control and with both caches enabled, with graph replay both enabled and disabled.

All 187 shader modules passed SPIR-V validation targeting Vulkan 1.3. The projection test ran on each tier. With both caches requested, CTest passed all 21 runnable tests per tier. The MiSS model test and both MTP model tests skipped on each tier. Prefill replay, the sync-mode check and the W8A16 projection suite passed. The Vulkan build retained the existing linker warning about libcrypto.so.3 and libcrypto.so.4.

## Reproduction

```sh
model=/mnt/nvme0n1/rwkv7-g1n-7.2b-20261212-ctx65536.pth
cmake --build build-vulkan --target rwkv_vulkan_fp16_projection_test rwkv_vulkan_prefill_replay_test
build-vulkan/rwkv_vulkan_fp16_projection_test
for b in 8 9 10 11 12 13 14 15 16; do
  for enabled in 0 1; do
    RWKV_VULKAN_GEMM_CACHE=$enabled build-vulkan/rwkv_vulkan_prefill_replay_test "$model" --decode-soak "$b" 1080 no-fc
  done
done
RWKV_VULKAN_GEMV_CACHE=1 RWKV_VULKAN_GEMM_CACHE=1 build-vulkan/rwkv_vulkan_prefill_replay_test "$model" --indexed-sweep
```

# Wave 59 · Lossless weight caching for B1–7 decode

2026-12-28 · RTX PRO 6000 Blackwell Workstation Edition · driver 620.73.04 · Release · CUDA SM 120

For small batches, set `RWKV_VULKAN_GEMV_CACHE=1` before loading the model. The loader keeps the FP16 tensors for prefill and fallback. On the 7.2B checkpoint, the model allocation reported by the loader rises from 14,146 to 20,679 MiB. Leave the flag unset to keep the original memory footprint. It is independent of the FFN transpose cache and the optional FFN split from Wave 58. Both were left off here.

## When the cache applies

The [PTH loader](../modeling_rwkv7/weights/load.cpp) checks 4,096 channels, FFN width 16,384, vocabulary size 65,536, tensor shapes and alignment. It requires Tier 1 with 32-lane subgroup arithmetic and checks for room for the entire cache plus a 4 GiB reserve. The budget check uses available device memory at load time. State, other applications and future workspace allocations may require additional space. The line `load_model packed_gemv_mib=6533` confirms allocation on this checkpoint.

The [forward loop](../modeling_rwkv7/forward/forward.cpp) uses the cache for ordinary and indexed one-token inference with one to seven rows. It covers RKV, attention output, FFN key and vocabulary projections. It preserves the RKV barrier policy, FFN routing and choice of FP32 or FP16 vocabulary output. Adapters, verification, multi-token prefill, B8 and larger batches, quantized models and the two fallback tiers retain their previous kernels.

## Representation and arithmetic

The input checkpoint stores BF16 weights. Many bits of the FP16 values are predictable after conversion. For example, only one of the 2,147,483,648 FFN key weights in this checkpoint reached magnitude 0.25. [ZipNN](https://arxiv.org/abs/2411.05239) discusses redundancy in floating-point model data. Here the GPU uses fixed offsets so a single output column can be read independently.

- The [packing shader](../modeling_rwkv7/kernels/linear/shaders/pack_gemv_f16.comp) starts from the runtime FP16 bit pattern. It multiplies each value by eight, converts to FP16 and checks bits 0–2 and 14 are clear. The scale allows small subnormals to fit. It also reverses the scale and compares every bit, including the sign of zero. Any failure selects the original FP16 buffer for the entire row. This includes nonfinite values.
- For a passing row, four groups of eight halves fit in three 16-byte loads. The fourth vector occupies the four verified spare bits of each of the first three. Each row uses 6,144 bytes plus a 32-bit fallback flag in a separate array. The original row uses 8,192 bytes.
- The [decode shader](../modeling_rwkv7/kernels/linear/shaders/gemv_f16_nk_packed.comp) assigns one 32-lane subgroup to a column across the full batch. It preserves the original eight-element FMA chains, lane distribution and reduction order. B1 and the first four rows of B4–7 have two accumulators. B2–3 and the remaining rows of B5–7 have one.
- For finite half inputs, products and FP32 partials lie on a grid of spacing 2⁻⁴⁸ or a coarser power of two. Even eight times 4,096 times 65,504² fits well within FP32 range. Uniform scaling by eight therefore commutes with FP32 rounding in this dot product. The shader undoes the scale once after subgroup reduction, before ReLU² or conversion. Rows using the original tensor have unit scale.

The first prototype processed up to four rows per group and scaled each weight before the FMA. At B7 that required a second read of each weight row. In a short fixed-input comparison the first version measured 7.98 ms, the single-pass version with early scaling 7.06 ms and the final layout with late scaling 7.02 ms.

## Sustained decode

The checkpoint was `/mnt/nvme0n1/rwkv7-g1n-7.2b-20261212-ctx65536.pth`. The [soak test](../test/prefill_replay_test.cpp) used MT19937 seed 1380668983, a 32-token prompt per sequence, 12 warmups and 1,080 timed calls with changing token IDs. Runs were serialized on the same GPU. Each entry is one run. Throughput is batch size divided by mean synchronous decode time. It excludes loading, cache construction, prompt processing, sampling and the final readback. CUDA used the same loop linked against the CUDA backend.

| FFN | Batch | Wave 58 tok/s | Cached tok/s | CUDA tok/s | vs CUDA | Cached mean ms | Cached p95 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| no-fc | 1 | 151.28 | 186.00 | 151.30 | +22.9% | 5.37629 | 5.42408 |
| no-fc | 2 | 284.13 | 347.20 | 290.24 | +19.6% | 5.7603 | 5.80705 |
| no-fc | 3 | 415.66 | 499.02 | 427.89 | +16.6% | 6.01175 | 6.08375 |
| no-fc | 4 | 548.86 | 657.39 | 561.82 | +17.0% | 6.08469 | 6.15436 |
| no-fc | 5 | 671.18 | 789.03 | 694.38 | +13.6% | 6.33686 | 6.40598 |
| no-fc | 6 | 792.54 | 922.03 | 823.55 | +12.0% | 6.50737 | 6.58438 |
| no-fc | 7 | 900.71 | 1,041.49 | 951.43 | +9.5% | 6.72112 | 6.80528 |
| off | 1 | 149.90 | 183.89 | 111.17 | +65.4% | 5.43797 | 5.47275 |
| off | 7 | 902.15 | 1,040.04 | 748.13 | +39.0% | 6.73054 | 6.80828 |

All nine cached runs reproduced the corresponding Wave 58 SHA-256 digest of final logits, shifts, WKV state and elapsed counters. With `no-fc`, the faster of the two CUDA modes tested at B1 and B7, the cached backend led CUDA by 9.5–22.9% at B1–7.

The following controls used the same `no-fc` protocol with the cache allocated. These sizes retain their previous execution paths. B8 and B12 still trail CUDA.

| Batch | Vulkan tok/s | CUDA tok/s | vs CUDA |
| ---: | ---: | ---: | ---: |
| 8 | 962.95 | 1,079.01 | -10.8% |
| 12 | 1,406.52 | 1,559.42 | -9.8% |
| 16 | 1,851.46 | 1,675.53 | +10.5% |
| 32 | 3,163.56 | 3,126.83 | +1.2% |

## Correctness

Full-vocabulary readbacks used one MT19937 generator seeded with 1380668983 and batches 1 through 9, 12 and 16 in order. Each batch started from fresh state with 32 random prompt tokens per sequence followed by 32 changing decode calls. Each token was the generator output modulo 65,536. All 2,336 rows of 65,536 FP32 logits per mode matched Wave 58 byte for byte. The SHA-256 digests were `4d913baf392bb1348dc23ac5dc6a2511913e4cfc392e4d26d7ef9ba555ec2400` for `off` and `d4b30c25ca5f32cff78bd33a030b5760882ed03efe142c246762e4c727013e93` for `no-fc`.

All logits were finite. These comparisons with one CUDA run use only the 896 rows at B1–7. A tie means that at least one backend assigned the same score to the two competing tokens. The differences are unchanged from the uncached Vulkan run.

| FFN | Mean cosine | Min cosine | RMS difference | Max difference | Top-1 changes | Ties among changes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| no-fc | 0.9999994922 | 0.99999539 | 0.0096608 | 0.286659 | 5 | 1 |
| off | 0.9999997705 | 0.99998917 | 0.0062479 | 0.222904 | 2 | 1 |

The indexed regression used to read the first B rows of a slot-indexed output buffer. Those rows could include inactive, unwritten slots and omit active slots. The corrected test hashes each selected slot in request order. Its digest is independent of unwritten memory and supersedes the earlier indexed digests. Wave 58, the cache with graph replay and the cache with eager execution all produced `c7e0499502e1482d7dce41b4d65b70e3e4261742321af94da1635e8f27ece5a3` for 3,324 active rows and 11 complete state snapshots, including inactive state slots.

With the cache requested, the physical GPU also completed a B1 32-step `no-fc` run under each fallback tier without allocating the cache.

The [FP16 projection test](../test/fp16_projection_test.cpp) checks row flags, subnormals, signed zeros, outliers, low mantissa bits, nonfinite values and 21 byte comparisons including output guards. The three tiers each passed standalone FP16 tests and all 21 runnable CTest cases. The MiSS model and two MTP fixtures were unavailable. The ordinary replay test passed 21 bitwise comparisons, 36 sync-mode comparisons and three final states. W8A16 passed 4,008 projections, 108 paired GEMVs and 17 residual tests. All 185 generated SPIR-V modules passed validation. All hardware tests used the same NVIDIA GPU.

## Reproduce

Run from the repository root after the [Vulkan build](../README.md#build--test).

```sh
cmake --build build-vulkan --target rwkv_vulkan_prefill_replay_test rwkv_vulkan_fp16_projection_test
model=/mnt/nvme0n1/rwkv7-g1n-7.2b-20261212-ctx65536.pth
replay=./build-vulkan/rwkv_vulkan_prefill_replay_test
./build-vulkan/rwkv_vulkan_fp16_projection_test
for cache in 0 1; do
  export RWKV_VULKAN_GEMV_CACHE=$cache
  for batch in 1 2 3 4 5 6 7; do
    "$replay" "$model" --decode-soak "$batch" 1080 no-fc
  done
  "$replay" "$model" --indexed-sweep
done
unset RWKV_VULKAN_GEMV_CACHE
```

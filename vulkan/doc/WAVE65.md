# Wave 65 · FP16 FFN value at 65–128, 161–192 and 225–255 rows

2026-12-28 · NVIDIA RTX PRO 6000 Blackwell Workstation Edition · driver 620.73.04 · Release · CUDA SM 120

## Dispatch

In the [Wave 64](WAVE64.md) build the FFN value multiply accounted for 28.7%, 28.5%, 32.3% and 29.1% of profiled GPU time at B96, B128, B192 and B255. The [Tier 1 dispatcher](../modeling_rwkv7/kernels/linear/projection.cpp) now selects three variants of the [cooperative multiply](../modeling_rwkv7/kernels/linear/shaders/cm2_product.glsl) for ordinary K × N weights, K = 16,384, N = 4,096, FP16 output without activation and 256-thread cooperative matrix 2 workgroups. Matching prefill shapes can use the same kernels.

| Rows | K partitions | Output tile | K step | Total workgroups |
| --- | ---: | ---: | ---: | ---: |
| 65–96 | 2 | 96 × 64 | 128 | 128 |
| 97–128 | 2 | 64 × 96 | 128 | 172 |
| 161–192 | 1 | 64 × 96 | 128 | 129 |
| 225–255 | 1 | 64 × 96 | 128 | 172 |

Each workgroup computes the transposed product with weights on the left and transposes the result on store. The physical tensors stay in place. The two-part kernels keep the split at K = 8,192, the FP32 planes spaced M × 4,096 floats apart and the existing final addition and FP16 rounding. The single-part kernels accumulate across all 16,384 entries before conversion. The optional N × K cache, [opt-in split above 128 rows](WAVE58.md#accuracy), one-part fallback at 65–128 rows and both lower tiers retain their previous paths. There is no new allocation or runtime setting.

## Handling the final columns

A width of 64 divides 4,096 evenly. At width 96, 42 full tiles leave just 64 columns. The [shader](../modeling_rwkv7/kernels/linear/shaders/gemm_f16_cm2.comp) shifts the final tile left by 32 columns to keep all weight loads in bounds. This keeps 43 column groups and replaces 32 columns of padding with duplicate reads. Only the reads overlap.

| Column group | Read interval | Write interval |
| --- | --- | --- |
| 0–40 | [0, 3936) | [0, 3936) |
| 41 | [3936, 4032) | [3936, 4000) |
| 42 | [4000, 4096) | [4000, 4096) |

The first 42 groups use a logical output width of 4,000. The last uses 4,096. Both use a physical row stride of 4,096. The [Khronos tensor layout and clamping rules](https://docs.vulkan.org/glslext/latest/glslext/nv/GLSL_NV_cooperative_matrix2.html) allow stores outside the logical extent to be discarded. Input row loads still zero-fill partial tiles. The compiler checks that each K partition contains whole tiles and that the weight tile fits within N. Only the weight load omits clamping.

## Candidate comparisons

These fixed-input tests used the same prompt and input IDs per batch, a fresh state per case, a 32-token prompt, 12 warmups and the median of 50 timed calls. The recurrent state advanced at each step. Controls ran at the beginning and end of the sweep.

| Case | B65 ms | B80 ms | B96 ms |
| --- | ---: | ---: | ---: |
| Control, first | 12.571 | 12.825 | 13.244 |
| Existing multiply with both reductions deferred | 12.769 | 12.984 | 13.359 |
| New multiply with both reductions deferred | 12.290 | 12.624 | 13.064 |
| New multiply alone | 12.298 | 12.681 | 13.039 |
| Control, last | 12.576 | 12.833 | 13.287 |

The 65–96 row path retains separate reductions for attention output and FFN value. The small differences between the two new schedules did not justify changing the consumers. Splitting the three RKV projections across differently sized workgroups also failed to give a consistent speedup. The sweep tried assigning two projections 64 groups each and the other 43 groups on the 188-SM test device. The original 43 groups per projection remained faster at 65–96 rows.

A separate search varied tile dimensions and layout, with the [Vulkan cooperative matrix benchmark](https://github.com/jeffbolznv/vk_cooperative_matrix_perf) as a reference. These shorter tests used one prompt token per row, four warmups and the median of ten timed calls. Among 34 candidates at 97–128 rows, moving the last tile inside the weight matrix and removing weight clamping saved 0.45–0.51 ms compared with the same transposed product using a clamped last tile.

| Case | B97 ms | B112 ms | B128 ms |
| --- | ---: | ---: | ---: |
| Control, first | 13.810 | 14.270 | 14.730 |
| 64 × 96 × 128, clamped | 13.740 | 14.185 | 14.663 |
| 64 × 96 × 128, shifted | 13.250 | 13.679 | 14.217 |
| Control, last | 14.112 | 14.357 | 15.050 |

Of 16 single-part candidates, the shifted kernel reduced median latency at B161, B192, B225 and B255 compared with both controls. At B160 it took 18.89 ms against 17.56–17.93 ms and at B224 it took 22.29 ms against 21.56–22.05 ms. Both ranges keep the Wave 64 prefix and tail dispatches.

The optional 4 GiB transpose cache was tested separately. None of 26 variants improved the average at B33, B48 and B64. The existing 96 × 64 × 128 NT attention kernel applied to cached FFN weights saved about 0.15 ms on average across B65, B80 and B96 in a short sweep. This remains a candidate for sustained testing.

## Sustained decode

The [soak test](../test/prefill_replay_test.cpp) used the 7.2B checkpoint, ordinary FP16 weights, dense FFN (`off`), graph replay and no MTP. Each batch started with fresh state, MT19937 seed 1380668983, a 32-token prompt per row and 12 warmups. Throughput uses the mean of 1,080 synchronous decode calls with changing IDs. Timing excludes model loading, prefill, ID generation, sampling and final readback. GPU jobs ran serially.

The same loop ran on all three builds. A local batch list selected 65/80/96, 97/112/128, 161/192 or 225/255 per model load. CUDA results for B161 and B192 come from Wave 64 on the same device with the same loop. The first two groups used successive builds as their kernels landed. Their measured shaders are byte-identical to the final versions.

| Batch | Wave 64 tok/s | Wave 65 tok/s | Gain | CUDA tok/s | Vulkan / CUDA | Mean ms | Old p95 ms | New p95 ms |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 65 | 5,178.7 | 5,253.3 | +1.44% | 5,514.2 | 95.27% | 12.3731 | 12.6342 | 12.5678 |
| 80 | 6,221.7 | 6,309.4 | +1.41% | 6,650.5 | 94.87% | 12.6794 | 12.9303 | 12.8749 |
| 96 | 7,216.3 | 7,285.7 | +0.96% | 7,448.1 | 97.82% | 13.1766 | 13.4202 | 13.4962 |
| 97 | 6,859.2 | 7,182.5 | +4.71% | 7,707.6 | 93.19% | 13.5050 | 14.3698 | 13.8343 |
| 112 | 7,660.2 | 8,030.7 | +4.84% | 8,707.3 | 92.23% | 13.9464 | 14.9225 | 14.3180 |
| 128 | 8,463.4 | 8,868.8 | +4.79% | 9,609.6 | 92.29% | 14.4325 | 15.3780 | 14.6281 |
| 161 | 8,114.0 | 7,930.5 | -2.26% | 11,161.8 | 71.05% | 20.3014 | 20.1527 | 23.3583 |
| 192 | 9,136.8 | 9,069.2 | -0.74% | 11,937.6 | 75.97% | 21.1705 | 21.1771 | 24.4262 |
| 225 | 9,548.7 | 9,730.9 | +1.91% | 13,115.6 | 74.19% | 23.1222 | 23.8341 | 23.3698 |
| 255 | 10,382.1 | 10,629.2 | +2.38% | 13,840.6 | 76.80% | 23.9905 | 24.8617 | 24.1600 |

B96 improved in throughput but had a higher p95. A second 1,080-step comparison in reverse order reproduced the direction. Throughput rose from 7,246.0 to 7,304.4 tok/s, while p95 went from 13.3164 to 13.4396 ms. Both runs produced the same digest.

A same-process comparison at B96 alternated the order of old and new kernels in four pairs of 270 timed calls, with changing IDs and the same prompt and warmup counts. Mean time improved in three pairs. Across all four, mean time fell from 13.355 to 13.315 ms. The new p95 was lower in each pair, including one noisy pair where both exceeded 15.6 ms. Given the opposite p95 direction in the longer tests, the latency improvement at the tail is uncertain.

At B161 and B192 the first long runs had lower medians but worse throughput. The slowest steps took 52.33 and 55.65 ms, versus 20.59 and 21.62 ms in the controls. Alternating kernels in the same process as above reduced mean step time from 19.820 to 19.633 ms at B161 and from 20.985 to 20.659 ms at B192. The new kernel was faster in three of four pairs at B161 and all four at B192.

Repeating both 1,080-step runs in reverse order gave the following results. The paired runs and the repeat support keeping the 64 × 96 tile. The sustained gains at these two sizes are uncertain. All ten measured batches remain below CUDA.

| Batch | Wave 64 tok/s | Wave 65 tok/s | Gain | Vulkan / CUDA | Old p95 ms | New p95 ms |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 161 | 8,172.0 | 8,200.0 | +0.34% | 73.46% | 19.9519 | 19.7395 |
| 192 | 9,204.6 | 9,314.5 | +1.19% | 78.03% | 20.9657 | 20.7295 |

## Accuracy and compatibility

The new [`--mid-sweep`](../test/prefill_replay_test.cpp) checks every batch size from 32 through 129. It uses a single MT19937 stream seeded with 1380668983, fresh state at each size, two prompt tokens per row and three changing decode inputs. It hashes the 294 successive FP32 logit buffers separately, then hashes the concatenated binary digests.

The final build reproduced the Wave 64 mid-sweep digest `585cc696315c50c05a0c474d4c30cb084c93eafb2f62979cf2783237f8cf2efc`. The 13-batch `--wide-sweep` matched the [earlier digests](WAVE62.md#accuracy-and-compatibility) in default, cached and optional two-way split modes. Every batch in the sustained table matched its Wave 64 digest over final logits, shift, WKV state and elapsed counters.

An independent host capture compared the build with both two-part kernels against Wave 64. All 6,204,162,048 bytes of output matched, with raw SHA-256 `3df380aa1701d8ebe9d886f4b50be6dd4f755cf43b7b0436f577794766c7a40d`. All 23,667 rows of 65,536 logits were finite on Vulkan and CUDA. Compared with CUDA, the two Vulkan builds had mean cosine similarity 0.9999994059, minimum cosine 0.99952552, RMS difference 0.00921234 and maximum absolute difference 0.591049. The same 75 rows differed from CUDA in top-1.

The [FP16 projection test](../test/fp16_projection_test.cpp) compares the full FP16 output and both FP32 partial buffers of two-way splits with a padded 256-row reference. It covers KN and cached NK weights, adds 79, 95, 112 and 127 rows and checks direct fallback with the aligned workspace one byte short at 65, 96, 97 and 128 rows. It checks unused workspace and output guards.

All 197 shader modules passed `spirv-val --target-env vulkan1.3`. Of these, 194 match the Wave 64 archive byte for byte. Three new variants replaced two obsolete ones.

Both default and opt-in Split-K passed 52 bitwise FFN transpose and workspace comparisons. Ordinary checkpoint replay produced 21 bitwise matches for logits and recurrent state. Across synchronization modes all 36 decode outputs and three final states matched. W8A16 passed 4,008 exact projections, 108 paired GEMV checks and 17 residual checks.

On this GPU, the default configuration, `RWKV_VULKAN_DISABLE_COOP2=1` and `RWKV_VULKAN_DISABLE_COOP=1` each passed the FP16 projection test, 92 TimeMix, 230 ChannelMix and 136 WKV checks. Each configuration passed 21 CTests and skipped three optional tests (MiSS, MTP and MTP K6). The linker warned about a possible conflict between libtrantor's libcrypto.so.3 dependency and libcrypto.so.4.

## Reproduce

Use the [Release build](../README.md#build--test). These commands run each measured batch individually.

```bash
model=/mnt/nvme0n1/rwkv7-g1n-7.2b-20261212-ctx65536.pth
unset RWKV_VULKAN_DISABLE_COOP2 RWKV_VULKAN_DISABLE_COOP RWKV_VULKAN_FFN_TRANSPOSE
unset RWKV_VULKAN_FFN_SPLIT_K RWKV_VULKAN_GEMV_CACHE RWKV_VULKAN_GEMM_CACHE
cmake --build build-vulkan -j12 --target rwkv_vulkan_prefill_replay_test rwkv_vulkan_fp16_projection_test
fp=./build-vulkan/rwkv_vulkan_fp16_projection_test
replay=./build-vulkan/rwkv_vulkan_prefill_replay_test
"$fp"
RWKV_VULKAN_FFN_SPLIT_K=2 "$fp"
"$replay" "$model" --mid-sweep
"$replay" "$model" --wide-sweep
RWKV_VULKAN_FFN_SPLIT_K=2 "$replay" "$model" --wide-sweep
RWKV_VULKAN_FFN_TRANSPOSE=1 "$replay" "$model" --wide-sweep
for batch in 65 80 96 97 112 128 161 192 225 255; do
  "$replay" "$model" --decode-soak "$batch" 1080 off
done
```

Checkpoint SHA-256 `af28887bda33f82a7432e0fcdadd63a9c67ff2690936dc967696c9873cece974`

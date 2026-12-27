# Wave 32 · W8A16 projections at 33–48 rows

2026-12-27 · RTX PRO 6000 Blackwell Workstation Edition · PCI `0000:01:00.0`

## Locating the B32 to B33 step

On [Wave 31](WAVE31.md) (`ec5b238`), median GPU time for one W8A16 decode graph rose from 3.551 ms at B32 to 4.709 ms at B33. A temporary build recorded timestamps at the start and end of the captured command buffer for 20 replays after five warmups. A separate build configuration added timestamps at existing compute barrier boundaries without adding barriers. The latter gives these approximate times across all 32 layers.

| Stage | B32 ms | B33 ms |
| --- | ---: | ---: |
| RKV and rank-in | 0.737 | 0.944 |
| Rank-out | 0.199 | 0.209 |
| Fused WKV | 0.389 | 0.403 |
| Attention output | 0.279 | 0.356 |
| FFN key | 0.745 | 0.936 |
| FFN value | 0.749 | 0.877 |

The largest increases coincided with W8A16 projections switching from 32×32 to 64×64 workgroups. With the new tile the whole-graph B33, B34 and B47 medians fell to 4.329, 4.349 and 4.668 ms from 4.709, 4.710 and 5.166 ms. The segmented profile is sensitive to instrumentation. At B34 the sum of stage medians rose from 4.240 to 4.291 ms despite the whole-graph improvement. At B48 the candidate whole-graph profile was an outlier at 7.404 ms. The performance comparisons below use independent runs with profiling off.

## Selected path

Aligned NK projections with 33–48 input rows use a 48×32 tile on the existing KHR cooperative matrix path. This covers linear, ReLU² and fused three-way RKV projections in decode and eligible prefill calls. Four subgroups compute the first 32 rows. Two reuse their weight fragments for the last 16 rows. The shader clamps activation reads, skips nonexistent fragments and bounds-checks partial and final stores. It uses 128 threads and 12,864 bytes of shared memory per workgroup.

The physical grid now has twice as many workgroups along N. The original logical grid determines the Split-K partitions. FP32 accumulation, scaling and reduction order are unchanged. All previous alignment, device capability and index checks still apply. FP16, the non-cooperative tier and the other W8A16 row ranges retain their existing kernels.

## W8A16 decode

Both sweeps use the same quantized 2.9B model, Release builds, graph replay, `--cmix-sparse off`, seed 1380668983 and a 32-token prompt. A temporary copy of `tools/bench_model.cpp` changes only the loop counts to ten warmups and 100 timed synchronous steps. Each cell is the median of three process medians in milliseconds per step. Runs alternate A/B, B/A, A/B with GPU idle checks. B16, B32 and B49 upwards are controls.

### Against Wave 31

| Batch | Control ms | Vulkan ms | Latency reduction |
| ---: | ---: | ---: | ---: |
| 16 | 3.166 | 3.151 | +0.5% |
| 32 | 3.682 | 3.668 | +0.4% |
| 33 | 4.852 | 4.450 | +8.3% |
| 34 | 4.715 | 4.369 | +7.3% |
| 36 | 4.774 | 4.380 | +8.2% |
| 40 | 4.885 | 4.488 | +8.1% |
| 44 | 5.020 | 4.644 | +7.5% |
| 47 | 5.172 | 4.691 | +9.3% |
| 48 | 4.623 | 4.476 | +3.2% |
| 49 | 4.665 | 4.763 | -2.1% |
| 64 | 4.898 | 4.904 | -0.1% |
| 65 | 5.731 | 5.663 | +1.2% |
| 96 | 6.248 | 6.180 | +1.1% |

In two sweeps with B49 directly following B48, the unchanged B49 path was 1.9% and 2.1% slower. A separate three-pair B49-only run measured 4.694 ms on Wave 31 and 4.699 ms on Wave 32, a 0.1% difference. The reason for the ordering sensitivity is unresolved.

### Against CUDA Release, SM 120

| Batch | Vulkan ms | CUDA ms | Time above CUDA |
| ---: | ---: | ---: | ---: |
| 16 | 3.169 | 3.034 | +4.5% |
| 32 | 3.664 | 3.569 | +2.6% |
| 33 | 4.457 | 3.624 | +23.0% |
| 34 | 4.452 | 3.677 | +21.1% |
| 36 | 4.428 | 3.733 | +18.6% |
| 40 | 4.523 | 3.848 | +17.5% |
| 44 | 4.648 | 3.960 | +17.4% |
| 47 | 4.736 | 4.071 | +16.3% |
| 48 | 4.522 | 4.086 | +10.7% |
| 49 | 4.745 | 4.108 | +15.5% |
| 64 | 4.885 | 4.557 | +7.2% |
| 65 | 5.721 | 4.749 | +20.5% |
| 96 | 6.225 | 5.278 | +17.9% |

## Rejected variants

- Reusing two 48-row tiles at B65–96 increased latency by 9.5%, 11.6% and 14.2% at B65, B80 and B96 in a separate three-pair comparison. These batches retain the 64×64 tile.
- At B34, a six-subgroup 48×32 tile took 5.194 ms and a four-subgroup 64×32 tile took 4.605 ms in short screening runs. The selected four-subgroup 48×32 tile took 4.446 ms. Increasing prefetch depth from four to five gave no clear benefit.
- Loading scales before the K loop increased B16 and B32 latency from 3.157 to 3.199 ms and 3.663 to 3.747 ms in three alternating pairs. Scale loads remain in the epilogue.
- A four-column vectorized epilogue with alignment checks reduced B16 from 3.156 to 3.133 ms and B32 from 3.662 to 3.649 ms. The B32 result reversed in one of three pairs. The small changes did not justify the extra path.

## Remaining gap

B16 and B32 remain 4.5% and 2.6% above CUDA in this sweep. At B33 the gap is 23.0%. A useful next experiment is to time FFN key, value and reduction as a single graph interval, with the same pair of timestamps on each backend. The segmented captures alone do not establish how much time a change to any one barrier would save. This wave did not retime FP16.

## Verification

- All 141 SPIR-V modules passed validation. All 11 pre-existing variants of the modified shader compiled byte for byte identically to Wave 31.
- Default, `RWKV_VULKAN_DISABLE_COOP2=1` and `RWKV_VULKAN_DISABLE_COOP=1` each passed 21 CTests. Each skipped `rwkv_miss_model_test`, `rwkv_mtp_test` and `rwkv_mtp_k6_test`. The existing libtrantor linker warning about libcrypto.so.3 and libcrypto.so.4 persists.
- Each tier passed 2,136 exact W8A16 projection cases, 108 paired GEMV and four residual comparisons, 29 FP16 KN, 24 rank-in, 48 rank-out and 20 bitwise WKV state and output comparisons. Projection coverage now includes M=40, 49, 96 and 97.
- All 13 W8A16 prefill replay comparisons of logits and recurrent state matched bitwise per tier.
- On the default tier, W8A16 matched Wave 31 byte for byte on all 2,223 standard and 4,088 additional rows of 65,536 logits and all 192 greedy tokens. The additional 4,088 rows also matched the KHR-only control with CoopMat2 disabled. Inputs follow [Wave 30](WAVE30.md#verification).
- Against CUDA, all 192 greedy tokens matched. Six of the 2,223 standard argmax indices differed, including four exact ties on CUDA. The largest CUDA gap was 0.0078125. Maximum and mean absolute differences were 0.08008 and 0.004145. Both Vulkan versions had identical differences against this CUDA run.

# Wave 42 · W8A16 row groups and 64-row projection tiles

2026-12-27 · NVIDIA RTX PRO 6000 Blackwell Workstation Edition · PCI `0000:01:00.0`

The control is [Wave 41](WAVE41.md) at `2d4f4bb`. This round targets the three independent RKV projections at B9–12 and the change from 48×32 to 64×64 workgroups at B49. All comparisons use the same fresh W8A16 conversion of the 2.9B model, dense FFN, seed 1380668983 and a 32-token prompt. The timing driver uses the Release model benchmark with ten warmups and 100 synchronous decode steps per batch. Each paired result is the median of three process medians. The order is A/B, B/A, A/B with graph replay on. Percentages use unrounded medians. Each sweep has its own control.

## B9–12

### Three RKV dispatches compared with a single grid

At B12 the profiler recorded 96 RKV dispatches per step, averaging 10.64 µs each. These accounted for 23.4% of the profiled GPU time. The three calls were already independent. They shared a barrier with the following rank-in projection.

The first prototype used the Z dimension of a single grid for the three sets of addresses. It kept the four-column dot product and each row group's reduction order. Dispatches per step fell from 358 to 294 and the profiler measured 22.85 µs per layer for RKV, down from 31.92. This profiler adds barriers around each dispatch and disables graphs. A separate graph experiment measured from the end of TimeMix to the end of rank-in at layers 3, 11, 19 and 27. That interval rose from 27.06 to 28.05 µs at B12. The graph measurement took the median of 20 four-layer means after five warmups.

| Batch order | Wave 41 B12 ms | Three-way B12 ms | Change in latency |
| --- | ---: | ---: | ---: |
| 8, 9, 10, 11, 12, 13, 16 | 3.524 | 3.502 | −0.6% |
| 12, 11, 10, 9, 8 | 3.479 | 3.490 | +0.3% |

In the reverse sweep B12 was slower in every pair. The unchanged B13 varied by 1.3% in the first sweep. The final build keeps the three independent calls.

### Keeping three row groups together

The [GEMV shader](../quant/shaders/w8a16_gemv.comp) previously gave one 128-thread workgroup 16 columns from a single group of up to four rows. Three workgroups visited the same weights. At 9–12 rows, two sets of three subgroups now each process four columns for all the input rows. Subgroup indices modulo three select rows 0–3, 4–7 or 8–11. Each subgroup still computes its own four columns and uses the original 16-element dot product and five-chunk stripes. The last group of one to three rows uses the original single accumulator. Full groups use the same even and odd accumulators before the subgroup sum.

[Host dispatch](../quant/rwkv_quantized.cpp) checks the 192-thread limit and X grid capacity before using this mapping. The existing NK layout, alignment, subgroup, K and N divisibility and single-split requirements remain in place. The two-column path handles devices below that workgroup limit, squared ReLU for the FFN key and other supported paired shapes. Only the four-column variants changed.

The first trial used a single set of three subgroups per workgroup. At B12 the FFN value projection rose from 26.37 to 34.08 µs and the vocabulary projection from 141.78 to 168.24 µs. The six-subgroup trial brought them to 25.73 and 135.80 µs. The following end-to-end sweeps have separate baselines. The three-subgroup sweep started at B8 and the six-subgroup sweep started at B12.

| B | Control ms | Three subgroups ms | Reduction | Control ms | Six subgroups ms | Reduction |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 9 | 3.244 | 3.183 | +1.9% | 3.261 | 3.220 | +1.3% |
| 10 | 3.348 | 3.296 | +1.6% | 3.369 | 3.320 | +1.4% |
| 11 | 3.513 | 3.438 | +2.1% | 3.490 | 3.402 | +2.5% |
| 12 | 3.528 | 3.776 | −7.0% | 3.463 | 3.375 | +2.5% |

## B49–64

[Wave 41](WAVE41.md#grouping-weight-loads-and-balancing-stores) found that grouping loads of cooperative weight fragments improved B49 and B64 but regressed B65–128. This round separates the kernels according to the number of workgroups along the row dimension. The 64×64 single-tile path now loads all valid weight fragments for two consecutive 32-wide K tiles before consuming them for each row band. Both loops guard the odd final tile. The original K partitions, MMA order, FP32 partials and final stores are unchanged.

The [shader build](../modeling_rwkv7/CMakeLists.txt) adds four modules totaling 49,932 bytes. Separate full and partial variants cover ordinary and three-way RKV projections. A distinct cache entry for single-tile projections prevents B64 and B128 from sharing a pipeline, or B63 and B65 from sharing a tail pipeline. All 13 previously compiled [narrow GEMM](../quant/shaders/w8a16_gemm_coop_narrow.comp) modules matched their Wave 41 binaries byte for byte. So did the two existing general GEMV modules.

The single-tile trial improved B49–63 by 5.3–9.6% across the sampled sizes. B64 improved by 2.9%, winning two of three pairs. A follow-up trial redistributed writes across the workgroup using 64-column rows in shared memory. Compared to the single-tile load change alone, this reduced B49 and B55 by 1.0% and 1.3%, left B56 flat and increased B60, B63 and B64 by 0.3%, 0.5% and 1.0%. The final 64-row path keeps the subgroup-local stores.

## Per-dispatch measurement

The temporary profiler tagged pipeline names with the projection dimensions and whether the caller requested a barrier. Mean µs per layer over ten steps after three warmups. RKV sums the three separate calls at small batches. The vocabulary head runs once per step. The profiler inserts extra synchronization, so the paired step results below are the performance test.

| B | Version | RKV | Output | FFN key | FFN value | Head |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 9 | Wave 41 | 34.56 | 11.31 | 23.32 | 27.32 | 122.60 |
| 9 | Wave 42 | 33.69 | 11.26 | 23.30 | 26.26 | 115.24 |
| 10 | Wave 41 | 33.72 | 12.45 | 23.62 | 26.29 | 128.21 |
| 10 | Wave 42 | 33.21 | 11.25 | 23.57 | 25.57 | 121.52 |
| 11 | Wave 41 | 33.54 | 11.26 | 24.92 | 26.29 | 135.75 |
| 11 | Wave 42 | 30.63 | 11.19 | 25.24 | 25.57 | 127.59 |
| 12 | Wave 41 | 31.92 | 10.31 | 25.35 | 26.37 | 141.78 |
| 12 | Wave 42 | 32.46 | 9.67 | 25.31 | 25.70 | 135.88 |
| 49 | Wave 41 | 28.40 | 13.08 | 27.20 | 29.88 | 129.16 |
| 49 | Wave 42 | 27.49 | 13.07 | 25.59 | 27.66 | 122.48 |
| 55 | Wave 41 | 29.46 | 13.07 | 27.40 | 29.74 | 132.24 |
| 55 | Wave 42 | 27.53 | 13.46 | 26.07 | 27.43 | 123.69 |
| 56 | Wave 41 | 29.50 | 13.07 | 27.43 | 29.93 | 133.13 |
| 56 | Wave 42 | 27.92 | 13.29 | 25.96 | 27.79 | 124.47 |
| 60 | Wave 41 | 30.65 | 13.08 | 27.51 | 29.90 | 134.45 |
| 60 | Wave 42 | 30.13 | 13.13 | 25.71 | 27.96 | 126.30 |
| 63 | Wave 41 | 31.21 | 13.10 | 27.70 | 29.96 | 137.84 |
| 63 | Wave 42 | 29.54 | 14.99 | 25.74 | 28.41 | 128.92 |
| 64 | Wave 41 | 28.52 | 13.08 | 26.43 | 28.89 | 130.85 |
| 64 | Wave 42 | 27.44 | 13.08 | 25.79 | 28.81 | 126.76 |
| 65 | Wave 41 | 36.42 | 14.80 | 37.91 | 39.70 | 230.40 |
| 65 | Wave 42 | 36.25 | 14.60 | 37.71 | 39.73 | 230.41 |
| 128 | Wave 41 | 37.87 | 17.00 | 39.72 | 40.47 | 245.38 |
| 128 | Wave 42 | 36.99 | 15.35 | 39.84 | 40.57 | 245.29 |

### Graph intervals

A second driver placed bottom-of-pipe timestamps after selected barriers during replay at layers 3, 11, 19 and 27. Each entry in µs is the median of 20 four-layer means after five warmups. Small batches measure the end of TimeMix through the end of rank-in, including RKV. The other sizes measure the end of ChannelMix through the next TimeMix, including FFN key and value and their reductions. The first four sizes in each profiler process were excluded. Instrumentation changes scheduling, so use the following intervals to locate costs and the uninstrumented results for comparisons of whole steps.

| B | Interval | Wave 41 µs | Wave 42 µs |
| ---: | --- | ---: | ---: |
| 9 | RKV and rank-in | 26.20 | 26.70 |
| 10 | RKV and rank-in | 28.25 | 28.00 |
| 11 | RKV and rank-in | 29.70 | 29.10 |
| 12 | RKV and rank-in | 27.18 | 26.62 |
| 49 | FFN and next TimeMix | 65.67 | 63.00 |
| 56 | FFN and next TimeMix | 68.15 | 65.60 |
| 63 | FFN and next TimeMix | 68.81 | 66.79 |
| 64 | FFN and next TimeMix | 66.08 | 66.21 |
| 65 | FFN and next TimeMix | 81.49 | 81.65 |

B12 illustrates the difference between the measurements. RKV alone took 0.54 µs longer per layer with the dispatch profiler. Its combined graph interval with rank-in fell by 0.56 µs. The attention output, FFN value and head projections also improved in the dispatch trace. B64 showed little change in the FFN graph interval, while RKV alone fell from 28.52 to 27.44 µs.

## Final decode vs Wave 41

Positive percentages indicate lower latency for Wave 42.

### W8A16

| Batch | Wave 41 ms | Wave 42 ms | Latency reduction | Wave 42 wins |
| ---: | ---: | ---: | ---: | ---: |
| 8 | 2.864 | 2.856 | +0.3% | 1/3 |
| 9 | 3.276 | 3.191 | +2.6% | 3/3 |
| 10 | 3.398 | 3.299 | +2.9% | 3/3 |
| 11 | 3.580 | 3.444 | +3.8% | 3/3 |
| 12 | 3.559 | 3.435 | +3.5% | 3/3 |
| 13 | 3.232 | 3.195 | +1.1% | 3/3 |
| 16 | 3.121 | 3.107 | +0.4% | 3/3 |
| 32 | 3.504 | 3.518 | -0.4% | 1/3 |
| 48 | 4.153 | 4.139 | +0.3% | 2/3 |
| 49 | 4.686 | 4.484 | +4.3% | 3/3 |
| 50 | 4.608 | 4.422 | +4.0% | 3/3 |
| 52 | 4.650 | 4.426 | +4.8% | 3/3 |
| 55 | 4.724 | 4.487 | +5.0% | 3/3 |
| 56 | 4.798 | 4.482 | +6.6% | 3/3 |
| 60 | 4.867 | 4.540 | +6.7% | 3/3 |
| 63 | 4.888 | 4.702 | +3.8% | 3/3 |
| 64 | 4.824 | 4.759 | +1.3% | 3/3 |
| 65 | 5.592 | 5.680 | -1.6% | 0/3 |
| 80 | 5.815 | 5.877 | -1.1% | 1/3 |
| 128 | 6.676 | 6.644 | +0.5% | 3/3 |

A repeat started with B65, B80 and B128 before testing the optimized sizes in descending order. The two builds use identical projection modules at those three larger sizes.

| B | Wave 41 ms | Wave 42 ms | Latency reduction | Wave 42 wins |
| ---: | ---: | ---: | ---: | ---: |
| 65 | 5.607 | 5.602 | +0.1% | 3/3 |
| 80 | 5.937 | 5.924 | +0.2% | 3/3 |
| 128 | 7.275 | 6.636 | +8.8% | 2/3 |
| 64 | 5.196 | 4.724 | +9.1% | 2/3 |
| 63 | 4.997 | 4.678 | +6.4% | 3/3 |
| 56 | 4.765 | 4.486 | +5.9% | 3/3 |
| 49 | 4.590 | 4.279 | +6.8% | 3/3 |
| 12 | 3.541 | 3.419 | +3.5% | 3/3 |
| 11 | 3.512 | 3.530 | -0.5% | 1/3 |
| 10 | 3.411 | 3.377 | +1.0% | 2/3 |
| 9 | 3.321 | 3.222 | +3.0% | 3/3 |

The first sweep favored Wave 42 in all 36 pairs at the 12 targeted sizes. B12 improved by 3.5% in both sweeps. B11 was sensitive to batch order, improving by 3.8% in the first sweep and regressing by 0.5% in the repeat. The B65 regression in the first sweep did not recur with B65 first. The unchanged B128 path also had large variation. Its three control medians in the repeat were 7.419, 7.275 and 6.546 ms. The 8.8% difference there cannot be attributed to this shader change.

## Final decode vs CUDA SM 120

A separate sweep paired fresh Vulkan runs with the CUDA Release build. Positive percentages indicate a Vulkan lead.

### W8A16

| Batch | CUDA ms | Wave 42 ms | Latency reduction | Wave 42 wins |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 2.436 | 2.285 | +6.2% | 3/3 |
| 4 | 2.841 | 2.560 | +9.9% | 3/3 |
| 8 | 2.887 | 2.887 | 0.0% | 2/3 |
| 9 | 2.910 | 3.225 | -10.8% | 0/3 |
| 10 | 2.935 | 3.321 | -13.2% | 0/3 |
| 11 | 2.946 | 3.465 | -17.7% | 0/3 |
| 12 | 2.959 | 3.483 | -17.7% | 0/3 |
| 16 | 3.035 | 3.115 | -2.6% | 0/3 |
| 32 | 3.573 | 3.498 | +2.1% | 3/3 |
| 33 | 3.632 | 3.964 | -9.1% | 0/3 |
| 48 | 4.091 | 4.070 | +0.5% | 2/3 |
| 49 | 4.113 | 4.432 | -7.8% | 0/3 |
| 50 | 4.131 | 4.420 | -7.0% | 0/3 |
| 52 | 4.201 | 4.336 | -3.2% | 0/3 |
| 55 | 4.307 | 4.351 | -1.0% | 0/3 |
| 56 | 4.323 | 4.389 | -1.5% | 0/3 |
| 60 | 4.457 | 4.449 | +0.2% | 2/3 |
| 63 | 4.532 | 4.504 | +0.6% | 2/3 |
| 64 | 4.555 | 4.816 | -5.7% | 0/3 |
| 65 | 4.748 | 5.648 | -19.0% | 0/3 |
| 80 | 5.011 | 5.770 | -15.1% | 0/3 |
| 96 | 5.289 | 6.087 | -15.1% | 0/3 |
| 128 | 5.946 | 6.628 | -11.5% | 0/3 |

## Alternating batches

A second driver kept independent states at B49 and B64, alternating fresh random token vectors every step. Each process performed 20 warmups and 1,000 measured synchronous calls at each size. The order was Wave 41, Wave 42, CUDA, CUDA, Wave 42, Wave 41. Each percentile pools 2,000 calls for one backend and size. The final logits from all four Vulkan processes matched byte for byte.

| B | Backend | P50 µs | P95 µs | P99 µs |
| ---: | --- | ---: | ---: | ---: |
| 49 | Wave 41 | 4,687.9 | 4,761.3 | 5,018.8 |
| 49 | Wave 42 | 4,417.4 | 4,513.7 | 4,662.0 |
| 49 | CUDA | 4,113.0 | 4,123.8 | 4,137.7 |
| 64 | Wave 41 | 4,691.1 | 4,759.5 | 4,832.9 |
| 64 | Wave 42 | 4,641.8 | 4,739.2 | 4,848.2 |
| 64 | CUDA | 4,557.1 | 4,567.4 | 4,578.9 |

At B49 the median improved by 5.8% over Wave 41 and remained 7.4% above CUDA. P99 fell by 356.8 µs. At B64 the median improved by 1.1% and remained 1.9% above CUDA. B64 P99 was 15.3 µs higher than Wave 41 and 269.3 µs higher than CUDA. These synchronous results leave a gap at both the median and the tail.

## Where the remaining time goes

B1, B4 and B32 won every pair against CUDA. B8, B48, B60 and B63 finished within 0.6% of CUDA, with only two wins each. The small differences are sensitive to run order. The B64 gap ranged from 1.9% in the alternating driver to 5.7% in the full sweep.

At B12, three separate RKV projections still account for 24.0% of the serialized GPU intervals. A follow-up should distinguish repeated activation reads from weight traffic across row groups. The grouped RKV dispatch experiment above already ruled out a consistent gain from reducing the dispatch count alone. Replacing the GEMV with a matrix multiply also changes the FP32 reduction order, as shown by the [Wave 39 accuracy comparison](WAVE39.md).

B65 adds a second 64-row workgroup along M. The FFN interval rises from 66.21 to 81.65 µs and the logical partition plan changes. A useful next test is a smaller physical tile for the second workgroup that keeps the original K boundaries and FP32 sum order. Applying the grouped weight loop to both tiles previously regressed B65–128. The FP16 projection and recurrent kernels are unchanged in this round. Their latest measurements are in [Wave 41](WAVE41.md#final-profile).

## Precision and compatibility

All six builds ran `cmake --build build-vulkan`, SPIR-V validation, and `ctest --test-dir build-vulkan --output-on-failure` on the default tier, with `RWKV_VULKAN_DISABLE_COOP2=1` and with `RWKV_VULKAN_DISABLE_COOP=1`. Each build passed 21 runnable CTests per tier. Each tier skipped `rwkv_miss_model_test`, `rwkv_mtp_test` and `rwkv_mtp_k6_test`. The final build validated 151 shader modules. The existing libtrantor linker warning about libcrypto.so.3 and libcrypto.so.4 remained. The CUDA regression target `rwkv_lighting_cuda` was up to date.

- Each prototype passed the standalone W8A16 projection test and byte comparisons with the control on 2,223 standard logit rows, 192 greedy tokens and 4,088 boundary logit rows. Each row covers the full 65,536-token vocabulary. The boundary cases use 32 batch sizes from 5 through 127, with a 32-token prompt and three subsequent random decode steps.
- The final [projection test](../test/w8a16_projection_test.cpp) revisits B64 after B128 and alternates full and partial 64-row tiles in the same process. Four-plane residual tests now include 49, 56, 63 and 65 rows. Each tier passed 2,968 exact W8A16 projections, 108 paired GEMV comparisons and 12 residual checks. The GEMV comparisons include 9–12 rows, K values 2,560, 5,120 and 10,240 and widths 64 and 72. They compare each row against the generic path, including guards after the output.
- Each tier also passed 124 WKV state and output comparisons, 29 FP16 KN, 12 NK and three-way, 32 rank-in, 56 rank-out, 35 wide rank-out and seven in-place residual checks.
- With both weight formats, each tier passed 13 prefill and decode replay comparisons plus 36 decode outputs and three final states across synchronization modes. Both fallback tiers also reproduced the corresponding Wave 41 W8A16 boundary results on all 4,088 full rows.
- A separate W8A16 greedy test used seed 1380668983 and 32 prompt tokens per sequence at B8–13, B16, B32 and B48–65. It generated 32 tokens per sequence at B12, B49, B56 and B64, and five elsewhere. All 10,527 rows of logits and token IDs matched Wave 41 exactly. The CUDA run agreed on 10,336 tokens and 1,107 of 1,128 complete sequences. At 9–12 rows all 534 tokens matched CUDA. At 49–64 rows 8,894 of 9,083 tokens and 884 of 904 complete sequences matched CUDA. Across the full sweep, four of the 21 first disagreements were at prefill and 14 involved tied logits. Later tokens in a divergent sequence can have different histories.
- On the standard set, both weight formats matched Wave 41 byte for byte on 2,223 rows and 192 greedy tokens. CUDA matched all 192 tokens per format. Against CUDA the W8A16 maximum and mean absolute errors were 0.08008 and 0.004142. Five of seven argmax disagreements were CUDA ties. Both non-tied disagreements had gaps no larger than 0.0078125 on either backend. The FP16 maximum and mean errors were 0.10177 and 0.004293, with CUDA ties on all four argmax disagreements.
- An extra test executable capped the new four-column eligibility check at 128 threads while keeping the real device and other checks unchanged. The two-column fallback passed the same 108 GEMV, 2,968 projection and 12 residual comparisons. All GPU measurements used the same NVIDIA device. The simulated limit only exercises dispatch logic.

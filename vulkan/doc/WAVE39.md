# Wave 39 · Low-rank output for 9–15 rows

2026-12-27 · NVIDIA RTX PRO 6000 Blackwell Workstation Edition · PCI `0000:01:00.0`

[Wave 38](WAVE38.md) at `576cbad` is the control. The profile below uses the same 2.9B model, a fresh W8A16 conversion and dense FFN. All decode step comparisons use Release builds, seed 1380668983, a 32-token prompt and graph replay. Each process times 100 synchronous steps after ten warmups. Each table compares three alternating pairs in A/B, B/A, A/B order using the median of the three process medians. Wall times exclude load and prompt processing.

## Why B12 takes longer than B16

A temporary profiler tagged W8A16 pipeline names with K, N and the presence of a following barrier to separate RKV from attention output. Each column gives the mean dispatch interval in µs over ten steps after three warmups and a profiler reset. The profiler disables graphs and inserts barriers before and after each dispatch. The RKV column adds the three projections at B8–12. B16 and B32 run one fused RKV dispatch. Separate reduction kernels are excluded. The vocabulary projection runs once per step. Other columns are per layer.

| B | RKV | Attention output | FFN key | FFN value | Rank-out | Vocabulary |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | 27.45 | 9.23 | 21.28 | 23.02 | 9.31 | 111.01 |
| 12 | 31.77 | 10.49 | 25.35 | 26.00 | 11.35 | 141.69 |
| 16 | 19.30 | 9.34 | 23.17 | 21.33 | 6.95 | 108.94 |
| 32 | 20.12 | 9.66 | 24.47 | 21.39 | 6.96 | 108.03 |

At B12 the ordinary four-column projections and two-column FFN key accounted for 71% of the profiled time. The largest difference relative to B16 is the three RKV calls. Two attempts to improve these projections kept the five 512-element chunks, FP32 FMA order, odd and even sums, and subgroup reduction.

- Two subgroups per four-column workgroup, including a four-column FFN key at B12, increased RKV from 10.59 to 11.07 µs per call and key from 25.35 to 27.65 µs. B12 went from 3.525 to 3.513 ms, but B9, B10 and B11 regressed by 1.1%, 1.4% and 0.7%.
- A shorter lookahead fetched the next set of four weight vectors during the previous chunk. B12 FFN value went from 26.00 to 26.87 µs. B12 stayed close to 3.55 ms, and B9–11 regressed by 1.9–4.3%.

Both builds matched the control on 2,223 W8A16 logit rows and all 192 standard greedy tokens. Neither change was kept.

## Rank-out across both weight types

The 2.9B model uses ranks 96, 96, 320 and 64. For a rank up to 128, the [GEMV shader](../modeling_rwkv7/kernels/linear/shaders/linear_wagv_rank_out_f16.comp) assigns eight lanes to a column. One 256-thread workgroup covers 32 columns. At rank 320 the previous path assigned a subgroup to a column. Each workgroup staged and activated the same four input rows for only eight output columns. At C=2,560 the longest rank required 320 workgroups per row group and the three shorter ranks returned early in 240 of their 320 workgroups.

The new shader gives each subgroup four independent columns spaced eight columns apart. All groups now cover 32 columns per workgroup. The grid uses 80 workgroups along X. The 320-wide gate computes its sigmoid a quarter as many times. Lanes retain their K stripe, eight-element FP32 dot products, accumulation order and subgroup reduction. At most four rows contribute to a column. Partial row groups skip invalid inputs and outputs.

[Dispatch](../modeling_rwkv7/kernels/linear/projection.cpp) requires 9–15 rows, C divisible by 32, a 32-lane subgroup, room for 144 bytes of push constants, aligned buffers and positive ranks divisible by 32 up to 512 with at least one rank above 128. Three- and four-projection launches share the same shader. The original two GEMV SPIR-V modules remained byte-identical to the control (46,348 and 47,080 bytes). The additional module is 33,452 bytes.

### Isolated trials

The initial trials ran on 4–15 rows. The first version paired columns within a subgroup. The second computed four at once. The third also loaded eight FP16 inputs per invocation, evaluated the sigmoid with a shared exponential of the negative absolute value, and used a single shared-memory barrier. All versions passed the standard logit and token checks in both weight formats.

Each entry below is a percentage reduction in median step latency from that trial's own control. Positive values are faster.

| Columns | Model | B4 | B8 | B12 | B13 | B15 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Two | W8A16 | -1.4% | +0.3% | +0.1% | -0.0% | -0.1% |
| Two | FP16 | -0.9% | -0.3% | +1.3% | +1.5% | +0.9% |
| Four | W8A16 | -1.5% | -0.1% | +1.4% | +0.8% | +0.6% |
| Four | FP16 | -0.5% | +1.2% | +8.4% | +2.6% | +4.7% |
| Four + wide loads | W8A16 | -1.3% | -0.1% | +0.9% | +1.7% | +1.3% |
| Four + wide loads | FP16 | -0.8% | +2.7% | +1.3% | +3.8% | +3.5% |

The B4 regression was consistent across all three versions. W8A16 B8 was close to flat. The final route keeps the original shader through B8 and uses the four-column implementation with the original activation staging from B9 through B15. B16 and above retain the existing tier selection. The large FP16 percentage changes are sensitive to timing variation. For example, the B12 control in the second trial ranged from 5.174 to 5.453 ms. The candidate ranged from 4.914 to 5.377 ms.

### Rank-out GPU time

The first four columns below use W8A16 dispatch profiling. The remaining columns use bottom-of-pipe timestamps after rank-in and rank-out in the recorded graph at zero-based layers 3, 11, 19 and 27. Each graph entry is the median of 20 four-layer means in µs after five warmups. B5 ran first and was discarded. Small intervals are sensitive to scheduling and timestamp overhead. Use the uninstrumented step times below to assess performance.

| B | Dispatch old | Two | Four | Four + loads | W8 graph old | Four | Four + loads | FP16 graph old | Four | Four + loads |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 9 | 11.21 | 9.40 | 9.38 | 9.27 | 10.17 | 7.06 | 7.21 | 10.34 | 7.47 | 7.42 |
| 10 | 11.18 | 9.32 | 9.30 | 9.29 | 9.36 | 7.48 | 7.41 | 11.46 | 7.53 | 8.84 |
| 11 | 11.22 | 9.42 | 9.23 | 9.23 | 9.52 | 7.71 | 7.56 | 11.29 | 7.82 | 8.99 |
| 12 | 11.36 | 11.40 | 9.31 | 9.35 | 9.83 | 8.10 | 7.80 | 11.52 | 9.41 | 9.17 |
| 13 | 11.35 | 11.17 | 11.13 | 11.09 | 10.69 | 9.62 | 9.35 | 12.28 | 10.74 | 10.74 |
| 15 | 12.09 | 11.19 | 11.19 | 11.15 | 13.49 | 10.17 | 10.41 | 12.72 | 11.56 | 11.52 |

## Final decode vs Wave 38

### W8A16

| Batch | Control ms | Vulkan ms | Latency reduction |
| ---: | ---: | ---: | ---: |
| 4 | 2.558 | 2.560 | -0.1% |
| 8 | 2.859 | 2.863 | -0.2% |
| 9 | 3.255 | 3.225 | +0.9% |
| 10 | 3.380 | 3.379 | +0.0% |
| 11 | 3.593 | 3.512 | +2.2% |
| 12 | 3.579 | 3.527 | +1.4% |
| 13 | 3.219 | 3.203 | +0.5% |
| 14 | 3.223 | 3.194 | +0.9% |
| 15 | 3.338 | 3.299 | +1.2% |
| 16 | 3.136 | 3.121 | +0.5% |

### FP16

| Batch | Control ms | Vulkan ms | Latency reduction |
| ---: | ---: | ---: | ---: |
| 4 | 4.345 | 4.325 | +0.5% |
| 8 | 5.040 | 5.051 | -0.2% |
| 9 | 5.100 | 4.896 | +4.0% |
| 10 | 5.114 | 4.915 | +3.9% |
| 11 | 5.179 | 4.963 | +4.2% |
| 12 | 5.201 | 4.935 | +5.1% |
| 13 | 5.317 | 4.962 | +6.7% |
| 14 | 5.333 | 5.016 | +6.0% |
| 15 | 5.405 | 5.116 | +5.4% |
| 16 | 5.107 | 4.974 | +2.6% |

W8A16 B9, B11 and B12 ran faster in all three pairs. B10 and B13–15 ran faster in two pairs. FP16 improved in every pair at all seven targeted sizes, but the magnitude is uncertain. Unchanged B16 improved by 2.6% in the FP16 comparison. B4, B8 and B16 are outside the final dispatch range.

## CUDA SM 120 comparison

The CUDA runs used a separate sweep with fresh Vulkan runs. Negative percentages indicate a Vulkan lead.

### W8A16

| Batch | Vulkan ms | CUDA ms | Time above CUDA |
| ---: | ---: | ---: | ---: |
| 1 | 2.287 | 2.436 | -6.1% |
| 4 | 2.561 | 2.836 | -9.7% |
| 8 | 2.865 | 2.886 | -0.7% |
| 9 | 3.263 | 2.909 | +12.2% |
| 10 | 3.399 | 2.934 | +15.8% |
| 11 | 3.564 | 2.945 | +21.0% |
| 12 | 3.598 | 2.959 | +21.6% |
| 13 | 3.192 | 2.977 | +7.2% |
| 14 | 3.233 | 2.989 | +8.1% |
| 15 | 3.313 | 3.019 | +9.7% |
| 16 | 3.129 | 3.033 | +3.2% |
| 32 | 3.614 | 3.574 | +1.1% |
| 64 | 4.713 | 4.548 | +3.6% |
| 128 | 6.529 | 5.920 | +10.3% |

### FP16

| Batch | Vulkan ms | CUDA ms | Time above CUDA |
| ---: | ---: | ---: | ---: |
| 1 | 4.065 | 3.959 | +2.7% |
| 4 | 4.401 | 4.280 | +2.8% |
| 8 | 5.062 | 4.362 | +16.1% |
| 9 | 4.926 | 4.352 | +13.2% |
| 10 | 4.980 | 4.383 | +13.6% |
| 11 | 5.043 | 4.395 | +14.7% |
| 12 | 5.035 | 4.413 | +14.1% |
| 13 | 5.071 | 4.426 | +14.6% |
| 14 | 5.145 | 4.441 | +15.9% |
| 15 | 5.245 | 4.467 | +17.4% |
| 16 | 5.017 | 4.471 | +12.2% |
| 32 | 5.449 | 4.722 | +15.4% |
| 64 | 6.183 | 5.241 | +18.0% |
| 128 | 7.806 | 6.326 | +23.4% |

FP16 prefill of 1,024 tokens in eight 128-token chunks took 70.766 ms on Vulkan and 79.192 ms on CUDA. The prefill benchmark used one warmup and three repetitions per process.

## Final decode profile

A separate run of the final library reset dispatch counters after three warmups per batch and profiled ten decode steps. The table reports shares of total timed GPU intervals. Main projections include RKV, attention output, FFN, vocabulary and their reductions. Rank-in includes its reduction. Mix covers TimeMix and ChannelMix input preparation. Rounding can move totals away from 100%. The profiler serializes dispatches and adds barriers. Use the uninstrumented graph comparisons above for end-to-end latency.

| Model | B | Main projections | Rank-in | Rank-out | WKV | Mix | Other |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| W8A16 | 1 | 67.9% | 7.1% | 6.8% | 5.0% | 12.5% | 0.6% |
| W8A16 | 8 | 69.0% | 7.4% | 7.5% | 5.7% | 9.9% | 0.6% |
| W8A16 | 12 | 72.7% | 6.5% | 6.6% | 5.1% | 8.6% | 0.5% |
| W8A16 | 16 | 65.7% | 11.4% | 5.6% | 7.2% | 9.5% | 0.7% |
| W8A16 | 32 | 63.1% | 10.6% | 5.2% | 10.0% | 10.5% | 0.5% |
| W8A16 | 64 | 65.6% | 9.0% | 5.3% | 11.4% | 8.2% | 0.5% |
| W8A16 | 128 | 62.6% | 10.0% | 4.9% | 14.8% | 7.3% | 0.4% |
| FP16 | 1 | 79.8% | 4.6% | 4.2% | 3.3% | 7.7% | 0.4% |
| FP16 | 8 | 78.7% | 4.5% | 5.0% | 5.0% | 6.5% | 0.3% |
| FP16 | 12 | 78.4% | 4.9% | 4.9% | 4.9% | 6.5% | 0.3% |
| FP16 | 16 | 75.8% | 9.3% | 3.6% | 4.7% | 6.3% | 0.3% |
| FP16 | 32 | 74.4% | 8.8% | 3.5% | 6.3% | 6.7% | 0.3% |
| FP16 | 64 | 73.1% | 8.0% | 3.9% | 8.3% | 6.4% | 0.3% |
| FP16 | 128 | 71.0% | 8.4% | 3.2% | 11.6% | 5.6% | 0.2% |

At W8A16 B16 and B32 the gap to CUDA is 96 and 40 µs per step. Main projections take almost two thirds of the timed intervals. Rank-in and its reduction together cost 14.18 and 14.16 µs per layer in the serialized run. Measure how much of that work overlaps RKV in graph replay before changing its synchronization. A second profile of the control confirmed a large discontinuity at B12. Three RKV calls took 32.01 µs per layer at B12, 28.29 at B13 and a single fused call took 19.32 at B16.

FP16 B128 trails by 1.480 ms per step. FFN value and key account for 20.8% and 18.7% of profiled GPU time, followed by fused RKV at 17.8% and packed WKV at 11.6%. Rank-out now contributes 3.2% at this size. The next high-value measurement is the combined FFN interval in a recorded graph, including its dependencies. [Wave 37](WAVE37.md) showed that improving isolated FFN dispatches alone could slow down the full step.

## Verification

- The two W8A16 GEMV trials validated 145 SPIR-V modules each. The rank-out trials and final build validated 146 each. Every build passed 21 runnable CTests in each of default, `RWKV_VULKAN_DISABLE_COOP2=1` and `RWKV_VULKAN_DISABLE_COOP=1`. Each tier skipped `rwkv_miss_model_test`, `rwkv_mtp_test` and `rwkv_mtp_k6_test`. The libtrantor warning about libcrypto.so.3 and libcrypto.so.4 remained. All tests used the same NVIDIA device.
- [The FP16 projection test](../test/fp16_projection_test.cpp) checks all seven row counts and ranks 160, 256, 288, 320 and 512. For each random input, adding one column to the 64-column test forces the original path and preserves the first 64 weight rows. The first 64 columns of each group must match byte for byte. The test also checks the output guard. Each tier passed 35 such checks and seven in-place residual cases.
- Each tier also passed 29 KN, 12 NK and three-way, 32 rank-in and 56 rank-out checks, 2,136 W8A16 projections, 108 paired GEMVs, four residual checks, 40 WKV, 56 TimeMix and 224 ChannelMix comparisons. Both models passed 13 prefill and decode replay checks per tier, plus 36 sync/async output matches and three final recurrent state matches.
- Each model matched Wave 38 byte for byte across 2,223 standard and 4,088 additional full logit rows on the default tier. Both fallback tiers matched their own controls on the 4,088 extra rows. Each row contains all 65,536 logits. All 192 standard greedy tokens per model matched the control and CUDA.
- Against the first CUDA reference, FP16 maximum and mean absolute logit error on standard rows were 0.10177 and 0.004267. W8A16 errors were 0.125 and 0.004226. All four FP16 argmax disagreements were CUDA ties. Five of eight W8A16 disagreements were CUDA ties. The largest gap between the top choices for W8A16 was 0.0078125 on either backend.
- The [B1–17 greedy test](WAVE37.md#greedy-trajectories-at-b117) gave identical logits and token IDs to Wave 38 across 4,896 rows for each model. FP16 matched 4,781 of 4,896 tokens and 149 of 153 complete sequences against CUDA. W8A16 matched 4,764 tokens and 147 sequences. Three of four FP16 first differences and five of six W8A16 first differences involved ties. The two untied differences were FP16 B13 step 3 and W8A16 B7 step 4. Subsequent tokens use different histories.

### W8A16 rounding and repeatability

Two additional runs of the unchanged CUDA reference changed at least one logit in 904 and 905 of 2,223 standard rows relative to the first run. The maximum absolute changes were 0.0703125 and 0.09375. One and two rows changed argmax respectively. Against the same Vulkan output the three CUDA runs disagreed on eight, seven and six rows. All three produced the same 192 greedy tokens. This variability limits the interpretation of a one-row change in CUDA agreement.

A standalone projection check used three random draws from seed 1380668983, FP16 inputs uniform on [−1, 1], uniform signed bytes and FP16 scales drawn from [0.1, 2.1] divided by 1,024 before conversion. The first 12 rows were shared across batches 12, 13 and 16. Vulkan ran GEMV at B12 and KHR cooperative matrices at B13 and B16. CUDA ran the corresponding packed projections with KN layout for value. Attention and value used four K splits except for Vulkan B12. Head and key used one split.

Counts below compare the first 2,048 columns against a CPU FP64 dot product, scaling and optional squared ReLU with one final cast to FP16. Each cell counts mismatches out of 73,728 results. The two KHR sizes agreed across all columns.

| Projection (K × N) | Vulkan GEMV | Vulkan KHR | CUDA B12 |
| --- | ---: | ---: | ---: |
| Head 2,560 × 65,536 | 39 | 620 | 620 |
| Key 2,560 × 10,240 | 23 | 464 | 18,385 |
| Attention 2,560 × 2,560 | 50 | 184 | 189 |
| Value 10,240 × 2,560 | 51 | 669 | 661 |

The KHR head matched CUDA on all 2,359,296 values. GEMV differed on 19,068 but gave fewer rounding mismatches against FP64. For key, [CUDA](../../quant/gemmv/rwkv_w8a16.cu) rounds the scaled projection to FP16 before squaring. Applying squared ReLU to CUDA's separately computed FP16 linear output reproduced every fused key output at all three sizes. Rounding the CPU reference before squaring reduced the CUDA B12 mismatch count from 18,385 to 239. Both [Vulkan GEMV](../quant/shaders/w8a16_gemv.comp) and [Vulkan KHR](../quant/shaders/w8a16_gemm_coop_narrow.comp) square in FP32. The production projection choice and rounding order remain unchanged. This synthetic check isolates arithmetic effects and cannot establish model quality.

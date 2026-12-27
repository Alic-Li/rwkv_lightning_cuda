# Wave 41 · W8A16 projection costs at 33–48 rows

2026-12-27 · NVIDIA RTX PRO 6000 Blackwell Workstation Edition · PCI `0000:01:00.0`

[Wave 40](WAVE40.md) at `50854cf` is the control. This round focuses on the largest jump in W8A16 decode latency above B16. The 2.9B model, W8A16 conversion, dense FFN, seed 1380668983 and 32-token prompt follow the previous comparison.

## Inference paths

- [ModelBackend](../rwkv7_fast_v4.cpp) submits one token per sequence for decode. The synchronous entry waits on the logits workspace stream when asynchronous submission is enabled. Prefill passes the sequences to the shared forward implementation. These timings cover the synchronous model call with device logits.
- [The forward loop](../modeling_rwkv7/forward/forward.cpp) handles graph capture and replay, state and scratch storage. Each layer combines TimeMix, RKV and low-rank projections, the recurrent WKV update, attention output, ChannelMix and the FFN. The final normalization and vocabulary projection run once per step. Independent projections can share a barrier, and the next mix can consume correctly aligned four-plane partials directly.
- [FP16 projection dispatch](../modeling_rwkv7/kernels/linear/projection.cpp) can use NV cooperative matrix 2 on capable devices. The second tier uses KHR cooperative matrices. The third uses ordinary compute shaders. The tiers share the same forward API. The forced fallback runs here test those branches on the same NVIDIA device.
- [W8A16 dispatch](../quant/rwkv_quantized.cpp) uses GEMV through 12 rows on this model. For aligned NK matrices the KHR kernels cover 13–16, 17–32, 33–48 and 49–128 rows with 16×32, 32×32, 48×32 and 64×64 physical tiles respectively. The logical plan determines K partitions before this choice. The matrix instructions consume half activations and dequantized signed bytes, with FP32 accumulation. The default W8A16 path uses KHR even when NV cooperative matrix 2 is available.

## Where the additional work goes

The per-dispatch profiler measured ten steps after three warmups, with graph replay disabled. Each entry is the mean time in µs per call. The head runs once per step. Each of the other projections runs 32 times. FFN reduction times are separate.

| B | RKV | Attention output | FFN key | FFN value | Head |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | 19.29 | 9.35 | 23.19 | 21.37 | 108.90 |
| 32 | 20.08 | 9.58 | 24.40 | 21.40 | 108.33 |
| 33 | 28.00 | 11.65 | 30.38 | 29.59 | 124.17 |
| 40 | 28.43 | 12.46 | 31.31 | 29.45 | 127.91 |
| 47 | 29.67 | 13.11 | 31.36 | 29.54 | 130.25 |
| 48 | 29.17 | 13.49 | 29.73 | 25.56 | 132.32 |

The first 32 rows use four 16×16 accumulators per workgroup. The [48×32 shader](../quant/shaders/w8a16_gemm_coop_narrow.comp) adds two more accumulators even at B33. At that boundary FFN value also changes from six K partitions and a separate reduction to four partitions reduced in the next TimeMix. The WKV variant stays the same.

A second profiler recorded bottom-of-pipe timestamps at layers 3, 11, 19 and 27 in graph replay. It measured from the end of ChannelMix through the end of the following TimeMix. Each value is the median of 20 four-layer means after five warmups. A repeat with B5 and B8 first avoided unreliable intervals at the beginning of the initial run. The combined interval includes any intervening reductions.

| B | Key µs | Value µs | Value reduction µs | Next TimeMix µs | Combined µs |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | 21.88 | 20.56 | 3.31 | 5.28 | 51.03 |
| 32 | 23.29 | 20.62 | 3.22 | 5.35 | 52.47 |
| 33 | 29.11 | 27.70 | fused | 6.65 | 63.41 |
| 36 | 29.22 | 28.08 | fused | 7.02 | 64.34 |
| 40 | 30.61 | 28.36 | fused | 7.14 | 66.08 |
| 47 | 33.82 | 28.54 | fused | 7.08 | 69.42 |

These are diagnostic measurements. Timestamps affect scheduling, and the run with separate dispatches introduces additional barriers. All end-to-end comparisons below use uninstrumented graphs.

## Screening

| B33 variant | RKV µs | FFN key µs | FFN value µs | Head µs | Step ms, single run |
| --- | ---: | ---: | ---: | ---: | ---: |
| Three subgroups, two column fragments each | 35.96 | 44.07 | 40.13 | 171.84 | 5.336 |
| Adjacent K tiles in one padded row | 28.86 | 31.52 | 29.56 | 117.91 | 4.360 |
| Eight subgroups, 48×64 outputs | 40.14 | 47.38 | 43.97 | 176.97 | 5.769 |
| Whole-row stores with four subgroups | 27.59 | 29.95 | 28.54 | 122.62 | 4.175 |

The adjacent K layout saved time at the head but regressed the repeated RKV and key projections. The three-subgroup and wider tiles both made the projections slower. Before timing, correctness checks caught missing stores and missing loads for columns 16–31 in the three-subgroup prototype. The standalone projection test also caught an accidental edit to the signed-byte mask in the first adjacent K build at M13, K32, N64. Only corrected builds appear in the table.

Whole-row stores alone reduced the median by 1.3% at B33, 1.5% at B40, 1.7% at B47 and 1.4% at B48. B36 and B44 regressed by 3.4% and 0.6% in the same three pairs. Extending the store to the smaller tiles cost 0.8% each at B13, B15 and B16, with B32 essentially flat. Those tiles keep their original stores.

## Grouping weight loads and balancing stores

The KHR kernel still stages two consecutive 32-wide K tiles at a time. Previously each subgroup loaded one 16×16 weight fragment, tested which row bands it owned and issued the corresponding multiply-adds before loading the next weight fragment. On the 48-row path the kernel now loads up to four fragments together, then tests band ownership once per band and consumes the fragments in their original order. An odd final tile supplies only two fragments. Empty splits still produce zero. Neither the FP32 partials nor the reduction tree changed.

Four subgroups share six result fragments. The first two subgroups produce two fragments each and the others produce one each. The shader now stores those fragments in a single 48×32 FP32 matrix with a padding vector after every row. The existing tile allocation accommodates all 432 vectors. A workgroup barrier makes the fragments visible to the other subgroups. Each subgroup then writes 32 adjacent columns of one row at a time. Only the last 16 rows need a tail check. Linear, squared ReLU and three-way RKV projections share the layout.

The following sweep also grouped weight loads for all the other narrow tiles. These data informed the choice of where to use the new loop. Only the 48-row shader used whole-row stores in this sweep.

| B | Wave 40 ms | All tiles ms | Latency reduction |
| ---: | ---: | ---: | ---: |
| 16 | 3.107 | 3.116 | −0.3% |
| 24 | 3.296 | 3.383 | −2.6% |
| 32 | 3.382 | 3.493 | −3.3% |
| 33 | 4.277 | 4.003 | +6.4% |
| 40 | 4.321 | 4.114 | +4.8% |
| 47 | 4.449 | 4.258 | +4.3% |
| 48 | 4.409 | 4.118 | +6.6% |
| 49 | 4.664 | 4.432 | +5.0% |
| 64 | 4.810 | 4.722 | +1.8% |
| 65 | 5.550 | 5.784 | −4.2% |
| 96 | 6.055 | 6.350 | −4.9% |
| 128 | 6.563 | 7.041 | −7.3% |

At B49–64 one workgroup covers the row dimension. B65–128 needs two, using the same 64×64 shader family. A separate single-tile specialization could test the B49–64 improvement in isolation. The final change applies only to aligned NK projections at 33–48 rows. It also covers eligible prefill calls with those row counts. Recompiling the other eleven variants of the same GLSL file produced byte-identical SPIR-V to Wave 40. The host dispatch, device checks, workgroup size, shared allocation and public APIs are unchanged.

### Final per-dispatch measurements

| B | RKV µs | Attention output µs | FFN key µs | FFN value µs | Head µs |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 32 | 20.19 | 9.45 | 24.51 | 21.44 | 108.33 |
| 33 | 25.00 | 11.32 | 27.65 | 25.37 | 117.50 |
| 36 | 25.33 | 11.08 | 27.91 | 25.44 | 117.69 |
| 40 | 25.64 | 11.12 | 28.25 | 26.06 | 120.01 |
| 44 | 25.66 | 11.14 | 28.74 | 26.20 | 120.61 |
| 47 | 25.91 | 11.42 | 28.62 | 26.38 | 122.35 |
| 48 | 25.43 | 11.89 | 27.20 | 23.68 | 124.87 |
| 49 | 28.57 | 13.08 | 27.28 | 29.83 | 129.24 |

At B33 graph replay measured 26.39 µs for key, 24.30 µs for value and 6.73 µs for the next TimeMix. The combined interval decreased from 63.41 to 57.40 µs. At B32 the unchanged combined interval measured 52.93 µs in the final run, versus 52.47 µs in the control.

All paired sweeps used Release builds, ten warmups and 100 synchronous steps per process and batch. Each cell is the median of three process medians. The process order was A/B, B/A, A/B. CUDA uses SM 120. Percentages use the unrounded process medians.

## Final decode vs Wave 40

Positive percentages indicate lower latency for Wave 41.

### W8A16

| Batch | Wave 40 ms | Wave 41 ms | Latency reduction | Wave 41 wins |
| ---: | ---: | ---: | ---: | ---: |
| 16 | 3.039 | 3.042 | -0.1% | 2/3 |
| 32 | 3.468 | 3.475 | -0.2% | 1/3 |
| 33 | 4.222 | 3.994 | +5.4% | 3/3 |
| 34 | 4.173 | 3.985 | +4.5% | 3/3 |
| 35 | 4.146 | 3.999 | +3.5% | 3/3 |
| 36 | 4.139 | 4.007 | +3.2% | 3/3 |
| 40 | 4.274 | 4.104 | +4.0% | 3/3 |
| 44 | 4.315 | 4.179 | +3.2% | 3/3 |
| 47 | 4.408 | 4.223 | +4.2% | 3/3 |
| 48 | 4.496 | 4.082 | +9.2% | 3/3 |
| 49 | 4.694 | 4.633 | +1.3% | 3/3 |
| 64 | 4.846 | 4.800 | +1.0% | 2/3 |

The changed sizes each won all three pairs. B16, B32, B49 and B64 use unchanged shaders. Their measured variations illustrate the effect of run order and other timing noise.

A second sweep reversed the order of the eight changed sizes. Each again favored the candidate in all three pairs.

| B | Wave 40 ms | Wave 41 ms | Latency reduction |
| ---: | ---: | ---: | ---: |
| 48 | 4.332 | 4.046 | +6.6% |
| 47 | 4.564 | 4.238 | +7.1% |
| 44 | 4.382 | 4.178 | +4.7% |
| 40 | 4.319 | 4.105 | +5.0% |
| 36 | 4.215 | 4.019 | +4.7% |
| 35 | 4.221 | 4.006 | +5.1% |
| 34 | 4.185 | 3.977 | +5.0% |
| 33 | 4.162 | 3.962 | +4.8% |

## Final decode vs CUDA SM 120

A separate sweep paired fresh Vulkan runs with the CUDA Release build. Positive percentages indicate a Vulkan lead.

### W8A16

| Batch | CUDA ms | Wave 41 ms | Latency reduction | Wave 41 wins |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 2.436 | 2.287 | +6.1% | 3/3 |
| 4 | 2.839 | 2.559 | +9.9% | 3/3 |
| 8 | 2.886 | 2.885 | +0.1% | 2/3 |
| 12 | 2.960 | 3.611 | -22.0% | 0/3 |
| 16 | 3.035 | 3.096 | -2.0% | 0/3 |
| 24 | 3.291 | 3.441 | -4.6% | 0/3 |
| 32 | 3.580 | 3.394 | +5.2% | 3/3 |
| 33 | 3.632 | 3.910 | -7.6% | 0/3 |
| 34 | 3.678 | 3.915 | -6.4% | 0/3 |
| 35 | 3.712 | 3.929 | -5.8% | 0/3 |
| 36 | 3.731 | 3.965 | -6.3% | 0/3 |
| 40 | 3.848 | 4.032 | -4.8% | 0/3 |
| 44 | 3.962 | 4.086 | -3.1% | 0/3 |
| 47 | 4.071 | 4.151 | -2.0% | 0/3 |
| 48 | 4.097 | 4.094 | +0.1% | 2/3 |
| 49 | 4.115 | 4.704 | -14.3% | 0/3 |
| 64 | 4.558 | 5.323 | -16.8% | 0/3 |
| 96 | 5.269 | 6.296 | -19.5% | 0/3 |
| 128 | 5.945 | 7.421 | -24.8% | 0/3 |

### FP16

| Batch | CUDA ms | Wave 41 ms | Latency reduction | Wave 41 wins |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 3.960 | 4.066 | -2.7% | 0/3 |
| 8 | 4.338 | 5.009 | -15.5% | 0/3 |
| 16 | 4.481 | 5.047 | -12.6% | 0/3 |
| 32 | 4.741 | 5.499 | -16.0% | 0/3 |
| 33 | 4.814 | 6.160 | -28.0% | 0/3 |
| 48 | 5.026 | 6.148 | -22.3% | 0/3 |
| 64 | 5.250 | 6.215 | -18.4% | 0/3 |
| 96 | 5.962 | 7.462 | -25.2% | 0/3 |
| 128 | 6.335 | 7.899 | -24.7% | 0/3 |

B1, B4 and B32 led CUDA in all three W8A16 pairs. B8 and B48 were within 0.1% of CUDA. At B48 the three Vulkan processes measured 4.068, 4.094 and 4.142 ms. The CUDA processes measured 4.090, 4.097 and 4.097 ms. Timing also depends on the rest of a sweep. At B64 the same Vulkan executable measured 4.800 ms against Wave 40 and 5.323 ms in the larger CUDA comparison. Each table uses its own paired control.

### Alternating W8A16 B33 and B48

A separate driver alternated the two batch sizes using independent states and fresh random tokens. Each process ran 20 warmups followed by 1,000 synchronous calls per batch. The order was Vulkan, CUDA, CUDA, Vulkan. Each percentile pools 2,000 calls per backend and size. The two Vulkan runs had byte-identical final logits.

| B | Backend | P50 µs | P95 µs | P99 µs |
| ---: | --- | ---: | ---: | ---: |
| 33 | Vulkan | 3,975.9 | 4,072.0 | 4,188.4 |
| 33 | CUDA | 3,636.6 | 3,648.7 | 3,659.4 |
| 48 | Vulkan | 4,078.4 | 4,172.5 | 4,287.7 |
| 48 | CUDA | 4,088.2 | 4,100.2 | 4,110.6 |

B48 was close at the median. Vulkan trailed CUDA by 72.3 µs at P95 and 177.1 µs at P99. At B33 Vulkan trailed CUDA by 9.3% at the median. The results support a lower step time relative to Wave 40 and leave a gap to CUDA across most batch sizes.

## Final profile

Mean GPU time in milliseconds per decode step over ten steps following three warmups. Profiling adds synchronization between dispatches and disables graphs. Projection time includes RKV, attention output, FFN, the vocabulary head and their separate reductions. Rank-in includes its reduction. Mix covers both TimeMix and ChannelMix input kernels. Totals include the remaining kernels.

| Model | B | Dispatches | Projections | Rank-in | Rank-out | WKV | Mix | Total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| W8A16 | 1 | 294 | 2.136 | 0.223 | 0.217 | 0.156 | 0.394 | 3.147 |
| W8A16 | 8 | 358 | 2.710 | 0.287 | 0.287 | 0.222 | 0.382 | 3.910 |
| W8A16 | 12 | 358 | 3.215 | 0.308 | 0.297 | 0.226 | 0.377 | 4.447 |
| W8A16 | 16 | 358 | 2.623 | 0.454 | 0.223 | 0.288 | 0.377 | 3.993 |
| W8A16 | 32 | 358 | 2.694 | 0.451 | 0.223 | 0.424 | 0.449 | 4.264 |
| W8A16 | 33 | 327 | 2.977 | 0.458 | 0.230 | 0.420 | 0.448 | 4.556 |
| W8A16 | 40 | 327 | 3.039 | 0.459 | 0.227 | 0.495 | 0.460 | 4.704 |
| W8A16 | 47 | 327 | 3.115 | 0.464 | 0.232 | 0.560 | 0.462 | 4.858 |
| W8A16 | 48 | 390 | 3.275 | 0.453 | 0.286 | 0.549 | 0.439 | 5.027 |
| W8A16 | 64 | 390 | 3.594 | 0.467 | 0.286 | 0.616 | 0.441 | 5.436 |
| W8A16 | 128 | 327 | 4.526 | 0.738 | 0.343 | 1.068 | 0.510 | 7.216 |
| FP16 | 1 | 325 | 3.892 | 0.225 | 0.205 | 0.159 | 0.376 | 4.874 |
| FP16 | 8 | 389 | 4.660 | 0.275 | 0.294 | 0.294 | 0.391 | 5.932 |
| FP16 | 12 | 389 | 4.654 | 0.295 | 0.292 | 0.296 | 0.388 | 5.943 |
| FP16 | 16 | 421 | 4.661 | 0.572 | 0.223 | 0.292 | 0.389 | 6.154 |
| FP16 | 32 | 421 | 4.921 | 0.578 | 0.231 | 0.419 | 0.466 | 6.632 |
| FP16 | 33 | 390 | 5.355 | 0.580 | 0.231 | 0.419 | 0.458 | 7.060 |
| FP16 | 40 | 390 | 5.388 | 0.580 | 0.240 | 0.484 | 0.466 | 7.175 |
| FP16 | 47 | 390 | 5.453 | 0.591 | 0.233 | 0.550 | 0.464 | 7.309 |
| FP16 | 48 | 390 | 5.458 | 0.583 | 0.346 | 0.550 | 0.472 | 7.427 |
| FP16 | 64 | 390 | 5.432 | 0.592 | 0.287 | 0.613 | 0.479 | 7.423 |
| FP16 | 128 | 358 | 6.593 | 0.852 | 0.287 | 1.068 | 0.511 | 9.332 |

## Remaining bottlenecks

- At W8A16 B32–33 the projection intervals still rise from 2.694 to 2.977 ms. At B33 they account for 65.3% of the measured total. There are 31 fewer dispatches at B33 than at B32. The combined cost of the extra row band and different K partitioning remains visible in the FFN graph intervals.
- At W8A16 B12 the four-column GEMV takes 54.0% of the trace and the FFN key GEMV takes 18.3%. [Dispatch](../quant/rwkv_quantized.cpp) submits three independent RKV calls without intervening barriers. A possible next test is to batch these calls along the third grid dimension, keeping the same [four-column shader](../quant/shaders/w8a16_gemv.comp) arithmetic including stripe parity and the subgroup reduction. The smaller three-way kernel has a different accumulation order.
- At FP16 B128 the two FFN projections and three-way RKV account for 20.6%, 18.6% and 17.8% of measured time respectively. The packed WKV kernel accounts for 11.4%, and rank-out for 3.1%. At B32–33 the main projections rise from 4.921 to 5.355 ms while the WKV time remains 0.419 ms. These points favor studying projection shapes and K partitions first. [Wave 40](WAVE40.md) documents the slower interleaved-split and two-accumulator trials at B128.
- The dispatch profiler cannot measure the effect of deleting barriers in normal graph replay. Test scheduling changes with graph timestamps and uninstrumented synchronous calls. These measurements do not establish serving latency or cross-vendor performance.

## Accuracy and compatibility

The final build validated 147 SPIR-V modules. The default, `RWKV_VULKAN_DISABLE_COOP2=1` and `RWKV_VULKAN_DISABLE_COOP=1` configurations each passed all 21 runnable CTests. Each skipped `rwkv_miss_model_test`, `rwkv_mtp_test` and `rwkv_mtp_k6_test`. The CUDA regression target `rwkv_lighting_cuda` was up to date. The existing libtrantor linker warning about libcrypto.so.3 and libcrypto.so.4 remained.

- The [projection test](../test/w8a16_projection_test.cpp) now covers all four possible row-count remainders in the new store loop. It checks the unused output space after each ordinary projection before a three-way projection can overwrite it. Additional four-plane residual comparisons use 33, 34, 35 and 48 rows.
- Each tier passed 2,344 exact W8A16 projections, 108 paired GEMVs, eight residual checks, 124 WKV state and output checks, 29 FP16 KN, 12 NK and three-way, 32 rank-in, 56 rank-out, 35 wide rank-out and seven in-place residual checks.
- Each weight format on each tier passed 13 prefill and decode replay comparisons. Across sync modes, all 36 decode outputs and three final states matched in each run.
- Across 32 batch sizes from B5 to B127, each tier reproduced the corresponding Wave 40 W8A16 logits byte for byte on 4,088 rows of 65,536 values. This used a 32-token prompt followed by three random decode steps for each sequence, with seed 1380668983.
- On both models Wave 41 reproduced Wave 40 byte for byte on 2,223 standard full logit rows and three greedy continuations of 64 tokens. CUDA matched all 192 tokens for each model. On W8A16, maximum and mean absolute errors against CUDA were 0.08008 and 0.004158. Eight rows had different argmax indices. Five involved a tie on CUDA and one a tie on Vulkan. On FP16 the corresponding errors were 0.10177 and 0.004267, with CUDA ties on all four disagreements.
- The longer [Wave 40 greedy comparison](WAVE40.md#greedy-trajectories-at-b1548) covered B15–48. All 8,568 full W8A16 logit rows and token IDs matched the previous Vulkan executable. CUDA matched 8,361 tokens and 1,044 of the 1,071 sequences end to end. Four of the 27 first disagreements were at prefill. Fourteen involved a tie on at least one backend. Later tokens in a divergent sequence can have different histories. Both Vulkan executables used the same fresh W8A16 conversion and were compared to the same CUDA run.

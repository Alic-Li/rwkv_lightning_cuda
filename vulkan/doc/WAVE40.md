# Wave 40 · FP16 feed-forward and recurrent decode

2026-12-27 · NVIDIA RTX PRO 6000 Blackwell Workstation Edition · PCI `0000:01:00.0`

The control is [Wave 39](WAVE39.md) at `20a3618`. The 2.9B FP16 model, W8A16 conversion, Release builds, dense FFN, graph replay, seed 1380668983 and 32 prompt tokens follow the previous comparison. Each uninstrumented entry uses three alternating pairs in control/candidate, candidate/control, control/candidate order. Each process times 100 synchronous steps after ten warmups. Tables report medians of process medians in ms per step. Each batch starts with the same seed.

## FFN at B96 and B128

A temporary graph profiler measured intervals between bottom-of-pipe timestamps after ChannelMix, FFN key, FFN value and the following TimeMix at zero-based layers 3, 11, 19 and 27. Each cell gives the median over 20 four-layer means in µs after five warmups. The combined interval is measured per step before taking the median. The first graph (B5) was discarded. The following graphs ran in batch order 16, 32, 64, 96 and 128.

At both large batches the FFN key uses 160 workgroups. Each workgroup produces 128×64 outputs with squared ReLU. Value uses 40 column tiles with four independent K partitions. The next TimeMix reduces the four planes. Both trials retained the same partitions, FP32 accumulation, 256 threads, 64-wide K step and constant tensor clamping.

| Variant | Batch | Key | Value | Next TimeMix | Combined |
| --- | ---: | ---: | ---: | ---: | ---: |
| Control | 96 | 46.72 | 51.63 | 7.15 | 105.55 |
| Interleaved splits | 96 | 48.03 | 53.03 | 7.17 | 108.21 |
| Two accumulators | 96 | 56.20 | 64.58 | 7.25 | 128.06 |
| Control | 128 | 48.13 | 53.57 | 9.14 | 110.80 |
| Interleaved splits | 128 | 48.90 | 54.58 | 7.58 | 111.06 |
| Two accumulators | 128 | 57.29 | 66.28 | 8.94 | 132.59 |

- Mapping adjacent workgroups to the four K partitions of each value tile increased step latency in all three pairs at both batches. B96 rose from 7.478 to 7.776 ms and B128 from 7.761 to 8.079 ms.
- Two 64×64 accumulators in one workgroup shared the same weight fragment for each K step on the 128×64 path. B96 went from 7.682 to 9.193 ms and B128 from 8.701 to 9.839 ms. The third control process was an outlier at 11.614 and 12.180 ms. Both earlier pairs favored the original shader. This experiment changed all 128×64 matrix products including attention output.

Both builds passed 146 SPIR-V checks, 21 runnable CTests per tier, and byte comparisons of 2,223 complete FP16 logit rows and 192 greedy tokens. Both were removed. The restored control passed the same build, SPIR-V and CTest checks.

## Rank-out store at 16–32 rows

A separate build converted each full 16×16 non-residual accumulator to FP16 and stored it directly with a KHR cooperative matrix store. Partial tiles and the fourth group kept their shared-memory epilogues. All three tiers passed the 21 runnable tests, and both models matched all 2,223 standard logit rows and 192 greedy tokens. The measured W8A16 B32 rank-out interval fell from 5.77 to 5.63 µs in graph replay, but B32 got slower in all three uninstrumented pairs. The direct store was removed.

| Model | Batch | Control ms | Direct store ms |
| --- | ---: | ---: | ---: |
| W8A16 | 16 | 3.071 | 3.071 |
| W8A16 | 24 | 3.625 | 3.626 |
| W8A16 | 32 | 3.596 | 3.651 |
| FP16 | 16 | 4.954 | 5.011 |
| FP16 | 24 | 5.352 | 5.332 |
| FP16 | 32 | 5.516 | 5.512 |

## Paired WKV state columns

[Wave 27](WAVE27.md) found little benefit from adjacent columns at B64, B128 and B256. [Wave 36](WAVE36.md) subsequently changed coefficient storage for B64 and above. The new experiment targets the middle batches that still transpose state through shared memory. This [shader](../modeling_rwkv7/kernels/wkv/shaders/rwkv7_wkv_fp16_one_fused.comp) uses one 32-lane subgroup per head. Each lane reads and writes adjacent columns as a half pair. The workgroup keeps 768 bytes of shared coefficients and output pairs. There is no 8,704-byte shared transpose in this variant.

- Each recurrence accumulates even and odd K separately. The two halves of each vector now represent independent output columns. Each column retains the same FP16 FMA sequence, including the three operations in each state update.
- Every lane computes the coefficients for columns `lane` and `lane + 32`. The two subgroup reductions and their final sum keep the original FP32 order. After the recurrence a shared-memory exchange restores that same column grouping for GroupNorm.
- [Host dispatch](../modeling_rwkv7/kernels/wkv/rwkv7_wkv_fp16_v2.cpp) checks for a 32-lane subgroup with arithmetic support, space for 144 bytes of push constants and four-byte aligned state and V inputs. The same checks apply to indexed decode. A negative slot zeros both outputs and leaves state untouched.
- The new module is 46,672 bytes. Recompiling the four existing variants from the previous revision gave byte-identical SPIR-V for each. The subgroup implementation works independently of both cooperative-matrix extensions.

### Experimental range

The first prototype enabled paired columns for B16 and above. Each entry gives the latency reduction relative to Wave 39 and how many of the three pairs favored the prototype. This sweep includes sizes excluded from the final dispatch.

| Model | B | Control ms | Paired ms | Reduction | Wins |
| --- | ---: | ---: | ---: | ---: | ---: |
| W8A16 | 16 | 3.072 | 3.044 | +0.9% | 3/3 |
| W8A16 | 17 | 3.381 | 3.290 | +2.7% | 3/3 |
| W8A16 | 20 | 3.549 | 3.333 | +6.1% | 3/3 |
| W8A16 | 24 | 3.649 | 3.423 | +6.2% | 3/3 |
| W8A16 | 28 | 3.794 | 3.486 | +8.1% | 3/3 |
| W8A16 | 31 | 3.874 | 3.474 | +10.3% | 3/3 |
| W8A16 | 32 | 3.673 | 3.438 | +6.4% | 3/3 |
| W8A16 | 33 | 4.373 | 4.218 | +3.5% | 3/3 |
| W8A16 | 40 | 4.454 | 4.292 | +3.6% | 3/3 |
| W8A16 | 47 | 4.630 | 4.445 | +4.0% | 3/3 |
| W8A16 | 48 | 4.415 | 4.485 | -1.6% | 1/3 |
| W8A16 | 56 | 4.832 | 4.856 | -0.5% | 1/3 |
| W8A16 | 63 | 4.816 | 4.973 | -3.3% | 1/3 |
| W8A16 | 64 | 4.787 | 4.798 | -0.2% | 1/3 |
| FP16 | 16 | 4.952 | 5.026 | -1.5% | 0/3 |
| FP16 | 17 | 5.168 | 5.111 | +1.1% | 3/3 |
| FP16 | 20 | 5.223 | 5.155 | +1.3% | 2/3 |
| FP16 | 24 | 5.271 | 5.208 | +1.2% | 2/3 |
| FP16 | 28 | 5.322 | 5.278 | +0.8% | 2/3 |
| FP16 | 31 | 5.372 | 5.313 | +1.1% | 3/3 |
| FP16 | 32 | 5.427 | 5.350 | +1.4% | 2/3 |
| FP16 | 33 | 5.990 | 5.990 | +0.0% | 2/3 |
| FP16 | 40 | 6.049 | 6.019 | +0.5% | 2/3 |
| FP16 | 47 | 6.168 | 6.119 | +0.8% | 2/3 |
| FP16 | 48 | 5.935 | 5.938 | -0.1% | 1/3 |
| FP16 | 56 | 6.118 | 6.218 | -1.6% | 1/3 |
| FP16 | 63 | 6.306 | 6.424 | -1.9% | 0/3 |
| FP16 | 64 | 6.201 | 6.313 | -1.8% | 0/3 |

The first, shorter sweep at B16, 24, 32, 64 and 128 gave consistent gains at W8A16 B16, B24 and B32 (0.9%, 6.2% and 3.7%). FP16 B16 regressed in all three pairs there as well. At B64 W8A16 improved by 1.0% in that first sweep, while FP16 regressed by 2.7%. The B128 W8A16 and FP16 medians improved by 2.0% and 0.4%, with only two and one pair respectively favoring the change. At B128 the sampled WKV graph intervals increased from 32.54 to 35.88 µs on W8A16 and from 31.30 to 34.52 µs on FP16. The instrumented WKV intervals at B32 were close (W8A16 12.40 to 12.37 µs, FP16 12.55 to 12.41 µs). Graph scheduling and the inserted timestamps make it difficult to attribute the full wall-time difference to a single interval.

A further trial moved the output normalization weights, bias, gate and residual V loads ahead of both recurrences. It shortened W8A16 B16, B24 and B40 by 0.4%, 0.3% and 1.3% against the first paired shader. B32 regressed in every pair, from 3.475 to 3.509 ms. The final build retains the original load positions.

[Both decode call sites](../modeling_rwkv7/forward/forward.cpp) identify an INT8 attention output projection. Paired columns are selected from B16 through B47 for those layers and B17 through B47 otherwise. The lower bound reflects the opposite B16 results across all six pairs. The upper bound excludes the region where the projection schedule changes and the step gains disappear. No weight layouts, cooperative-matrix paths, prefill sequence kernels or public APIs changed.

## Final decode vs Wave 39

Positive percentages indicate lower latency for Wave 40. B48 is outside the new range, as is FP16 B16.

### W8A16

| Batch | Wave 39 ms | Wave 40 ms | Latency reduction | Wave 40 wins |
| ---: | ---: | ---: | ---: | ---: |
| 16 | 3.081 | 3.047 | +1.1% | 3/3 |
| 17 | 3.383 | 3.284 | +2.9% | 3/3 |
| 24 | 3.662 | 3.343 | +8.7% | 3/3 |
| 31 | 3.834 | 3.477 | +9.3% | 3/3 |
| 32 | 3.697 | 3.404 | +7.9% | 3/3 |
| 33 | 4.372 | 4.182 | +4.3% | 3/3 |
| 40 | 4.439 | 4.314 | +2.8% | 3/3 |
| 47 | 4.622 | 4.452 | +3.7% | 3/3 |
| 48 | 4.449 | 4.407 | +0.9% | 2/3 |

### FP16

| Batch | Wave 39 ms | Wave 40 ms | Latency reduction | Wave 40 wins |
| ---: | ---: | ---: | ---: | ---: |
| 16 | 4.947 | 4.954 | -0.2% | 0/3 |
| 17 | 5.231 | 5.121 | +2.1% | 3/3 |
| 24 | 5.335 | 5.191 | +2.7% | 2/3 |
| 31 | 5.444 | 5.355 | +1.6% | 3/3 |
| 32 | 5.467 | 5.281 | +3.4% | 3/3 |
| 33 | 5.906 | 5.935 | -0.5% | 2/3 |
| 40 | 6.007 | 5.995 | +0.2% | 2/3 |
| 47 | 6.157 | 6.174 | -0.3% | 1/3 |
| 48 | 5.930 | 6.020 | -1.5% | 0/3 |

W8A16 improved in all three pairs at every changed batch in this sweep. The FP16 gains were concentrated at B17–32. FP16 B33, B40 and B47 moved by at most half a percent. The unchanged FP16 B48 also varied by 1.5%.

## Final decode vs CUDA SM 120

A separate sweep paired fresh Vulkan runs with the CUDA Release build. Positive percentages indicate a Vulkan lead.

### W8A16

| Batch | CUDA ms | Wave 40 ms | Latency reduction | Wave 40 wins |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 2.437 | 2.287 | +6.2% | 3/3 |
| 4 | 2.840 | 2.563 | +9.8% | 3/3 |
| 8 | 2.887 | 2.885 | +0.1% | 2/3 |
| 12 | 2.959 | 3.559 | -20.3% | 0/3 |
| 16 | 3.034 | 3.115 | -2.7% | 0/3 |
| 17 | 3.108 | 3.236 | -4.1% | 0/3 |
| 20 | 3.184 | 3.240 | -1.7% | 0/3 |
| 24 | 3.292 | 3.332 | -1.2% | 0/3 |
| 28 | 3.400 | 3.423 | -0.7% | 0/3 |
| 31 | 3.472 | 3.507 | -1.0% | 0/3 |
| 32 | 3.579 | 3.416 | +4.6% | 3/3 |
| 33 | 3.635 | 4.219 | -16.1% | 0/3 |
| 40 | 3.847 | 4.275 | -11.1% | 0/3 |
| 47 | 4.071 | 4.410 | -8.3% | 0/3 |
| 48 | 4.095 | 4.456 | -8.8% | 0/3 |
| 64 | 4.557 | 4.910 | -7.7% | 0/3 |
| 128 | 5.933 | 6.727 | -13.4% | 0/3 |

### FP16

| Batch | CUDA ms | Wave 40 ms | Latency reduction | Wave 40 wins |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 3.959 | 4.072 | -2.9% | 0/3 |
| 4 | 4.279 | 4.456 | -4.1% | 0/3 |
| 8 | 4.363 | 5.011 | -14.8% | 0/3 |
| 12 | 4.414 | 5.099 | -15.5% | 0/3 |
| 16 | 4.474 | 5.011 | -12.0% | 0/3 |
| 17 | 4.658 | 4.946 | -6.2% | 0/3 |
| 20 | 4.692 | 5.025 | -7.1% | 0/3 |
| 24 | 4.626 | 5.111 | -10.5% | 0/3 |
| 28 | 4.678 | 5.252 | -12.3% | 0/3 |
| 31 | 4.723 | 5.292 | -12.0% | 0/3 |
| 32 | 4.725 | 5.336 | -12.9% | 0/3 |
| 33 | 4.800 | 5.993 | -24.9% | 0/3 |
| 40 | 4.917 | 6.024 | -22.5% | 0/3 |
| 47 | 5.005 | 6.197 | -23.8% | 0/3 |
| 48 | 5.007 | 6.117 | -22.2% | 0/3 |
| 64 | 5.246 | 6.421 | -22.4% | 0/3 |
| 128 | 6.341 | 7.801 | -23.0% | 0/3 |

W8A16 B32 won all three pairs against CUDA. B8's 0.002 ms difference is within the observed run-to-run spread. B16 results depend on the preceding batch order. The three Vulkan process medians against Wave 39 ranged from 3.040 to 3.048 ms with B16 first. Against CUDA they ranged from 3.083 to 3.131 ms after B1, B4, B8 and B12. Each sweep has its own control.

### Alternating W8A16 B16 and B32

A second driver maintained independent states at B16 and B32, alternated batches, and drew fresh random token IDs every step. Each process warmed up for 20 calls per batch and timed 1,000 per batch. The process order was Vulkan, CUDA, CUDA, Vulkan. Each percentile pools 2,000 synchronous API calls per backend and batch. Both Vulkan runs produced byte-identical final logits.

| B | Backend | P50 µs | P95 µs | P99 µs |
| ---: | --- | ---: | ---: | ---: |
| 16 | Vulkan | 3,091.9 | 3,194.8 | 3,335.4 |
| 16 | CUDA | 3,037.0 | 3,044.6 | 3,053.7 |
| 32 | Vulkan | 3,499.7 | 3,633.0 | 3,773.7 |
| 32 | CUDA | 3,569.6 | 3,577.5 | 3,590.4 |

Vulkan led by 2.0% at the B32 median and trailed by 1.8% at B16. Vulkan P95 and P99 were higher at both sizes. A useful next test is a calibrated GPU end timestamp on these alternating requests to separate GPU time from submission and wait variability. The results do not establish parity for asynchronous serving.

## Final dispatch profile

The profiler reset after three warmups per batch and captured ten steps. Each cell is the total measured GPU time in ms divided by ten. Projection time includes RKV, attention output, FFN, the vocabulary head and their reductions. Rank-in includes its own reduction. Mix covers the TimeMix and ChannelMix input kernels. Totals include miscellaneous kernels. The profiler disables graphs and adds synchronization between dispatches, so only the uninstrumented comparisons above measure user-visible latency.

| Model | B | Dispatches per step | WKV variant | Projections | Rank-in | Rank-out | WKV | Mix | Total |
| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| W8A16 | 16 | 358 | pair | 2.580 | 0.449 | 0.223 | 0.292 | 0.390 | 3.956 |
| W8A16 | 17 | 358 | pair | 2.673 | 0.451 | 0.223 | 0.295 | 0.432 | 4.097 |
| W8A16 | 24 | 358 | pair | 2.746 | 0.453 | 0.223 | 0.361 | 0.440 | 4.244 |
| W8A16 | 31 | 358 | pair | 2.788 | 0.459 | 0.223 | 0.425 | 0.448 | 4.365 |
| W8A16 | 32 | 358 | pair | 2.676 | 0.455 | 0.222 | 0.424 | 0.438 | 4.239 |
| W8A16 | 33 | 327 | pair | 3.318 | 0.456 | 0.226 | 0.420 | 0.445 | 4.887 |
| W8A16 | 40 | 327 | pair | 3.385 | 0.458 | 0.227 | 0.494 | 0.454 | 5.042 |
| W8A16 | 47 | 327 | pair | 3.452 | 0.457 | 0.228 | 0.560 | 0.453 | 5.175 |
| W8A16 | 48 | 390 | push | 3.574 | 0.452 | 0.287 | 0.550 | 0.443 | 5.332 |
| FP16 | 16 | 421 | column | 4.656 | 0.575 | 0.225 | 0.289 | 0.382 | 6.144 |
| FP16 | 17 | 421 | pair | 4.683 | 0.575 | 0.224 | 0.293 | 0.422 | 6.215 |
| FP16 | 24 | 421 | pair | 4.798 | 0.577 | 0.223 | 0.354 | 0.434 | 6.405 |
| FP16 | 31 | 421 | pair | 4.922 | 0.581 | 0.223 | 0.419 | 0.435 | 6.598 |
| FP16 | 32 | 421 | pair | 4.939 | 0.578 | 0.223 | 0.421 | 0.436 | 6.614 |
| FP16 | 33 | 390 | pair | 5.340 | 0.575 | 0.228 | 0.419 | 0.543 | 7.122 |
| FP16 | 40 | 390 | pair | 5.395 | 0.580 | 0.234 | 0.484 | 0.478 | 7.189 |
| FP16 | 47 | 390 | pair | 5.438 | 0.694 | 0.228 | 0.549 | 0.463 | 7.390 |
| FP16 | 48 | 390 | push | 5.449 | 0.587 | 0.342 | 0.550 | 0.467 | 7.413 |

B32 to B33 adds 0.803 ms in the W8A16 graph comparison against CUDA and 0.657 ms in FP16. The WKV variant stays the same. The serialized W8A16 projection intervals grow by 0.642 ms out of a 0.648 ms total increase. In the [three-band shader](../quant/shaders/w8a16_gemm_coop_narrow.comp) each workgroup handles 48 rows even when the final 16-row band contributes just one row. RKV rises from 20.23 to 27.85 µs per layer, and FFN key rises from 24.30 to 30.71 µs. The FFN value split count and its following reduction also change. B33 has 31 fewer dispatches per step.

FP16 projections add 0.401 ms in the serialized run. RKV changes from 32×128 to 64×128, attention output from 32×128 to 64×64, and FFN value uses two 32-row bands. The next profile should distinguish the extra work of the second row band from the switch in K partitions. Another target is W8A16 B12, where [Wave 39](WAVE39.md) measured three RKV calls. Neither change in projection schedule belongs to the paired WKV shader.

## Accuracy and compatibility

- The two FP16 trials, restored control and rank-out trial validated 146 SPIR-V modules per build. Both WKV prototypes and the final build validated 147. Each build ran `cmake --build build-vulkan` and `ctest --test-dir build-vulkan --output-on-failure` on the default tier, with `RWKV_VULKAN_DISABLE_COOP2=1`, and with `RWKV_VULKAN_DISABLE_COOP=1` on the same NVIDIA card. All 21 runnable tests passed on every tier. Each tier skipped `rwkv_miss_model_test`, `rwkv_mtp_test` and `rwkv_mtp_k6_test`. The known libtrantor linker warning about libcrypto.so.3 and libcrypto.so.4 remained. The CUDA regression target `rwkv_lighting_cuda` was up to date.
- The two paired prototypes each matched the previous Vulkan build on 76 standalone WKV output and state comparisons through B128, 2,223 full logit rows per model and 192 greedy tokens per model.
- The expanded [WKV test](../test/wkv_decode_test.cpp) compares the active kernel against the first independent rows of a B65 reference. Tests cover identity and reversed state order, a negative slot, the optional W bias, separate two-byte offsets for state and V, the B16 weight hint and the boundaries on both sides of the paired range. The output and all updated and untouched state slots matched byte for byte in 124 cases per tier.
- Each tier passed 2,136 W8A16 projections, 108 paired GEMVs, four W8A16 residual checks, 29 FP16 KN, 12 NK and three-way, 32 rank-in, 56 rank-out, 35 wide rank-out and seven in-place residual checks. TimeMix and ChannelMix passed 56 and 224 comparisons per tier. Both weight types passed 13 prefill and decode replay comparisons and 36 sync/async output and three final state comparisons per tier. A final test-only revision isolated the V offset from the following inputs and checked the prefix guard before offset state. The build, SPIR-V checks, all three CTest runs and all three standalone WKV runs were repeated.
- With both weight formats the final build reproduced the control byte for byte on the 2,223 standard full logit rows and all 192 greedy tokens. CUDA matched all 192 tokens. Against CUDA, W8A16 maximum and mean absolute logit errors were 0.08008 and 0.004139. Five of seven argmax disagreements were CUDA ties. FP16 errors were 0.10177 and 0.004293, with CUDA ties on all four disagreements.

### Greedy trajectories at B15–48

A separate driver used seed 1380668983 and a 32-token random prompt for each independent sequence. It saved the full vocabulary after prefill and at each following greedy selection. B16, B24, B32 and B47 each generated 32 tokens. Each remaining batch size generated five. Both Vulkan builds produced identical bytes for all 8,568 rows of 65,536 logits and identical token IDs per model. Each comparison included 1,071 prefill rows and 7,497 subsequent decode rows. The control executable linked the original Wave 39 WKV implementation.

| Model | Tokens matching CUDA | Complete sequences matching CUDA | First differences at prefill | First differences involving ties |
| --- | ---: | ---: | ---: | ---: |
| W8A16 | 8,351 / 8,568 | 1,043 / 1,071 | 4 / 28 | 19 / 28 |
| FP16 | 8,471 / 8,568 | 1,057 / 1,071 | 3 / 14 | 7 / 14 |

The largest gap between the chosen logits at the first difference on either backend was 0.015625 for W8A16 and 0.012464 for FP16. Later disagreements may result from different histories. These comparisons establish equivalence with the previous Vulkan build on the tested inputs. The CUDA and Vulkan trajectories still differ.

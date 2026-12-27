# Wave 34 · FP16 decode scheduling

2026-12-27 · RTX PRO 6000 Blackwell Workstation Edition · PCI `0000:01:00.0`

The control is [Wave 33](WAVE33.md) at `2e45be8`. Both backends used the 2.9B model with no sparse FFN, graph replay, seed 1380668983 and 32 prompt tokens. Decode timings use ten warmups and 100 synchronous steps per process. The long comparisons alternate A/B, B/A, A/B and report the median of the three process medians.

## Where the time goes

A temporary build recorded GPU timestamps at the beginning and end of the captured command buffer. Host timestamps cover entry to graph replay, command preparation, queue submission including fence reset, and the remaining time until synchronous decode returns. The query read and printing happen after the timed step. Columns are independent medians in µs over 100 steps. The last column is the median of each step's total time minus the GPU timestamp interval. It includes work outside the captured command buffer, including the separate buffer update. The host's wait overlaps GPU execution.

| Model | B | Calls | Step | Before replay | Prep | Submit | After submit | GPU graph | Outside graph |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| W8A16 | 16 | 358 | 3241 | 10 | 7 | 71 | 3150 | 3088 | 146 |
| W8A16 | 32 | 358 | 3701 | 10 | 8 | 59 | 3624 | 3570 | 126 |
| FP16 | 5 | 325 | 5752 | 11 | 7 | 37 | 5700 | 5636 | 123 |
| FP16 | 16 | 421 | 5368 | 10 | 7 | 30 | 5275 | 5178 | 113 |
| FP16 | 32 | 421 | 5601 | 10 | 6 | 17 | 5556 | 5491 | 113 |
| FP16 | 64 | 390 | 6311 | 14 | 7 | 21 | 6259 | 6201 | 106 |
| FP16 | 128 | 358 | 8626 | 26 | 18 | 35 | 8543 | 8485 | 139 |

Separate runs with per-dispatch profiling reset the counters after warmup. The profiler inserts barriers around every dispatch, so these numbers only locate expensive kernels. At W8A16 B16 and B32 the narrow projections accounted for 61% and 60% of profiled time. At FP16 B128, the FFN value, FFN key and RKV projections averaged 59.58, 54.16 and 53.26 µs per layer. Fused WKV took 36.84 µs, rank-in 17.27 µs and rank-out 9.01 µs.

## Isolated experiments

### Row groups in FP16 NK GEMV

When two groups of four rows share an even grid of column tiles, each pair of neighboring workgroups visits the same columns. The old Y coordinate selects the lower or upper half of the column grid. The low bit of X selects the row group. Odd grids and other group counts retain their original mapping. Each subgroup retains its own dot products, Split-K boundaries and reduction order.

| B | Control ms | Paired ms | Latency reduction |
| ---: | ---: | ---: | ---: |
| 1 | 4.205 | 4.190 | +0.4% |
| 4 | 4.494 | 4.485 | +0.2% |
| 5 | 5.946 | 5.686 | +4.4% |
| 6 | 6.440 | 5.744 | +10.8% |
| 7 | 6.815 | 5.949 | +12.7% |
| 8 | 5.181 | 5.157 | +0.5% |

B5–7 improved in all three pairs. The head went from 397.69 to 204.85 µs at B5 and from 402.26 to 205.54 µs at B7. FFN key went from 39.67 to 37.84 µs at B5 and from 43.68 to 38.12 µs at B7. RKV itself rose from 30.32 to 30.67 µs and from 30.66 to 31.66 µs in the instrumented runs.

### Sharing the RKV and rank-in barriers

FP16 rank-in writes its partials to the idle FFN hidden buffer. RKV writes to the linear workspace. With sufficient space for both, recording rank-in first lets the barrier after the RKV multiply cover both producers. The two reductions have disjoint outputs. The barrier after the rank-in reduction makes both results visible to rank-out. This removes one compute barrier per eligible layer. The original reduction shaders, dispatch counts and plane order are unchanged.

| B | Control ms | Shared ms | Latency reduction |
| ---: | ---: | ---: | ---: |
| 16 | 5.252 | 5.137 | +2.2% |
| 32 | 5.828 | 5.647 | +3.1% |
| 64 | 6.431 | 6.287 | +2.2% |
| 96 | 7.526 | 7.535 | -0.1% |
| 128 | 8.168 | 8.048 | +1.5% |

B16, B32, B64 and B128 improved in all three pairs. B96 improved in one pair.

### Graph measurements of RKV and rank-in

A temporary build counted dispatches with a trailing compute barrier and recorded eight timestamps at existing boundaries in each graph. The interval starts after the TMix input normalization and ends after the rank-in reduction. The timings are the medians of the four-layer means at zero-based layers 3, 11, 19 and 27 over 20 measured replays per batch. This is a separate diagnostic run. The timing differences should not be extrapolated to the full step.

| B | Dispatches | Barriers before | Barriers after | Control µs/layer | Combined µs/layer |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | 421 | 389 | 357 | 44.33 | 38.76 |
| 32 | 421 | 389 | 357 | 46.89 | 40.98 |
| 64 | 390 | 358 | 326 | 50.15 | 45.15 |
| 96 | 358 | 326 | 294 | 68.33 | 58.16 |
| 128 | 358 | 326 | 294 | 74.65 | 60.48 |

### Experiments excluded

- Interleaving consecutive K partitions for each 32-column W8A16 output tile retained all 2,223 standard logit rows byte for byte. Over three pairs B16 changed from 3.170 to 3.182 ms and B32 from 3.702 to 3.695 ms. The original axes remain in place.
- Prefetching the next 32 KN weight vectors while using the current block increased B5 kernel time from 56.75 to 125.26 µs. B5, B6 and B7 step times rose from 5.487, 5.573 and 5.927 ms with just the row pairing to 7.362, 7.423 and 7.500 ms. The original 128-thread KN path with 512 output columns is unchanged.

## Combined changes

The following comparison starts with the largest batch. Each batch receives the same inputs as in the isolated runs above because the benchmark resets its random seed for every batch.

| Batch | Control ms | Vulkan ms | Latency reduction |
| ---: | ---: | ---: | ---: |
| 128 | 8.420 | 8.093 | +3.9% |
| 96 | 8.144 | 7.757 | +4.7% |
| 64 | 6.430 | 6.223 | +3.2% |
| 32 | 5.776 | 5.556 | +3.8% |
| 16 | 5.287 | 5.102 | +3.5% |
| 8 | 5.122 | 5.095 | +0.5% |
| 7 | 6.341 | 5.616 | +11.4% |
| 6 | 5.764 | 5.532 | +4.0% |
| 5 | 5.534 | 5.329 | +3.7% |
| 4 | 4.514 | 4.501 | +0.3% |
| 1 | 4.229 | 4.228 | +0.0% |

The control took 12.326 ms in the third B96 process. B96 was nearly flat in the isolated test, so the magnitude of its improvement remains uncertain. B16 improved in two pairs. B5–7, B32, B64 and B128 improved in all three pairs. B1, B4 and B8 are outside the targeted schedules.

### FP16 against CUDA Release, SM 120

These three pairs were run separately from the comparison against Wave 33. Vulkan B128 process medians were 8.364, 7.855 and 9.752 ms. CUDA B128 ranged from 6.368 to 6.440 ms.

| Batch | Vulkan ms | CUDA ms | Time above CUDA |
| ---: | ---: | ---: | ---: |
| 128 | 8.364 | 6.428 | +30.1% |
| 96 | 8.151 | 5.975 | +36.4% |
| 64 | 6.303 | 5.259 | +19.8% |
| 32 | 5.542 | 4.747 | +16.8% |
| 16 | 5.142 | 4.477 | +14.9% |
| 8 | 5.147 | 4.337 | +18.7% |
| 7 | 5.649 | 4.308 | +31.1% |
| 6 | 5.420 | 4.298 | +26.1% |
| 5 | 5.323 | 4.285 | +24.2% |
| 4 | 4.511 | 4.278 | +5.4% |
| 1 | 4.217 | 3.957 | +6.6% |

### W8A16 against CUDA

| Batch | Vulkan ms | CUDA ms | Time above CUDA |
| ---: | ---: | ---: | ---: |
| 16 | 3.189 | 3.034 | +5.1% |
| 32 | 3.710 | 3.570 | +3.9% |

Neither W8A16 batch uses the two changed schedules. The remaining gaps at B16 and B32 exceed the measured cost of preparing the graph update command. FP16 B128 still spends substantial time in both FFN projections and fused WKV. The next profiling target is to separate FFN key and value within normal graph replay without serializing every dispatch.

### FP16 prefill

The standard prefill benchmark ran one 1,024-token prompt as eight 128-token chunks with one warmup and three measured passes. Across three alternating process pairs, Vulkan took 71.509, 71.323 and 70.694 ms. CUDA took 80.283, 79.447 and 79.484 ms. Median Vulkan latency was 10.3% lower.

## Verification

- All 141 SPIR-V modules passed validation. Default, `RWKV_VULKAN_DISABLE_COOP2=1` and `RWKV_VULKAN_DISABLE_COOP=1` each passed 21 CTests. Each tier skipped `rwkv_miss_model_test`, `rwkv_mtp_test` and `rwkv_mtp_k6_test`. The existing libtrantor linker warning about libcrypto.so.3 and libcrypto.so.4 persists.
- Each tier passed 12 new exact FP16 NK and three-way comparisons including guarded tails, 32 rank-in comparisons including optional deferred reductions, 29 KN projections, 48 rank-out comparisons and 20 bitwise WKV state and output comparisons. W8A16 checks passed on every tier with 2,136 projections, 108 paired GEMV comparisons and four residual comparisons.
- The default tier matched the FP16 control byte for byte on 2,223 standard and 4,088 extra rows of 65,536 logits, and all 192 standard greedy tokens. The extra 4,088 rows matched the corresponding control on both fallback tiers. All three tiers passed 13 bitwise prefill replay tests for logits and recurrent state. Input batches follow [Wave 30](WAVE30.md#verification).
- FP16 against CUDA matched all 192 standard greedy tokens. The 2,223 standard rows had four argmax differences, all exact CUDA ties. Maximum and mean absolute errors were 0.10177 and 0.004267. The additional 4,088 rows had 14 argmax differences, four exact CUDA ties and a maximum CUDA gap of 0.01171875. Maximum and mean absolute errors were 0.08652 and 0.004205. Among the 72 forced-input rows at B5–7, one B7 row differed by 0.00390625 on CUDA. The Vulkan control made the same choices.
- A separate greedy run used random 32-token prompts from `std::mt19937(1380668983u)` modulo vocabulary size in batch order 5, 6, 7, 9, 10, 11. Each sequence fed its own first maximum token back for 32 predictions. All 1,536 rows of logits matched the Vulkan control byte for byte, and all 1,536 token choices matched both the control and CUDA.

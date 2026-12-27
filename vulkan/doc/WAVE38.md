# Wave 38 · Synchronous decode fence latency

2026-12-27 · NVIDIA RTX PRO 6000 Blackwell Workstation Edition · PCI `0000:01:00.0`

[Wave 37](WAVE37.md) at `c0fde9c` is the control. The calibrated measurements there attributed 42 and 70 µs to the interval from the last GPU timestamp to return from W8A16 B16 and B32 decode. This round changes how the host waits for an already submitted graph. All dispatches, arithmetic, weights, token updates, graph keys and recurrent state layouts stay the same.

W8A16 B16 and B32 improved in each pair against the control. Both remain about 0.10 ms slower than CUDA. W8A16 B1 and B4 beat CUDA in every pair. At B8 a 0.003 ms median lead was smaller than the run-to-run variation. Vulkan lost the third pair. FP16 B128 remains the largest absolute gap.

## Scope

- [ModelBackend::forward_decode](../rwkv7_fast_v4.cpp) normally calls the async submission API and immediately synchronizes its workspace. Only this immediate synchronization can request the new wait. A first trial attached the hint to the inner synchronous forward path, which the default wrapper bypassed. Its B16 and B32 medians changed by just +0.1% and −0.1% in latency reduction.
- [The runtime](../modeling_rwkv7/backend/runtime_compat.cpp) selects a single pending graph on a stream with no ordinary command buffers in flight. Each graph has its own estimate. A per-graph mutex keeps its fence alive during this wait without holding the queue or graph registry mutex.
- On Linux with a discrete NVIDIA device, two consecutive wait samples within 120 µs can enable prediction for a 1.5–12 ms estimate. A gap of at least 50 ms forces a blocking observation. The host sleeps until 110 µs before expected completion and polls for at most 100 µs of clock budget. It always finishes with `vkWaitForFences` and checks the result. The estimate moves one quarter of the way towards a consistent sample. A large change forces another blocking observation.
- A 150 µs prototype woke 145 µs early. After a GPU stall it mistook its own sleep time for the faster graph duration. W8A16 B12 took 23 consecutive steps to get back below 350 µs of post-GPU latency. The final version discards the estimate when the very first poll sees a signaled fence. One early completion can still be observed late.
- Set `RWKV_VULKAN_DISABLE_DECODE_POLL=1` before initializing Vulkan for the blocking path. Explicit async submission and its later `sync_decode`, indexed decode, prefill, graphs off, profiling and `RWKV_VULKAN_ASYNC_DECODE=0` retain their ordinary synchronization. The synchronous benchmark does not establish a speedup for asynchronous serving.

## Uninstrumented decode

Same 2.9B FP16 model and fresh W8A16 conversion as [Wave 37](WAVE37.md). Release builds use graphs, dense FFN, seed 1380668983 and 32 prompt tokens. Each process runs ten warmups and 100 timed synchronous steps per batch. Each cell is the median of three process medians in A/B, B/A, A/B order. The two comparisons are separate sweeps. All tests and benchmarks ran on the same NVIDIA device.

### W8A16 vs Wave 37

| Batch | Control ms | Vulkan ms | Latency reduction |
| ---: | ---: | ---: | ---: |
| 1 | 2.330 | 2.285 | +1.9% |
| 8 | 2.897 | 2.864 | +1.1% |
| 16 | 3.139 | 3.104 | +1.1% |
| 32 | 3.688 | 3.656 | +0.9% |
| 64 | 4.891 | 4.859 | +0.7% |
| 128 | 6.641 | 6.609 | +0.5% |

### FP16 vs Wave 37

| Batch | Control ms | Vulkan ms | Latency reduction |
| ---: | ---: | ---: | ---: |
| 1 | 4.131 | 4.063 | +1.6% |
| 8 | 5.053 | 5.028 | +0.5% |
| 16 | 5.261 | 5.242 | +0.4% |
| 32 | 5.464 | 5.579 | -2.1% |
| 64 | 6.528 | 6.241 | +4.4% |
| 128 | 7.829 | 7.861 | -0.4% |

FP16 B32 and B128 moved in the opposite direction from B16. At B32 the control ran in 5.675, 5.229 and 5.464 ms. The new binary ran in 5.641, 5.402 and 5.579 ms. At B128 the change was +0.032 ms. The separate CUDA sweep below measured 8.570, 8.664 and 7.799 ms for Vulkan B128. A wait change cannot cover the GPU time gap at this batch.

### W8A16 vs CUDA SM 120

| Batch | Vulkan ms | CUDA ms | Time above CUDA |
| ---: | ---: | ---: | ---: |
| 1 | 2.293 | 2.436 | -5.9% |
| 4 | 2.561 | 2.836 | -9.7% |
| 8 | 2.881 | 2.884 | -0.1% |
| 12 | 3.584 | 2.959 | +21.1% |
| 13 | 3.288 | 2.976 | +10.5% |
| 16 | 3.140 | 3.034 | +3.5% |
| 17 | 3.422 | 3.107 | +10.2% |
| 24 | 3.633 | 3.290 | +10.4% |
| 32 | 3.676 | 3.573 | +2.9% |
| 64 | 4.809 | 4.548 | +5.7% |
| 128 | 6.611 | 5.919 | +11.7% |

### FP16 vs CUDA SM 120

| Batch | Vulkan ms | CUDA ms | Time above CUDA |
| ---: | ---: | ---: | ---: |
| 1 | 4.073 | 3.960 | +2.9% |
| 4 | 4.423 | 4.280 | +3.4% |
| 8 | 5.061 | 4.330 | +16.9% |
| 12 | 5.142 | 4.421 | +16.3% |
| 13 | 5.204 | 4.428 | +17.5% |
| 16 | 5.032 | 4.471 | +12.5% |
| 17 | 5.199 | 4.649 | +11.8% |
| 24 | 5.208 | 4.625 | +12.6% |
| 32 | 5.359 | 4.734 | +13.2% |
| 64 | 6.212 | 5.244 | +18.5% |
| 128 | 8.570 | 6.339 | +35.2% |

FP16 prefill over 1,024 tokens in eight 128-token chunks took 70.820 ms on Vulkan and 79.053 ms on CUDA. Each entry uses the median of three process medians with one warmup and three timed repetitions.

## Calibrated graph timing

The [Wave 37 method](WAVE37.md) measures the start of the call to the first GPU timestamp and the last GPU timestamp to return. The table uses µs, 100 samples per row. The final build ran with polling enabled and then disabled in separate processes. The prototype ran separately. These runs have different stalls. The P90 columns are diagnostic and cannot be treated as paired measurements of the same stall.

| Model | B | Before off | Before on | After off | After on | After P90 off | After P90 prototype | After P90 on |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| W8A16 | 1 | 29.3 | 25.7 | 51.4 | 7.7 | 54.8 | 9.1 | 8.8 |
| W8A16 | 8 | 26.6 | 34.6 | 50.9 | 16.6 | 54.6 | 17.1 | 16.9 |
| W8A16 | 12 | 58.6 | 69.0 | 43.3 | 5.9 | 55.0 | 996.8 | 7.2 |
| W8A16 | 16 | 103.8 | 106.9 | 50.5 | 5.9 | 62.8 | 54.2 | 52.0 |
| W8A16 | 32 | 83.9 | 91.7 | 78.5 | 6.6 | 99.2 | 40.0 | 135.6 |
| W8A16 | 64 | 72.9 | 70.9 | 48.7 | 8.5 | 76.7 | 48.7 | 78.6 |
| W8A16 | 128 | 51.3 | 70.6 | 51.0 | 6.4 | 101.7 | 146.2 | 47.9 |
| FP16 | 1 | 33.3 | 34.1 | 78.9 | 76.9 | 89.8 | 16.7 | 87.9 |
| FP16 | 8 | 73.9 | 80.5 | 72.8 | 8.1 | 80.2 | 2382.3 | 77.0 |
| FP16 | 12 | 61.7 | 37.4 | 96.4 | 59.3 | 106.8 | 478.2 | 91.9 |
| FP16 | 16 | 47.5 | 51.2 | 104.2 | 61.1 | 134.1 | 92.3 | 125.7 |
| FP16 | 32 | 50.8 | 44.1 | 128.3 | 106.6 | 137.6 | 67.6 | 133.5 |
| FP16 | 64 | 72.5 | 60.0 | 55.5 | 6.3 | 79.1 | 3560.6 | 46.2 |
| FP16 | 128 | 57.2 | 64.3 | 55.6 | 6.1 | 88.6 | 13.1 | 62.7 |

B16 and B32 W8A16 still spent 107 and 92 µs respectively before the first GPU timestamp. The median `vkQueueSubmit` interval alone was 77 and 63 µs in this run. Post-GPU latency dropped to roughly 6 µs at both sizes. B32 P90 increased, so the median savings do not apply to every request. At W8A16 B12, the measured GPU interval was 3.52 ms, already above CUDA's full 2.96 ms step. Improving this batch requires work on the three four-row GEMV groups. For FP16 B128, [the FFN value and RKV profiles](WAVE35.md) remain a stronger lead than host-side waiting.

## CPU cost and changing batches

Five independent states used seeded prompts and new tokens on each call. The diagnostic timed 100 steps per batch, first with consecutive requests of one size and then rotating through 16, 128, 8, 32 and 1. The CPU columns use median thread CPU time for the complete API call from `CLOCK_THREAD_CPUTIME_ID`. All columns are µs. The control, 150 µs prototype and final 100 µs budget ran in separate processes. With only 100 observations, a single stall has a large effect on P99.

### Fixed batches

| Model | B | Old median | New median | Old P95 | New P95 | Old P99 | New P99 | Old CPU | 150 µs CPU | 100 µs CPU |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| W8A16 | 1 | 2368 | 2306 | 2412 | 2345 | 2436 | 2364 | 59 | 140 | 94 |
| W8A16 | 8 | 2898 | 2864 | 2937 | 2926 | 2957 | 2980 | 65 | 152 | 108 |
| W8A16 | 16 | 3147 | 3117 | 3207 | 3159 | 3221 | 3173 | 62 | 156 | 116 |
| W8A16 | 32 | 3630 | 3588 | 3678 | 3665 | 3748 | 3717 | 64 | 149 | 102 |
| W8A16 | 128 | 6541 | 6525 | 6594 | 6569 | 6653 | 6587 | 53 | 158 | 119 |
| FP16 | 1 | 4130 | 4091 | 4164 | 4129 | 4178 | 4140 | 49 | 150 | 106 |
| FP16 | 8 | 4992 | 4954 | 5014 | 5001 | 5023 | 5019 | 44 | 154 | 115 |
| FP16 | 16 | 5051 | 5006 | 5086 | 5121 | 5137 | 5144 | 58 | 164 | 124 |
| FP16 | 32 | 5444 | 5380 | 5499 | 5423 | 5548 | 5431 | 64 | 147 | 114 |
| FP16 | 128 | 7795 | 7756 | 7859 | 7807 | 7868 | 7865 | 60 | 148 | 115 |

### Rotating batches

| Model | B | Old median | New median | Old P95 | New P95 | Old P99 | New P99 | Old CPU | 150 µs CPU | 100 µs CPU |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| W8A16 | 1 | 2420 | 2366 | 2487 | 2424 | 2530 | 2579 | 75 | 157 | 115 |
| W8A16 | 8 | 2928 | 2887 | 2987 | 2964 | 3251 | 3505 | 79 | 165 | 123 |
| W8A16 | 16 | 3173 | 3137 | 3218 | 3245 | 3435 | 3825 | 69 | 155 | 109 |
| W8A16 | 32 | 3677 | 3642 | 3736 | 3689 | 3793 | 3717 | 70 | 169 | 124 |
| W8A16 | 128 | 6458 | 6437 | 6508 | 6486 | 6522 | 6526 | 69 | 168 | 129 |
| FP16 | 1 | 4152 | 4127 | 4200 | 4182 | 4225 | 4292 | 48 | 156 | 125 |
| FP16 | 8 | 5033 | 5006 | 5085 | 5064 | 5182 | 5077 | 54 | 175 | 138 |
| FP16 | 16 | 5062 | 5039 | 5125 | 5090 | 5209 | 5118 | 54 | 168 | 133 |
| FP16 | 32 | 5442 | 5407 | 5514 | 5474 | 5553 | 5510 | 56 | 174 | 132 |
| FP16 | 128 | 7790 | 7772 | 7841 | 7832 | 7873 | 7899 | 57 | 177 | 134 |

### Longer alternating W8A16 run

The same final binary ran twice per mode in blocking, bounded, bounded, blocking order. Each process alternated B16 and B32, with 20 warmups and 1,000 timed calls per size. Each row pools 2,000 observations in µs. All four processes returned byte-identical final logits for both states.

| B | Wait | Median | P95 | P99 | P99.9 | Max | Median CPU | Mean CPU |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | Blocking | 3151.2 | 3235.6 | 3515.0 | 5808.0 | 6802.5 | 34.2 | 44.0 |
| 16 | Bounded | 3090.8 | 3149.6 | 3221.0 | 3664.4 | 5084.0 | 85.6 | 88.8 |
| 32 | Blocking | 3639.4 | 3779.2 | 3822.0 | 4375.4 | 4650.8 | 35.6 | 43.2 |
| 32 | Bounded | 3581.0 | 3646.1 | 3722.0 | 4217.1 | 5595.7 | 85.4 | 88.2 |

### Longer alternating FP16 run

Same protocol, rotating B32 and B128. Each row pools 2,000 observations in µs.

| B | Wait | Median | P95 | P99 | P99.9 | Max | Median CPU | Mean CPU |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 32 | Blocking | 5487.5 | 5572.3 | 5638.7 | 6443.8 | 7670.5 | 54.4 | 63.0 |
| 32 | Bounded | 5458.6 | 5615.9 | 5691.9 | 7636.6 | 13263.6 | 119.4 | 125.4 |
| 128 | Blocking | 7784.3 | 7829.6 | 7893.8 | 8059.4 | 8823.5 | 53.3 | 60.8 |
| 128 | Bounded | 7745.0 | 7801.5 | 7842.5 | 7987.6 | 8834.3 | 117.0 | 120.7 |

The long runs reduced median step time at all four sizes at a cost of roughly 50–65 µs additional thread CPU per call. The W8A16 B16 P99 increase in the short rotating sweep did not recur here. FP16 B32 improved by 29 µs at the median but added 53 µs at P99. Both bounded runs had higher B32 P99 values than their respective controls, by 66 and 6 µs. For a workload sensitive to CPU use or that latency tail, compare with `RWKV_VULKAN_DISABLE_DECODE_POLL=1`.

## Verification

- All 145 shader modules passed SPIR-V validation. All three tiers passed 21 runnable CTests each. The disabled CoopMat2 and disabled CoopMat runs used the same NVIDIA device. The model-dependent `rwkv_miss_model_test`, `rwkv_mtp_test` and `rwkv_mtp_k6_test` were skipped in each tier. The existing libtrantor warning about libcrypto.so.3 and libcrypto.so.4 remained.
- Each tier passed 2,136 W8A16 projections, 108 paired GEMVs, four residual checks, 29 FP16 KN projections, 12 NK and three-way checks, 32 rank-in and 56 rank-out checks, 40 WKV, 56 TimeMix and 224 ChannelMix comparisons.
- The optional [replay test](../test/prefill_replay_test.cpp) compares both models on all three tiers. Its original 13 checks cover prefill and decode. It also alternates three cached batches (16, 1, 32), including a switch to explicit async submission on step 8, checking 36 full decode outputs and three final recurrent states against ordinary async submission with explicit synchronization. W8A16 also passed with polling off, with async decode disabled and with graph replay disabled in separate runs.
- On the default tier, all 2,223 standard and 4,088 extra rows of 65,536 logits per model were byte-identical to the control. Both fallback tiers also matched on the extra rows per model. Fixed-batch, rotating, explicit async and mixed runs each ended with byte-identical logits on all five states for both models. A temporary deterministic clock simulation checked independent estimates, stale samples, a sudden speedup, a long stall, the 100 µs poll budget and fence errors.
- All 192 standard greedy tokens per model matched both the control and CUDA. Across the standard rows, FP16 maximum and mean absolute errors against CUDA were 0.10177 and 0.004267. W8A16 errors were 0.125 and 0.004150. The four FP16 argmax mismatches were CUDA ties. Five of seven W8A16 mismatches were CUDA ties. The largest W8A16 gap on disagreements was 0.0078125 on each backend.
- The [B1–17 greedy trajectories](WAVE37.md#greedy-trajectories-at-b117) matched the control byte for byte on all 4,896 logit rows and token IDs per model. Against this run's CUDA reference, FP16 matched 4,750 tokens and 147 of 153 complete sequences. W8A16 matched 4,851 tokens and 151 of 153 sequences. Five of the six FP16 first differences were CUDA ties. The sixth had a gap of 0.00390625 on CUDA and 0.00002050 on Vulkan. Both W8A16 first differences were Vulkan ties with a CUDA gap of 0.001953125. Once a token differs the two paths see different histories.

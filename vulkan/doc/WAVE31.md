# Wave 31 · Low-rank output projection at 16–47 rows

2026-12-27 · RTX PRO 6000 Blackwell Workstation Edition · PCI `0000:01:00.0`

## Selected path

Both W8A16 and FP16 use FP16 low-rank projections. The NV tier can now use two independent KHR cooperative matrix subgroups for 16×32 output tiles when rank-in has already applied the W and G activations. Each subgroup accumulates a 16×16 tile in FP32 and stages its own result for the vectorized output and V residual. K traversal and the FP32 sigmoid and residual order are unchanged.

The last tile slides back to keep all 16 input rows in bounds. Only previously uncovered rows access the residual and write output. The dispatch checks the 16–47 row range, KHR matrix support, 144-byte push constant capacity, 32-column and 32-rank alignment, 16-byte buffer alignment and grid and output index limits. Ineligible projections retain their original dispatch. The KHR-only and non-cooperative tiers keep their original paths.

## GPU profile

Mean W8A16 microseconds per rank-out dispatch over 416 calls per batch, 32 layers across 13 decode steps. The profiler inserts synchronization and disables normal graph replay. End-to-end measurements below use graph replay.

| Batch | Control µs | Vulkan µs |
| ---: | ---: | ---: |
| 16 | 11.21 | 7.07 |
| 24 | 11.17 | 7.06 |
| 32 | 11.25 | 7.08 |
| 47 | 11.62 | 7.27 |

## Experiments removed after graph replay

- Direct KHR rank-in partials used the same FP32 planes and K boundaries as CM2. At FP16 B128 the average kernel time fell from 17.22 to 13.18 µs. Combining this with the experiments below increased median step time from 7.983 to 8.625 ms. W8A16 B32 went from 3.778 to 3.871 ms. The same combination without the new rank-in measured 8.153 ms against 7.970 ms for FP16 B128 in a separate sweep.
- Pairing successive K iterations reduced the B128 FP16 RKV and attention output averages from 53.63 and 26.86 µs to 43.49 and 21.35 µs respectively. Extending the change to FFN increased the key and value averages from 54.05 and 59.63 µs to 60.27 and 66.18 µs. Even a specialization constant restoring the original inner trip count left FFN slower. A separate build restored the original FFN SPIR-V but the B64 and B128 step times were still 3.7% and 2.3% slower with paired attention loops and the original rank-in. All paired loops were removed.
- Specializing K for all W8A16 narrow projections increased regular projection time by 3.8% and 4.9% at B16 and B32. Restricting specialization to RKV lowered RKV from 19.03 to 17.59 µs and 19.85 to 19.39 µs. The mixed experiment did not establish a separate end-to-end benefit for specialization. The existing dynamic kernels remain in place.

The following FP16 B256 process medians in ms include two outliers, one in each column. B256 decode is outside the selected path.

| Experiment | Control | Candidate |
| --- | --- | --- |
| Rank-in, paired K, specialized W8 RKV and rank-out | 13.5535, 12.5745, 13.3871 | 12.58, 13.0803, 67.6291 |
| Paired K, specialized W8 RKV and rank-out | 13.5607, 13.4863, 46.2401 | 13.9135, 13.7592, 16.0555 |

## Decode against the Vulkan control

The control is [Wave 30](WAVE30.md), `3d79794`. Both comparisons use the same 2.9B weights, Release builds, default graph replay, state tuning disabled, `--cmix-sparse off` and seed 1380668983. A 32-token prompt precedes ten warmups and 100 synchronous decode steps. The benchmark changes only the two loop counts in `tools/bench_model.cpp`. Each cell is the median of three process medians in ms per step. Runs alternate in A/B, B/A, A/B order with GPU idle checks. B64 and B128 are unchanged controls. The CUDA comparison uses a separate sweep and targets SM 120.

### W8A16

| Batch | Control ms | Vulkan ms | Latency reduction |
| ---: | ---: | ---: | ---: |
| 16 | 3.242 | 3.152 | +2.8% |
| 17 | 3.505 | 3.476 | +0.8% |
| 24 | 3.755 | 3.706 | +1.3% |
| 32 | 3.790 | 3.761 | +0.8% |
| 34 | 5.061 | 4.996 | +1.3% |
| 47 | 5.290 | 5.192 | +1.9% |
| 64 | 4.895 | 4.878 | +0.4% |
| 128 | 6.641 | 6.724 | -1.2% |

### FP16

| Batch | Control ms | Vulkan ms | Latency reduction |
| ---: | ---: | ---: | ---: |
| 16 | 5.355 | 5.192 | +3.0% |
| 17 | 5.644 | 5.496 | +2.6% |
| 24 | 5.704 | 5.509 | +3.4% |
| 32 | 5.840 | 5.657 | +3.1% |
| 34 | 6.159 | 6.115 | +0.7% |
| 47 | 6.373 | 6.303 | +1.1% |
| 64 | 6.304 | 6.324 | -0.3% |
| 128 | 7.975 | 8.014 | -0.5% |

The most consistent changes were at FP16 B16, B24 and B32 and W8A16 B16. At W8A16 B32 the three process medians were 3.775, 3.812 and 3.790 ms for the control and 3.778, 3.675 and 3.761 ms for the candidate. The 0.8% median reduction is small relative to this variation.

## Decode against CUDA

### W8A16

| Batch | Vulkan ms | CUDA ms | Time above CUDA |
| ---: | ---: | ---: | ---: |
| 16 | 3.165 | 3.033 | +4.3% |
| 17 | 3.482 | 3.105 | +12.1% |
| 24 | 3.696 | 3.287 | +12.4% |
| 32 | 3.761 | 3.570 | +5.3% |
| 34 | 4.884 | 3.673 | +33.0% |
| 47 | 5.148 | 4.071 | +26.5% |
| 64 | 4.897 | 4.553 | +7.6% |
| 128 | 6.678 | 5.921 | +12.8% |

### FP16

| Batch | Vulkan ms | CUDA ms | Time above CUDA |
| ---: | ---: | ---: | ---: |
| 16 | 5.182 | 4.482 | +15.6% |
| 17 | 5.512 | 4.662 | +18.2% |
| 24 | 5.588 | 4.625 | +20.8% |
| 32 | 5.456 | 4.739 | +15.1% |
| 34 | 6.105 | 4.819 | +26.7% |
| 47 | 6.287 | 5.024 | +25.1% |
| 64 | 6.350 | 5.246 | +21.0% |
| 128 | 7.976 | 6.336 | +25.9% |

FP16 prefill of 1,024 tokens in eight 128-token chunks took 71.869 ms on Vulkan and 80.018 ms on CUDA. This uses the original benchmark with one warmup and three timed runs.

## Remaining bottlenecks

The [earlier profile](DECODE_PROFILE_20261227.md) identified the FFN projections as the largest stage. In this build FP16 B128 FFN value and key still averaged 59.52 and 54.15 µs per dispatch, followed by RKV at 53.63 µs and fused WKV at 33.80 µs. A useful next measurement would place timestamps around the entire attention projection sequence during graph replay, preserving the overlap between RKV reduction and rank-in. Isolated dispatch measurements alone failed to predict the paired-loop regressions above. W8A16 B34 also remains an expensive transition to the 64-row tile.

## Verification

- The final build validated 139 SPIR-V modules. Default, `RWKV_VULKAN_DISABLE_COOP2=1` and `RWKV_VULKAN_DISABLE_COOP=1` each passed 21 CTests and skipped the same three fixtures, `rwkv_miss_model_test`, `rwkv_mtp_test` and `rwkv_mtp_k6_test`. The existing linker warning about libtrantor and two libcrypto versions persists.
- Each tier passed 48 rank-out cases, including three- and four-group projections, partial K and M tiles, unaligned residual bias and in-place V output at 17, 33 and 47 rows. The tests follow the active tier's rank-in activation convention. Each tier also passed 29 KN and 24 rank-in comparisons, 1,720 W8A16 projections, 108 paired GEMV comparisons, four residual checks and 20 bitwise WKV state and output checks.
- All 13 comparisons of prefill logits and recurrent state matched bitwise for each model on all three tiers.
- Against the Vulkan control, each model matched 2,223 standard logit rows, 4,088 additional boundary rows and 192 greedy tokens byte for byte. Each row has 65,536 values. The inputs follow [the previous wave](WAVE30.md#verification).
- Each model matched all 192 greedy tokens against CUDA Release. Of 2,223 rows, four FP16 argmax indices differed, all exact ties on CUDA. Seven differed for W8A16, including four CUDA ties. The three other rows had a maximum CUDA gap of 0.0078125. Maximum and mean absolute errors against CUDA were 0.10177 and 0.004267 for FP16, 0.08008 and 0.004146 for W8A16. Both Vulkan versions had the same differences against this CUDA run.

# Wave 35 · Decode profiling and TimeMix

2026-12-27 · RTX PRO 6000 Blackwell Workstation Edition · PCI `0000:01:00.0`

The control is [Wave 34](WAVE34.md) at `1706793`. Both backends use the same [2.9B weights](WAVE20.md) and W8A16 conversion. All step timings below use Release builds with graph replay, dense FFN, seed 1380668983 and a 32-token prompt. Each process measures 100 synchronous steps after ten warmups. Comparisons alternate A/B, B/A, A/B and report the median of three process medians.

## FP16 graph intervals

A temporary Vulkan build recorded timestamps after ChannelMix normalization and each successive dispatch through the next TimeMix normalization. A separate capture measured RKV plus rank-in. Each cell is the median of 20 four-layer means at zero-based layers 3, 11, 19 and 27 after five warmups. The CUDA columns use differences between kernel end times at those layers from the [earlier Nsight Systems capture](DECODE_PROFILE_20261227.md), taking the median of the last ten replay means. All times are µs per layer. The instruments affect scheduling and these intervals only approximate the relative costs.

| Backend | B | RKV + rank-in | Key | ReLU² or key reduction | Value | Value reduction | Next TimeMix |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Vulkan | 16 | 38.58 | 36.90 | 2.66 | 36.02 | 2.76 | 6.18 |
| CUDA | 16 | 34.86 | 35.48 | 0.72 | 35.34 | 1.45 | 2.70 |
| Vulkan | 32 | 41.00 | 40.94 | 3.60 | 46.84 | 2.85 | 6.20 |
| CUDA | 32 | 35.71 | 35.84 | 0.80 | 36.23 | 1.78 | 2.84 |
| Vulkan | 64 | 45.07 | 40.30 | 3.64 | 43.85 | in TimeMix | 6.94 |
| CUDA | 64 | 38.05 | 38.45 | 1.09 | 36.53 | 1.75 | 3.16 |
| Vulkan | 128 | 60.28 | 48.17 | in key | 53.32 | in TimeMix | 9.17 |
| CUDA | 128 | 48.88 | 40.42 | 1.84 | 37.48 | 2.24 | 4.11 |

At B128 the largest gap among these stages is FFN value through the next TimeMix, followed by RKV plus rank-in. The FP16 B128 FFN value dispatch alone took longer than the entire corresponding CUDA sequence. [Wave 34](WAVE34.md) also identified fused WKV as a major contributor. Subtracting stage times cannot isolate the cost of a barrier.

## Rank-out and fused WKV

The first profiled graph sometimes showed implausible splits. With W8A16 B16 first, the two intervals were 0.91 and 39.55 µs. With B128 first and bottom-of-pipe timestamps, they were 27.68 and 41.28 µs at B128. The table below uses a separate bottom-of-pipe run with B48 first, followed by B128, B16, B32 and B64. B48 is excluded from both Vulkan series. The three timestamps follow the rank-in reduction, rank-out and fused WKV. The CUDA intervals use kernel end times at the same four layers. Units are µs per layer.

| Model | Batch | Vulkan rank-out | CUDA rank-out | Vulkan WKV | CUDA WKV |
| --- | ---: | ---: | ---: | ---: | ---: |
| W8A16 | 16 | 6.10 | 3.84 | 7.93 | 6.42 |
| W8A16 | 32 | 6.24 | 4.10 | 12.47 | 10.25 |
| W8A16 | 64 | 8.16 | 4.72 | 18.61 | 17.66 |
| W8A16 | 128 | 9.56 | 6.96 | 32.82 | 31.00 |
| FP16 | 16 | 6.44 | 4.07 | 7.68 | 6.34 |
| FP16 | 32 | 6.65 | 4.17 | 12.21 | 10.25 |
| FP16 | 64 | 7.85 | 5.08 | 18.49 | 17.69 |
| FP16 | 128 | 8.36 | 7.46 | 32.71 | 30.82 |

At W8A16 B16 and B32, rank-out and WKV each merit attention. Both use FP16 intermediates. The next useful comparison is to time all four rank-out groups together and separately to locate work imbalance, with the first graph reserved for warmup. At FP16 B128 the measured gaps in these two operations are small compared with the FFN projections. The next FFN experiment should separate the effect of weight layout from the logical tile size while preserving all split boundaries.

## Experiments excluded

- Computing the transposed FP16 product with a physical 64×128 tile for a logical 128×64 result preserved the K partitions. At B128 key took 47.27 µs and value took 55.82 µs. The value projection regressed.
- Two KHR subgroups writing 16×32 RKV partials directly increased RKV plus rank-in at B16, B32, B64 and B128 to 43.43, 46.21, 61.23 and 118.05 µs. The test used KHR subgroup matrices exclusively for these partials.
- Two 32×64 workgroups per 32×128 logical FFN value tile kept the original K partitions. At B16, B32 and B64 value took 40.37, 42.60 and 56.24 µs. The B32 change did not carry over to the other batches.
- Mapped token input reduced median preparation time inside graph replay to 0.31 and 0.35 µs at W8A16 B16 and B32. It passed 80 asynchronous replays. Across three pairs B16 fell from 3.239 to 3.212 ms and B32 stayed near 3.74 ms. W8A16 B8 rose from 2.962 to 3.213 ms and FP16 B128 from 8.053 to 8.393 ms. The runtime stays unchanged.
- Applying the new TimeMix path to four-plane residuals as well reduced the B128 instrumented interval from 9.17 to 6.85 µs. In the three-pair step comparison B128 rose from 7.859 to 7.974 ms. The four-plane route retains its original shader.
- With the 128×64 FP16 tile, reducing the matrix instruction's K extent from 64 to 32 while preserving the original 64-wide partition boundaries gave 88.68 µs for B128 key and 62.03 µs for value. B96 and B128 median step times rose from 7.676 and 8.810 ms to 8.613 and 9.274 ms. These runs were noisy, including one 18.595 ms control at B128. The original K extent remains in use.

## TimeMix for contiguous state

The new variant of [the fused TimeMix shader](../modeling_rwkv7/kernels/normalization/shaders/add_layer_norm_tmix_mix6_f16.comp) receives 168 bytes of push constants. Each workgroup owns one row. The host checks for a dense state, a single residual tensor, 16-byte buffer alignment, a multiple of eight channels up to 4,096, enough push constant space and up to 65,535 rows. Other calls retain the buffer-backed shader. Both paths share the arithmetic for the first two eight-channel vectors per lane, including FP16 rounding and shift updates.

The sampled W8A16 graph intervals below end after the next TimeMix dispatch. The last two columns isolate TimeMix by timestamping after the last FFN value operation. Times are µs per layer. B128 still takes the four-plane route.

| Batch | Control key | New key | Control value | New value | Control reduction | New reduction | Control TimeMix | New TimeMix |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | 20.69 | 20.60 | 21.85 | 21.64 | — | — | 6.11 | 5.40 |
| 16 | 21.95 | 21.76 | 20.56 | 20.70 | 3.34 | 3.25 | 5.98 | 5.26 |
| 32 | 23.30 | 23.34 | 20.66 | 20.64 | 3.23 | 3.25 | 6.07 | 5.30 |
| 64 | 29.15 | 29.20 | 27.42 | 27.43 | 3.14 | 3.12 | 6.22 | 5.44 |
| 128 | 37.54 | 37.36 | 39.13 | 38.96 | in TimeMix | in TimeMix | 7.74 | 7.72 |

Key includes ReLU². At B64 this adds the separately measured reduction to the key projection. Shorter TimeMix intervals did not consistently translate into lower full-step times.

### Control comparison

The first sweep uses the batches in the order listed. Positive percentages indicate lower latency. FP16 B64 and B128 use four-plane residuals and serve as checks on run-to-run variation.

#### W8A16

| Batch | Control ms | Vulkan ms | Latency reduction |
| ---: | ---: | ---: | ---: |
| 1 | 2.371 | 2.341 | +1.2% |
| 4 | 2.666 | 2.636 | +1.1% |
| 5 | 2.853 | 2.851 | +0.1% |
| 6 | 2.883 | 2.835 | +1.7% |
| 8 | 3.141 | 3.174 | -1.0% |
| 16 | 3.227 | 3.204 | +0.7% |
| 32 | 3.724 | 3.729 | -0.1% |
| 64 | 4.917 | 4.870 | +1.0% |
| 128 | 6.677 | 6.676 | +0.0% |

#### FP16

| Batch | Control ms | Vulkan ms | Latency reduction |
| ---: | ---: | ---: | ---: |
| 1 | 4.203 | 4.171 | +0.8% |
| 4 | 4.525 | 4.503 | +0.5% |
| 8 | 5.137 | 5.097 | +0.8% |
| 16 | 5.224 | 5.123 | +1.9% |
| 32 | 5.508 | 5.602 | -1.7% |
| 64 | 6.386 | 6.396 | -0.2% |
| 128 | 8.600 | 8.545 | +0.7% |

### Repeat in descending order

The second sweep ran W8A16 B64, 32, 16, 8, 6, 4, 1 and FP16 B32, 16, 8, 4, 1. It reversed the initial backend order. The benchmark resets its random seed for each batch, so the inputs for each batch size stay the same. Below, each time column takes the median across all six processes. The reduction column is the median of six paired percentage reductions.

| Model and batch | Control ms | Vulkan ms | Paired reduction | Faster pairs |
| --- | ---: | ---: | ---: | ---: |
| W8A16 B1 | 2.386 | 2.365 | +1.00% | 4/6 |
| W8A16 B4 | 2.654 | 2.634 | +0.78% | 4/6 |
| W8A16 B6 | 2.865 | 2.840 | +0.86% | 4/6 |
| W8A16 B8 | 2.965 | 2.972 | -0.86% | 2/6 |
| W8A16 B16 | 3.223 | 3.188 | +1.03% | 6/6 |
| W8A16 B32 | 3.716 | 3.719 | +0.02% | 3/6 |
| W8A16 B64 | 4.863 | 4.797 | +1.17% | 5/6 |
| FP16 B1 | 4.211 | 4.197 | +0.10% | 4/6 |
| FP16 B4 | 4.532 | 4.501 | +0.56% | 4/6 |
| FP16 B8 | 5.207 | 5.153 | +0.67% | 4/6 |
| FP16 B16 | 5.259 | 5.259 | -0.31% | 3/6 |
| FP16 B32 | 5.553 | 5.563 | +0.43% | 4/6 |

W8A16 B16 improved in all six pairs. W8A16 B32 was effectively flat. B8 regressed in the mixed sweeps but improved in three additional isolated pairs, from 2.928 to 2.907 ms. Its effect remains uncertain. The FP16 B32 median moved in the opposite direction to its median paired change. The comparisons support a small gain for selected batches.

## CUDA Release comparison

Three separate process pairs used the CUDA SM 120 build. Negative percentages indicate lower Vulkan latency.

### W8A16

| Batch | Vulkan ms | CUDA ms | Time above CUDA |
| ---: | ---: | ---: | ---: |
| 1 | 2.355 | 2.436 | -3.3% |
| 4 | 2.645 | 2.836 | -6.7% |
| 5 | 2.785 | 2.843 | -2.0% |
| 6 | 2.871 | 2.843 | +1.0% |
| 8 | 3.023 | 2.884 | +4.8% |
| 16 | 3.224 | 3.033 | +6.3% |
| 32 | 3.697 | 3.573 | +3.5% |
| 64 | 4.860 | 4.545 | +6.9% |
| 128 | 6.715 | 5.903 | +13.8% |

### FP16

| Batch | Vulkan ms | CUDA ms | Time above CUDA |
| ---: | ---: | ---: | ---: |
| 1 | 4.173 | 3.960 | +5.4% |
| 4 | 4.519 | 4.304 | +5.0% |
| 8 | 5.075 | 4.332 | +17.1% |
| 16 | 5.223 | 4.474 | +16.7% |
| 32 | 5.522 | 4.738 | +16.5% |
| 64 | 6.273 | 5.254 | +19.4% |
| 128 | 8.508 | 6.342 | +34.2% |

The strongest results against CUDA were W8A16 B1, B4 and B5. B16 and B32 remain above CUDA, and the largest FP16 gap here is B128. Vulkan B128 process medians ranged from 8.495 to 8.560 ms. The control sweeps and CUDA comparison were separate runs.

### FP16 prefill

The original prefill benchmark processes a single 1,024-token prompt as eight 128-token chunks. It uses one warmup and three timed repeats. Process medians were 70.648, 70.634, 70.343 ms on Vulkan and 79.173, 79.908, 80.125 ms on CUDA. Median latency was 70.634 ms versus 79.908 ms, an 11.6% reduction.

## Verification

- The original buffer-backed SPIR-V module is byte-identical to the control (181,604 bytes). The new dense module is 28,604 bytes. All 142 modules passed SPIR-V validation. Default, `RWKV_VULKAN_DISABLE_COOP2=1` and `RWKV_VULKAN_DISABLE_COOP=1` each passed 21 runnable CTests. Each tier skipped `rwkv_miss_model_test`, `rwkv_mtp_test` and `rwkv_mtp_k6_test`. The pre-existing libtrantor linker warning about libcrypto.so.3 and libcrypto.so.4 remains.
- The optional [TimeMix test](../test/tmix_decode_test.cpp) passed 56 bitwise comparisons per tier. It uses identity slot indices as a reference, two successive state updates, eight guarded output regions, batches 1, 16, 32 and 64, channel counts 64, 2048, 2056, 2560, 4096 and 4104, and a misaligned input at 2560 channels. Build the target `rwkv_vulkan_tmix_decode_test` explicitly.
- Each tier passed 2,136 W8A16 projections, 108 paired GEMVs, four residual checks, 29 FP16 KN checks, 12 NK and three-way comparisons, 32 rank-in checks, 48 rank-out checks and 20 WKV state and output comparisons. Both weight types passed all 13 prefill replay comparisons of logits and state per tier.
- The default tier matched the control byte for byte on 2,223 standard and 4,088 additional rows of 65,536 logits per model and all 192 standard greedy tokens per model. The 4,088 additional rows also matched each corresponding fallback control byte for byte for both models. Test batches follow [Wave 30](WAVE30.md#verification).
- CUDA matched all 192 standard greedy tokens for each model. FP16 had three different first maxima on the 2,223 standard rows, all tied on CUDA. Maximum and mean absolute error were 0.10177 and 0.004261. W8A16 had seven differences, one tied on Vulkan and four tied on CUDA. Two had no exact tie. The maximum gap on disagreements was 0.0078125 on each backend. Maximum and mean absolute error were 0.08008 and 0.004148.
- With [Wave 34's independent greedy prompts](WAVE34.md#verification) at B5, 6, 7, 9, 10 and 11, both weight types matched their Vulkan control byte for byte on all 1,536 complete logit rows and all tokens. FP16 matched CUDA on 48/48 sequences. W8A16 matched on 46/48 sequences and 1,478/1,536 tokens. The first differences were at B5 step 3 (Vulkan tie, CUDA gap 0.005859375) and B9 step 2 (CUDA tie, Vulkan gap 0.0078125). Later tokens in those sequences use different histories.

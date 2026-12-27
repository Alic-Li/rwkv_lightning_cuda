# Wave 37 · ChannelMix and FP16 feed-forward projections

2026-12-27 · NVIDIA RTX PRO 6000 Blackwell Workstation Edition · PCI `0000:01:00.0`

[Wave 36](WAVE36.md) at `1353d80` is the control. All decode comparisons use Release builds with graph replay, the same 2.9B FP16 model and fresh W8A16 conversion, dense FFN, seed 1380668983 and a 32-token prompt. Each process measures 100 synchronous decode steps after ten warmups. The A/B, B/A, A/B sweeps below use the median of three process medians. Batch order follows each table. Model load and prefill are outside decode timings.

## ChannelMix

The [previous graph profile](WAVE36.md#attention-output-and-channelmix) measured 5.26 and 5.19 µs for fused ChannelMix at FP16 B16 and B32. The CUDA intervals were 1.93 and 1.96 µs. The Vulkan kernel also consumes the four FP32 output planes left by the projection. Reducing the time spent here could help both models.

- The first build compiled a separate dense path for non-indexed, 16-byte aligned tensors with channels divisible by eight up to 4,096 and one row per workgroup. Separate mean and variance arrays allow each reduction to use a single barrier. Each of the 256 lanes still processes up to two groups of eight channels.
- The second build prefetched the layer norm weight, bias, mixing coefficient and previous shift state before the two reductions. On 32-lane devices it unrolled the eight subgroup sums in the original order. It preserved the pairwise FP32 sums and rounded the residual to FP16 before adding it to the hidden state.
- Each trial kept the original generic SPIR-V byte for byte. Each matched the control on all 2,223 standard rows of full logits and 192 greedy tokens for each weight type.

### Decode latency

Each variant ran against a fresh control process. The percentage is the reduction in milliseconds per step relative to its own control. Positive values mean lower latency.

| Model | B | Control A | Dense | Change | Control B | Early loads | Change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| W8A16 | 16 | 3.140 | 3.126 | +0.4% | 3.135 | 3.126 | +0.3% |
| W8A16 | 32 | 3.618 | 3.609 | +0.3% | 3.625 | 3.658 | -0.9% |
| W8A16 | 64 | 4.774 | 4.777 | -0.1% | 4.803 | 4.783 | +0.4% |
| W8A16 | 128 | 6.547 | 6.523 | +0.4% | 6.584 | 6.472 | +1.7% |
| W8A16 | 8 | 2.926 | 2.936 | -0.3% | 2.966 | 2.921 | +1.5% |
| W8A16 | 1 | 2.371 | 2.384 | -0.6% | 2.397 | 2.363 | +1.4% |
| FP16 | 16 | 5.056 | 5.004 | +1.0% | 5.043 | 5.007 | +0.7% |
| FP16 | 32 | 5.510 | 5.525 | -0.3% | 5.498 | 5.470 | +0.5% |
| FP16 | 64 | 6.192 | 6.266 | -1.2% | 6.220 | 6.335 | -1.8% |
| FP16 | 128 | 7.794 | 8.088 | -3.8% | 7.783 | 7.989 | -2.7% |
| FP16 | 8 | 5.064 | 5.259 | -3.8% | 5.134 | 5.110 | +0.5% |
| FP16 | 1 | 4.186 | 4.170 | +0.4% | 4.205 | 4.169 | +0.9% |

### ChannelMix timing

Times are µs per layer. The graph run recorded bottom-of-pipe timestamps after WKV, the attention output projection and ChannelMix at layers 3, 11, 19 and 27. Each entry is the median of 20 four-layer means after five warmups. B48 ran first and was discarded. W8A16 B16 and B32 show unusually short intervals in all three builds, including the control. W8A16 B32 in the same control previously measured 4.90 µs. These two graph rows are unreliable.

The dispatch run disabled graph replay and reset the profiler after three warmups. Each number is the mean of 320 calls over ten timed decode steps. This profiler adds synchronization, so compare columns within each method.

| Model | B | Graph control | Graph dense | Graph early loads | Dispatch control | Dispatch early loads |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| W8A16 | 16 | 0.89 | 0.88 | 0.88 | 6.55 | 5.00 |
| W8A16 | 32 | 0.95 | 0.92 | 0.92 | 6.94 | 4.98 |
| W8A16 | 64 | 5.07 | 5.11 | 4.55 | 6.88 | 5.14 |
| W8A16 | 128 | 6.37 | 6.22 | 5.95 | 6.96 | 6.90 |
| W8A16 | 8 | 4.19 | 4.40 | 3.83 | 5.03 | 5.04 |
| W8A16 | 1 | 4.08 | 4.28 | 3.66 | 5.26 | 5.16 |
| FP16 | 16 | 5.23 | 5.32 | 4.76 | 5.98 | 4.92 |
| FP16 | 32 | 5.19 | 5.35 | 4.73 | 6.83 | 5.14 |
| FP16 | 64 | 5.02 | 5.89 | 4.61 | 6.87 | 5.45 |
| FP16 | 128 | 5.51 | 6.20 | 5.30 | 7.18 | 7.12 |
| FP16 | 8 | 5.82 | 5.63 | 4.34 | 6.49 | 5.02 |
| FP16 | 1 | 4.19 | 4.37 | 3.83 | 4.92 | 4.94 |

The early-load build improved the measured FP16 B16 and B32 graph intervals. Still, W8A16 B32 and FP16 B128 regressed in all three uninstrumented pairs. With one batch per process and the early-load build first in pairs one and three, W8A16 B32 measured 3.630 ms against 3.596 ms and FP16 B128 measured 7.856 ms against 7.816 ms. W8A16 B32 regressed in all three isolated pairs and FP16 B128 in two.

## FP16 feed-forward experiment

The [previous FFN trials](WAVE35.md#fp16-graph-intervals) retained a K extent of 64. A separate CM2 shader doubled this to 128 for complete pairs of K tiles in 128×64 workgroups. Only FFN-shaped 4:1 or 1:4 projections with at most 128 rows and K divisible by 128 times the original split count could select the new shader. Both builds used the second ChannelMix variant. The workgroup size, output shape, constant clamping and 188-SM floor rule stayed unchanged.

The candidate matched the previous Vulkan implementation on 2,223 FP16 logit rows and 192 greedy tokens. The first four timing columns are µs per sampled layer, following [Wave 35](WAVE35.md#fp16-graph-intervals). The last two are ms per decode step with instrumentation off.

| Batch | Key K64 | Key K128 | Value K64 | Value K128 | Step K64 | Step K128 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 55.93 | 50.48 | 62.07 | 55.99 | 7.825 | 8.647 |
| 96 | 46.99 | 49.29 | 51.65 | 54.66 | 7.684 | 8.497 |

Despite shorter instrumented intervals at B128, each batch regressed in all three pairs. The larger K tile was removed. The final build contains no change to FFN dispatch or matrix shaders.

## Short-batch dispatch

The [host dispatch](../modeling_rwkv7/kernels/normalization/layer_norm.cpp) limits the early-load path to 1–16 rows, non-indexed state, 16-byte alignment of all eight buffers, channel counts divisible by eight up to 4,096 and a fixed 32-lane subgroup size. Both ordinary and four-plane residuals are supported. The [shader](../modeling_rwkv7/kernels/normalization/shaders/add_layer_norm_cmix_mix_f16.comp) uses the same output expressions as the generic path. Other shapes and indexed state retain the generic module. The code is shared by all three tiers. GPU traces on this machine confirmed the dense path at B1, B8 and B16 and the generic path at B32, B64 and B128.

The following sweeps compare uninstrumented latency to Wave 36. B17 and larger serve as controls. Their decode dispatches are unchanged.

### W8A16

| Batch | Control ms | Vulkan ms | Latency reduction |
| ---: | ---: | ---: | ---: |
| 16 | 3.128 | 3.111 | +0.5% |
| 32 | 3.627 | 3.618 | +0.3% |
| 8 | 2.964 | 2.958 | +0.2% |
| 1 | 2.410 | 2.387 | +1.0% |
| 4 | 2.649 | 2.621 | +1.1% |
| 12 | 3.580 | 3.567 | +0.4% |
| 13 | 3.272 | 3.239 | +1.0% |
| 15 | 3.372 | 3.359 | +0.4% |
| 17 | 3.462 | 3.481 | -0.6% |
| 24 | 3.675 | 3.672 | +0.1% |
| 64 | 4.764 | 4.826 | -1.3% |
| 128 | 6.633 | 6.634 | 0.0% |

### FP16

| Batch | Control ms | Vulkan ms | Latency reduction |
| ---: | ---: | ---: | ---: |
| 16 | 5.042 | 5.013 | +0.6% |
| 32 | 5.510 | 5.533 | -0.4% |
| 8 | 5.086 | 5.105 | -0.4% |
| 1 | 4.201 | 4.143 | +1.4% |
| 4 | 4.448 | 4.431 | +0.4% |
| 12 | 5.146 | 5.161 | -0.3% |
| 13 | 5.283 | 5.209 | +1.4% |
| 15 | 5.477 | 5.421 | +1.0% |
| 17 | 5.202 | 5.254 | -1.0% |
| 24 | 5.240 | 5.387 | -2.8% |
| 64 | 6.432 | 6.280 | +2.4% |
| 128 | 8.582 | 8.562 | +0.2% |

At B16, W8A16 latency fell from 3.128 to 3.111 ms and FP16 from 5.042 to 5.013 ms. Both were faster in all three pairs. The W8A16 median decreased at all seven sampled batch sizes up to 16. FP16 medians increased by 0.4% at B8 and 0.3% at B12. At B8 the candidate was faster in two pairs. At B12 it was faster in one. Even with unchanged dispatches, FP16 B24 rose by 2.8% and B64 fell by 2.4%. This limits confidence in small changes.

The final FP16 B16 ChannelMix interval was 4.76 µs versus 5.23 µs on the original shader. B32 used the generic shader and measured 5.18 µs against 5.19 µs.

## Comparison with CUDA

The CUDA Release binary targets SM 120. This is a separate three-pair sweep with both backends using the same inputs and dense FFN. Negative percentages mean Vulkan took less time.

### W8A16

| Batch | Vulkan ms | CUDA ms | Time above CUDA |
| ---: | ---: | ---: | ---: |
| 1 | 2.329 | 2.436 | -4.4% |
| 4 | 2.612 | 2.835 | -7.9% |
| 8 | 2.910 | 2.887 | +0.8% |
| 12 | 3.601 | 2.959 | +21.7% |
| 13 | 3.268 | 2.976 | +9.8% |
| 16 | 3.191 | 3.034 | +5.2% |
| 17 | 3.477 | 3.107 | +11.9% |
| 24 | 3.734 | 3.291 | +13.5% |
| 32 | 3.711 | 3.573 | +3.9% |
| 64 | 4.900 | 4.549 | +7.7% |
| 128 | 6.650 | 5.918 | +12.4% |

### FP16

| Batch | Vulkan ms | CUDA ms | Time above CUDA |
| ---: | ---: | ---: | ---: |
| 1 | 4.109 | 3.959 | +3.8% |
| 4 | 4.424 | 4.278 | +3.4% |
| 8 | 5.069 | 4.329 | +17.1% |
| 12 | 5.168 | 4.420 | +16.9% |
| 13 | 5.174 | 4.427 | +16.9% |
| 16 | 5.017 | 4.471 | +12.2% |
| 17 | 5.072 | 4.647 | +9.2% |
| 24 | 5.139 | 4.628 | +11.0% |
| 32 | 5.301 | 4.733 | +12.0% |
| 64 | 6.283 | 5.244 | +19.8% |
| 128 | 7.848 | 6.341 | +23.8% |

### FP16 prefill

The standard benchmark processed 1,024 tokens in eight chunks of 128 with one warmup and three timed passes per process. Across three alternating process pairs, Vulkan measured 70.311 ms and CUDA measured 79.234 ms. Vulkan latency was 11.3% lower.

## CPU and GPU timing

A temporary Vulkan runtime timestamped the start and end of the captured command buffer. After each synchronous step it read the query pool and used `VK_EXT_calibrated_timestamps` with the device clock and `CLOCK_MONOTONIC`. The median reported maximum deviation was 2.8 µs in both runs. Over 1,100 samples per weight type, the 99th percentile was about 8 µs. The host timer spans the entire synchronous call. The input update command buffer precedes the captured graph.

The CUDA columns come from the [earlier Nsight Systems runs](DECODE_PROFILE_20261227.md). For the final ten launches of each graph, the measured window starts at the preceding asynchronous copy API call and ends when the following stream synchronization returns. The GPU portion spans the first through last kernel. This CUDA window omits host work outside those API calls. Vulkan used 100 steps after ten warmups. All entries are independent medians in µs, so individual columns need not sum to the median total. These instruments and boundaries differ. Use the uninstrumented table above for speed comparisons.

| Model | B | Vulkan before | Vulkan GPU | Vulkan after | Vulkan total | CUDA before | CUDA GPU | CUDA after | CUDA window |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| W8A16 | 8 | 46.6 | 2815.7 | 42.0 | 2898.3 | 10.1 | 2865.2 | 1.3 | 2876.9 |
| W8A16 | 12 | 78.8 | 3495.5 | 40.2 | 3609.9 | 10.7 | 2940.5 | 1.2 | 2951.9 |
| W8A16 | 16 | 59.6 | 3059.4 | 41.8 | 3162.3 | 10.5 | 3019.4 | 1.3 | 3030.2 |
| W8A16 | 32 | 65.6 | 3600.5 | 70.0 | 3750.5 | 12.9 | 3572.9 | 1.3 | 3587.6 |
| W8A16 | 64 | 73.8 | 4679.0 | 58.2 | 4822.9 | 12.4 | 4550.0 | 1.6 | 4566.6 |
| W8A16 | 128 | 76.3 | 6541.2 | 57.7 | 6676.5 | 11.2 | 5988.0 | 1.2 | 6000.8 |
| FP16 | 1 | 33.7 | 4021.7 | 56.7 | 4116.2 | 9.8 | 3953.6 | 1.2 | 3965.0 |
| FP16 | 16 | 55.5 | 4679.3 | 100.1 | 4840.5 | 8.6 | 4463.5 | 1.3 | 4473.9 |
| FP16 | 32 | 37.8 | 5094.9 | 108.3 | 5242.8 | 10.1 | 4713.9 | 1.3 | 4725.5 |
| FP16 | 64 | 68.8 | 6205.0 | 51.6 | 6346.8 | 10.7 | 5226.8 | 1.4 | 5238.0 |
| FP16 | 128 | 43.6 | 7713.9 | 63.7 | 7827.1 | 11.7 | 6411.8 | 1.5 | 6426.2 |

At W8A16 B16 and B32, Vulkan recorded roughly 40 and 28 µs longer GPU intervals than CUDA. Time outside the Vulkan graph was 104.5 and 140.4 µs per step. The Vulkan GPU started about 10 µs after queue submission returned. The host spent 42 and 70 µs between the ending timestamp and return from synchronous decode. These intervals include driver and scheduling effects. At FP16 B128 the GPU gap exceeded 1.3 ms, much larger than time outside the graph.

### Wait experiments

Three temporary builds alternated the normal fence wait with an experimental wait in groups of ten steps (50 samples per mode and batch). They still waited for the same graph completion before returning. CPU time is thread CPU consumed inside the single-fence wait, including polling. The measurements use the same timestamps as above. Some GPU intervals also changed between groups, so compare the after-GPU interval and CPU cost directly.

- Full polling checked fence status repeatedly for up to 16 ms before a normal wait.
- Timed fence waiting used a finite driver timeout 125 µs below the estimated duration, then polled for up to 175 µs on timeout.
- Timed sleeping used the host clock to wake 145 µs before estimated completion and polled for up to 150 µs. This can oversleep if a later step finishes early. Both estimates followed the recent observed wait duration and reset after a large change.

| Experiment | Model | B | Default step µs | Trial step µs | Default after µs | Trial after µs | Default wait CPU µs | Trial wait CPU µs |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Full polling | W8A16 | 16 | 3121.2 | 3072.7 | 42.2 | 5.4 | 3.1 | 3044.0 |
| Full polling | W8A16 | 32 | 3639.6 | 3603.7 | 42.7 | 5.4 | 4.3 | 3542.5 |
| Full polling | W8A16 | 128 | 6688.6 | 6626.5 | 53.3 | 5.4 | 5.3 | 6580.7 |
| Full polling | FP16 | 16 | 5226.9 | 5161.1 | 42.1 | 5.7 | 3.6 | 5108.9 |
| Full polling | FP16 | 32 | 5483.0 | 5402.5 | 48.2 | 5.7 | 5.4 | 5343.4 |
| Full polling | FP16 | 128 | 7974.0 | 7912.7 | 42.1 | 5.9 | 3.6 | 7876.1 |
| Timed fence | W8A16 | 16 | 3122.4 | 3075.2 | 42.4 | 5.3 | 3.3 | 992.7 |
| Timed fence | W8A16 | 32 | 3648.1 | 3606.6 | 41.1 | 5.5 | 2.4 | 519.2 |
| Timed fence | W8A16 | 128 | 6691.6 | 6620.3 | 56.5 | 6.7 | 4.8 | 483.8 |
| Timed fence | FP16 | 16 | 5095.3 | 5028.8 | 44.2 | 5.8 | 3.3 | 858.9 |
| Timed fence | FP16 | 32 | 5556.7 | 5514.8 | 98.2 | 62.0 | 3.3 | 398.9 |
| Timed fence | FP16 | 128 | 8545.7 | 8556.9 | 74.7 | 9.7 | 1.4 | 477.7 |
| Timed sleep | W8A16 | 16 | 3126.9 | 3089.7 | 42.9 | 5.7 | 4.1 | 73.7 |
| Timed sleep | W8A16 | 32 | 3647.8 | 3625.5 | 41.8 | 5.9 | 3.7 | 74.9 |
| Timed sleep | W8A16 | 128 | 6666.1 | 6640.3 | 51.1 | 7.2 | 5.7 | 64.4 |
| Timed sleep | FP16 | 16 | 5117.5 | 5090.3 | 49.2 | 14.0 | 5.7 | 71.3 |
| Timed sleep | FP16 | 32 | 5514.9 | 5463.0 | 107.3 | 62.3 | 4.5 | 65.1 |
| Timed sleep | FP16 | 128 | 8870.1 | 8840.1 | 55.7 | 58.3 | 4.4 | 45.2 |

Full polling occupied about one host core. The finite driver timeout still consumed hundreds of microseconds of CPU time. Timed sleeping used much less CPU and shortened the W8A16 B16 and B32 post-GPU intervals by about 37 and 36 µs. Its dependence on predictable step duration needs testing with changing batch sizes and asynchronous submissions. All three experiments stayed outside the repository. The runtime still uses its original wait.

For W8A16 B16 and B32, the calibrated measurements make submission and fence latency worthwhile targets alongside GPU tuning. W8A16 B12 has a much larger GPU gap. A useful next measurement would isolate the three four-row groups in its GEMV projections. For FP16 B128, prioritize the FFN projections and RKV. The measured time outside the graph cannot cover the gap.

## Verification

- All 145 SPIR-V modules passed validation. The generic ChannelMix module remained 114,076 bytes and byte-identical to the control. The new module is 19,404 bytes. The existing libtrantor link warning about libcrypto.so.3 and libcrypto.so.4 remains.
- Each trial rebuilt Vulkan and passed 21 runnable CTests at each of default, `RWKV_VULKAN_DISABLE_COOP2=1` and `RWKV_VULKAN_DISABLE_COOP=1`. Each tier skipped `rwkv_miss_model_test`, `rwkv_mtp_test` and `rwkv_mtp_k6_test`. All tiers ran on the same NVIDIA device.
- Build `rwkv_vulkan_cmix_decode_test` explicitly to run the [ChannelMix test](../test/cmix_decode_test.cpp). It compares two successive calls with the indexed reference using identity slots and checks the shift state, residual output, mixed output and guard vectors. Each tier passed 224 comparisons at 1, 8, 13, 16, 17, 32, 64 and 128 rows. It covers both residual types, aligned channel counts of 64, 2048, 2056, 2560, 4096 and 4104 and a misaligned input at 2560 channels.
- Each tier passed 2,136 W8A16 projection checks, 108 paired GEMVs, four residual checks, 29 FP16 KN checks, 12 NK and three-way checks, 32 rank-in checks, 56 rank-out checks, 40 WKV state and output comparisons and 56 TimeMix state and output comparisons. Both models passed 13 prefill replay checks of logits and state per tier.
- On the default tier, the control and candidate produced identical bytes for all 2,223 standard and 4,088 extra rows of 65,536 logits for each model. The batches follow [Wave 30](WAVE30.md#verification). On both fallback tiers, each model also matched its corresponding control on the 4,088 extra rows byte for byte. All 192 standard greedy tokens per model matched both the control and CUDA.
- On the standard rows, maximum and mean absolute errors against CUDA were 0.10177 and 0.004267 for FP16 and 0.08008 and 0.004189 for W8A16. All four different FP16 first maxima were CUDA ties. Of the six W8A16 disagreements four were CUDA ties and two were untied. The largest W8A16 gap on disagreements was 0.0078125 on each backend.

### Greedy trajectories at B1–17

A single `std::mt19937(1380668983u)` generated row-major 32-token prompts in ascending batch order, taking each output modulo 65,536. Each sequence used the prefill result to predict its first token and continued for 31 greedy decode steps. For both models, all 4,896 full logit rows and token IDs were byte-identical to the original Vulkan path.

| Model | Sequences matching CUDA | Tokens matching CUDA | CUDA ties at first difference | Vulkan ties at first difference |
| --- | ---: | ---: | ---: | ---: |
| FP16 | 149/153 | 4,781/4,896 | 3 | 0 |
| W8A16 | 148/153 | 4,758/4,896 | 2 | 2 |

The untied FP16 first difference was at B13 step 3, where the gap between the two tokens was 0.00390625 on CUDA and 0.00002050 on Vulkan. The untied W8A16 first difference was at B5 step 7, with a gap of 0.00390625 on each backend. Tokens following a divergence use different histories.

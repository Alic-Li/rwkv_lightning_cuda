# Wave 36 · Decode projection layouts and low-rank output

2026-12-27 · RTX PRO 6000 Blackwell Workstation Edition · PCI `0000:01:00.0`

[Wave 35](WAVE35.md) at `d201658` is the control. All step comparisons use the [same 2.9B FP16 model](WAVE20.md) and a fresh W8A16 conversion, Release binaries, graph replay, dense FFN, a 32-token prompt and seed 1380668983. Each batch uses ten warmups and 100 timed synchronous decode steps. Cells are medians of three process medians, alternating A/B, B/A, A/B. The Vulkan and CUDA comparisons use separate sweeps. The temporary benchmark changes only the warmup and repeat counts.

## FFN value layout

Two temporary builds packed a second copy of each layer's FP16 FFN value weight during model loading. This increased device weight storage from 5,802 to 7,402 MiB. Only single-token decode switched layouts. The output tile, K partitions, accumulation order, reduction and four-plane residual stayed fixed. Both builds matched the control on 2,223 rows of FP16 logits and all 192 standard greedy tokens.

The table shows the FFN value multiply alone in µs per layer. The instrumentation follows [Wave 35](WAVE35.md#fp16-graph-intervals). Each cell takes the median of 20 means over layers 3, 11, 19 and 27. B5 ran first to warm up the instrumented process.

| Batch | Original K×N | N×K | 64-column panels |
| ---: | ---: | ---: | ---: |
| 8 | 35.34 | 38.74 | — |
| 16 | 35.96 | 39.26 | — |
| 32 | 37.61 | 41.67 | — |
| 96 | 52.08 | 56.62 | 52.13 |
| 128 | 53.51 | 64.32 | 53.93 |

The N×K layout raised B32 from 5.494 to 5.655 ms. B128 fell from 8.325 to 8.041 ms, but the paired changes were −3.1%, +3.5% and +0.4% in latency reduction. Storing each 64-column panel contiguously changed B96 from 7.613 to 7.597 ms and raised B128 from 7.842 to 8.135 ms. One B128 control process took 10.594 ms. Neither trial justified storing or maintaining another weight layout. Both were removed.

## Low-rank output

For aligned preactivated projections on the NV tier, the [small rank-out kernel](../modeling_rwkv7/kernels/linear/shaders/linear_wagv_rank_out_small.comp) uses two KHR subgroups. The 2.9B model uses ranks 96, 96, 320 and 64. Giving those loops constant strides and bounds exposes 6, 6, 20 and 4 matrix multiplies per subgroup respectively. Each K step still multiplies 16 elements and accumulates into the same FP32 tile. Other ranks use the dynamic loop. The partial row masks, residual handling, FP16 stores and scheduling of the four groups stay unchanged.

- Hard-coding the three common strides for all 16–47 rows improved W8A16 B16, B24 and B32 by 0.5%, 1.1% and 0.5%. B47 regressed in each pair, from 4.707 to 4.855 ms overall.
- Unrolling the short-batch variant and selecting it with a specialization constant improved W8A16 B32 from 3.676 to 3.627 ms. Despite selecting the dynamic branch above 32 rows, B33 and B47 rose 3.8% and 3.7% on W8A16 and 2.1% and 2.4% on FP16.
- The next build compiled separate modules for 16–32 and 33–47 rows from the same source. The device cache has a separate slot for each. All other dispatch conditions remain unchanged.

### Rank-out graph timings

Columns give µs per layer. Vulkan timestamps at the bottom of the pipeline follow the rank-in reduction, rank-out and fused WKV. This table uses the interval between the first two. The first batch (B48) is excluded because of the [first graph timing anomaly](WAVE35.md#rank-out-and-fused-wkv). The remaining batches ran in order 16, 32, 24, 47. Each value covers the same four layers and 20 steps as above.

| Model | Batch | Control | Constant strides | Specialization constant | Separate modules | Final build |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| W8A16 | 16 | 6.13 | 5.83 | 5.77 | 5.75 | 5.71 |
| W8A16 | 24 | 6.23 | 5.77 | 5.63 | 5.67 | 5.66 |
| W8A16 | 32 | 6.30 | 5.74 | 5.70 | 5.68 | 5.70 |
| W8A16 | 47 | 6.59 | 6.23 | 8.08 | 6.52 | 6.52 |
| FP16 | 16 | 6.38 | 6.23 | 6.12 | 6.09 | 6.12 |
| FP16 | 24 | 6.62 | 6.38 | 6.27 | 6.25 | 6.19 |
| FP16 | 32 | 6.74 | 6.42 | 6.34 | 6.36 | 6.35 |
| FP16 | 47 | 7.23 | 6.40 | 8.23 | 6.68 | 6.66 |

The first build with separate modules still changed the compiled dynamic shader. FP16 B33 and B47 regressed by 2.4% and 1.3%. The final build uses a shared loop macro with the original dynamic loop body and three constant strides. The original rank-out module and the three existing fused WKV modules all matched the control SPIR-V byte for byte.

## Fused WKV coefficients

In the [fused WKV shader](../modeling_rwkv7/kernels/wkv/shaders/rwkv7_wkv_fp16_one_fused.comp), the second recurrence uses four FP16 coefficients for each K. The candidate stores them together in a single shared `f16vec4`. Each iteration reads the two adjacent groups and reconstructs the original half pairs. All five FP16 FMA operations per pair, including the first recurrence, retain their order. Shared coefficient storage still uses 640 bytes per workgroup.

The first trial applied this change to every batch. The table shows the interval from rank-out to the end of WKV, sampled as above with batch order 48, 128, 64, 32, 16 and the first batch excluded. The control here already uses the separate rank-out pipelines.

| Batch | W8A16 control µs | W8A16 packed µs | FP16 control µs | FP16 packed µs |
| ---: | ---: | ---: | ---: | ---: |
| 16 | 7.88 | 8.05 | 7.77 | 7.89 |
| 32 | 12.64 | 11.68 | 12.47 | 11.69 |
| 64 | 18.52 | 17.79 | 18.94 | 18.32 |
| 128 | 32.76 | 32.79 | 32.56 | 31.42 |

At B32 the W8A16 step regressed in each pair, with the median rising from 3.698 to 3.767 ms. FP16 B32 fell from 5.649 to 5.442 ms. At B64 and B128 the FP16 step decreased from 6.341 and 8.023 ms to 6.178 and 7.793 ms. W8A16 changed from 4.797 and 6.572 ms to 4.767 and 6.570 ms. The final dispatch uses the packed implementation from B64 on devices with 32-lane subgroups and space for the 144-byte push constants. It keeps the smaller batches on their original WKV pipelines.

## Combined decode comparison

The final build and Wave 35 ran in the listed batch order. The benchmark resets the generator at the start of each batch. Batch order can affect runtime conditions, but the inputs for each batch size remain the same. Positive percentages indicate lower latency compared with Wave 35. B33 and B47 use the original shader modules.

### W8A16

| Batch | Control ms | Vulkan ms | Latency reduction |
| ---: | ---: | ---: | ---: |
| 47 | 4.728 | 4.727 | +0.0% |
| 33 | 4.475 | 4.467 | +0.2% |
| 32 | 3.689 | 3.755 | -1.8% |
| 31 | 3.972 | 3.936 | +0.9% |
| 24 | 3.777 | 3.691 | +2.3% |
| 17 | 3.463 | 3.393 | +2.0% |
| 16 | 3.157 | 3.121 | +1.1% |
| 64 | 4.900 | 4.908 | -0.1% |
| 128 | 6.736 | 6.676 | +0.9% |

### FP16

| Batch | Control ms | Vulkan ms | Latency reduction |
| ---: | ---: | ---: | ---: |
| 47 | 6.174 | 6.178 | -0.1% |
| 33 | 5.955 | 6.110 | -2.6% |
| 32 | 5.462 | 5.443 | +0.3% |
| 31 | 5.428 | 5.430 | 0.0% |
| 24 | 5.312 | 5.321 | -0.2% |
| 17 | 5.163 | 5.203 | -0.8% |
| 16 | 5.103 | 5.104 | 0.0% |
| 64 | 6.220 | 6.349 | -2.1% |
| 128 | 7.826 | 7.846 | -0.2% |

### Isolated batch comparison

Each of the following batches also ran as the only batch in a fresh process. Wave 36 ran first in pairs one and three, and Wave 35 ran first in pair two.

| Model | Batch | Wave 35 ms | Wave 36 ms | Latency reduction | Faster pairs |
| --- | ---: | ---: | ---: | ---: | ---: |
| W8A16 | 16 | 3.153 | 3.125 | +0.9% | 3/3 |
| W8A16 | 32 | 3.637 | 3.613 | +0.7% | 3/3 |
| FP16 | 128 | 7.793 | 7.788 | +0.1% | 2/3 |

The W8A16 B16 improvement held in both sweeps. B32 reversed direction, so its lower rank-out time did not yield a consistent step improvement. FP16 B128 remained effectively flat. The mixed-batch sweep also showed movement on unchanged B33 and B47 pipelines. The kernel results alone do not establish a general decode speedup.

## CUDA Release comparison

CUDA targets SM 120. Negative percentages indicate lower Vulkan latency.

### W8A16

| Batch | Vulkan ms | CUDA ms | Time above CUDA |
| ---: | ---: | ---: | ---: |
| 1 | 2.358 | 2.436 | -3.2% |
| 8 | 2.927 | 2.885 | +1.5% |
| 16 | 3.220 | 3.032 | +6.2% |
| 24 | 3.708 | 3.290 | +12.7% |
| 32 | 3.691 | 3.572 | +3.3% |
| 33 | 4.422 | 3.630 | +21.8% |
| 47 | 4.729 | 4.070 | +16.2% |
| 64 | 4.883 | 4.548 | +7.4% |
| 128 | 6.678 | 5.915 | +12.9% |

### FP16

| Batch | Vulkan ms | CUDA ms | Time above CUDA |
| ---: | ---: | ---: | ---: |
| 1 | 4.132 | 3.958 | +4.4% |
| 8 | 5.094 | 4.365 | +16.7% |
| 16 | 5.213 | 4.478 | +16.4% |
| 24 | 5.334 | 4.624 | +15.3% |
| 32 | 5.895 | 4.740 | +24.4% |
| 33 | 6.233 | 4.805 | +29.7% |
| 47 | 6.424 | 4.999 | +28.5% |
| 64 | 6.288 | 5.244 | +19.9% |
| 128 | 7.870 | 6.326 | +24.4% |

The Vulkan FP16 B128 process medians were 7.820, 23.175 and 7.870 ms. All three were retained. FP16 B32 ranged from 5.448 to 6.018 ms in this sweep, compared with 5.438 to 5.455 ms against Wave 35. Cross-sweep differences are large enough to obscure small gains.

### FP16 prefill

The original benchmark uses eight 128-token chunks, one warmup and three timed passes. Across three alternating process pairs, median latency for 1,024 tokens was 70.294 ms on Vulkan and 79.106 ms on CUDA. Vulkan latency was 11.1% lower.

## Layer profile of the combined build

Each row gives µs per layer. Vulkan used a temporary graph with bottom-of-pipe timestamps after the previous TimeMix, rank-in reduction, rank-out, fused WKV, ChannelMix and next TimeMix. The instrumented batches ran in order 48 (discarded), 16, 32, 64, 128. CUDA intervals use the same boundaries in the [earlier CUDA graph captures](DECODE_PROFILE_20261227.md). Vulkan takes the median of 20 four-layer means and CUDA the median of the final ten. Both sample zero-based layers 3, 11, 19 and 27. The measurements include synchronization and scheduling effects. They cannot be summed to reconstruct a whole step.

| Model | Backend | B | RKV + rank-in | Rank-out | WKV | Attention output + CMix | FFN + next TMix |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| W8A16 | Vulkan | 16 | 20.29 | 5.74 | 7.99 | 11.88 | 46.50 |
| W8A16 | CUDA | 16 | 26.37 | 3.84 | 6.42 | 9.10 | 44.72 |
| W8A16 | Vulkan | 32 | 21.20 | 5.62 | 12.48 | 11.93 | 49.12 |
| W8A16 | CUDA | 32 | 31.09 | 4.10 | 10.25 | 10.82 | 51.62 |
| W8A16 | Vulkan | 64 | 29.10 | 8.14 | 17.90 | 16.11 | 60.67 |
| W8A16 | CUDA | 64 | 41.96 | 4.72 | 17.66 | 14.50 | 58.83 |
| W8A16 | Vulkan | 128 | 43.16 | 9.77 | 32.60 | 21.40 | 82.12 |
| W8A16 | CUDA | 128 | 53.99 | 6.96 | 31.00 | 19.43 | 69.34 |
| FP16 | Vulkan | 16 | 38.45 | 5.99 | 7.64 | 20.43 | 79.22 |
| FP16 | CUDA | 16 | 34.86 | 4.07 | 6.34 | 11.96 | 75.67 |
| FP16 | Vulkan | 32 | 40.64 | 6.09 | 12.15 | 21.18 | 82.00 |
| FP16 | CUDA | 32 | 35.71 | 4.17 | 10.25 | 12.50 | 77.41 |
| FP16 | Vulkan | 64 | 45.04 | 7.77 | 17.69 | 25.20 | 94.51 |
| FP16 | CUDA | 64 | 38.05 | 5.08 | 17.69 | 14.36 | 80.95 |
| FP16 | Vulkan | 128 | 59.55 | 9.17 | 32.88 | 30.69 | 120.02 |
| FP16 | CUDA | 128 | 48.88 | 7.46 | 30.82 | 19.89 | 86.10 |

At FP16 B16 and B32, the attention output through ChannelMix showed the largest gap among these stages. B128 still has the largest gap in FFN through the next TimeMix. For W8A16 B32, RKV plus rank-in was faster in the sampled layers. This makes the full graph, output head and host submission particularly important to check before attributing the step gap to a specific kernel.

### Attention output and ChannelMix

A separate graph added one timestamp between the output projection and fused residual, normalization and ChannelMix. Vulkan consumes the four FP32 planes in the latter kernel. CUDA's W8A16 projection interval includes initialization and scaling, and its FP16 B128 projection includes a reduction. The extra timestamp perturbs execution, so use the preceding table for the combined stage. Times are µs per sampled layer.

| Model | B | Vulkan projection | CUDA projection | Vulkan ChannelMix | CUDA ChannelMix |
| --- | ---: | ---: | ---: | ---: | ---: |
| W8A16 | 16 | 8.57 | 7.18 | 4.84 | 1.92 |
| W8A16 | 32 | 8.78 | 8.80 | 4.90 | 2.01 |
| W8A16 | 64 | 12.08 | 12.20 | 5.09 | 2.30 |
| W8A16 | 128 | 14.92 | 15.46 | 6.36 | 3.86 |
| FP16 | 16 | 12.64 | 10.04 | 5.26 | 1.93 |
| FP16 | 32 | 13.34 | 10.53 | 5.19 | 1.96 |
| FP16 | 64 | 13.41 | 12.16 | 5.06 | 2.21 |
| FP16 | 128 | 18.73 | 15.72 | 5.44 | 4.16 |

### Output head

A third instrumented graph sampled from the final layer norm through position advance, vocabulary projection and any separate conversion to FP32. Five warmups preceded 20 timed replays. B48 ran first and was excluded. CUDA uses the same final ten graph captures as above. All times are µs per **step**. The FP16 Vulkan projection writes FP32 logits directly.

| Model | B | Vulkan advance | CUDA advance | Vulkan head | CUDA head | Vulkan conversion | CUDA conversion |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| W8A16 | 16 | 2.14 | 0.66 | 107.52 | 109.05 | 3.23 | 2.53 |
| W8A16 | 32 | 2.11 | 0.64 | 107.42 | 112.33 | 4.19 | 4.45 |
| W8A16 | 64 | 2.24 | 0.67 | 122.58 | 122.93 | 6.30 | 8.54 |
| W8A16 | 128 | 2.21 | 0.70 | 243.34 | 177.92 | 11.78 | 17.25 |
| FP16 | 16 | 2.30 | 0.85 | 214.00 | 213.50 | — | 2.70 |
| FP16 | 32 | 2.14 | 0.86 | 219.36 | 220.08 | — | 4.53 |
| FP16 | 64 | 2.34 | 0.90 | 228.30 | 226.16 | — | 8.38 |
| FP16 | 128 | 2.34 | 0.93 | 256.34 | 225.18 | — | 16.03 |

At B16 and B32 the output head took similar time on both backends. At W8A16 B128, the extra 65 µs in the vocabulary projection explains only a fraction of the 763 µs step gap. For smaller batches, a useful target shared by the two weight types is the fused ChannelMix kernel. Its four-plane pairwise addition, FP16 rounding, subgroup sums, shift state and indexed fallback all need independent checks.

### Rejected attention projection change

A final trial switched only FP16 square transposed output projections with four deferred planes and at most 32 rows from 32×128 to 32×64 CM2 tiles. The switch followed K partitioning, preserving 64-element K tiles, four FP32 planes and the existing reduction order. It doubled the 2.9B projection grid from 80 to 160 workgroups. All 2,223 standard rows and 192 standard greedy tokens matched the control exactly.

Both builds ran the extra-timestamp profile at B48 (discarded), 16, 32, 24 and 8. The projection and fused ChannelMix times are µs per sampled layer. The last two columns give uninstrumented step medians in ms, measured in the listed batch order.

| B | 128 columns projection | 64 columns projection | 128 columns ChannelMix | 64 columns ChannelMix | 128 columns step | 64 columns step |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | 12.66 | 12.52 | 5.24 | 5.33 | 5.027 | 5.160 |
| 32 | 13.29 | 12.64 | 5.16 | 5.30 | 5.511 | 5.561 |
| 24 | 12.92 | 20.41 | 5.21 | 5.25 | 5.318 | 5.523 |
| 8 | 11.99 | 19.72 | 4.81 | 4.79 | 5.129 | 5.174 |
| 17 | — | — | — | — | 5.157 | 5.323 |
| 31 | — | — | — | — | 5.363 | 5.580 |

Every batch regressed in all three pairs. The original dispatch was restored and the build and three test tiers were repeated.

## Verification

- All 144 SPIR-V modules passed validation. Default, `RWKV_VULKAN_DISABLE_COOP2=1` and `RWKV_VULKAN_DISABLE_COOP=1` each passed 21 runnable CTests. Each skipped `rwkv_miss_model_test`, `rwkv_mtp_test` and `rwkv_mtp_k6_test`. The existing libtrantor link warning about libcrypto.so.3 and libcrypto.so.4 remains.
- Each tier passed 2,136 W8A16 projections, 108 paired GEMVs, four residual checks, 29 FP16 KN checks, 12 NK and three-way comparisons, 32 rank-in checks, 56 rank-out checks, 40 WKV and 56 TimeMix state and output comparisons. Both weight types passed all 13 prefill replay comparisons of logits and state per tier.
- The [projection test](../test/fp16_projection_test.cpp) adds a dynamic rank of 128 at eight batch sizes. The [WKV test](../test/wkv_decode_test.cpp) checks the leading independent rows of B65 against B1, 4, 8, 12, 16, 17, 32, 47, 63 and 64, with and without indexed state, at aligned and offset addresses.
- The default tier matched the control byte for byte on 2,223 standard and 4,088 additional rows of 65,536 logits per model. Both fallback tiers also matched their respective controls on all 4,088 additional rows for both models. Batch sizes follow [Wave 30](WAVE30.md#verification). All 192 standard greedy tokens per model matched both the control and CUDA.
- Against CUDA on the 2,223 standard rows, FP16 maximum and mean absolute errors were 0.10177 and 0.004261. All three different first maxima were CUDA ties. W8A16 maximum and mean errors were 0.08008 and 0.004164. Of eight different first maxima, one tied on Vulkan, five tied on CUDA and two had no exact tie. The largest gap on disagreements was 0.0078125 on each backend.

### Extra greedy sequences

A single `std::mt19937(1380668983u)` generated row-major 32-token prompts at B16, 17, 24, 31, 32 and 33 in that order, taking each output modulo 65,536. For each sequence the first prediction came from prefill, followed by 31 greedy decode steps. Both models reproduced all 4,896 full logit rows and token IDs of the previous Vulkan implementation byte for byte.

| Model | Identical sequences vs CUDA | Matching tokens vs CUDA | CUDA ties at first divergence |
| --- | ---: | ---: | ---: |
| FP16 | 146/153 | 4,743/4,896 | 5 of 7 |
| W8A16 | 151/153 | 4,853/4,896 | 0 of 2 |

The two untied FP16 divergences occurred at B31 step 1 and B33 step 32, with CUDA gaps of 0.00390625 and 0.0078125. Both W8A16 divergences occurred at step 3, with CUDA gaps of 0.001953125 at B16 and 0.00390625 at B32. Subsequent tokens in divergent sequences use different histories.

During the rejected narrow-tile experiment, `rwkv_quantize_peft_merge_test` failed in the temporary directory. Its retry reported a file creation failure. Moving test scratch space to a fresh `/var/tmp` directory allowed eight consecutive runs of that test and all three complete suites to pass. A partial logit dump from a later temporary storage quota error was discarded and regenerated before comparison.

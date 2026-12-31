# Wave E on RTX PRO 6000 Blackwell

**Sampling overhead** fell from 7.24–9.47% to 1.87–2.25% of synchronous 7.2B FP16 step time for k = 500. CUDA measured 1.94–2.28% on the same inputs. The largest decode gains occur at small dense FP16 batches and in selected W8A16 projections. CUDA parity remains open, especially for 2.9B FP16 and large non-aligned batches.

## Sampling

The [standalone benchmark](../test/sampling_bench.cpp) uses 65,536 FP16-rounded normal logits (σ = 2), seed 1380668983, eight warmups and the median of nine blocks of 32 calls, synchronizing once per block. Times cover the entire batch. All cases use presence 1, frequency 0.1 and decay 0.99. Greedy uses T = 0 and k = 1. The other cases use T = 1 and p = 0.5. k = 0 means the full vocabulary.

| B | k | Before µs | After µs | CUDA µs | Speedup |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | greedy | 158.38 | 15.39 | 40.15 | 10.29× |
| 1 | 500 | 745.04 | 123.96 | 207.82 | 6.01× |
| 1 | 0 | 1673.22 | 152.70 | 708.33 | 10.96× |
| 8 | greedy | 159.66 | 15.76 | 43.07 | 10.13× |
| 8 | 500 | 835.23 | 126.98 | 218.87 | 6.58× |
| 8 | 0 | 1659.78 | 155.81 | 726.38 | 10.65× |
| 32 | greedy | 158.51 | 15.90 | 43.13 | 9.97× |
| 32 | 500 | 858.75 | 128.85 | 218.83 | 6.66× |
| 32 | 0 | 1689.84 | 156.51 | 729.23 | 10.80× |
| 128 | greedy | 162.00 | 17.31 | 43.40 | 9.36× |
| 128 | 500 | 891.06 | 136.38 | 220.91 | 6.53× |
| 128 | 0 | 1716.63 | 165.61 | 731.36 | 10.37× |

**Observed sampling share on 7.2B dense FP16.** A separate run timed synchronous forward and then synchronous sampling on the resulting logits, using k = 500. Each column is the median of sample time divided by total time per step, over 60 steps after ten warmups. Fixed input IDs keep the decode workload independent of the draw. This excludes token readback, HTTP and scheduling. The standalone loop amortizes synchronization over 32 samples, which explains part of the latency difference.

| B | Before | After | CUDA | After sample µs |
| --- | ---: | ---: | ---: | ---: |
| 1 | 9.08% | 2.18% | 2.02% | 203.33 |
| 8 | 9.47% | 2.25% | 2.25% | 220.58 |
| 32 | 9.10% | 2.23% | 2.28% | 242.65 |
| 128 | 7.24% | 1.87% | 1.94% | 265.11 |

The 512-thread sampling path needs subgroup arithmetic, 32 or 64 lanes, shader FP16 and 40 KiB of shared memory. Aligned rows use four-wide loads. Smaller devices use 128 threads, with software half conversion only when needed. Seven radix bytes cover the sortable FP32 value and token ID. Striped integer histograms accumulate exact mantissas within a byte bucket before conversion to FP32. A 1,024-entry list holds a complete matching prefix or is discarded on overflow. Greedy skips scratch writes. PCG setup and draw counts are unchanged. CUDA uses Philox. Different floating-point reduction orders can move decisions near a CDF boundary.

## Decode

[All 153 model, mode and batch combinations](WAVE_E.csv) give tok/s for the original Vulkan build, Wave E and CUDA. Positive percentages indicate higher throughput. The candidate exceeded baseline in 89 of 153 cases and reached or exceeded CUDA in 21. The largest median regression was 7.2B W8A16 no-fc B224 (−6.70%), with readings from 8,213.63 to 10,486.6 tok/s. SB6 W4 shows no consistent throughput gain.

| Model and CMix | B | Before | After | CUDA | Change % | vs CUDA % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 7.2B FP16 off | 7 | 675.634 | 735.414 | 748.536 | 8.85 | -1.75 |
| 7.2B FP16 off | 32 | 3057.43 | 3015.47 | 3123.37 | -1.37 | -3.45 |
| 7.2B FP16 off | 128 | 9252.69 | 9129.98 | 9567.2 | -1.33 | -4.57 |
| 7.2B FP16 off | 224 | 10678.8 | 11024.2 | 13338.1 | 3.23 | -17.35 |
| 7.2B FP16 off | 256 | 12586.5 | 12340.2 | 13903.4 | -1.96 | -11.24 |
| 7.2B FP16 no-fc | 8 | 958.614 | 958.646 | 1044.51 | 0.00 | -8.22 |
| 7.2B FP16 no-fc | 12 | 1302.21 | 1392.28 | 1486.12 | 6.92 | -6.31 |
| 7.2B FP16 no-fc | 224 | 10694.2 | 10959.4 | 13318.6 | 2.48 | -17.71 |
| 2.9B FP16 off | 7 | 1279.91 | 1563.33 | 1625.57 | 22.14 | -3.83 |
| 2.9B FP16 off | 64 | 10582.1 | 10818.5 | 12185.0 | 2.23 | -11.21 |
| 2.9B FP16 off | 128 | 16983.3 | 17334.1 | 19952.1 | 2.07 | -13.12 |
| 2.9B FP16 off | 160 | 16598.5 | 17978.6 | 21913.2 | 8.31 | -17.96 |
| 2.9B FP16 off | 224 | 20019.2 | 21254.6 | 27697.2 | 6.17 | -23.26 |
| 2.9B FP16 off | 256 | 23520.0 | 23240.8 | 28822.1 | -1.19 | -19.36 |
| 7.2B W8A16 off | 64 | 7863.11 | 8006.61 | 8763.6 | 1.82 | -8.64 |
| 7.2B W8A16 off | 65 | 6444.95 | 6587.16 | 6633.9 | 2.21 | -0.70 |
| 7.2B W8A16 off | 128 | 9540.39 | 9582.69 | 10818.3 | 0.44 | -11.42 |
| 7.2B W8A16 off | 129 | 7851.74 | 7932.27 | 8681.09 | 1.03 | -8.63 |
| 7.2B W8A16 off | 193 | 9165.15 | 9582.32 | 10020.5 | 4.55 | -4.37 |
| 7.2B W8A16 off | 256 | 11011.9 | 11380.0 | 11601.8 | 3.34 | -1.91 |
| 7.2B W8A16 no-fc | 64 | 7602.11 | 8076.14 | 8756.95 | 6.24 | -7.77 |
| 7.2B W8A16 no-fc | 128 | 9795.47 | 9885.99 | 10792.7 | 0.92 | -8.40 |
| 7.2B W8A16 no-fc | 224 | 10150.3 | 9470.67 | 10874.1 | -6.70 | -12.91 |
| 7.2B W8A16 no-fc | 256 | 11063.5 | 11473.3 | 11596.3 | 3.70 | -1.06 |
| 2.9B W8A16 off | 7 | 2303.47 | 2409.04 | 2442.79 | 4.58 | -1.38 |
| 2.9B W8A16 off | 64 | 13524.8 | 14914.8 | 14043.1 | 10.28 | 6.21 |
| 2.9B W8A16 off | 224 | 21049.4 | 20688.6 | 22576.6 | -1.71 | -8.36 |
| 2.9B W8A16 no-fc | 7 | 2504.95 | 2630.0 | 2679.26 | 4.99 | -1.84 |
| 2.9B W8A16 no-fc | 8 | 2992.48 | 2872.15 | 2758.69 | -4.02 | 4.11 |
| 2.9B W8A16 no-fc | 64 | 14124.6 | 14672.6 | 14294.5 | 3.88 | 2.65 |
| 2.9B W8A16 no-fc | 256 | 23270.3 | 23278.9 | 24194.7 | 0.04 | -3.79 |
| 7.2B SB6 W4 off | 16 | 2258.09 | 2261.66 | 2024.59 | 0.16 | 11.71 |
| 7.2B SB6 W4 off | 64 | 7746.29 | 7717.19 | 5004.88 | -0.38 | 54.19 |
| 7.2B SB6 W4 off | 128 | 9403.99 | 9370.17 | 6818.6 | -0.36 | 37.42 |
| 7.2B SB6 W4 off | 256 | 10020.0 | 9999.28 | 7144.08 | -0.21 | 39.97 |

A three-run 2.9B dense W8A16 control gave B7 medians of 2,292.29 → 2,419.54 tok/s. The intermediate 64-column low-rank kernel regressed large batches. A second A/B comparison with four measurements per tile restored 32-column tiles above B128, improving B192 from 21,163.05 to 22,054.45 tok/s and B256 from 22,591.95 to 23,098.55. A broader 64×64 W8A16 schedule lost the five-run 7.2B dense B64 comparison, 7,536.97 versus 7,644.75 tok/s, so the narrower dispatch rule remains.

## FP16 low-rank input timings

Mean milliseconds for all 32 layers, including rank-in reduction and preactivation. As in [Wave B](WAVE_B.md), Vulkan sums pipeline timestamps over six decode steps after a one-token prompt and three warmups. CUDA uses events over ten timed steps with the standard prompt. Profiling changes synchronization and prevents graph replay. These phase timings cannot be added to predict throughput.

| Model | B | Before ms | After ms | CUDA ms | After / CUDA |
| --- | ---: | ---: | ---: | ---: | ---: |
| 7.2B | 16 | 0.615 | 0.462 | 0.314 | 1.47× |
| 7.2B | 32 | 0.645 | 0.470 | 0.315 | 1.49× |
| 7.2B | 64 | 0.665 | 0.545 | 0.383 | 1.42× |
| 7.2B | 128 | 0.840 | 0.848 | 0.789 | 1.07× |
| 7.2B | 160 | 0.860 | 0.890 | 0.713 | 1.25× |
| 7.2B | 192 | 0.873 | 0.972 | 0.781 | 1.24× |
| 7.2B | 224 | 1.098 | 0.945 | 0.765 | 1.23× |
| 7.2B | 256 | 1.105 | 1.037 | 0.760 | 1.36× |
| 2.9B | 16 | 0.573 | 0.389 | 0.243 | 1.60× |
| 2.9B | 32 | 0.578 | 0.416 | 0.251 | 1.66× |
| 2.9B | 64 | 0.601 | 0.441 | 0.304 | 1.45× |
| 2.9B | 128 | 0.788 | 0.588 | 0.548 | 1.07× |
| 2.9B | 160 | 0.722 | 0.722 | 0.486 | 1.49× |
| 2.9B | 192 | 0.715 | 0.734 | 0.495 | 1.48× |
| 2.9B | 224 | 0.802 | 0.742 | 0.491 | 1.51× |
| 2.9B | 256 | 0.757 | 0.743 | 0.502 | 1.48× |

[Projection timings and selected pipelines](WAVE_E_phases.csv) include FFN key, value and attention output. Two small 2.9B batches used one pipeline name for both key and attention in the control, so those entries are omitted. Standalone FP16 reductions are excluded from these three phases.

At B16 the rank-in gap fell from 1.96× to 1.47× on 7.2B and from 2.35× to 1.60× on 2.9B. The separate reduction still costs about 0.16 ms at B16. Gains are uneven at larger batches. At 7.2B B224, key fell from 5.002 to 4.445 ms, value from 5.018 to 4.697 ms and attention from 1.928 to 1.345 ms. At 2.9B B224, value fell from 2.899 to 2.074 ms. The 7.2B B128 value timer remained high at 3.914 ms versus CUDA's 3.149 ms.

* CUDA also runs a separate low-rank reduction with preactivation for small batches. Its 16-column groups and SM-based partition count supply more workgroups. A single pass underfilled the GPU here. At C = 2560, B32, the best single-pass candidate measured 11.78 µs per projection against 4.72 µs for the staged 32×32 kernel with eight partitions before reduction. The staged KHR route serves aligned small batches on both models. It checks workspace capacity and retains the existing FP32 reduction. The original fixed K = 4096 stride remains available for the wide CM2 kernel alongside a dynamic variant. A 64×32 tile covers tall, wide batches.
* Two row groups of 128×192 replace the 224×96 key schedule on eligible wide models. The KN path uses a shifted final column tile and clips the preceding store. Small dense B5–7 can use CM2. The sparse B8/B12 offsets kernel stays unchanged. The narrower 2.9B value projection already used generic Split-K. Accounting for the physical grid allows four partitions at B129–255. TimeMix can consume six partial planes directly.
* The KHR sweep tested 64×128 and 128×128 tiles with three or four steps of register prefetch and padded shared storage. The CM2 sweep tested alternative workgroup orders and K tiles of 64 and 128. In isolated 4096 → 16384 key tests the best stock KHR time fell from 138.3 to 98.6 µs at B64 and from 138.7 to 95.2 µs at B128. CM2 still won those shapes. The new KHR route targets aligned NVIDIA Tier 2 inputs.
* W8A16 switches 2.9B to cooperative multiplication at B7, adds a six-step 64×64 kernel and adjusts partitions by grid size. Both the shared policy and CUDA's local tune file extend 18 of 32 layers to 64 rows despite a global limit of 32. Three B64 no-fc trials gave median 7,601.89 tok/s with that extension and 7,886.37 when capped at 32. Wave E prefers dense KN above 48 rows on wide NVIDIA W8A16 decode, respecting explicit overrides.

## Accuracy and compatibility

All tests used the same discrete GPU with NVIDIA's ICD, device 0 and integrated selection disabled. Configurations were default, `RWKV_VULKAN_DISABLE_COOP2=1`, `RWKV_VULKAN_DISABLE_COOP=1` and `RWKV_VULKAN_DISABLE_VK14=1` separately. The last config caps the API on the same driver. Native 64-lane hardware and other vendors remain untested.

CTest passed 24 tests per configuration, including sampling, SB6 and varlen. The remaining MiSS model test needs fixture arguments and passed separately in each configuration. All eight standalone tests passed in each configuration (FP16, W8A16, SB6, TimeMix, ChannelMix, WKV, memory policy and allocator). All 16 FP16/W8A16 replay runs had 21 bitwise logit and state matches, 36 matching decode outputs and three matching final states. `spirv-val` passed all 255 modules against their compiler targets (183 Vulkan 1.2, 71 Vulkan 1.3 and one Vulkan 1.4).

The new CPU reference test checks 264 draws or greedy steps, including ties, both vocabularies (1,031 and 65,536), k = 0, 1, 500, 1,024 and 1,025, p = 0.5 and 1, T = 0, decaying histories and exact RNG state. Score tests cover remapped rows, disabled and invalid targets. Temporary builds also exercised both 128-thread sampling variants.

Each entry below gives **greedy agreements out of 1,010 / largest absolute logit error / largest relative L2 error** against Release CUDA for dense inference. Each comparison used four teacher-forced steps at B1, 4, 8, 12, 16, 24, 32, 40, 48 and 64 and four prefill shapes through 1,024 tokens. The comparator reports differences without enforcing a tolerance. These results do not establish exact CUDA agreement.

| Model | Base | CM2 | KHR | Portable | 1.2 cap |
| --- | ---: | ---: | ---: | ---: | ---: |
| 7.2B FP16 | 1004 / 0.18767 / 0.001525 | 1004 / 0.18767 / 0.001525 | 1005 / 0.19506 / 0.001525 | 1006 / 0.19560 / 0.001891 | 1005 / 0.19506 / 0.001525 |
| 2.9B FP16 | 1006 / 0.06947 / 0.001942 | 1006 / 0.08685 / 0.001969 | 1004 / 0.06688 / 0.001897 | 1003 / 0.07658 / 0.003813 | 1004 / 0.06688 / 0.001897 |
| 7.2B W8A16 | 1006 / 0.18750 / 0.001543 | 1005 / 0.18750 / 0.001394 | 1006 / 0.18750 / 0.001394 | 1008 / 0.18750 / 0.001351 | 1006 / 0.18750 / 0.001394 |
| 2.9B W8A16 | 1006 / 0.14062 / 0.001435 | 1006 / 0.17969 / 0.001435 | 1008 / 0.16406 / 0.001435 | 1007 / 0.15625 / 0.001771 | 1008 / 0.16406 / 0.001435 |

A second check compared one dense decode after a one-token prompt at B7, 65, 96, 128, 129, 160, 192, 193, 224 and 256.

| Dense CM2 | Matches | Rows | Max abs | Max rel L2 |
| --- | ---: | ---: | ---: | ---: |
| 7.2B FP16 | 1446 | 1450 | 0.315243 | 0.00103068 |
| 2.9B FP16 | 1442 | 1450 | 0.197704 | 0.00200092 |
| 7.2B W8A16 | 1448 | 1450 | 0.34375 | 0.00121456 |
| 2.9B W8A16 | 1443 | 1450 | 0.255859 | 0.00108875 |

**Device loss during development.** A temporary stock KHR timing harness used N instead of K for the transposed weight stride, triggering Xid 13. I corrected the stride, checked buffer bounds and reran all 112 controls. Two later FP16 no-fc candidate sweeps also reported Xid 13 after B128 and B7. Narrowing the new 128×192 attention schedule only at B129 did not prevent the second fault. I removed the extension to B129–160 and B256. This also drops the experimental 1.35 ms B256 attention result. The faulting instruction was not identified. Failed runs are excluded. The retained build completed two consecutive 21-batch no-fc sweeps, 12 additional B128/B129/B160 checks and 60 batches cycling through B8, B16 and B32. The kernel log showed no further Xids from the start of these runs through final validation and timing.

## Reproduction

* Baseline `37a2a30`, local Release builds, GCC 15. The existing root CUDA build was Debug. The comparison uses a fresh SM 120 Release build with `-O3 -DNDEBUG` and `RWKV7_STATE_TUNING=OFF`. All jobs ran serially after checking GPU idle with `nvidia-smi`.
* `rwkv_model_bench` used 32-token prompts, three warmups, the median of ten synchronous steps and seed 1380668983. The before and CUDA columns each use one sweep. After shows the median of three sweeps, one in a fresh process and two consecutive sweeps in a second process per model and mode. The CSV retains each individual reading. Some readings were unstable, including 7.2B W8A16 B12. Small differences may reflect run variance. Decode excludes sampling, model load and prefill.
* 7.2B uses `rwkv7-g1n-7.2b-20261212-ctx65536` in FP16, W8A16 and SB6 W4. The 2.9B checkpoints differ by format, with `rwkv7-g1m-2.9b-dsh-zh-v3-merged.pth` for FP16 and `rwkv7-g1n-2.9b-native-audio-v2.1.1-w8a16.rwkvq` for W8A16. Every comparison within a row uses the same checkpoint. Later 7.2B runs used a local copy verified against the [recorded SHA-256](WAVE44.md).
* Build the optional `rwkv_vulkan_sampling_bench` target with Vulkan tests enabled. With no arguments it measures synthetic logits. Pass the FP16 checkpoint path to time synchronous sampling after decode. For CUDA, compile the same file against `src/utils/sampling.h` and the CUDA backend core.

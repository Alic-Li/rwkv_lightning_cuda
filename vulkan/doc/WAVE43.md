# Wave 43 · W8A16 decode at 65–128 rows

2026-12-27 · NVIDIA RTX PRO 6000 Blackwell Workstation Edition · PCI `0000:01:00.0`

The control is [Wave 42](WAVE42.md) at `945e059`. The two changes affect aligned NK projections on the KHR cooperative matrix path. They preserve the logical tile plan, Split-K boundaries, FP32 accumulation order, scaling, rounding and residual reductions. They also apply to eligible projections during prefill. No FP16 weight or recurrent kernels changed.

## Where the B65 step came from

The initial dispatch trace showed a large increase in projection time between B64 and B65. At B64 the FFN key and value took 25.73 and 28.31 µs per layer. At B65 these rose to 37.84 and 39.65 µs. The two increases together correspond to 0.75 ms across 32 layers in this serialized trace. RKV added another 0.27 ms. The head increased from 124.89 to 229.90 µs per step. These intervals include extra synchronization, and the logical split plan changes at the same boundary. They cannot simply be added to predict replay time.

The previous 65–128 row grid launched two 64×64 workgroups per output column tile and K partition. At B65 they staged the same weight block twice to compute 128 rows of matrix products, 63 of which were discarded. At B80 the FFN key and value still took 38.01 and 39.75 µs per layer. The cost was nearly independent of how many rows in the second tile reached the output.

## Selected changes

- For 65–96 rows, one 256-thread workgroup covers 96×64 results. Each subgroup reuses its weight fragment for three 16×16 accumulators. The first 64 rows are always present. The third band clamps its reads and skips invalid output rows. This saves a second weight load and dequantization for each workgroup pair, and reduces the number of computed rows from 128 to 96.
- The [shader](../quant/shaders/w8a16_gemm_coop_narrow.comp) uses 1,604 shared vectors of 16 bytes each. Two K stages use 800 vectors each, separated by four padding vectors. Storing each FP32 accumulator row in four vectors instead of five lets 24 output fragments fit into the same space after the last K barrier. They require 1,536 vectors.
- The [host](../quant/rwkv_quantized.cpp) checks for 25,664 bytes of shared memory in addition to the previous subgroup, workgroup, grid, alignment and dimension checks. Devices with enough memory for the original pair of 64-row tiles can still use those tiles when the 96-row tile does not fit. Each of the linear, squared ReLU and three-way RKV pipelines has its own cache entry.
- At exactly 128 rows the grid still has two 64-row workgroups along M. Consecutive logical group indices now select both halves of the same 64 output columns before moving to the next column tile. The mapping is bijective for odd and even column tile counts and leaves the Z dimension untouched. It places matching weight reads near one another in the grid. The hardware controls execution order.
- The [build](../modeling_rwkv7/CMakeLists.txt) adds two SPIR-V modules totaling 22,964 bytes. Among the 17 existing narrow GEMM modules only the two full two-tile variants changed. The other 15 compiled byte for byte as in Wave 42, including the partial two-tile path at B97–127.

## Candidate screening

All timings below use the 2.9B W8A16 model with dense FFN. The first table gives single process medians from the screening runs. A dash indicates a size outside that trial. The paired sweeps later in this report test the retained changes.

| Trial | B65 ms | B80 ms | B96 ms | B112 ms | B128 ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| 96×64, four prefetch slots | 4.920 | 5.308 | 5.642 | — | — |
| 96×64 and 128×64, grouped weight loads, padded output | 5.053 | 5.459 | 5.768 | 6.906 | 7.230 |
| 96×64 and 128×64, reuse the same output space for each band | 4.921 | 5.306 | 5.619 | 6.514 | 6.851 |
| Conditional last fragment up to B96, interleaved groups above B96 | 7.376 | 7.788 | 8.070 | 6.489 | 6.509 |
| Five prefetch slots up to B96, interleaved groups above B96 | 5.002 | 5.392 | 5.787 | 6.496 | 6.485 |

The four-band 128×64 variants halved the number of workgroups but increased step latency. At B128 even the version that reused output space took 41.89 µs for RKV, 44.17 for FFN key and 43.86 for FFN value. The control took 36.48, 39.73 and 40.43. At B65–80 the conditional variant tried to skip the last 16 rows in the inner loop. RKV at B65 rose from 31.63 to 53.82 µs. The final 96×64 version keeps uniform matrix operations and four prefetch slots.

A separate three-pair comparison interleaved the two groups for every size from 97 to 128 in the following table. B112 and B113 regressed in all three pairs. Only the full 128-row variant retained the new mapping.

| B | Wave 42 ms | Interleaved ms | Latency reduction |
| ---: | ---: | ---: | ---: |
| 97 | 6.188 | 6.161 | +0.4% |
| 104 | 6.389 | 6.383 | +0.1% |
| 112 | 6.466 | 6.668 | −3.1% |
| 113 | 6.476 | 6.687 | −3.3% |
| 120 | 6.663 | 6.667 | −0.1% |
| 127 | 6.808 | 6.792 | +0.2% |
| 128 | 6.671 | 6.505 | +2.5% |

## Final dispatch profile

Mean GPU times in µs over ten steps following three warmups. The vocabulary head runs once per step. Other columns give per-layer times. The profiler disables graph replay and adds barriers. It identifies costs but does not measure production throughput.

| B | Version | RKV | Output | FFN key | FFN value | Head | WKV |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 64 | Wave 42 | 27.53 | 13.08 | 25.73 | 28.31 | 124.89 | 19.21 |
| 64 | Wave 43 | 27.55 | 13.07 | 25.74 | 28.48 | 125.16 | 19.19 |
| 65 | Wave 42 | 36.10 | 14.45 | 37.84 | 39.65 | 229.90 | 19.52 |
| 65 | Wave 43 | 31.67 | 14.61 | 33.75 | 32.96 | 178.75 | 19.57 |
| 72 | Wave 42 | 36.34 | 14.54 | 37.88 | 39.76 | 230.80 | 21.18 |
| 72 | Wave 43 | 31.84 | 14.99 | 34.20 | 33.60 | 182.89 | 21.08 |
| 80 | Wave 42 | 36.23 | 14.68 | 38.01 | 39.75 | 236.63 | 21.99 |
| 80 | Wave 43 | 32.24 | 15.19 | 35.54 | 33.85 | 189.13 | 22.07 |
| 81 | Wave 42 | 36.39 | 14.63 | 38.07 | 39.86 | 236.24 | 22.76 |
| 81 | Wave 43 | 32.84 | 15.19 | 35.65 | 34.03 | 189.17 | 22.65 |
| 88 | Wave 42 | 36.35 | 14.91 | 37.89 | 39.81 | 238.35 | 23.98 |
| 88 | Wave 43 | 33.77 | 15.19 | 35.64 | 35.22 | 193.97 | 24.00 |
| 96 | Wave 42 | 37.71 | 15.19 | 38.85 | 40.14 | 242.57 | 26.03 |
| 96 | Wave 43 | 34.46 | 15.24 | 36.23 | 35.67 | 200.04 | 25.70 |
| 97 | Wave 42 | 37.77 | 15.23 | 39.37 | 40.14 | 242.20 | 28.88 |
| 97 | Wave 43 | 37.25 | 15.26 | 38.77 | 39.88 | 242.81 | 25.97 |
| 112 | Wave 42 | 38.06 | 16.37 | 40.37 | 40.76 | 250.68 | 33.42 |
| 112 | Wave 43 | 37.99 | 15.66 | 40.05 | 41.00 | 251.04 | 29.70 |
| 113 | Wave 42 | 38.20 | 16.54 | 40.26 | 40.60 | 249.77 | 34.09 |
| 113 | Wave 43 | 37.92 | 15.71 | 40.07 | 40.75 | 250.95 | 29.57 |
| 127 | Wave 42 | 39.84 | 17.19 | 41.77 | 41.67 | 261.55 | 36.86 |
| 127 | Wave 43 | 39.12 | 16.85 | 41.73 | 41.79 | 262.16 | 32.65 |
| 128 | Wave 42 | 36.48 | 15.36 | 39.73 | 40.43 | 245.35 | 37.00 |
| 128 | Wave 43 | 37.07 | 15.22 | 38.61 | 39.73 | 216.79 | 33.36 |

At B65, the FFN projections and RKV saved 15.21 µs per layer in total. The attention output projection took 0.16 µs longer. At B128 the head saved 28.56 µs per step but RKV took 0.59 µs longer per layer. WKV times varied between sweeps even though the recurrent code was identical.

## FFN in a replayed graph

A separate driver placed bottom-of-pipe timestamps after ChannelMix and after each subsequent barrier through the next TimeMix at layers 3, 11, 19 and 27. Values in µs are medians of 20 four-layer means after five warmups. The timestamps change scheduling. Use the uninstrumented comparisons below for step latency.

| B | Wave 42 µs | Wave 43 µs | Saved µs |
| ---: | ---: | ---: | ---: |
| 64 | 64.49 | 64.58 | -0.09 |
| 65 | 81.45 | 70.61 | +10.84 |
| 72 | 82.19 | 71.85 | +10.34 |
| 80 | 83.08 | 73.88 | +9.20 |
| 81 | 84.29 | 74.05 | +10.24 |
| 88 | 85.04 | 75.27 | +9.77 |
| 96 | 86.16 | 76.85 | +9.31 |
| 97 | 85.96 | 83.97 | +1.99 |
| 112 | 87.38 | 85.86 | +1.52 |
| 127 | 89.98 | 87.87 | +2.11 |
| 128 | 88.01 | 83.24 | +4.77 |

At B64 the key and value use four and six K partitions respectively, each with a separate reduction. At B65 the key uses one partition with fused squared ReLU and the value uses four, with the reduction in the following TimeMix. The logical transition is the same on both builds. At B65 the new physical grids are 160×1×1 and 40×1×4, down from 160×2×1 and 40×2×4. The B64 to B65 interval increase fell from 16.96 to 6.03 µs. The B96 to B97 increase is now 7.12 µs.

## Timing method

All step comparisons use Release builds on the same GPU and a single fresh quantization of the RWKV7 2.9B model. The model benchmark uses seed 1380668983, dense FFN, graph replay, a 32-token prompt, ten warmups and 100 synchronous decode steps per size. Each step advances state using a fixed random token vector. Each cell is the median of three process medians. The order is A/B, B/A, A/B. The control and CUDA sweeps have independent Wave 43 measurements. Percentages use unrounded values.

## Final decode vs Wave 42

Positive percentages indicate lower latency for Wave 43.

| Batch | Wave 42 ms | Wave 43 ms | Latency reduction | Wave 43 wins |
| ---: | ---: | ---: | ---: | ---: |
| 16 | 3.038 | 3.043 | -0.1% | 0/3 |
| 32 | 3.471 | 3.475 | -0.1% | 0/3 |
| 48 | 4.139 | 4.125 | +0.3% | 2/3 |
| 64 | 4.699 | 4.704 | -0.1% | 1/3 |
| 65 | 5.631 | 5.006 | +11.1% | 3/3 |
| 66 | 5.532 | 4.997 | +9.7% | 3/3 |
| 70 | 5.626 | 5.100 | +9.4% | 3/3 |
| 72 | 5.673 | 5.176 | +8.8% | 3/3 |
| 75 | 5.698 | 5.203 | +8.7% | 3/3 |
| 79 | 5.799 | 5.308 | +8.5% | 3/3 |
| 80 | 5.832 | 5.387 | +7.6% | 3/3 |
| 81 | 5.833 | 5.387 | +7.6% | 3/3 |
| 88 | 5.971 | 5.602 | +6.2% | 3/3 |
| 95 | 6.085 | 5.719 | +6.0% | 3/3 |
| 96 | 6.100 | 5.735 | +6.0% | 3/3 |
| 97 | 6.152 | 6.314 | -2.6% | 0/3 |
| 104 | 6.307 | 6.340 | -0.5% | 1/3 |
| 112 | 6.474 | 6.477 | −0.04% | 2/3 |
| 120 | 6.687 | 6.640 | +0.7% | 2/3 |
| 127 | 6.826 | 6.781 | +0.7% | 3/3 |
| 128 | 6.666 | 6.624 | +0.6% | 3/3 |

## Final decode vs CUDA SM 120

A second sweep paired fresh Vulkan runs with the CUDA Release build. Positive percentages indicate a Vulkan lead.

| Batch | CUDA ms | Wave 43 ms | Latency reduction | Wave 43 wins |
| ---: | ---: | ---: | ---: | ---: |
| 16 | 3.038 | 3.048 | -0.3% | 0/3 |
| 32 | 3.577 | 3.475 | +2.9% | 3/3 |
| 48 | 4.088 | 4.129 | -1.0% | 0/3 |
| 64 | 4.558 | 4.689 | -2.9% | 0/3 |
| 65 | 4.771 | 5.000 | -4.8% | 0/3 |
| 66 | 4.788 | 5.006 | -4.5% | 0/3 |
| 70 | 4.859 | 5.094 | -4.8% | 0/3 |
| 72 | 4.901 | 5.161 | -5.3% | 0/3 |
| 75 | 4.955 | 5.229 | -5.5% | 0/3 |
| 79 | 5.029 | 5.351 | -6.4% | 0/3 |
| 80 | 5.052 | 5.354 | -6.0% | 0/3 |
| 81 | 5.075 | 5.395 | -6.3% | 0/3 |
| 88 | 5.189 | 5.573 | -7.4% | 0/3 |
| 95 | 5.316 | 5.699 | -7.2% | 0/3 |
| 96 | 5.337 | 5.728 | -7.3% | 0/3 |
| 97 | 5.372 | 6.364 | -18.5% | 0/3 |
| 104 | 5.505 | 6.341 | -15.2% | 0/3 |
| 112 | 5.662 | 6.500 | -14.8% | 0/3 |
| 120 | 5.846 | 6.699 | -14.6% | 0/3 |
| 127 | 5.981 | 6.811 | -13.9% | 0/3 |
| 128 | 6.004 | 6.703 | -11.6% | 0/3 |

## Repeat starting at B97

Wave 43 won all 33 pairs at the 11 sampled sizes from 65 through 96. The step from B64 to B65 fell from 0.932 to 0.302 ms. B97 was slower in all three pairs despite using the unchanged two-tile shader. The following three-pair repeat started with B97, then measured the other sizes in table order.

| B | Wave 42 ms | Wave 43 ms | Latency reduction |
| ---: | ---: | ---: | ---: |
| 97 | 6.235 | 6.236 | −0.02% |
| 128 | 6.628 | 6.592 | +0.5% |
| 127 | 6.861 | 6.855 | +0.1% |
| 112 | 6.533 | 6.515 | +0.3% |
| 96 | 6.103 | 5.706 | +6.5% |
| 80 | 5.807 | 5.297 | +8.8% |
| 65 | 5.576 | 4.950 | +11.2% |

The 2.6% increase at B97 did not recur with B97 first. B128 improved in all six final pairs, but by a smaller amount than in the initial interleaving trial. The gap to CUDA remains substantial at both sizes.

## Alternating batches

A second driver used independent states at B65, B96 and B128 and cycled through them in that order. It generated a fresh vector of random input tokens for each synchronous call. Each process performed 20 warmups and 1,000 measured steps per size. The order was Wave 42, Wave 43, CUDA, CUDA, Wave 43, Wave 42. Each percentile pools 2,000 individual calls at one size. Final logits from all four Vulkan processes matched byte for byte.

| B | Backend | P50 µs | P95 µs | P99 µs |
| ---: | --- | ---: | ---: | ---: |
| 65 | Wave 42 | 5,745.3 | 5,875.3 | 6,330.2 |
| 65 | Wave 43 | 5,025.6 | 5,097.4 | 5,347.9 |
| 65 | CUDA | 4,807.2 | 4,820.9 | 4,833.9 |
| 96 | Wave 42 | 6,237.7 | 6,368.5 | 6,508.1 |
| 96 | Wave 43 | 5,700.7 | 5,815.3 | 5,966.6 |
| 96 | CUDA | 5,298.3 | 5,315.7 | 5,326.3 |
| 128 | Wave 42 | 6,633.5 | 6,804.0 | 6,880.5 |
| 128 | Wave 43 | 6,461.0 | 6,541.9 | 6,644.3 |
| 128 | CUDA | 5,944.5 | 5,964.0 | 5,973.4 |

Compared with Wave 42, pooled medians fell by 12.5% at B65, 8.6% at B96 and 2.6% at B128. Wave 43 was still 4.5%, 7.6% and 8.7% slower than CUDA respectively. Pooled P99 also improved at each size. Individual runs varied, especially in the slowest 1% of calls.

| B | Wave 43 run 1 P50 µs | Run 2 P50 µs | Run 1 P99 µs | Run 2 P99 µs |
| ---: | ---: | ---: | ---: | ---: |
| 65 | 5,035.0 | 5,019.8 | 6,754.0 | 5,167.2 |
| 96 | 5,707.7 | 5,693.7 | 6,791.0 | 5,851.9 |
| 128 | 6,432.7 | 6,476.1 | 6,610.1 | 6,651.5 |

In the first run 13 B65 calls and 12 B96 calls exceeded their respective medians by more than 15%. In the second run no calls at either size crossed that threshold. The driver also measured thread CPU time. Across these two runs the median per batch ranged from 87 to 116 µs on Vulkan and from 4,796 to 5,944 µs on CUDA. The tests used each backend's existing synchronization policy. They do not establish the cause of the P99 variation.

## Verification

All six builds passed SPIR-V validation, a full Vulkan build and all 63 runnable CTests. Each of default, `RWKV_VULKAN_DISABLE_COOP2=1` and `RWKV_VULKAN_DISABLE_COOP=1` ran 21 tests and skipped `rwkv_miss_model_test`, `rwkv_mtp_test` and `rwkv_mtp_k6_test`. The final build validated 153 modules. The existing libtrantor linker warning about libcrypto.so.3 and libcrypto.so.4 remained. The CUDA `rwkv_lighting_cuda` target was up to date. All GPU jobs ran serially on the same NVIDIA device.

- The [projection test](../test/w8a16_projection_test.cpp) now revisits the 96-row pipeline in a process that alternates between full and partial 64-row tiles. Widths 64 and 192 exercise one and three column tiles at 128 rows. The tests use 1, 2, 3, 4 and 6 K splits when valid, including empty trailing partitions. They check output and workspace guards as well as squared ReLU, separate outputs and three-way RKV. Each tier passed 4,008 exact W8A16 projections, 108 paired GEMV checks and 17 four-plane residual comparisons.
- Each tier also passed 124 WKV state and output comparisons, 29 FP16 KN, 12 NK and three-way, 32 rank-in, 56 rank-out, 35 wide rank-out and seven in-place residual comparisons. Both weight formats on each tier passed 13 prefill and decode replay comparisons and 36 outputs plus three final states across synchronization modes.
- Each tier reproduced its own Wave 42 W8A16 boundary logits byte for byte on 4,088 rows of 65,536 entries. This suite uses 32 batch sizes from 5 to 127 with a 32-token prompt and three additional random decode steps. The tests use the same seed on both builds.
- A separate binary simulated 20,544 available bytes for just the new eligibility check on the same NVIDIA device. The original two-tile fallback passed all 4,008 projections, 17 residuals and 108 paired GEMVs. This exercises the host branch. It cannot validate a different GPU or driver.
- Standard model checks reproduced Wave 42 bit for bit on 2,223 full rows and 192 greedy tokens per weight format. CUDA agreed on all 192 greedy tokens for both. W8A16 maximum and mean absolute errors versus CUDA were 0.08008 and 0.004219. Four of six argmax differences involved CUDA ties and neither non-tied gap exceeded 0.0078125. FP16 errors were 0.10177 and 0.004293 with ties on CUDA for all four argmax differences.

### Greedy trajectories

The separate W8A16 test uses seed 1380668983 and 32 random prompt tokens per sequence. The 24 batch sizes are 16, 32, 48, 63, 64, 65, 66, 70, 72, 75, 79, 80, 81, 88, 95, 96, 97, 104, 111, 112, 113, 120, 127 and 128. Each sequence generated 32 tokens at B65, B80, B96 and B128, and five at other sizes.

All 19,973 full logit rows and all greedy tokens matched Wave 42 byte for byte. CUDA agreed on 19,609 tokens and 1,956 of 2,002 complete sequences. Of the 46 first differences, seven were at prefill and 26 involved tied logits. Once a sequence diverges its later inputs can differ. The error calculation below keeps only rows with identical input histories, including the first disagreement.

| B | Matching tokens | Matching sequences | Rows with identical histories | Maximum absolute error | Mean absolute error |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 65 | 2,016 / 2,080 | 62 / 65 | 2,001 | 0.12500 | 0.007734 |
| 80 | 2,550 / 2,560 | 79 / 80 | 2,532 | 0.18750 | 0.007874 |
| 96 | 2,962 / 3,072 | 90 / 96 | 2,937 | 0.15625 | 0.007652 |
| 97 | 484 / 485 | 96 / 97 | 485 | 0.18750 | 0.005863 |
| 128 | 4,003 / 4,096 | 125 / 128 | 4,006 | 0.18750 | 0.007618 |
| All 24 sizes | 19,609 / 19,973 | 1,956 / 2,002 | 19,573 | 0.21875 | 0.006971 |

Across the 19,573 comparable rows there were 46 argmax differences. The maximum score gap between the two selected tokens at any first difference was 0.015625 on either backend. The maximum absolute error over the entire vocabulary occurred at B127. This comparison measures the existing numerical differences between backends. The new shader reproduced the control for every tested row.

## Remaining work

Of the 21 sizes in the CUDA comparison, B32 won every pair by a median 2.9%. B16 finished 0.3% behind CUDA. Across B65–96 the median gap was 4.5–7.4% depending on size. At B97 it was 18.5%, and at B128 it was 11.6%. The FP16 performance gaps measured in [Wave 41](WAVE41.md) remain open.

At B97 the two FFN projections together accounted for 36.7% of the serialized trace, RKV for 17.4% and WKV for 12.1%. The 96-row tile removed duplicated work through B96, but its four-band extension was slower. A next experiment could keep two 64-row tiles and change how each physical tile is divided among subgroups. The [CUDA path](../../quant/gemmv/rwkv_w8a16.cu) has a four-warp 64×64 strategy for this range. The Vulkan [general 64×64 path](../quant/shaders/w8a16_gemm_coop_64x64.comp) also uses four subgroups with four accumulator fragments each. The aligned NK kernel here uses eight subgroups with two fragments each, stages adjacent K tiles together and prefetches four pairs. Testing the four-subgroup distribution with the aligned loader while preserving K order would separate workgroup size from weight layout. Evaluate B97–127 separately from the two full tiles at B128.

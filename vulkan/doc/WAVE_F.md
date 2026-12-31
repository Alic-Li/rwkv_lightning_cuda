# Wave F on RTX PRO 6000 Blackwell

**Historical results.** Five Wave F processes logged Xid 13 MMU faults. The latest one lost the device after B192 in 7.2B FP16 off, even after the experimental wide projection, rank-in and residual schedules had been removed. GPU testing stopped at that point. See [Wave G](WAVE_G_FINAL.md) for the reproduction, command buffer workaround and new measurements.

| Build | Changes and evidence |
| --- | --- |
| F1 | Initial integrated candidate. The extra 7.2B FP16 no-fc control lost the device. |
| F2 | Exact-column attention and a 128-thread value tile. Completed the full grid and test matrix, then lost the device on a separate repeated 7.2B FP16 off control. Withdrawn. |
| F3 | Removed the new 128-thread kernel and its split policy. The repeated control lost the device. |
| F4 | Also restored the wide rank-in and residual schedules. Completed 110 cases before the first wide FP16 sweep faulted. Its incomplete sweep is excluded. |
| F5 | Isolates W8 residual modules from the FP16 modules. Wave F ended after the clean Release build and offline shader validation. Wave G subsequently reproduced the fault on F5. |

**F5 offline checks.** The build compiled all targets and the standalone tests. All 258 embedded modules passed `spirv-val` against their compiler targets (185 Vulkan 1.2, 72 Vulkan 1.3 and one Vulkan 1.4). The Vulkan 1.4 compiler probe passed separately. All seven ordinary add-and-normalize shader binaries were found byte-for-byte in the saved Wave E executable. The two dedicated W8 modules matched F4's corresponding generic module bytes. This does not establish runtime correctness. The linker warned that the system's libtrantor references libcrypto.so.3 while libcrypto.so.4 was also present.

## F4 results before device loss

The [complete CSV](WAVE_F.csv) contains the Wave E and CUDA reruns, prior [Wave E](WAVE_E.csv) values, all three F2 observations, and the 110 completed F4 cases. Rates are tokens per second. Geometric means weight batches equally. Δ compares the indicated build with the Wave E rerun. No earlier measurement substitutes for a missing F5 result.

| Checkpoint | CMix | Cases | Wave E | F4 | CUDA | Δ | F4 / CUDA |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 7.2B FP16 | off | — | — | — | — | — | — |
| 7.2B FP16 | no-fc | — | — | — | — | — | — |
| 2.9B FP16 | off | 21 | 5,139.40 | 5,354.22 | 6,004.71 | +4.18% | 89.17% |
| 7.2B W8A16 | off | 21 | 3,554.90 | 3,177.89 | 3,736.20 | -10.61% | 85.06% |
| 7.2B W8A16 | no-fc | 21 | 3,739.46 | 3,731.69 | 3,998.31 | -0.21% | 93.33% |
| 2.9B W8A16 | off | 21 | 7,017.23 | 7,157.06 | 7,164.21 | +1.99% | 99.90% |
| 2.9B W8A16 | no-fc | 21 | 7,250.46 | 7,394.61 | 7,426.45 | +1.99% | 99.57% |
| 7.2B SB6 W4 | off | 5 | 3,393.00 | 3,407.97 | 2,648.48 | +0.44% | 128.68% |

At 2.9B FP16 B8, F4 reached 1,768.80 versus 1,599.51 before and 1,833.20 on CUDA. At 7.2B W8A16 B128, off measured 9,556.34 versus 9,588.03 and 10,760.40. No-fc measured 10,033.40 versus 9,819.30 and 10,764.20. The off mean includes a B12 outlier of 504.865 versus 2,054.44 on Wave E. The device losses and timing spikes preclude a reliable sustained speedup claim.

### F4 selected batches

| Checkpoint | CMix | B | Wave E | F4 | CUDA | Δ % | F4 / CUDA % |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2.9B FP16 | off | 8 | 1599.51 | 1768.8 | 1833.2 | 10.58 | 96.49 |
| 2.9B FP16 | off | 12 | 2377.15 | 2589.3 | 2719.13 | 8.92 | 95.23 |
| 2.9B FP16 | off | 32 | 5798.86 | 6232.77 | 6753.96 | 7.48 | 92.28 |
| 2.9B FP16 | off | 64 | 10788.7 | 11115.8 | 12198.3 | 3.03 | 91.13 |
| 2.9B FP16 | off | 128 | 17401.3 | 17304.2 | 19913.3 | -0.56 | 86.9 |
| 2.9B FP16 | off | 160 | 18039.9 | 18379.3 | 21945.4 | 1.88 | 83.75 |
| 2.9B FP16 | off | 192 | 20419.3 | 20653.6 | 25761.8 | 1.15 | 80.17 |
| 2.9B FP16 | off | 224 | 21182.0 | 21511.4 | 27699.8 | 1.56 | 77.66 |
| 2.9B FP16 | off | 256 | 23233.1 | 23162.8 | 28453.5 | -0.3 | 81.41 |
| 7.2B W8A16 | off | 64 | 7985.61 | 8089.59 | 8750.42 | 1.3 | 92.45 |
| 7.2B W8A16 | off | 128 | 9588.03 | 9556.34 | 10760.4 | -0.33 | 88.81 |
| 7.2B W8A16 | off | 256 | 11380.7 | 11428.8 | 11582.5 | 0.42 | 98.67 |
| 7.2B W8A16 | no-fc | 64 | 8100.67 | 8242.51 | 8740.24 | 1.75 | 94.31 |
| 7.2B W8A16 | no-fc | 128 | 9819.3 | 10033.4 | 10764.2 | 2.18 | 93.21 |
| 7.2B W8A16 | no-fc | 256 | 11460.6 | 11480.1 | 11556.7 | 0.17 | 99.34 |
| 2.9B W8A16 | off | 64 | 14924.1 | 14966.9 | 14032.1 | 0.29 | 106.66 |
| 2.9B W8A16 | off | 128 | 19867.1 | 21144.5 | 21615.7 | 6.43 | 97.82 |
| 2.9B W8A16 | off | 256 | 22954.5 | 23692.9 | 24103.0 | 3.22 | 98.3 |
| 2.9B W8A16 | no-fc | 64 | 14611.1 | 14701.4 | 14288.1 | 0.62 | 102.89 |
| 2.9B W8A16 | no-fc | 128 | 20113.3 | 21049.7 | 21538.1 | 4.66 | 97.73 |
| 2.9B W8A16 | no-fc | 256 | 22881.1 | 23547.3 | 24053.4 | 2.91 | 97.9 |
| 7.2B SB6 W4 | off | 1 | 267.886 | 269.522 | 266.043 | 0.61 | 101.31 |
| 7.2B SB6 W4 | off | 16 | 2262.72 | 2275.04 | 2023.34 | 0.54 | 112.44 |
| 7.2B SB6 W4 | off | 64 | 7851.24 | 7875.77 | 5003.51 | 0.31 | 157.4 |
| 7.2B SB6 W4 | off | 128 | 9393.94 | 9430.75 | 6796.18 | 0.39 | 138.77 |
| 7.2B SB6 W4 | off | 256 | 10058.9 | 10093.8 | 7119.05 | 0.35 | 141.79 |

## Withdrawn F2 throughput

This build had complete data before the repeated control failed. Its FP16 grid regressed 4.13% off and 3.55% no-fc at 7.2B. B224 off varied from 1,888.91 to 10,874.8 tok/s. The final column counts rates at or above CUDA.

| Checkpoint | CMix | Cases | Wave E | F2 | CUDA | Δ | F / CUDA | ≥ CUDA |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 7.2B FP16 | off | 21 | 2,634.37 | 2,525.52 | 2,810.11 | -4.13% | 89.87% | 0 |
| 7.2B FP16 | no-fc | 21 | 2,820.51 | 2,720.45 | 3,018.53 | -3.55% | 90.13% | 0 |
| 2.9B FP16 | off | 21 | 5,139.40 | 5,335.82 | 6,004.71 | +3.82% | 88.86% | 0 |
| 7.2B W8A16 | off | 21 | 3,554.90 | 3,558.38 | 3,736.20 | +0.10% | 95.24% | 1 |
| 7.2B W8A16 | no-fc | 21 | 3,739.46 | 3,762.19 | 3,998.31 | +0.61% | 94.09% | 1 |
| 2.9B W8A16 | off | 21 | 7,017.23 | 7,103.52 | 7,164.21 | +1.23% | 99.15% | 8 |
| 2.9B W8A16 | no-fc | 21 | 7,250.46 | 7,339.80 | 7,426.45 | +1.23% | 98.83% | 9 |
| 7.2B SB6 W4 | off | 5 | 3,393.00 | 3,423.39 | 2,648.48 | +0.90% | 129.26% | 5 |

### Selected batches

| Checkpoint | CMix | B | Wave E | F2 | CUDA | Δ | F / CUDA |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 7.2B FP16 | off | 8 | 824.713 | 820.927 | 853.782 | -0.46% | 96.15% |
| 7.2B FP16 | off | 12 | 1,205.99 | 1,201.58 | 1,267.27 | -0.37% | 94.82% |
| 7.2B FP16 | off | 64 | 5,490.89 | 5,320.18 | 5,541.82 | -3.11% | 96.00% |
| 7.2B FP16 | off | 128 | 9,222.43 | 8,648.54 | 9,575.48 | -6.22% | 90.32% |
| 7.2B FP16 | off | 160 | 9,518.27 | 9,342.18 | 10,969.8 | -1.85% | 85.16% |
| 7.2B FP16 | off | 192 | 10,421.6 | 9,964.31 | 11,817.6 | -4.39% | 84.32% |
| 7.2B FP16 | off | 224 | 11,038.5 | 9,222.47 | 13,331.9 | -16.45% | 69.18% |
| 7.2B FP16 | off | 256 | 12,381.2 | 12,290.0 | 13,979.4 | -0.74% | 87.92% |
| 7.2B FP16 | no-fc | 8 | 955.994 | 943.907 | 1,045.15 | -1.26% | 90.31% |
| 7.2B FP16 | no-fc | 12 | 1,398.99 | 1,360.12 | 1,486.18 | -2.78% | 91.52% |
| 7.2B FP16 | no-fc | 64 | 5,491.39 | 5,362.63 | 5,528.99 | -2.34% | 96.99% |
| 7.2B FP16 | no-fc | 128 | 9,232.8 | 8,594.04 | 9,572.52 | -6.92% | 89.78% |
| 7.2B FP16 | no-fc | 160 | 9,438.23 | 9,284.09 | 10,949.1 | -1.63% | 84.79% |
| 7.2B FP16 | no-fc | 192 | 10,392.4 | 9,885.69 | 11,771.6 | -4.88% | 83.98% |
| 7.2B FP16 | no-fc | 224 | 11,045.3 | 8,804.02 | 13,279.6 | -20.29% | 66.30% |
| 7.2B FP16 | no-fc | 256 | 12,366.6 | 12,245.2 | 13,854.3 | -0.98% | 88.39% |
| 2.9B FP16 | off | 8 | 1,599.51 | 1,758.84 | 1,833.2 | +9.96% | 95.94% |
| 2.9B FP16 | off | 12 | 2,377.15 | 2,574.46 | 2,719.13 | +8.30% | 94.68% |
| 2.9B FP16 | off | 64 | 10,788.7 | 11,129.8 | 12,198.3 | +3.16% | 91.24% |
| 2.9B FP16 | off | 128 | 17,401.3 | 17,208.9 | 19,913.3 | -1.11% | 86.42% |
| 2.9B FP16 | off | 160 | 18,039.9 | 18,236.0 | 21,945.4 | +1.09% | 83.10% |
| 2.9B FP16 | off | 192 | 20,419.3 | 20,572.6 | 25,761.8 | +0.75% | 79.86% |
| 2.9B FP16 | off | 224 | 21,182.0 | 21,355.5 | 27,699.8 | +0.82% | 77.10% |
| 2.9B FP16 | off | 256 | 23,233.1 | 23,045.4 | 28,453.5 | -0.81% | 80.99% |
| 7.2B W8A16 | off | 64 | 7,985.61 | 8,038.24 | 8,750.42 | +0.66% | 91.86% |
| 7.2B W8A16 | off | 128 | 9,588.03 | 9,905.12 | 10,760.4 | +3.31% | 92.05% |
| 7.2B W8A16 | off | 256 | 11,380.7 | 11,412.5 | 11,582.5 | +0.28% | 98.53% |
| 7.2B W8A16 | no-fc | 64 | 8,100.67 | 8,248.92 | 8,740.24 | +1.83% | 94.38% |
| 7.2B W8A16 | no-fc | 128 | 9,819.3 | 10,274.4 | 10,764.2 | +4.63% | 95.45% |
| 7.2B W8A16 | no-fc | 256 | 11,460.6 | 11,512.1 | 11,556.7 | +0.45% | 99.61% |
| 2.9B W8A16 | off | 64 | 14,924.1 | 14,951.5 | 14,032.1 | +0.18% | 106.55% |
| 2.9B W8A16 | off | 128 | 19,867.1 | 20,862.8 | 21,615.7 | +5.01% | 96.52% |
| 2.9B W8A16 | off | 256 | 22,954.5 | 23,085.7 | 24,103.0 | +0.57% | 95.78% |
| 2.9B W8A16 | no-fc | 64 | 14,611.1 | 14,698.8 | 14,288.1 | +0.60% | 102.87% |
| 2.9B W8A16 | no-fc | 128 | 20,113.3 | 21,096.5 | 21,538.1 | +4.89% | 97.95% |
| 2.9B W8A16 | no-fc | 256 | 22,881.1 | 23,194.7 | 24,053.4 | +1.37% | 96.43% |
| 7.2B SB6 W4 | off | 1 | 267.886 | 268.985 | 266.043 | +0.41% | 101.11% |
| 7.2B SB6 W4 | off | 16 | 2,262.72 | 2,262.99 | 2,023.34 | +0.01% | 111.84% |
| 7.2B SB6 W4 | off | 64 | 7,851.24 | 7,853.78 | 5,003.51 | +0.03% | 156.97% |
| 7.2B SB6 W4 | off | 128 | 9,393.94 | 9,568.57 | 6,796.18 | +1.86% | 140.79% |
| 7.2B SB6 W4 | off | 256 | 10,058.9 | 10,278.8 | 7,119.05 | +2.19% | 144.38% |

## Scope and timing

The starting point was the uncommitted Wave E tree on `Vulkan` at `37a2a30`. Both backends were built in Release with GCC 15 and state tuning disabled. The CUDA control targets SM 120. Device 0 was an RTX PRO 6000 Blackwell Workstation Edition with NVIDIA driver 620.73.04. The Vulkan runs used the NVIDIA ICD and the default weight layout. No persistent weight copies or sampling changes were introduced.

Each `rwkv_model_bench` invocation used 32-token prompts, seed 1380668983, three warmups, and the median of ten synchronous decode steps. Loading, prefill and sampling are excluded. Wave E and CUDA used one fresh process per model and mode. F2 used the median of three fresh processes per case. F4 used one pass per completed grid. Small differences are sensitive to run variance. All timing jobs were serialized. The CSV also retains the previously published Wave E and CUDA numbers so that day-to-day variation can be checked. The matched control in the tables is the rerun. Ratios use unrounded rates.

The batch grid was 1, 4, 5, 6, 7, 8, 12, 13, 16, 32, 48, 64, 65, 96, 128, 129, 160, 192, 193, 224 and 256. SB6 W4 used 1, 16, 64, 128 and 256. The 7.2B checkpoints share the `rwkv7-g1n-7.2b-20261212-ctx65536` stem. The 2.9B models were `rwkv7-g1m-2.9b-dsh-zh-v3-merged.pth` and `rwkv7-g1n-2.9b-native-audio-v2.1.1-w8a16.rwkvq`. Comparisons use the same weights within each row.

## What changed

* **Compact FP16.** With 2,560 channels the old three-way RKV planner counted 60 groups at 128 columns and chose three partitions. At 4,096 channels it counted 96 groups and chose one. The standalone reduction at B8–64 was primarily `gemv_f16_reduce_3way`. Attention and FFN residuals already folded into normalization. A 64-column direct RKV grid now gives 120 groups at C=2560 and writes FP16 directly. This covers widths divisible by 256 from 2,048 through 2,816. Above B64, partial-row 96×128 and 128×128 transposed products cover compact RKV and key. Multi-part RKV still has its own reduction there.
* **Compact attention and value.** The small square attention path uses 32×64 with four planes. The KN down projection uses transposed 64×64 at B33–64 and BK64 at B65–128 with four planes. Smaller six-part KN calls retain the original K partition boundaries. Compact contiguous FP16 decode can now fold two-plane residuals starting at B65.
* **Rank input.** On compact CM2 shapes at B65–256, the existing staged KHR kernel now uses up to eight partitions. Selection requires aligned inputs, whole 32-column ranks and whole K partitions, and checks the actual workspace size. The 4,096-wide schedule is unchanged.
* **Wide FP16.** The final source keeps Wave E’s wide projection tiles, split policy and FP16 residual schedules. W8-only shader modules handle five- and eight-plane ChannelMix and eight-plane TimeMix. That includes the original B161–255 eligibility for shifted attention. There is no extension to B129–160 or B256. No new B8/B12 no-fc gather was promoted.
* **W8A16.** For a wide 64×128 RKV grid, B49–64 uses three partitions and B97–128 uses five. At B128 the dense NK contraction uses 64×128. The head uses 64×64 at B49–64 and 128×128 at B97–128 for aligned large vocabularies. It retains the FP16 rounding boundary and separate FP32 conversion. Five- and eight-plane W8 partials can feed the contiguous decoder's add, layer norm and mix directly. The shader sums those planes sequentially and rounds to FP16 before the residual addition. Four-plane calls retain pairwise order. The last layer still materializes a result when a fused consumer is unavailable. The extended Vulkan W8 function accepts an optional plane-count pointer. Consumers linking directly to that C++ symbol need to relink.

## Withdrawn F2 pipeline timings

[Phase data and pipeline names](WAVE_F_phases.csv) report milliseconds per step across 32 layers. The F2 profiles use `RWKV_VULKAN_PROFILE=1` with a one-token prompt, three warmups and counters reset before six measured steps. Temporary instrumentation labels W8 dispatches by dimensions and split count. The published FP16 comparisons come from [Wave E phases](WAVE_E_phases.csv), including CUDA events. Additional baseline rows use the Wave E profiler totals over one single-token prompt, three warmups and six decode steps, divided by ten. Missing references are blank. A zero denotes an absent dispatch in an available trace. Profiling changes synchronization and graph replay, so subtracting these times from ordinary decode latency overstates some gains.

| FP16 | B | Phase | Wave E ms | F2 ms | CUDA ms |
| --- | ---: | --- | ---: | ---: | ---: |
| 2.9B | 8 | att_output | 0.5552 | 0.4233 | — |
| 2.9B | 8 | reduce | 0.1189 | 0.0035 | — |
| 2.9B | 32 | att_output | 0.5510 | 0.4342 | — |
| 2.9B | 32 | reduce | 0.1592 | 0.0042 | — |
| 2.9B | 64 | att_output | 0.6972 | 0.4900 | 0.4587 |
| 2.9B | 64 | ffn_value | 1.5088 | 1.2732 | 1.3532 |
| 2.9B | 64 | reduce | 0.1601 | 0.0045 | — |
| 2.9B | 96 | rkv | 1.7220 | 1.1535 | — |
| 2.9B | 128 | ffn_key | 1.4682 | 1.4690 | 1.2973 |
| 2.9B | 128 | ffn_value | 1.8997 | 1.7493 | 1.4104 |
| 2.9B | 256 | ffn_key | 2.0298 | 2.0452 | 1.4562 |
| 2.9B | 256 | ffn_value | 2.0090 | 2.0015 | 1.4983 |
| 2.9B | 256 | att_lowrank_in | 0.7428 | 0.5923 | 0.5018 |
| 7.2B | 96 | reduce | — | 0.0048 | — |
| 7.2B | 128 | ffn_value | 3.9137 | 3.3598 | 3.1492 |
| 7.2B | 128 | att_lowrank_in | 0.8477 | 0.6385 | 0.7894 |
| 7.2B | 160 | att_output | 1.8187 | 1.2808 | 1.2889 |
| 7.2B | 192 | att_output | 1.3238 | 1.4563 | 1.1047 |
| 7.2B | 224 | att_output | 1.3448 | 1.6200 | 1.1915 |
| 7.2B | 256 | att_output | 1.7277 | 1.6562 | 1.2516 |
| 7.2B | 256 | ffn_key | 4.1145 | 4.1637 | 3.2178 |
| 7.2B | 256 | ffn_value | 4.4192 | 4.4185 | 3.5780 |
| 7.2B | 256 | att_lowrank_in | 1.0367 | 0.8508 | 0.7598 |

At 2.9B B8, B16 and B32 the new attention and RKV paths both use 32×64. Key already used aligned 32×64 and value retained 32×128. The 7.2B paths use 32×96 for attention, key and three-way RKV, and 32×128 for value. A smaller weight matrix gives less independent work per layer and fixed dispatch costs consume a larger fraction of the step. At B64, direct RKV increased multiply time from 0.9915 to 1.1658 ms, offsetting the savings from removing its reduction. Attention and value account for most of the gain there.

The F2 7.2B B128 value and rank-in improvements did not translate to higher full-grid throughput. At B160, the attention profile reached CUDA's time. The exact-column schedule gives up 0.1325 ms at B192 and 0.2752 ms at B224 relative to Wave E. B256 still spends about a millisecond more on key and 0.84 ms more on value than CUDA. At 2.9B B256, key and value also remain the largest measured gaps.

The 7.2B no-fc B8 and B12 paths retain the existing sparse gather. Offset generation measured 0.0943 and 0.1572 ms, and the gather measured 1.4408 and 1.5325 ms. I did not promote a new sparse shader. Both batches remain below CUDA.

### 7.2B W8A16 off

Each pair shows Wave E → F2 milliseconds. RKV and ReLU² reductions are listed separately from the plain projection reduction. The fused residual work moves into normalization.

| Phase | B64 | B128 | B256 |
| --- | ---: | ---: | ---: |
| ffn_key | 1.7395 → 1.7362 | 2.7126 → 2.7583 | 4.2663 → 4.2858 |
| ffn_value | 1.7806 → 1.7787 | 2.9640 → 2.6138 | 4.1546 → 4.1660 |
| att_output | 0.6241 → 0.6113 | 0.8493 → 0.8200 | 1.6794 → 1.6875 |
| rkv | 1.6249 → 1.3470 | 2.0972 → 1.9003 | 3.9877 → 4.0180 |
| head | 0.2118 → 0.1947 | 0.3699 → 0.2868 | 0.5796 → 0.5843 |
| head_cast | 0.0089 → 0.0090 | 0.0130 → 0.0130 | 0.0233 → 0.0233 |
| quant_reduce | 0.3123 → 0.0048 | 0.3231 → 0.0048 | 0.4684 → 0.4858 |
| quant_reduce_rkv | 0.1674 → 0.1580 | 0.2272 → 0.2993 | 0.2286 → 0.2345 |
| quant_reduce_relusq | 0.1600 → 0.1552 | — | 0.2290 → 0.2332 |
| att_lowrank_in | 0.5182 → 0.5180 | 0.7866 → 0.6305 | 0.8918 → 0.7857 |
| wkv_fused | 0.8688 → 0.8600 | 1.8924 → 2.0300 | 4.9650 → 4.9560 |

## Tile measurements

[Tile results](WAVE_F_tiles.csv) give the fastest screened configuration and number of candidates in each group. BM×BN×BK are matrix tile dimensions, WG counts threads, S counts K partitions, T denotes a transposed product and D denotes register lookahead. These are microseconds per dispatch with synthetic data, a rotating weight allocation, warmups and the median of three synchronized blocks. They exclude the cost of a separate reduction. The grids vary by batch and family. End-to-end throughput and the layer profiles determine whether a kernel was retained.

The FP16 grid covers key NK, value KN and attention NK at both widths and B128, 160, 192, 224 and 256. It includes staged KHR with 64×128, 128×64, 128×128 and 64×64 tiles at depths 3 and 4. CM2 includes 128-thread 64×128×64, 128×64×64 and 128×128×32, along with 256-thread controls and two- and four-way splits for value and attention. The 160-workgroup grid at 2,560-wide B256 key does not imply peak utilization. It has only 40 iterations at BK64. Neither workgroup capacity nor register occupancy can be inferred from thread count alone.

| Width | B | Key CM2 / KHR µs | Value CM2 / KHR µs | Attention CM2 / KHR µs |
| ---: | ---: | ---: | ---: | ---: |
| 2560 | 128 | 46.33 / 46.22 | 40.65 / 42.62 | 15.77 / 17.01 |
| 2560 | 256 | 60.43 / 61.01 | 53.40 / 59.46 | 20.92 / 21.19 |
| 4096 | 128 | 97.60 / 93.12 | 95.87 / 92.32 | 29.50 / 29.74 |
| 4096 | 256 | 147.87 / 160.64 | 148.97 / 140.22 | 39.30 / 43.45 |

KHR won some isolated 4096-wide value tests. No new KHR value schedule was promoted from the isolated screen. The default key at B256 uses a wider tile than this exact-column screen.

### W8A16

The shader allocates two padded shared arrays within a single buffer. At BK32 the allocation is `2 × (BM + BN) × 5 × 16` bytes, or 20, 30 and 40 KiB for 64×64, 64×128 and 128×128. The reported 48 KiB limit applies to a workgroup. Reducing the lookahead changes the register arrays. It does not halve that shared allocation. The 128-row production kernel uses one-tile lookahead. The experimental odd-depth loop alternated stages by global tile parity. The BK64 prototype used one shared stage with an extra barrier. The weight loads are packed int8 and the cooperative fragments require expanded FP16 data. No persistent expansion was added.

Best dispatch times across the tested tile and partition choices at each depth follow. The separate CSV includes KN contractions and head projections. The B128 BK64 value winner with 16 partitions consumes 32 MiB of partials before reduction. A fast multiplication alone does not justify that schedule.

| B | Operation | BK32 D2 / D3 / D4 µs | BK64 D2 / D3 / D4 µs |
| ---: | --- | ---: | ---: |
| 64 | Key NK | 63.59 / 58.59 / 51.75 | 51.75 / 52.80 / 50.61 |
| 64 | Value NK | 65.13 / 56.43 / 53.11 | 52.10 / 52.09 / 51.33 |
| 64 | Attention | 19.18 / 18.83 / 18.91 | 20.08 / 19.04 / 19.98 |
| 64 | RKV | 47.77 / 44.51 / 41.03 | 41.18 / 39.66 / 41.10 |
| 128 | Key NK | 77.91 / 72.83 / 71.66 | 70.04 / 70.43 / 76.29 |
| 128 | Value NK | 76.14 / 74.11 / 73.17 | 69.93 / 69.21 / 73.62 |
| 128 | Attention | 24.36 / 24.38 / 24.28 | 25.76 / 24.54 / 27.18 |
| 128 | RKV | 59.47 / 60.48 / 57.35 | 55.98 / 55.16 / 58.01 |

## Fault investigation

**Five processes logged Xid 13. The session-wide zero-fault target was missed.** Kernel timestamps here are local (UTC+8). Each incident produced multiple per-SM messages. The kernel journal was used because direct access to the dmesg ring buffer was restricted.

1. At 18:22:51 the standalone tile timer lost the device. The next uncompleted case was a 128×96×128, 128-thread FP16 key candidate at C=4096 and B160. The journal reported an MMU fault. There is no instruction-level attribution. That prototype is absent from the backend. I restricted subsequent screens to exact column tiles, guarded buffers and smaller workgroup products. I did not dispatch the high-pressure 128×128×64 or 64×128×128 variants with 128 threads after this incident.
2. At 18:39:37 a 7.2B FP16 no-fc control with the first integrated build reported `vkWaitForFences` result −4. B193 was the last completed batch. B224 includes prefill and decode, so the log does not identify a particular shader. I discarded that build's throughput runs and tried 64×128×64 attention with a 128-thread workgroup and exact columns.
3. At 18:56:44 the exact-column candidate lost the device on the third pass from B96 into B128 in a separate 7.2B FP16 off check. Its earlier full sweeps, tests and integer-batch stress checks had succeeded. The short test repeated B8, 12, 64, 96, 128 and 160 three times in one process. The saved Wave E executable completed the sequence. It did not execute the 128×192 shifted attention route. I removed the new 128-thread kernel and its split policy.
4. At 18:58:04 the same transition faulted again with the 128-thread kernel removed. The shared B96→B128 symptom cannot be attributed solely to either that kernel or the shifted attention tile. I then also restored Wave E's wide rank-in and residual schedules.
5. At 19:00:16 F4 lost the device in 7.2B FP16 off. The last printed result was B192, before the B193 result. I terminated the benchmark when it continued running after the failed fence wait. Neither the Metal bridge nor the teardown hooks were modified. All further checks were offline.

The rejected candidate's profile measured 3.3598 ms for 7.2B B128 FFN value and 1.2808 ms for B160 attention. Its exact-column schedule cost 0.1325 ms at B192 and 0.2752 ms at B224 versus Wave E. None of these are retained performance claims.

For N=4096 and BN=192 there are 22 column groups. The penultimate weight window is [3840,4032) and its output ends at 3904. The last window starts at 3904 and ends at 4096. The physical stride stays 4096. Integer enumeration of the eight-column bands for every M from 129 through 256 gave disjoint complete scalar store ranges and in-bounds weight ranges for the shifted attention grid. That check cannot establish driver behavior or localize the earlier Wave E losses. The rejected exact-column candidate used 32 exact column tiles at width 4096, 64-row groups with clipped final rows and four 1,024-element K partitions. The same range check covered 1,120 wide value and attention shapes across the seven eligible widths. The exact faulting instruction and the root cause of the Wave E incidents remain unresolved.

## F2 validation before the subsequent device loss

The F2 CM2 build was tested with both FP16 and both W8A16 checkpoints, in `off` and `no-fc`. Every integer batch from 1 through 256 ran a one-token prefill and two decode steps. The last decode's shape and all logits were checked for finiteness, totaling 32,896 rows per sweep and 263,168 rows across eight sweeps. The stress test checks finiteness independently of the CUDA comparison. The benchmark grid also exercised the 32-token prompts.

CTest passed 24 cases per configuration with one expected skip. `rwkv_miss_model_test` requires arguments and passed directly in each configuration with the 2.9B model and a small generated adapter. The CTest runs supplied the 7.2B FP16 model and MTP sidecar. All eight standalone tests (FP16 projection, W8A16 projection, SB6 projection, TimeMix, ChannelMix, WKV, allocator, memory policy) plus the standalone sampling test passed in all four configurations. The sampling tests also ran through CTest. The Wave E sampling source and the two sampling shaders matched their starting copies byte for byte.

All 16 replay jobs (four configurations × four checkpoints) each matched 21 bitwise logits and recurrent states, 36 decode outputs and three final states. The dense CUDA suite agreed on 16,100 of 16,160 greedy choices. Compared with the published Wave E CM2 results, 2.9B FP16 lost two greedy agreements and 7.2B W8A16 gained four. The 7.2B FP16 maximum absolute difference increased from 0.18767 to 0.265467. The separate wide-batch check had 5,780 agreements in 5,800 rows. Its maximum row-relative error was 0.019576.

All configurations used the same physical GPU. The controls were default CM2, `RWKV_VULKAN_DISABLE_COOP2=1`, `RWKV_VULKAN_DISABLE_COOP=1` and `RWKV_VULKAN_DISABLE_VK14=1`, set separately. These exercise compatibility paths on the installed driver. Other vendors and native Vulkan 1.2 hardware remain untested.

### Release CUDA logit checks

The cells give greedy matches out of 1,010, maximum absolute logit difference and maximum relative L2 difference over test cases. The [per-case measurements](WAVE_F_logits.csv) cover 224 cases across the four configurations. The dense comparator uses four teacher-forced decode steps after 32-token prompts at B1, 4, 8, 12, 16, 24, 32, 40, 48 and 64, plus prefill at 1×256, 4×256, 8×256 and 1×1024. It rejects nonfinite values and reports differences without imposing a numeric tolerance. Exact CUDA agreement was not achieved.

| Model | CM2 | KHR | Portable | Vulkan 1.2 cap |
| --- | ---: | ---: | ---: | ---: |
| 7.2B FP16 | 1004 / 0.265467 / 0.00152481 | 1005 / 0.195057 / 0.00152481 | 1006 / 0.195602 / 0.00189083 | 1005 / 0.195057 / 0.00152481 |
| 2.9B FP16 | 1004 / 0.0770016 / 0.00189668 | 1004 / 0.0668755 / 0.00189668 | 1003 / 0.0765839 / 0.0038131 | 1004 / 0.0668755 / 0.00189668 |
| 7.2B W8A16 | 1009 / 0.1875 / 0.00139426 | 1009 / 0.203125 / 0.00139426 | 1007 / 0.21875 / 0.00135134 | 1009 / 0.203125 / 0.00139426 |
| 2.9B W8A16 | 1006 / 0.1875 / 0.00143457 | 1008 / 0.171875 / 0.00143457 | 1009 / 0.171875 / 0.00177106 | 1008 / 0.171875 / 0.00143457 |

An additional CM2 check compared one dense decode step after a one-token prompt at B7, 65, 96, 128, 129, 160, 192, 193, 224 and 256. Relative L2 here is the maximum over individual rows.

| Model | Matches / 1,450 | Max abs | Max relative L2 |
| --- | ---: | ---: | ---: |
| 7.2B FP16 | 1446 | 0.460045 | 0.019576 |
| 2.9B FP16 | 1443 | 0.118552 | 0.00976166 |
| 7.2B W8A16 | 1448 | 0.4375 | 0.0148891 |
| 2.9B W8A16 | 1443 | 0.1875 | 0.00792463 |

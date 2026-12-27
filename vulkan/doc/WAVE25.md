# Wave 25 decode measurements

2026-12-27 · NVIDIA RTX PRO 6000 Blackwell Workstation Edition · PCI `0000:01:00.0`

## Decode latency in milliseconds per step

The control is `a623e10`. Both backends ran the [same 2.9B model](WAVE20.md) and a new W8A16 quantization of its weights. Each cell is the median of three fresh processes. CUDA and the new Vulkan build alternated order between pairs. The control ran separately. Each process used the batch list in the table, default graphs, 32 prompt tokens, seed 1380668983, three warmups and ten timed steps with `--cmix-sparse off`. GPU utilization was checked before and after each process.

| Mode | Batch | Control | Wave 25 | CUDA | Vulkan latency drop | Time above CUDA |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| W8A16 | 1 | 2.353 | 2.371 | 2.470 | -0.8% | -4.0% |
| W8A16 | 4 | 2.688 | 2.656 | 2.843 | 1.2% | -6.6% |
| W8A16 | 8 | 3.103 | 2.884 | 2.926 | 7.1% | -1.4% |
| W8A16 | 12 | 3.960 | 3.749 | 2.999 | 5.3% | +25.0% |
| W8A16 | 16 | 3.434 | 3.431 | 3.076 | 0.1% | +11.5% |
| W8A16 | 32 | 4.009 | 3.984 | 3.633 | 0.6% | +9.7% |
| W8A16 | 64 | 5.073 | 5.044 | 4.619 | 0.6% | +9.2% |
| W8A16 | 128 | 6.889 | 6.880 | 5.946 | 0.1% | +15.7% |
| W8A16 | 256 | 12.000 | 11.936 | 10.465 | 0.5% | +14.1% |
| FP16 | 1 | 4.301 | 4.308 | 4.000 | -0.2% | +7.7% |
| FP16 | 4 | 4.460 | 4.475 | 4.324 | -0.3% | +3.5% |
| FP16 | 8 | 5.069 | 5.103 | 4.371 | -0.7% | +16.7% |
| FP16 | 16 | 5.606 | 5.511 | 4.522 | 1.7% | +21.9% |
| FP16 | 32 | 6.037 | 6.247 | 4.797 | -3.5% | +30.2% |
| FP16 | 64 | 6.919 | 6.773 | 5.328 | 2.1% | +27.1% |
| FP16 | 128 | 8.677 | 8.325 | 6.448 | 4.1% | +29.1% |
| FP16 | 256 | 13.408 | 13.310 | 8.975 | 0.7% | +48.3% |

The clearest gains were at W8A16 B8 and B12. B1, B4 and B8 had lower latency than CUDA in each short pair. For FP16 B32 and B128 there was substantial run-to-run variation. A second three-pair comparison isolating the cooperative rank-in parameter change gave 5.903 to 5.905 ms at B32 and 8.279 to 8.198 ms at B128. The larger FP16 swings in the table were not reproducible in that comparison. FP16 prefill took 74.153 ms for 1,024 tokens in eight chunks of 128, with one warmup and three timed repetitions.

## Sustained W8A16 timing

For the longer runs a temporary build of `tools/bench_model.cpp` changed only the warmup and sample counts to 10 and 100. Each column is the median of three processes. The second comparison used the two FFN key Split-K choices from Wave 24 in the CUDA cache, changing the M8 entry from two splits to one and M32 from two to four. The Vulkan build was identical in both comparisons. Both series alternated order, starting with CUDA in the first and third pairs.

| Batch | Vulkan | CUDA | Time above CUDA | Vulkan repeat | CUDA with prior choices |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 2.364 | 2.471 | -4.4% | 2.371 | 2.472 |
| 4 | 2.650 | 2.843 | -6.8% | 2.651 | 2.843 |
| 8 | 2.949 | 2.925 | +0.8% | 2.944 | 2.925 |
| 12 | 3.977 | 2.999 | +32.6% | 3.986 | 2.999 |
| 16 | 3.467 | 3.076 | +12.7% | 3.462 | 3.075 |
| 32 | 4.063 | 3.632 | +11.9% | 4.040 | 3.637 |

Vulkan sustained lower latency at B1 and B4 in both comparisons. At B8 Vulkan trailed CUDA by 0.8% in the first comparison and 0.7% in the repeat. The short-run B8 lead did not persist. B12 was the largest W8A16 gap. B16 and B32 also remained above CUDA.

## Changes and isolated comparisons

- For aligned W8A16 GEMV, adjacent workgroups now process different sets of four input rows against the same eight output columns. The launch checks the device limits for both grid dimensions. The shader keeps the same two accumulators and subgroup reduction. In three alternating runs on batches 4, 8 and 12, B8 fell from 3.124 to 2.898 ms and B12 from 3.954 to 3.718 ms. The profiled FFN key including ReLU² went from 25.48 to 21.66 µs at B8 and from 31.56 to 25.53 µs at B12.
- Cooperative rank-in uses the same address fields for its FP16 destination or its FP32 partials. This brings the projection parameter block down from 160 to 128 bytes. The reduction takes its own 88-byte block. Both fit in push constants on all tiers. The split count, arithmetic and workspace bounds stay unchanged. Isolated timing changes were small and mixed. In three alternating comparisons, FP16 B128 went from 8.212 to 8.144 ms while W8A16 B128 went from 6.791 to 6.831 ms.
- When rank-in GEMV has four full rows, aligned vectors, a subgroup of 32 and K divisible by 2,560, each lane fetches ten weight vectors ahead. It adds the eight-element dot products in their original order. At W8A16 B12 the average profiled time fell from 11.13 to 9.84 µs with five loads and to 9.26 µs with ten.

## Experiments excluded

- Combining the three paired RKV projections removed 832 dispatches across the timed and warmup steps. B8 took 2.922 ms and B12 took 3.702 ms, with little improvement over independent barrier-free dispatches.
- Specializing the paired GEMV for a single 2,560-element stripe increased the profiled B8 FFN key to 22.81 µs. Transposing the shared activation buffer for rank-out GEMV had little effect. Assigning both four-row groups to one workgroup at B8 did not clearly improve the median.
- Running the longest gate rank first and prefetching the next pair of 32-wide K tiles increased CoopMat1 rank-out from 17.39 to 17.84 µs at FP16 B128 and from 13.69 to 14.13 µs at B64.
- Distributing each 32-lane group across eight pairs of state rows with shared stride 65 increased WKV time from 13.25 to 14.18 µs at W8A16 B32 and from 19.26 to 20.70 µs at FP16 B64. The shared stride stays at 68.
- Combining two FP16 stores increased B12 median latency from 3.704 to 3.901 ms in a three-pair comparison.
- Addressing paired GEMV reads in units of 16 bytes helped B4 slightly but increased B12 FFN key time from 25.53 to 27.26 µs. The final build retains byte addressing.
- Loading the longer gate weights before the shared-memory barrier did not provide a consistent end-to-end gain across B1 through B12.

## Numerical checks

All 128 shader variants passed SPIR-V validation. The final build passed 21 runnable CTests on each of the default, CoopMat1 and non-cooperative tiers. Each tier skipped the same three model-dependent cases as [Wave 24](WAVE24.md). The runtime flags exercised all three paths on the same NVIDIA card.

The optional tests passed 18 rank-in comparisons and six rank-out comparisons per tier. Rank-in used direct output, two-plane and four-plane workspace sizes, including an output offset by one FP16 value. The offset tests scalar reduction alongside vectorized groups on cooperative paths. Rank-out included 32, 96 and 320 columns of input, saturated activations and partial output tiles. The existing 11 KN, 576 W8A16, 18 paired GEMV, four residual and 20 WKV comparisons passed per tier. Each mode also matched all 13 steps of fresh versus reused logits and recurrent state on each tier.

The default tier matched the control byte for byte for each mode, with [the Wave 24 protocol](WAVE24.md#correctness) covering 2,223 rows of 65,536 logits and 192 greedy tokens. With the freshly tuned CUDA backend, both modes matched all 192 greedy tokens per model. CUDA logits differed from the Vulkan control and final build by the same amounts.

| Mode | Matching argmax rows | Disagreements involving a tie | Mean absolute error | Maximum absolute error |
| --- | ---: | ---: | ---: | ---: |
| W8A16 | 2,216 / 2,223 | 6 / 7 | 0.004085 | 0.078125 |
| FP16 | 2,219 / 2,223 | 2 / 4 | 0.004256 | 0.132826 |

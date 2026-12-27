# Wave 30 · Decode across batch boundaries

2026-12-27 · RTX PRO 6000 Blackwell Workstation Edition · PCI `0000:01:00.0`

[The preceding profile](DECODE_PROFILE_20261227.md) identified abrupt latency changes between adjacent batch sizes. The earlier FP16 specialization and normalization experiments regressed several batches and were removed before these measurements. The Vulkan control is `b7f762f`.

## W8A16

- The two- and four-column GEMV kernels can process the last one to three rows of a partial group. The terminal group retains the generic NK kernel's single running sum. Every complete group still uses separate even and odd accumulators.
- Aligned NK projections from 13 to 128 rows can use the 16-, 32- or 64-row CoopMat1 kernels. Each activation band clamps its own input address, and invalid rows skip both FP32 partial stores and FP16 output stores. The logical grid still determines K partitions. A 33–47 row projection can fit in one physical 64-row tile even when the logical grid has two rows.
- At 13–15 rows, R, K and V can write to disjoint workspace planes. One compute barrier then makes all three available for independent reduction. A small workspace keeps sequential reuse. The regular fused RKV dispatch still starts at 16 rows and ends at 128.
- Specialization constants for the tail checks cost 7.3% at B32 in the first three-pair trial. The final build compiles seven additional tail variants. The eight original GEMV and narrow GEMM binaries matched the control SPIR-V byte for byte.

| Batch | Control ms | Vulkan ms | Latency reduction |
| ---: | ---: | ---: | ---: |
| 4 | 2.632 | 2.633 | 0.0% |
| 5 | 3.059 | 2.855 | +6.7% |
| 6 | 3.319 | 2.958 | +10.9% |
| 7 | 3.570 | 3.091 | +13.4% |
| 8 | 2.987 | 2.983 | +0.2% |
| 9 | 4.211 | 3.604 | +14.4% |
| 10 | 4.499 | 3.709 | +17.5% |
| 11 | 4.769 | 3.789 | +20.5% |
| 12 | 3.655 | 3.655 | 0.0% |
| 13 | 6.482 | 3.296 | +49.1% |
| 14 | 6.525 | 3.303 | +49.4% |
| 15 | 6.662 | 3.433 | +48.5% |
| 16 | 3.278 | 3.332 | -1.7% |
| 24 | 6.408 | 3.813 | +40.5% |
| 32 | 3.845 | 3.846 | 0.0% |
| 64 | 4.909 | 4.899 | +0.2% |
| 128 | 6.652 | 6.673 | -0.3% |

For an additional B16/B32 check, three alternating pairs with only these two batch sizes gave the following medians.

| Batch | Control ms | Vulkan ms | Latency reduction |
| ---: | ---: | ---: | ---: |
| 16 | 3.235 | 3.253 | -0.5% |
| 32 | 3.745 | 3.724 | +0.6% |

The full W8A16 sweep and the two-batch repeat each show small differences at B16 and B32. Neither establishes a speedup for those two shapes.

## FP16

The KN GEMV path now stages aligned splits in chunks of up to 512 K elements. It retains accumulators across chunks, clamps activation loads for incomplete four-row groups, and stores valid rows only. The 128-thread workgroup, 512 output columns and K partition boundaries are unchanged. Separate GPU profiles put the FFN down projection at 70.77 → 56.75 µs for B5 and 71.56 → 57.70 µs for B7. B4 went from 37.16 to 37.24 µs.

| Batch | Control ms | Vulkan ms | Latency reduction |
| ---: | ---: | ---: | ---: |
| 1 | 4.136 | 4.159 | -0.6% |
| 4 | 4.472 | 4.505 | -0.7% |
| 5 | 6.208 | 5.885 | +5.2% |
| 6 | 6.604 | 6.301 | +4.6% |
| 7 | 6.853 | 6.584 | +3.9% |
| 8 | 5.085 | 5.066 | +0.4% |
| 16 | 5.463 | 5.494 | -0.6% |
| 32 | 5.882 | 5.871 | +0.2% |
| 128 | 8.009 | 8.007 | 0.0% |

At B5–7 the median step time decreased by 3.9–5.2%. Run-to-run variation was larger than the change in some pairs. B1 and B4 increased by less than 1%.

## CUDA comparison

All runs use the [same 2.9B model](WAVE20.md), Release mode, CUDA SM 120, state tuning disabled, default graphs, `--cmix-sparse off` and seed 1380668983. The temporary build of `tools/bench_model.cpp` changes only the two loop counts. A 32-token prompt precedes ten warmups and 100 synchronous decode steps. Each cell is the median of three process medians, alternating backend order. The control and CUDA comparisons are separate sweeps. GPU utilization was checked before and after each process. Smaller times are better.

### W8A16

| Batch | Vulkan ms | CUDA ms | Time above CUDA |
| ---: | ---: | ---: | ---: |
| 1 | 2.365 | 2.436 | -2.9% |
| 4 | 2.646 | 2.841 | -6.9% |
| 5 | 2.879 | 2.843 | +1.3% |
| 6 | 2.962 | 2.852 | +3.9% |
| 7 | 3.087 | 2.870 | +7.5% |
| 8 | 2.985 | 2.889 | +3.3% |
| 9 | 3.598 | 2.910 | +23.6% |
| 10 | 3.722 | 2.936 | +26.8% |
| 11 | 3.810 | 2.945 | +29.4% |
| 12 | 3.665 | 2.961 | +23.8% |
| 13 | 3.283 | 2.977 | +10.3% |
| 14 | 3.310 | 2.991 | +10.7% |
| 15 | 3.401 | 3.020 | +12.6% |
| 16 | 3.308 | 3.035 | +9.0% |
| 24 | 3.834 | 3.293 | +16.4% |
| 32 | 3.847 | 3.580 | +7.5% |
| 34 | 5.060 | 3.679 | +37.5% |
| 48 | 4.740 | 4.092 | +15.8% |
| 64 | 5.058 | 4.558 | +11.0% |
| 96 | 6.314 | 5.273 | +19.8% |
| 128 | 7.007 | 5.958 | +17.6% |
| 256 | 12.249 | 10.665 | +14.8% |

### FP16

| Batch | Vulkan ms | CUDA ms | Time above CUDA |
| ---: | ---: | ---: | ---: |
| 1 | 4.165 | 3.960 | +5.2% |
| 4 | 4.484 | 4.303 | +4.2% |
| 5 | 5.850 | 4.284 | +36.6% |
| 6 | 6.320 | 4.291 | +47.3% |
| 7 | 6.628 | 4.307 | +53.9% |
| 8 | 5.076 | 4.367 | +16.2% |
| 16 | 5.475 | 4.473 | +22.4% |
| 32 | 5.900 | 4.723 | +24.9% |
| 64 | 6.384 | 5.246 | +21.7% |
| 128 | 8.060 | 6.343 | +27.1% |
| 256 | 13.338 | 8.999 | +48.2% |

The B256 Vulkan process medians were 12.5673, 16.4586 and 13.3385 ms. All three samples are included. This batch still has considerable variation as well as a large gap to CUDA.

FP16 prefill with eight 128-token chunks took 71.523 ms on Vulkan and 78.919 ms on CUDA with the original one-warmup, three-repeat benchmark.

## Verification

- All 138 SPIR-V variants passed validation. The default, `RWKV_VULKAN_DISABLE_COOP2=1` and `RWKV_VULKAN_DISABLE_COOP=1` runs each passed 21 CTests. Each skipped the same three cases, `rwkv_miss_model_test`, `rwkv_mtp_test` and `rwkv_mtp_k6_test`. The existing libtrantor warning about libcrypto.so.3 alongside libcrypto.so.4 persists.
- Each tier passed 1,720 W8A16 projection checks, 108 paired GEMV comparisons against generic NK with an extra output column, four residual comparisons, 29 FP16 KN cases, 24 rank-in cases, 20 rank-out cases and 20 bitwise WKV output and state checks. The W8A16 cases cover output and workspace guards, including 65 rows, disjoint RKV scratch and sequential workspace reuse. Prefill replay passed all 13 comparisons of logits and recurrent state for each model on every tier.
- Both models matched the Vulkan control byte for byte on 2,223 rows of 65,536 logits and 192 greedy tokens each under the [Wave 26 protocol](WAVE26.md). An additional comparison used 32 random prompt tokens and three forced decode steps per batch, seed 1380668983, at B5–18, 21, 23–25, 29, 31–34, 44, 47, 48, 55, 63–65, 96 and 127. The 4,088 extra logit rows matched the control byte for byte for each model.
- Both models matched all 192 greedy tokens against CUDA Release. On the standard 2,223 rows, FP16 had four argmax differences, all CUDA ties. W8A16 had six, including four CUDA ties and two other rows with a maximum CUDA gap of 0.0078125. The maximum and mean absolute differences were 0.10177 and 0.004267 for FP16, 0.08008 and 0.004145 for W8A16. The control had the same differences against this CUDA run.

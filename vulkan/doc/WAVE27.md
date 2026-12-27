# Wave 27 decode measurements

2026-12-27 · NVIDIA RTX PRO 6000 Blackwell Workstation Edition · PCI `0000:01:00.0`

## Decode latency in milliseconds per step

The control is `3651d80`. Both Vulkan builds and CUDA use Release mode with state tuning disabled. CUDA targets SM 120. The [same 2.9B model](WAVE20.md) and a fresh W8A16 conversion were used for all three builds. Measurements use default graphs, 32 prompt tokens, seed 1380668983 and `--cmix-sparse off`. Each row reports the median of three processes. Each process runs the batches for one model in the order shown. GPU utilization was checked before and after each process.

The short sweep uses three warmups and ten timed steps. Vulkan and CUDA alternated order between pairs. The control ran separately.

| Mode | Batch | Control | Wave 27 | CUDA | Vulkan latency drop | Time above CUDA |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| W8A16 | 1 | 2.366 | 2.375 | 2.436 | -0.4% | -2.5% |
| W8A16 | 4 | 2.645 | 2.647 | 2.835 | -0.1% | -6.6% |
| W8A16 | 8 | 2.886 | 2.886 | 2.884 | 0.0% | +0.1% |
| W8A16 | 12 | 3.546 | 3.555 | 2.956 | -0.2% | +20.2% |
| W8A16 | 16 | 3.301 | 3.272 | 3.032 | 0.9% | +7.9% |
| W8A16 | 32 | 3.816 | 3.730 | 3.568 | 2.3% | +4.5% |
| W8A16 | 64 | 4.838 | 4.844 | 4.544 | -0.1% | +6.6% |
| W8A16 | 128 | 6.611 | 6.656 | 5.855 | -0.7% | +13.7% |
| W8A16 | 256 | 11.928 | 11.912 | 10.436 | 0.1% | +14.1% |
| FP16 | 1 | 4.291 | 4.283 | 3.960 | 0.2% | +8.2% |
| FP16 | 4 | 4.458 | 4.463 | 4.279 | -0.1% | +4.3% |
| FP16 | 8 | 5.101 | 5.070 | 4.358 | 0.6% | +16.3% |
| FP16 | 16 | 5.482 | 5.397 | 4.470 | 1.5% | +20.7% |
| FP16 | 32 | 5.992 | 5.975 | 4.734 | 0.3% | +26.2% |
| FP16 | 64 | 6.659 | 6.484 | 5.252 | 2.6% | +23.5% |
| FP16 | 128 | 8.300 | 8.135 | 6.350 | 2.0% | +28.1% |
| FP16 | 256 | 12.981 | 12.711 | 8.870 | 2.1% | +43.3% |

FP16 B64, B128 and B256 took 2.6%, 2.0% and 2.1% less time than the control in the short sweep. W8A16 B32 improved by 2.3%, while W8A16 B128 took 0.7% longer. Some of these differences are small compared with the variation across runs.

## Sustained decode

A temporary copy of `tools/bench_model.cpp` changed only the warmups to ten and the timed steps to 100. Each table below uses three alternating pairs per comparison. The two comparisons ran separately with their own batch lists.

| Mode | Batch | Wave 27 ms | CUDA ms | Time above CUDA |
| --- | ---: | ---: | ---: | ---: |
| W8A16 | 1 | 2.369 | 2.437 | -2.8% |
| W8A16 | 4 | 2.678 | 2.841 | -5.7% |
| W8A16 | 8 | 2.971 | 2.887 | +2.9% |
| W8A16 | 12 | 3.756 | 2.960 | +26.9% |
| W8A16 | 16 | 3.292 | 3.034 | +8.5% |
| W8A16 | 32 | 3.818 | 3.572 | +6.9% |
| W8A16 | 64 | 4.897 | 4.550 | +7.6% |
| W8A16 | 128 | 6.665 | 5.920 | +12.6% |
| FP16 | 32 | 5.938 | 4.732 | +25.5% |
| FP16 | 64 | 6.422 | 5.251 | +22.3% |
| FP16 | 128 | 8.086 | 6.432 | +25.7% |
| FP16 | 256 | 12.522 | 8.960 | +39.8% |

W8A16 B1 and B4 sustained lower latency than CUDA. B8 was close in the short sweep but trailed by 2.9% here. Vulkan B8 varied from 2.960 to 3.216 ms. B12 remained the largest W8A16 gap. FP16 B256 took 39.8% longer than CUDA.

| Mode | Batch | Control ms | Wave 27 ms | Vulkan latency drop |
| --- | ---: | ---: | ---: | ---: |
| W8A16 | 16 | 3.283 | 3.247 | 1.1% |
| W8A16 | 32 | 3.853 | 3.778 | 1.9% |
| W8A16 | 64 | 4.901 | 4.917 | -0.3% |
| W8A16 | 128 | 6.647 | 6.769 | -1.8% |
| FP16 | 32 | 5.990 | 5.969 | 0.4% |
| FP16 | 64 | 6.781 | 6.495 | 4.2% |
| FP16 | 128 | 8.185 | 8.076 | 1.3% |
| FP16 | 256 | 13.993 | 12.550 | 10.3% |

Isolated repetitions with ten warmups and 100 timed steps put W8A16 B128 at 6.650 ms against 6.628 ms for the control, a 0.3% increase. The 1.8% regression in the full list was smaller when isolated.

The B256 control was unusually variable. In the full list it took 13.757, 13.993 and 18.751 ms. In isolation the three control runs took 35.111, 13.501 and 26.696 ms, while Wave 27 took 12.717, 12.716 and 12.726 ms. The cause of the control variability is unresolved. The 10.3% drop in the table should not be treated as a stable speedup.

FP16 prefill took 72.566 ms on Vulkan and 80.078 ms on CUDA for 1,024 tokens in eight chunks of 128. Each backend ran one warmup and three timed repetitions in a single process.

## Measurements by operator

Each timing below is the average in a single profiling run, in microseconds. Profiling inserts barriers before and after each dispatch. The unprofiled comparisons above determine whether an operator change helped the whole model.

| Mode | Batch | Operator | Control | Wave 27 |
| --- | ---: | --- | ---: | ---: |
| FP16 | 64 | FFN value | 47.96 | 47.01 |
| FP16 | 64 | Attention output | 23.91 | 21.67 |
| FP16 | 64 | RKV | 42.11 | 40.23 |
| FP16 | 128 | RKV | 56.79 | 53.37 |
| FP16 | 128 | Rank-out | 17.30 | 16.28 |
| FP16 | 256 | FFN key | 78.65 | 79.93 |
| FP16 | 256 | FFN value | 83.48 | 83.72 |
| FP16 | 256 | Attention output | 41.71 | 39.33 |
| FP16 | 256 | Rank-in | 19.40 | 18.38 |
| FP16 | 256 | Rank-out | 26.02 | 24.18 |
| W8A16 | 32 | Rank-out | 11.99 | 11.29 |

- Cooperative rank-out now uses the same 144-byte push constants as the small-batch GEMV when supported. The direct CoopMat1 shader separates adjacent K tiles by 64 bytes in shared memory. Devices below the push constant limit or the required 20 KiB plus 64 bytes of shared memory keep the buffer-backed implementation. All three shaders share one parameter declaration.
- The CM2 rank-in grid concatenates the 32-column tiles for each group. The four ranks of this model are 96, 96, 320 and 64. Each row tile and split now launches 18 workgroups instead of 40. The original grid remains available if the concatenated width exceeds the X limit. Split selection still uses the number of active tiles.
- CM2 specializes M, N, K and the selected split count for projections with 64 or 256 rows. The three-way RKV kernel also specializes 128 rows. These are row counts, so matching prefill calls use the same pipelines. All other sizes keep dynamic dimensions. The cache key includes all specialized values. Tile sizes, the constant clamp mode and summation order stay unchanged.

## Experiments and limits

- Specializing every projection at 16, 32, 64, 128 and 256 rows improved some individual kernels but increased sustained B32 from 5.918 to 5.988 ms and B128 from 8.104 to 8.266 ms against the low-rank changes alone. The median total for the ten B128 warmups increased from 91.77 to 94.36 ms. These totals include graph setup and execution. B64 fell from 6.658 to 6.393 ms and B256 from 12.562 to 12.463 ms in the same test.
- With only RKV specialized at B128, three alternating 100-step comparisons measured 8.031, 8.082 and 8.037 ms against 8.061, 8.252 and 8.894 ms. The control also had a B256 outlier of 19.691 ms. These runs show enough variability to warrant a separate comparison with the original build.
- A 256×64 CM2 tile at B256 increased FFN value from 83.48 to 90.87 µs, FFN key from 78.65 to 89.88 µs and RKV from 59.12 to 64.85 µs. The original 128×128 tile remains in use.
- A single 32-lane subgroup processing two adjacent WKV state columns per invocation passed the bitwise state and output tests. At B64 it took 20.60 µs against 19.34 µs for the existing shader. B128 and B256 showed no gain.
- Reusing quantized weight columns across six rows at B12 increased W8A16 latency to 4.498 ms. The four-row kernel remains in use.

## Correctness and compatibility

- All 131 SPIR-V variants passed validation. Default, `RWKV_VULKAN_DISABLE_COOP2=1` and `RWKV_VULKAN_DISABLE_COOP=1` each passed 21 runnable CTest cases. Each tier skipped `rwkv_miss_model_test`, `rwkv_mtp_test` and `rwkv_mtp_k6_test`.
- Per tier the extra tests passed 19 exact KN projections, 24 rank-in and 12 rank-out comparisons, 576 W8A16 projections, 36 bitwise GEMVs, four W8A16 residual comparisons and 20 bitwise WKV decode comparisons. New cases alternate CM2 input shapes and workspace availability, skip empty ranks and cancel the fourth projection with its bias so the residual must equal the exact midpoint.
- For each model and tier, all 13 prefill replays matched logits and recurrent state bitwise. The default build matched the control byte for byte for 2,223 rows of 65,536 logits per model and three 64-token greedy runs per model, using the [Wave 26 comparison protocol](WAVE26.md).
- CUDA Release matched all 192 greedy tokens per model. Of 2,223 argmax comparisons, FP16 differed on four CUDA ties and W8A16 on four CUDA ties plus two other rows. The largest CUDA score gap on a W8A16 disagreement was 0.0078125. Maximum and mean absolute differences against CUDA were 0.10177 and 0.004267 for FP16 and 0.08008 and 0.004208 for W8A16. The Vulkan control had the same differences against this CUDA run.
- The Vulkan application link still warns about `libcrypto.so.3` required by `libtrantor` alongside `libcrypto.so.4`. All builds and tests completed.
- A temporary projection test build forced a 128-byte push constant limit for rank-out and disabled the compact rank-in grid. The same 19 KN, 24 rank-in and 12 rank-out checks passed on each tier. All hardware measurements used the one GPU named above.

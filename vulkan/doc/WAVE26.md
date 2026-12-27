# Wave 26 decode measurements

2026-12-27 · NVIDIA RTX PRO 6000 Blackwell Workstation Edition · PCI `0000:01:00.0`

## Decode latency in milliseconds per step

The control is `7e4f2b4`. All three benchmarks use Release builds with state tuning disabled. CUDA was built separately for SM 120, leaving the local Debug build untouched. Both backends used the [same 2.9B model](WAVE20.md) and a fresh W8A16 conversion. Each cell is the median of three fresh processes. CUDA and Vulkan alternated order between pairs. The control ran separately. Each process used the listed batches in order with default graphs, 32 prompt tokens, seed 1380668983, three warmups, ten timed steps and `--cmix-sparse off`. GPU utilization was checked before and after each process.

| Mode | Batch | Control | Wave 26 | CUDA | Vulkan latency drop | Time above CUDA |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| W8A16 | 1 | 2.364 | 2.362 | 2.434 | 0.1% | -3.0% |
| W8A16 | 4 | 2.647 | 2.661 | 2.835 | -0.5% | -6.2% |
| W8A16 | 8 | 2.889 | 2.890 | 2.885 | 0.0% | +0.2% |
| W8A16 | 12 | 3.750 | 3.538 | 2.958 | 5.6% | +19.6% |
| W8A16 | 16 | 3.435 | 3.308 | 3.032 | 3.7% | +9.1% |
| W8A16 | 32 | 3.985 | 3.810 | 3.571 | 4.4% | +6.7% |
| W8A16 | 64 | 5.025 | 4.858 | 4.548 | 3.3% | +6.8% |
| W8A16 | 128 | 6.903 | 6.646 | 5.854 | 3.7% | +13.5% |
| W8A16 | 256 | 11.796 | 11.807 | 10.434 | -0.1% | +13.2% |
| FP16 | 1 | 4.317 | 4.319 | 3.959 | -0.1% | +9.1% |
| FP16 | 4 | 4.443 | 4.462 | 4.298 | -0.4% | +3.8% |
| FP16 | 8 | 5.072 | 5.079 | 4.330 | -0.2% | +17.3% |
| FP16 | 16 | 5.577 | 5.450 | 4.469 | 2.3% | +22.0% |
| FP16 | 32 | 6.072 | 6.124 | 4.737 | -0.8% | +29.3% |
| FP16 | 64 | 6.619 | 6.538 | 5.256 | 1.2% | +24.4% |
| FP16 | 128 | 8.281 | 8.243 | 6.378 | 0.5% | +29.2% |
| FP16 | 256 | 13.443 | 13.038 | 8.866 | 3.0% | +47.1% |

W8A16 B12 through B128 improved by 3.3–5.6% over the control in this sweep. At B8, 0.005 ms separated the two backends. The only FP16 change targets B256 decode. The other FP16 batches give an indication of measurement variation. B256 showed substantial variability too, with control times from 13.017 to 15.090 ms.

## Sustained decode

The same protocol used ten warmups and 100 timed steps per process, with the batch lists below. The temporary benchmark changed only the two sample counts in `tools/bench_model.cpp`.

| Mode | Batch | Wave 26 ms | CUDA ms | Time above CUDA |
| --- | ---: | ---: | ---: | ---: |
| W8A16 | 1 | 2.372 | 2.436 | -2.6% |
| W8A16 | 4 | 2.650 | 2.834 | -6.5% |
| W8A16 | 8 | 3.153 | 2.885 | +9.3% |
| W8A16 | 12 | 3.771 | 2.958 | +27.5% |
| W8A16 | 16 | 3.361 | 3.033 | +10.8% |
| W8A16 | 32 | 3.884 | 3.571 | +8.8% |
| W8A16 | 64 | 4.908 | 4.546 | +8.0% |
| W8A16 | 128 | 6.640 | 5.910 | +12.4% |
| FP16 | 128 | 8.423 | 6.433 | +30.9% |
| FP16 | 256 | 12.639 | 8.955 | +41.1% |

W8A16 sustained lower latency than CUDA at B1 and B4. B8 was sensitive to the run. The three B8 samples paired with CUDA were 3.128, 3.153 and 3.187 ms. In a separate three-pair comparison against the Vulkan control with the same batch list, B8 took 2.970 ms versus 2.949 ms for the control, a 0.7% increase. The larger gap in the CUDA comparison was not reproducible in this control run. The B8 shader was unchanged. B12, B16 and B32 in the control comparison went from 4.004, 3.467 and 4.047 ms to 3.720, 3.347 and 3.861 ms.

FP16 prefill took 72.930 ms on Vulkan and 80.661 ms on CUDA for 1,024 tokens in eight chunks of 128, using one warmup and three timed repetitions per backend. The retained FP16 change applies only to single-token decode.

## Isolated comparisons

- FP16 decode at B256 can now consume four FP32 projection planes directly in the next residual and normalization step. The existing pairwise sum order, workspace checks and FP16 rounding still apply. With adapters disabled, this removed 819 standalone reductions in the 13-step trace. Dispatches fell from 7,353 to 6,534 and barriers from 17,092 to 15,454. The profiler inserts a barrier on both sides of each timed dispatch, so these barrier counts describe the trace only. In three alternating comparisons, the median fell from 12.917 to 12.582 ms.
- Aligned W8A16 GEMV at B12 reuses the same four input rows across four output columns per subgroup. The two-column path still handles ReLU² and widths divisible by eight but not sixteen. All paths keep the two FP32 accumulators, stripe parity and subgroup sum. The original two-column SPIR-V matched the control byte for byte.
- Adjacent lanes in the narrow W8A16 GEMM stage two consecutive K tiles. The second tile now starts four 16-byte vectors later. This offsets the banks used by paired stores without changing the logical tile, Split-K count or order of operations. At B32 the profiled RKV average fell from 21.68 to 20.25 µs and FFN key with ReLU² from 25.33 to 24.55 µs.

Extending the same offset to 64×64 tiles requires 20 KiB plus 64 bytes of shared memory. Devices below this limit use the existing fallback. In a three-pair comparison including the two FP16 scheduling experiments described below, W8A16 B64 fell from 5.060 to 4.855 ms and B128 from 6.855 to 6.558 ms.

A separate sustained comparison tested the B12, B16 and B32 changes with ten warmups and 100 timed steps per process. The table reports the medians of three alternating pairs using the same benchmark source with only those two constants changed.

| W8A16 batch | Control ms | Candidate ms | Latency drop |
| ---: | ---: | ---: | ---: |
| 8 | 2.923 | 2.915 | 0.3% |
| 12 | 3.991 | 3.722 | 6.7% |
| 16 | 3.471 | 3.334 | 4.0% |
| 32 | 4.037 | 3.835 | 5.0% |

## Experiments excluded

- Specializing the narrow GEMM to omit tail checks for full K stripes increased B16 FFN key from 23.48 to 25.57 µs and B32 from 25.33 to 28.18 µs. Vectorizing the output stage or converting even and odd weight bytes separately gave no consistent gain.
- Four-column GEMV across all aligned shapes increased B4 and B8 latency. Using a specialization constant for the column count also increased sustained B8 latency from 2.918 to 3.101 ms even with two columns selected. A separately compiled variant avoids the regression.
- Replacing the banded workgroup order with direct coordinates for FP16 CM2 128×64 and three-way projections yielded mixed results. At B128 the attention output fell from 26.36 to 25.76 µs but FFN key rose from 54.16 to 54.80 µs and FFN value from 59.60 to 60.14 µs.
- Moving the second K tile of FP16 rank-out by four rows and deferring the B256 RKV barrier gave no end-to-end gain. The median was 8.157 versus 8.124 ms at B128 and 12.577 versus 12.529 ms at B256.
- Using a stride of 66 with a gap between the two 32-column halves of WKV state gave 33.70 µs at FP16 B128 versus 33.67 µs for stride 68. The original layout remains in use.

## Correctness

- The final build validated all 129 SPIR-V modules. Default, `RWKV_VULKAN_DISABLE_COOP2=1` and `RWKV_VULKAN_DISABLE_COOP=1` each passed all 21 runnable CTest cases. Each tier skipped `rwkv_miss_model_test`, `rwkv_mtp_test` and `rwkv_mtp_k6_test`.
- Each tier also passed 576 exact W8A16 projections, 36 bitwise GEMV comparisons including 64 and 72 output columns, four residual comparisons, 11 exact FP16 KN projections, 18 rank-in and six rank-out comparisons, and 20 bitwise WKV state and output comparisons. Each model passed 13 bitwise prefill replay comparisons of logits and recurrent state on each tier.
- On the default tier, W8A16 and FP16 each matched the control byte for byte across 2,223 rows of 65,536 logits and three 64-token greedy runs. The logit comparison used batches 1, 4, 8, 12, 16, 32, 34, 64, 128 and 256 with 32-token prompts and three decode steps, plus prompts of 13, 32 and 1,024 tokens for the greedy runs.
- CUDA Release reproduced all 192 greedy tokens per model. FP16 had four argmax differences, all exact ties on CUDA. W8A16 had seven, including five CUDA ties. The largest CUDA logit gap on a W8A16 disagreement was 0.0078125. Maximum and mean absolute errors against CUDA were 0.10177 and 0.004293 for FP16 and 0.08008 and 0.004160 for W8A16. The control had the same differences.
- The Vulkan application link still warns that `libtrantor` needs `libcrypto.so.3` while `libcrypto.so.4` is also linked. The build and tests completed.

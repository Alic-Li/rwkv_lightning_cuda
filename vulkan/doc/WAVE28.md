# Wave 28 decode measurements

2026-12-27 · NVIDIA RTX PRO 6000 Blackwell Workstation Edition · PCI `0000:01:00.0`

## Decode latency

The control is `d27ea14`. All three builds used Release mode with state tuning disabled. CUDA targeted SM 120. The benchmark used the [same 2.9B model](WAVE20.md), freshly quantized W8A16 weights, default graphs, a 32-token prompt, seed 1380668983 and `--cmix-sparse off`. We checked GPU utilization before and after each process. Every entry is a median of three processes in milliseconds per decode step. The batch order within each model follows the tables.

### Sustained decode

A temporary build of `tools/bench_model.cpp` changed only the warmups to ten and the timed steps to 100. The first comparison alternated the order of Vulkan and CUDA between pairs.

| Mode | Batch | Wave 28 ms | CUDA ms | Time above CUDA |
| --- | ---: | ---: | ---: | ---: |
| W8A16 | 1 | 2.370 | 2.436 | -2.7% |
| W8A16 | 4 | 2.666 | 2.837 | -6.0% |
| W8A16 | 8 | 2.956 | 2.886 | +2.4% |
| W8A16 | 12 | 3.622 | 2.959 | +22.4% |
| W8A16 | 16 | 3.289 | 3.033 | +8.4% |
| W8A16 | 32 | 3.811 | 3.573 | +6.7% |
| W8A16 | 64 | 4.855 | 4.551 | +6.7% |
| W8A16 | 128 | 6.645 | 5.929 | +12.1% |
| W8A16 | 256 | 11.744 | 10.627 | +10.5% |
| FP16 | 1 | 4.167 | 3.960 | +5.2% |
| FP16 | 4 | 4.530 | 4.282 | +5.8% |
| FP16 | 8 | 5.125 | 4.359 | +17.6% |
| FP16 | 16 | 5.469 | 4.475 | +22.2% |
| FP16 | 32 | 5.841 | 4.737 | +23.3% |
| FP16 | 64 | 6.353 | 5.253 | +20.9% |
| FP16 | 128 | 8.014 | 6.418 | +24.9% |
| FP16 | 256 | 12.525 | 8.986 | +39.4% |

W8A16 B1 and B4 beat CUDA in all three pairs. B8 trailed by 2.4% over 100 steps, with individual Vulkan times of 2.953, 2.956 and 3.202 ms. B12 had the largest W8A16 gap at 22.4%. FP16 B128 and B256 still took 24.9% and 39.4% longer than CUDA.

The following comparison paired the two Vulkan builds directly, also alternating their order. It used its own batch list. A positive drop means lower latency.

| Mode | Batch | Control ms | Wave 28 ms | Latency drop |
| --- | ---: | ---: | ---: | ---: |
| W8A16 | 8 | 2.939 | 2.933 | 0.2% |
| W8A16 | 12 | 3.738 | 3.646 | 2.5% |
| W8A16 | 16 | 3.290 | 3.319 | -0.9% |
| W8A16 | 32 | 3.770 | 3.846 | -2.0% |
| W8A16 | 64 | 4.915 | 4.949 | -0.7% |
| W8A16 | 128 | 6.729 | 6.735 | -0.1% |
| W8A16 | 256 | 11.940 | 11.991 | -0.4% |
| FP16 | 1 | 4.328 | 4.181 | 3.4% |
| FP16 | 4 | 4.538 | 4.486 | 1.1% |
| FP16 | 64 | 6.420 | 6.388 | 0.5% |
| FP16 | 128 | 8.083 | 8.322 | -3.0% |
| FP16 | 256 | 12.662 | 12.636 | 0.2% |

W8A16 B12 and FP16 B1 improved in all three pairs. The FP16 B128 result went in the opposite direction to the rank-out kernel measurement. The control took 8.059, 8.193 and 8.083 ms. Wave 28 took 8.183, 8.790 and 8.322 ms. W8A16 B16 and B32 also ran slower, although neither uses the changed GEMVs or CoopMat1 rank-out during decode. They do use CoopMat1 rank-out during prompt processing.

We repeated the comparison with W8A16 B16 and B32 and FP16 B128 only, starting with Wave 28 and alternating order. The three-pair medians changed from 3.250 to 3.246 ms, 3.779 to 3.772 ms and 8.456 to 8.263 ms respectively. The B128 samples ranged from 8.059 to 8.645 ms on the control and from 7.995 to 8.810 ms on Wave 28. The rank-out improvement is visible in the profile. These runs do not establish a consistent end-to-end speedup at B128.

### Short sweep

The standard benchmark uses three warmups and ten timed steps. Vulkan and CUDA alternated order between pairs. The Vulkan control ran separately.

| Mode | Batch | Control | Wave 28 | CUDA | Vulkan latency drop | Time above CUDA |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| W8A16 | 1 | 2.361 | 2.372 | 2.436 | -0.5% | -2.6% |
| W8A16 | 4 | 2.643 | 2.647 | 2.838 | -0.2% | -6.7% |
| W8A16 | 8 | 2.897 | 2.889 | 2.886 | 0.3% | +0.1% |
| W8A16 | 12 | 3.553 | 3.490 | 2.957 | 1.8% | +18.0% |
| W8A16 | 16 | 3.276 | 3.262 | 3.036 | 0.4% | +7.5% |
| W8A16 | 32 | 3.724 | 3.728 | 3.572 | -0.1% | +4.4% |
| W8A16 | 64 | 4.840 | 4.814 | 4.544 | 0.5% | +5.9% |
| W8A16 | 128 | 6.634 | 6.641 | 5.850 | -0.1% | +13.5% |
| W8A16 | 256 | 11.827 | 11.627 | 10.430 | 1.7% | +11.5% |
| FP16 | 1 | 4.315 | 4.153 | 3.960 | 3.7% | +4.9% |
| FP16 | 4 | 4.437 | 4.458 | 4.280 | -0.5% | +4.2% |
| FP16 | 8 | 5.095 | 5.085 | 4.333 | 0.2% | +17.4% |
| FP16 | 16 | 5.521 | 5.639 | 4.469 | -2.1% | +26.2% |
| FP16 | 32 | 6.026 | 6.077 | 4.737 | -0.8% | +28.3% |
| FP16 | 64 | 6.524 | 6.572 | 5.252 | -0.7% | +25.1% |
| FP16 | 128 | 8.202 | 8.180 | 6.416 | 0.3% | +27.5% |
| FP16 | 256 | 12.793 | 12.759 | 8.881 | 0.3% | +43.7% |

The short sweep gave a 3.7% drop in FP16 B1 and a 1.8% drop in W8A16 B12. FP16 B16 took 2.1% longer. It ranged from 5.529 to 5.797 ms on Vulkan. Neither the KN single-row kernel nor the CoopMat1 rank-out kernel is used for the B16 decode projections on this device. The W8A16 B16 and B32 short results changed by less than 0.5%.

FP16 prefill for 1,024 tokens took 72.662 ms on Vulkan and 80.010 ms on CUDA, a 9.2% reduction. Both used eight chunks of 128, one warmup and three timed repetitions. The historical CUDA reference was 82.80 ms.

## Changes

- At W8A16 B12 the four-column GEMV unpacks signed bytes with `unpack8` and converts them directly to FP32. Every int8 value has an exact FP32 representation. The five-chunk stripe, even and odd sums, subgroup reduction and scale remain unchanged. The two-column and generic paths keep the existing conversion. Their shared SPIR-V matched the control byte for byte, and the four-column variant requires no new SPIR-V capability. In three alternating 100-step runs on B12, B16 and B32, the B12 times were 3.577, 3.573 and 3.569 ms versus 3.657, 3.652 and 3.672 ms for the control.
- The CoopMat1 rank-out pipeline can skip scalar tails when both output dimensions are multiples of 64, all active ranks are multiples of 32 and all participating buffers have 16-byte alignment. This includes the fourth projection's residual inputs. The host checks every group before selecting the specialization. Partial tiles still use bounds checks, and odd counts of 32-wide K tiles keep their final iteration.
- The same CoopMat1 shader now assigns the gate and residual to the first two Z indices. The three-group version starts with the gate. No other group reads their outputs. The earlier [Wave 25 experiment](WAVE25.md) combined gate scheduling with prefetching, which remains disabled. With complete tiles specialized, moving these groups earlier reduced the B256 rank-out average from 23.96 to 23.10 µs. The median over three 100-step trials went from 12.744 to 12.535 ms. At B128, the corresponding medians were 8.326 and 8.061 ms, including a 10.942 ms sample with the new order.
- FP16 KN GEMV now stages a complete single-row split in shared memory under the same alignment and size conditions as the four-row path. Each participating lane fetches a vector of four activations. One barrier covers up to 512 K elements. Workgroups still have 128 threads and handle 512 output columns. The K partitions, FP32 FMA order and FP32 partial storage stay unchanged.

### Kernel measurements

Separate runs with `RWKV_VULKAN_PROFILE=1` measured average microseconds per dispatch. The profiler adds barriers and disables graph replay. The rank-out averages include 32 prompt calls alongside 416 decode calls.

| Mode | Batch | Kernel | Control µs | Wave 28 µs |
| --- | ---: | --- | ---: | ---: |
| W8A16 | 8 | Two-column GEMV | 12.60 | 12.64 |
| W8A16 | 12 | Four-column GEMV | 15.29 | 14.57 |
| W8A16 | 16 | RKV | 19.12 | 19.05 |
| W8A16 | 32 | RKV | 20.03 | 20.03 |
| FP16 | 1 | FFN value | 37.39 | 35.62 |
| FP16 | 4 | FFN value | 37.18 | 37.20 |
| FP16 | 64 | Rank-out | 12.04 | 11.45 |
| FP16 | 128 | Rank-out | 16.38 | 14.73 |
| FP16 | 256 | Rank-out | 24.12 | 23.12 |
| FP16 | 128 | WKV | 33.76 | 33.76 |
| FP16 | 256 | RKV | 58.44 | 58.47 |

## Experiments

- At FP16 B256, a 128×256 RKV tile halved the workgroup count while preserving the three K partitions. Average RKV time rose from 58.44 to 79.20 µs. The 128×128 tile remains in use.
- Using signed unpacking on all W8A16 GEMVs increased B8 FFN key from 21.47 to 25.02 µs and B12 from 25.54 to 31.93 µs. Extending the four-column path with signed unpacking to B8 increased ordinary GEMVs from 12.60 to 13.03 µs.
- One subgroup per paired GEMV workgroup increased B8 from 12.60 to 12.73 µs and B12 from 15.29 to 15.74 µs. Reducing the narrow GEMM prefetch depth from four to three increased B32 FFN key from 24.69 to 27.06 µs.
- Reading activations directly from device memory increased W8A16 RKV from 19.12 to 31.06 µs at B16 and from 20.03 to 35.53 µs at B32. Alternating between two shared buffers eliminated a barrier inside the loop but increased ordinary narrow projections from 17.19 to 18.14 µs at B16 and from 17.35 to 18.35 µs at B32. Both retain the original staging and barriers.
- Moving WKV state stores ahead of the final variance barrier changed FP16 B128 from 33.78 to 33.84 µs and B256 from 83.25 to 83.14 µs. The original timing of the stores remains in use.
- Loading ten FP16 NK weight vectors ahead increased B4 RKV from 29.63 to 31.87 µs. The median B4 latency over three 100-step pairs rose from 4.525 to 4.604 ms. B1 changed from 4.167 to 4.163 ms. The NK kernels remain unchanged.

## Correctness and compatibility

- All 131 SPIR-V variants passed validation. Default, `RWKV_VULKAN_DISABLE_COOP2=1` and `RWKV_VULKAN_DISABLE_COOP=1` each passed 21 runnable CTest cases. Each tier skipped `rwkv_miss_model_test`, `rwkv_mtp_test` and `rwkv_mtp_k6_test`.
- Every tier also passed 25 exact KN projections, 24 rank-in and 20 rank-out comparisons, 576 W8A16 projections, 36 bitwise GEMV comparisons, four W8A16 residual comparisons and 20 bitwise WKV output and state comparisons. The new rank-out cases alternate aligned widths with partial tiles for both the three-group path and the four-group residual. They also exercise a 40-element rank and a bias offset by one half. The new KN cases cover the split size limit and tails for a single row.
- Both models passed all 13 bitwise prefill replay comparisons of logits and recurrent state per tier. The default Vulkan build matched the control byte for byte on 2,223 rows of 65,536 logits and 192 greedy tokens per model using the [Wave 26 protocol](WAVE26.md).
- CUDA Release matched all 192 greedy tokens per model. FP16 argmax differed on four of the 2,223 rows, all exact ties on CUDA. W8A16 differed on seven rows including five CUDA ties. The two other rows had a maximum CUDA gap of 0.0078125. Maximum and mean absolute differences against CUDA were 0.10177 and 0.004267 for FP16 and 0.09375 and 0.004187 for W8A16. The Vulkan control had identical differences against this CUDA run.
- A separate temporary build forced the 128-byte push constant fallback and disabled the compact rank-in grid. All 25 KN, 24 rank-in and 20 rank-out cases passed on each tier.
- The Vulkan application still links with a warning about `libcrypto.so.3` required by `libtrantor` alongside `libcrypto.so.4`. All builds and tests completed on the GPU named above.

# Wave 24 decode measurements

2026-12-27 · NVIDIA RTX PRO 6000 Blackwell Workstation Edition · PCI `0000:01:00.0`

## End-to-end results

The control is `5ba9bac`, using the [Wave 22 model](WAVE22.md) and a fresh W8A16 quantization of the same weights. Each timing is the median of three fresh processes in milliseconds per decode step. The Vulkan and CUDA runs alternated order between pairs. Each used default graphs, 32 prompt tokens, seed 1380668983, three warmups and ten timed steps with `--cmix-sparse off`. The batch lists match the table, including B12 for W8A16. GPU utilization was checked before and after each process.

| Mode | Batch | Control | Wave 24 | CUDA | Vulkan latency drop | Time above CUDA |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| W8A16 | 1 | 2.416 | 2.361 | 2.434 | 2.3% | -3.0% |
| W8A16 | 4 | 2.879 | 2.704 | 2.833 | 6.1% | -4.6% |
| W8A16 | 8 | 3.629 | 3.113 | 2.883 | 14.2% | +8.0% |
| W8A16 | 12 | 4.734 | 3.975 | 2.956 | 16.1% | +34.4% |
| W8A16 | 16 | 4.146 | 3.421 | 3.031 | 17.5% | +12.9% |
| W8A16 | 32 | 4.002 | 3.974 | 3.568 | 0.7% | +11.4% |
| W8A16 | 64 | 5.145 | 5.037 | 4.539 | 2.1% | +11.0% |
| W8A16 | 128 | 6.931 | 6.888 | 5.854 | 0.6% | +17.7% |
| W8A16 | 256 | 11.933 | 11.900 | 10.440 | 0.3% | +14.0% |
| FP16 | 1 | 4.370 | 4.320 | 3.959 | 1.1% | +9.1% |
| FP16 | 4 | 4.535 | 4.467 | 4.280 | 1.5% | +4.3% |
| FP16 | 8 | 5.226 | 5.074 | 4.357 | 2.9% | +16.5% |
| FP16 | 16 | 5.654 | 5.619 | 4.474 | 0.6% | +25.6% |
| FP16 | 32 | 6.163 | 6.116 | 4.735 | 0.8% | +29.2% |
| FP16 | 64 | 6.866 | 6.870 | 5.254 | -0.1% | +30.8% |
| FP16 | 128 | 8.366 | 8.259 | 6.427 | 1.3% | +28.5% |
| FP16 | 256 | 13.386 | 13.244 | 8.844 | 1.1% | +49.8% |

W8A16 B1 and B4 were faster than CUDA in each pair. B8 and B16 improved over the control but still trailed CUDA by 8.0% and 12.9%. Other batches and FP16 remain behind. Small changes in the larger batches are within the observed run-to-run variation. FP16 B64 had a slower third run at 8.123 ms, included in the median.

The FP16 prefill check took 72.358 ms for 1,024 tokens in eight 128-token chunks with one warmup and three timed runs. The historical CUDA reference was 82.80 ms. Only decode had a fresh CUDA timing in this comparison.

## Implementation

- The aligned NK GEMV computes two adjacent columns from each four-row block of activations. Lanes issue five weight loads per column before the dot products. The even and odd accumulators swap roles at each 2,560-element stripe boundary to preserve the same FP32 order across long rows. Eligibility requires full groups of four rows, no Split-K, aligned addresses, N divisible by eight, K divisible by 2,560, and a 32-lane cooperative device. Other shapes retain the original GEMV. With profiling enabled, B8 generic projections went from 14.77 to 13.54 µs and FFN key with ReLU² from 27.64 to 25.55 µs.
- At B16 two subgroups stage adjacent K tiles in shared memory and consume the same activations with two different bands of weights. Each workgroup covers 16×32 and the original split boundaries are unchanged. RKV went from 23.54 to 19.44 µs, FFN key from 25.59 to 23.32 µs and other narrow projections from 19.63 to 17.13 µs. A wider 16×64 variant increased end-to-end time to 3.82 ms. Reducing the prefetch depth to two made B16 and B32 slower.
- The one-token WKV kernel keeps a column of recurrent state per invocation through B16 on devices with subgroup size 32 and at least 144 bytes of push constant space. Each row is accessed by neighboring lanes. Larger batches keep the shared transpose and vectorized transfers. In a three-run comparison on top of the projection changes, W8A16 B8 fell from 3.272 to 3.104 ms and B16 from 3.525 to 3.410 ms. The 64-thread workgroup and recurrence order are unchanged.

## Experiments excluded from the final timings

- Folding six partial planes into residual normalization removed 403 dispatches in the profiled B16 run. In three uninstrumented trials the median increased from 3.514 to 3.568 ms. The existing four-plane path remains in place.
- Packing WKV coefficients with subgroup shuffles added implementation complexity for a small benefit. The large-batch register-only state path took 34.84 µs at B128 against 33.82 µs for the original shared transpose.
- Increasing the CM2 K tile to 128 on aligned FP16 B128 projections increased latency to 9.007 ms. FFN key and value grew to 70.71 and 74.41 µs respectively.
- Using 128 threads instead of 256 for the 32×128, 64×128 and 128×64 CM2 variants increased FP16 B128 to 10.375 ms. The original group sizes remain in place.

## Correctness

All 128 shader variants passed SPIR-V validation. The default, CoopMat1 and non-cooperative tiers each passed 21 CTests. The same three model-dependent cases were skipped on each tier. All tests used the NVIDIA device above. The three tiers were selected by runtime flags on this card.

Per tier, the optional tests passed 576 exact W8A16 projections, four bitwise residual comparisons, 11 exact FP16 projections, 18 GEMV comparisons and 20 WKV output and state comparisons. The GEMV tests exercise the paired kernel only when supported. They cover four, eight and twelve rows with K of 2,560, 5,120 and 10,240, with and without ReLU². Both models passed all 13 steps of logits and state replay on each tier.

On the default tier the two models each reproduced the control byte for byte across 2,223 full logits rows of 65,536 values and 192 greedy tokens. The checks used batches 1, 4, 8, 12, 16, 32, 34, 64, 128 and 256 with a 32-token prompt and three forced decode steps, followed by three independent 64-token greedy continuations from prompts of length 13, 32 and 1,024.

The fresh CUDA comparison used identical inputs. Both modes matched CUDA on all 192 greedy tokens per model. Full logits differed from CUDA, including some top-token choices. The tie column counts disagreements where at least one backend gave both candidate tokens the same maximum logit.

| Mode | Matching argmax rows | Disagreements with ties | Mean absolute error | Maximum absolute error |
| --- | ---: | ---: | ---: | ---: |
| W8A16 | 2,215 / 2,223 | 7 / 8 | 0.004115 | 0.078125 |
| FP16 | 2,219 / 2,223 | 2 / 4 | 0.004253 | 0.132826 |

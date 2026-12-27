# Wave 33 · W8A16 GEMV for partial groups of four

2026-12-27 · RTX PRO 6000 Blackwell Workstation Edition · PCI `0000:01:00.0`

The control is [Wave 32](WAVE32.md), `1b0435e`. Tests used the same 2.9B weights, a fresh W8A16 quantization, default graphs, no sparse FFN, 32 prompt tokens and seed 1380668983. Long runs used ten warmups and 100 synchronous steps per batch. The three-pair comparisons alternate A/B, B/A, A/B and use the median of three process medians.

## Selected path

The aligned NK GEMV path assigns four rows to a workgroup. At B5–7 and B9–11, the previous last group clamped out-of-range activation reads to the last valid row and computed all four dots. The tail variants now select one, two, three or four rows once per workgroup, outside the K loop. They fetch, accumulate and store only valid rows. Complete groups still swap even and odd sums at each 2,560-element stripe. Partial groups still use one running sum. Host routing, the generic GEMV fallback and all FP16 model shaders are unchanged. Both cooperative tiers can use the changed path.

An initial version also changed the generated code for complete batches and regressed B8 by 6.5%. The final shader gives the non-tail variants their original argument-free function and constant trip count. Both non-tail binaries match Wave 32 byte for byte. The two tail binaries match the faster experimental build.

The following dispatch averages in µs come from separate W8A16 runs with `RWKV_VULKAN_PROFILE=1`. The two-column kernel handles FFN key at all six affected batches. Other eligible projections use two columns at B5–7 and four at B9–11.

| Batch | Key control | Key new | Other control | Other new |
| ---: | ---: | ---: | ---: | ---: |
| 5 | 22.04 | 21.75 | 17.99 | 17.49 |
| 7 | 22.57 | 21.50 | 18.08 | 17.12 |
| 9 | 27.56 | 23.66 | 15.23 | 15.40 |
| 11 | 27.67 | 25.45 | 15.61 | 15.30 |

## W8A16 decode against Wave 32

| Batch | Control ms | Vulkan ms | Latency reduction |
| ---: | ---: | ---: | ---: |
| 1 | 2.375 | 2.382 | -0.3% |
| 4 | 2.654 | 2.646 | +0.3% |
| 5 | 2.876 | 2.802 | +2.6% |
| 6 | 2.954 | 2.851 | +3.5% |
| 7 | 3.066 | 2.974 | +3.0% |
| 8 | 2.968 | 2.969 | <0.1% slower |
| 9 | 3.584 | 3.379 | +5.7% |
| 10 | 3.713 | 3.497 | +5.8% |
| 11 | 3.772 | 3.634 | +3.7% |
| 12 | 3.636 | 3.643 | -0.2% |
| 13 | 3.278 | 3.299 | -0.7% |
| 16 | 3.237 | 3.225 | +0.4% |
| 32 | 3.766 | 3.686 | +2.1% |

B5 process medians were 2.876, 2.865 and 2.885 ms for the control and 2.802, 2.797 and 3.082 ms for the candidate. The third pair regressed. B6 and B9–11 improved in all three pairs. The B8 median difference was less than 0.001 ms.

## W8A16 decode against CUDA Release, SM 120

| Batch | Vulkan ms | CUDA ms | Time above CUDA |
| ---: | ---: | ---: | ---: |
| 1 | 2.368 | 2.436 | -2.8% |
| 4 | 2.651 | 2.835 | -6.5% |
| 5 | 2.803 | 2.843 | -1.4% |
| 6 | 2.876 | 2.844 | +1.1% |
| 7 | 2.947 | 2.870 | +2.7% |
| 8 | 2.974 | 2.887 | +3.0% |
| 9 | 3.340 | 2.909 | +14.8% |
| 10 | 3.483 | 2.935 | +18.7% |
| 11 | 3.641 | 2.945 | +23.6% |
| 12 | 3.640 | 2.959 | +23.0% |
| 13 | 3.306 | 2.975 | +11.1% |
| 16 | 3.232 | 3.034 | +6.6% |
| 32 | 3.786 | 3.572 | +6.0% |

These sweeps run independently with profiling disabled. Only B5–7 and B9–11 use the changed shader in this model. Differences elsewhere show run-to-run variation.

### Sensitivity to batch order

A second three-pair run visited the following batches in descending order. The benchmark resets the random seed for every batch, so inputs at a given batch size stay the same. B1, B4 and B5 were faster than CUDA in both sweeps. B6 changed sides. B16 and B32 still trail CUDA and use unchanged shaders.

| Batch | Vulkan ms | CUDA ms | Time above CUDA |
| ---: | ---: | ---: | ---: |
| 32 | 3.636 | 3.570 | +1.9% |
| 16 | 3.195 | 3.037 | +5.2% |
| 11 | 3.617 | 2.947 | +22.7% |
| 10 | 3.483 | 2.937 | +18.6% |
| 9 | 3.374 | 2.912 | +15.9% |
| 8 | 2.965 | 2.889 | +2.6% |
| 7 | 2.996 | 2.865 | +4.6% |
| 6 | 2.813 | 2.852 | -1.3% |
| 5 | 2.733 | 2.843 | -3.9% |
| 4 | 2.633 | 2.843 | -7.4% |
| 1 | 2.407 | 2.435 | -1.1% |

## FFN within graph replay

For zero-based layers 3, 11, 19 and 27, the interval begins after the CMix input normalization and ends after the next layer's TMix input normalization. This includes key, ReLU², value, any separate reduction and the next residual, normalization and mix. A temporary Vulkan build recorded eight compute timestamps on existing dependency boundaries per replay. The CUDA reference uses kernel end timestamps in the earlier [Nsight Systems trace](DECODE_PROFILE_20261227.md). Each cell is the median of the four-layer mean across 20 Vulkan replays or ten CUDA replays. The tools affect scheduling differently, so these timings identify candidates for investigation.

| Model | Batch | Vulkan µs/layer | CUDA µs/layer |
| --- | ---: | ---: | ---: |
| W8A16 | 16 | 47.20 | 44.72 |
| W8A16 | 32 | 50.10 | 51.62 |
| FP16 | 128 | 119.78 | 86.10 |

## Experiments excluded

- Keeping the original 64-element FP16 split boundaries while reading 32 K elements per iteration raised B128 key/value time from 54.08/59.52 to 89.12/63.34 µs. Step latency was 10.789 ms. The 64×64, 64×128 and 128×128 alternatives with the original split count took 8.191, 8.451 and 9.635 ms respectively at B128. All three increased FFN value time. The 128×128 run also had a B96 outlier at 14.799 ms.
- A 64-thread W8A16 kernel for six aligned FP32 partial planes retained the pairwise reduction order. At B16 and B32, time per dispatch fell from 4.17/4.60 to 2.93/3.15 µs. Full steps changed from 3.173/3.755 to 3.178/3.733 ms across three pairs. The gain was inconsistent.
- A separate 64-thread preactivated rank-in reduction for aligned two- and four-plane inputs lowered the B32 W8A16 dispatch average from 4.80 to 3.56 µs. In three pairs B32 step latency rose from 3.666 to 3.768 ms for W8A16 and from 5.578 to 5.702 ms for FP16. Both models matched all 2,223 standard logit rows and all 192 greedy tokens against the control.
- When measuring rank-out, resetting the Vulkan profiler after warmup excludes prompt calls. This matters when the candidate and control use different pipelines for prefill. With two successive K fragments per loop and a single 16-row output band extended through B128, the W8A16 B128 decode-only average went from 10.90 to 11.06 µs. At B48 it fell from 9.25 to 7.11 µs. This trial included the rank-in experiment above.
- Computing two 16-row bands per subgroup reused one weight fragment for both. This increased W8A16 rank-out from 7.07 to 8.08 µs at B32 and 6.95 to 8.95 µs at B47. Simply extending the unmodified single-band kernel to 48–96 rows lowered B48 dispatch time to 7.58 µs but increased step time at all eight tested batches for both models. The single-band path still ends at 47.
- An alternative WKV state transpose swapped the four-column halves of each eight-column vector in columns 32–63 and changed the row stride from 68 to 65 half pairs. This spread the transpose addresses across 32 banks in a simple address model. FP16 B128 remained at 33.82 µs. The original shared layout remains in place.
- A per-row test inside the W8A16 GEMV loop skipped out-of-range activation loads and dots. The four-column projection at B9 rose from 15.23 to 24.49 µs. Step latency reached 4.841 ms.

## Verification

- All 141 SPIR-V modules passed validation. Default, `RWKV_VULKAN_DISABLE_COOP2=1` and `RWKV_VULKAN_DISABLE_COOP=1` each passed 21 CTests and skipped `rwkv_miss_model_test`, `rwkv_mtp_test` and `rwkv_mtp_k6_test`. The pre-existing libtrantor linker warning about libcrypto.so.3 and libcrypto.so.4 persists.
- Each tier passed 108 bitwise GEMV comparisons including all tail lengths, both column widths, ReLU² and output guards. Each also passed 2,136 exact W8A16 projections, four residual comparisons, 29 FP16 KN, 24 rank-in, 48 rank-out and 20 bitwise WKV state and output comparisons.
- The default tier matched Wave 32 byte for byte on 2,223 standard rows and 4,088 additional rows of 65,536 logits, and all 192 standard greedy tokens. Inputs follow [Wave 30](WAVE30.md#verification).
- The additional 4,088 rows also matched the control byte for byte with CoopMat2 disabled. All 13 W8A16 prefill replay comparisons of logits and recurrent state passed bitwise on every tier.
- Against CUDA the 192 standard greedy tokens matched. The standard 2,223 rows had six argmax differences, including four CUDA ties. The largest CUDA gap was 0.0078125. Maximum and mean absolute errors were 0.08008 and 0.004180. The 4,088 extra rows had 18 argmax differences including seven CUDA ties, with a maximum CUDA gap of 0.015625. All 192 rows at B5–7 and B9–11 in this forced-input check agreed on argmax.
- A separate greedy check used 32-token random prompts from `std::mt19937(1380668983u)` modulo vocabulary size, in batch order 5, 6, 7, 9, 10, 11. Each sequence selected the first maximum logit and fed its own token back for 32 predictions. All 1,536 rows of 65,536 logits and all selected tokens matched Wave 32 byte for byte. Against CUDA, 46 of 48 sequences matched in full. One sequence at B5 first differed on prediction three and one at B9 on prediction four. Both were exact ties on Vulkan with CUDA gaps of 0.00390625 and 0.0078125 respectively. Both Vulkan versions made the same choices. Later tokens in those sequences have different input histories.

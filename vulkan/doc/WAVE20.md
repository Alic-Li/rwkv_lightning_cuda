# Wave 20 Vulkan measurements

2026-12-27 · NVIDIA RTX PRO 6000 Blackwell Workstation Edition · PCI `0000:01:00.0` · 2.9B `rwkv7-g1m-2.9b-dsh-zh-v3-merged.pth` and its W8A16 quantization

## End-to-end latency

All times are milliseconds, lower is better. The baseline binaries were saved after the dead-code cleanup and before kernel changes. They were rerun after idle GPU memory use changed from 26,371 to 366 MiB. The table uses runs with the latter footprint, with 0% utilization verified before and after each benchmark. The original 26,371 MiB baseline was 5.992, 6.624, 9.187 and 89.312 ms respectively.

| Workload | Baseline Vulkan | Final Vulkan | Latency drop | CUDA rerun | [CUDA reference](HANDOFF_GPT63_ASTRA.md) |
| --- | ---: | ---: | ---: | ---: | ---: |
| W8A16 decode B=16 | 5.832 | 5.215 | 10.6% | 3.033 | 3.03 |
| W8A16 decode B=32 | 6.370 | 5.215 | 18.1% | 3.566 | 3.57 |
| FP16 decode B=128 | 8.930 | 8.276 | 7.3% | 6.429 | 6.35 |
| FP16 prefill 1024 | 85.579 | 73.168 | 14.5% | 83.873 | 82.80 |

Both benchmarks used `--cmix-sparse off`, seed 1380668983 and normal graph settings. Decode used `rwkv_model_bench` with a 32-token prompt, three warmups and ten repeats. Prefill used the unchanged `rwkv_prefill_bench` with eight 128-token chunks, one warmup and three timed repeats. Three fresh final Vulkan processes reported medians of 73.168, 72.888 and 73.203 ms. The table uses their median. The decode workloads still trail CUDA.

## What changed

- Audited source, build rules and dispatch sites with `git grep --untracked`. Removed 14 obsolete shaders, inactive tile choices, cache entries and the 64×64 CM2 rank-out build variant. Kept the standalone GEMM pair referenced by `gemm.cpp` and the disabled diagnostic dequantization override. The common RKV push-constant layout stays at 96 bytes. Folding shift updates into the mix kernels removed a fifteenth shader.
- Aligned NK W8A16 projections use a 16×64 or 32×64 CoopMat1 tile, including the three RKV projections. Shared memory is double buffered. The K partition and integer conversion are unchanged. Unaligned shapes and other layouts retain their prior dispatch choices.
- Eligible FP16 rank-in borrows the idle FFN buffer, allowing independent work before the barrier that makes RKV results visible. Rank-out stages its four fragments per subgroup together. Single-token WKV stores K pairs in shared memory. Layer zero writes its V result directly to the persistent buffer.
- At 128 rows, eligible four-way Split-K reductions run inside the following add and layer norm. The same FP32 pairwise tree and intermediate FP16 rounding are preserved. Other split counts use the original reducer.
- Uniform prefill assigns each shift update to the invocation that reads its previous value. Long FP16 WKV sequences fold the W0 bias while keeping the original FP16 rounding. The 32-lane split-V path shares packed B/K/W/R vectors and retains the half2 FMA order. The coefficient staging design was informed by [llama.cpp WKV7](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-vulkan/vulkan-shaders/wkv7.comp) and [web-rwkv time mix](https://github.com/cryscan/web-rwkv/blob/main/src/shaders/time_mix_v7.wgsl). No external shader source was imported.
- A synchronous 128-token, single-sequence prefill can replay commands in the same workspace. A warmup populates scratch addresses. Changed buffer identities invalidate the slot. A short tail or decode releases it. Token IDs are refreshed on every replay.

## Validation

- All 15 build and CTest batches passed 21 runnable tests per tier, including the cleanup and final builds. The three existing skips per tier were `rwkv_miss_model_test`, `rwkv_mtp_test` and `rwkv_mtp_k6_test`. The final 121 shader variants passed `spirv-val`. The standalone Vulkan library and CUDA executable also built. The main Vulkan executable still links with a system warning about libtrantor requiring libcrypto.so.3 alongside libcrypto.so.4.
- [Optional tests](../README.md#build--test) cover 164 W8A16 projection cases per tier, including empty trailing splits, RKV and ReLU². The model replay test compares full logits, shift, WKV and elapsed buffers bitwise across 13 steps using reused and fresh workspaces. It includes a 17-token tail, recapture and decode. FP16 and W8A16 each passed all 13 steps on all three tiers.
- The separate full-model comparison used `std::mt19937 rng(1380668983u)` and `rng() % vocab` with one continuous RNG stream per model. For batches 1, 4, 8, 12, 16, 32, 34 and 128 it saved one 32-token prefill and three random decode steps. It then saved the first logits of three greedy runs with prompt lengths 13, 32 and 1024. This yields 943 rows of 65,536 logits per precision. All bytes and all three 64-token greedy sequences per precision matched the saved Vulkan baseline.
- Against CUDA, both modes matched 941/943 argmax decisions and all 192 greedy tokens per mode. W8A16 max/mean absolute logit differences were 0.0625/0.004043. Both differences in argmax were ties in CUDA. FP16 max/mean differences were 0.084629/0.004313. One argmax difference was a CUDA tie, the other had a 0.00390625 margin. These differences were present before optimization. This fixed random sample does not establish whether the previous handoff's W8A16 prompt #1 divergence is resolved.

## Profiling notes

GPU timestamp profiling automatically disables command replay. Counts include model load and warmup. Use unprofiled runs for end-to-end timing. The earlier baseline profiles include the larger idle memory footprint, so small per-kernel differences can reflect environmental changes.

| Measurement | Baseline | Final |
| --- | ---: | ---: |
| W8A16 B=16 NK / RKV, µs | 27.57 / 35.79 | 23.45 / 33.76 |
| W8A16 B=32 NK / RKV, µs | 28.06 / 37.34 | 20.07 / 32.06 |
| FP16 B=128 rank-out / one-token WKV, µs | 18.83 / 38.55 | 17.86 / 36.83 |
| FP16 B=128 dispatches / barriers | 7,462 / 17,338 | 6,534 / 15,454 |
| FP16 prefill split-V WKV, µs | 56.09 | 43.91 |
| FP16 prefill dispatches / barriers | 22,004 / 46,480 | 16,916 / 36,240 |

The split-V coefficient packing reduced this kernel from 54.77 to 43.95 µs in successive test builds. The earlier two-token lookahead increased the same kernel to 70.87 µs and was discarded. Changing the FP16 CM2 tile depth to 32 in the tested projections raised decode to 12.64 ms and prefill to 113.00 ms. That change and the alternate 64×128 tile were reverted. Synchronization2 alone did not show a clear gain and was also dropped.

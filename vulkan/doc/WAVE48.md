# Wave 48 · FP16 decode and indexed replay

2026-12-28 · NVIDIA RTX PRO 6000 Blackwell Workstation Edition · driver 620.73.04 · Release

The model is `/mnt/nvme0n1/rwkv7-g1n-7.2b-20261212-ctx65536.pth`. The control is [Wave 47](WAVE47.md). CUDA targets SM 120. The main comparison uses `--cmix-sparse off`, graph replay, one token per sequence per step, synchronous completion and full vocabulary output. MTP, sampling, model loading and host readback are outside the timed loop.

B1–4 beat CUDA under these dense FFN settings. B1 rose from 110.5 to 145.8 tokens/s and B4 from 424.9 to 519.3 over 1,080 measured steps. B5 and above still trail CUDA. The default sparse settings have different arithmetic and timing. See the separate comparison below.

## Dense FFN value

The FFN activation is the FP16 result of squared ReLU. For each K position in [the KN shader](../modeling_rwkv7/kernels/linear/shaders/gemv_f16_kn.comp), a workgroup must load a different row of the 16,384 × 4,096 weight matrix if **any** of its one to four input rows has a nonzero multiplier. When all are exactly zero, every column can reuse the corresponding weight from the first row. This keeps the full sequence of FP32 FMAs, including the operations with zero inputs. The memory traffic depends on the activations. No threshold, token pruning or approximate sparsity is involved.

- Each lane inspects four K positions across the rows. The bitwise OR of their FP32 representations, shifted left by one, tests for ±0 while retaining the magnitude bits of even the smallest nonzero half. A missing row repeats the last valid row. The 512 offsets in shared memory cost 2 KiB. The loop reads its offsets in the original K order.
- The [loader](../modeling_rwkv7/weights/load.cpp) checks BF16 magnitudes in both chunked and mapped uploads. The largest BF16 value below 65,536 is 65,280. A magnitude field of 0x4780 or higher disqualifies the entire model, including infinities and NaNs. This matters because multiplying infinity by zero can produce NaN. This check adds one host read of the FFN value weights at load time. It adds no device copy.
- For finite FP16 operands the smallest possible nonzero exact product has magnitude 2⁻⁴⁸. A zero product cannot change a nonzero FP32 sum. With an initial +0 accumulator and round-to-nearest, adding a signed zero to +0 still produces +0. The [Vulkan float controls](https://docs.vulkan.org/refpages/latest/refpages/source/VkPhysicalDeviceFloatControlsProperties.html) describe device-specific floating point properties. The tests below check actual output and partial bits.
- [Dispatch](../modeling_rwkv7/kernels/linear/projection.cpp) enables this specialization only for verified weights, FP16 output, contiguous KN layout, K=16,384, N=4,096 and one through seven rows on the CM2 tier with Split-K. Generic callers default to unverified weights. The two paths have separate pipeline cache entries. B1–4 still use 32 partitions, B5–7 still use eight. The existing FP32 reductions and final FP16 rounding are unchanged.
- Ordinary and indexed single-token decode opt in. Adapter, quantized and sparse FFN paths retain their previous calculations. A model that defaults to sparse single-row FFN needs `--cmix-sparse off` to exercise this optimization at B1.

In a preliminary B1 test, branching around each zero weight load took 7.79 ms. Selecting the first row at each load took 7.05 ms. Staging the offsets with the activations reduced that to 6.92 ms. A separate trial with one workgroup covering all seven rows took 10.77 ms at B7 with 32 lanes and 16 prefetched weights. B7 took 10.11 ms with shared offsets and the original four-row groups. These are single-process medians from temporary binaries.

## Projection scheduling

[Forward](../modeling_rwkv7/forward/forward.cpp) now records the 4096-wide FP16 RKV projection before rank-in through B256 on CM2 devices with 256-thread workgroups. The two operations have independent outputs. Rank-in borrows the idle FFN hidden buffer only if the full workspace fits. The first rank-in barrier then covers both writes, before rank-out reads V. Indexed decode uses the same schedule, with slot selection in the existing mixing and recurrent operations.

[The barrier policy](../modeling_rwkv7/include/projection.vk.hpp) distinguishes deferring a direct output from deferring a reduction. When rank-in partials come first, the RKV multiply must still supply a barrier even if RKV itself has no reduction. A split RKV multiply always has a barrier before its own reduction. W8A16 keeps its former behavior.

A short trial at B224 measured 25.12 ms when rank-in came first and 24.56 ms when RKV came first. B256 measured 23.81 and 23.48 ms respectively. The local 128×64 projection layouts at B97–128 also received a second trial after the [command buffer fix](WAVE47.md#compute-command-buffers). B112 measured 14.67 ms with both changes against 15.08 ms for the control. The sustained B128 comparison follows below.

The [NVIDIA matrix multiplication guide](https://docs.nvidia.com/deeplearning/performance/dl-performance-matrix-multiplication/index.html) discusses tile reuse and workgroup count. A further 125-variant FFN value sweep varied row, column and K tiles and local versus full tensor slices. The fastest isolated B192 and B256 variants still used the Wave 47 tiles. A trial combining two-plane reductions with layer normalization measured 15.20 ms at B128 against 15.16 ms without fusion. The final version keeps the existing reduction. A transposed FFN key candidate also lost at B160 and B192 despite small gains at B224 and B256.

## Sustained decode

The [replay test](../test/prefill_replay_test.cpp) starts with 32 prompt tokens per row, runs 12 warmups, then measures 1,080 synchronous steps with new deterministic tokens each time. Tokens/s uses the mean. All Vulkan final digests (logits, shift, WKV and elapsed counters) matched Wave 47 for their respective batch and step counts. These end-state checks do not cover every intermediate step.

| Batch | Backend | Median ms | Mean ms | P95 ms | Max ms | Tokens/s |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: |
| 1 | Wave 47 | 9.035 | 9.049 | 9.132 | 10.900 | 110.5 |
| 1 | Wave 48 | 6.839 | 6.857 | 6.938 | 8.678 | 145.8 |
| 1 | CUDA | 8.994 | 8.995 | 8.999 | 9.227 | 111.2 |
| 4 | Wave 47 | 9.396 | 9.415 | 9.554 | 11.372 | 424.9 |
| 4 | Wave 48 | 7.680 | 7.702 | 7.851 | 9.424 | 519.3 |
| 4 | CUDA | 9.351 | 9.352 | 9.360 | 9.583 | 427.7 |
| 128 | Wave 47 | 15.441 | 15.473 | 15.671 | 16.170 | 8,272.5 |
| 128 | Wave 48 | 15.232 | 15.231 | 15.286 | 15.439 | 8,404.0 |
| 128 | CUDA | 13.302 | 13.304 | 13.332 | 13.578 | 9,621.0 |
| 256 | Wave 47 | 24.196 | 24.209 | 24.435 | 24.884 | 10,574.6 |
| 256 | Wave 48 | 23.563 | 23.582 | 23.817 | 24.290 | 10,855.9 |
| 256 | CUDA | 18.614 | 18.614 | 18.656 | 18.874 | 13,753.2 |

The B4 controls were recorded in this round. The other controls come from [Wave 47](WAVE47.md#continuous-decode). These are individual long runs. B1 sustained 31.2% more tokens/s than CUDA and B4 sustained 21.4% more. B256 reached 78.9% of CUDA throughput. The B1 and B4 final Vulkan SHA-256 values are `0e23092308cf03aae2a46ff832a1e6df7ca8c699bb1e58f59571a45187a4f7d3` and `e81c19fd832047450c0e2e3e5a5f8a747e15e6a607f8dad95840a7f3f67e14ba`.

## Fixed-input decode

The [Wave 47 protocol](WAVE47.md#fixed-input-decode) takes the midpoint of two process medians in opposite batch orders, with 12 warmups and 60 measured steps per batch. The prompt length is 32. Decode IDs stay fixed as the recurrent state advances. B2, B3 and B5–7 were missing from the original sweeps, so these rows use one new ascending control run for each backend. The other controls come from Wave 47. The last column divides CUDA latency by Vulkan latency.

| Batch | Wave 47 ms | Wave 48 ms | CUDA ms | Tokens/s vs CUDA |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 9.043 | 6.913 | 8.994 | 130.1% |
| 2 | 9.282 | 7.650 | 9.266 | 121.1% |
| 3 | 9.398 | 7.772 | 9.258 | 119.1% |
| 4 | 9.378 | 7.756 | 9.324 | 120.2% |
| 5 | 10.283 | 9.630 | 9.297 | 96.5% |
| 6 | 10.418 | 9.734 | 9.345 | 96.0% |
| 7 | 10.523 | 9.937 | 9.349 | 94.1% |
| 8 | 10.056 | 9.874 | 9.368 | 94.9% |
| 16 | 10.128 | 10.082 | 9.557 | 94.8% |
| 32 | 10.635 | 10.636 | 10.230 | 96.2% |
| 64 | 12.588 | 12.485 | 11.561 | 92.6% |
| 96 | 13.668 | 13.355 | 13.019 | 97.5% |
| 128 | 15.425 | 15.209 | 13.299 | 87.4% |
| 160 | 20.200 | 19.855 | 14.584 | 73.5% |
| 192 | 21.527 | 21.313 | 16.200 | 76.0% |
| 224 | 25.288 | 24.645 | 16.738 | 67.9% |
| 256 | 23.956 | 23.558 | 18.380 | 78.0% |

## Default FFN mode

The `no-fc` setting has different routing on these two backends. Vulkan uses its separate sparse path at B1 and the dense projection at B4 with the default row limit. The CUDA comparison uses its own `no-fc` setting. Each driver ran B1 three times then B4 once in a fresh process. B1 shows the median of the three medians. These results are separate from the dense FFN comparison and have no cross-mode bitwise equivalence claim.

| Batch | Vulkan ms | CUDA ms | Vulkan latency above CUDA |
| ---: | ---: | ---: | ---: |
| 1 | 6.875 | 6.759 | 1.7% |
| 4 | 7.747 | 7.339 | 5.6% |

A temporary unrolled sparse reduction for exactly 64 partials took 6.836 ms at B1 with 32 lanes and 6.848 ms with 64 lanes. Both gains were below 1% in this single-process trial. The sparse reduction is unchanged.

## Indexed decode

One additional pair used the same prompt, warmups and measurement counts. This time every step called `forward_decode_indexed_async` with slots in reverse order, followed by `sync_decode`. This measures the model entry point used for indexed batching. It excludes the HTTP server and scheduler.

| Active rows | Wave 47 ms | Wave 48 ms | Latency saved |
| ---: | ---: | ---: | ---: |
| 1 | 9.221 | 7.031 | +23.8% |
| 4 | 9.633 | 7.878 | +18.2% |
| 7 | 10.579 | 9.922 | +6.2% |
| 8 | 10.242 | 10.057 | +1.8% |
| 64 | 12.919 | 12.591 | +2.5% |
| 128 | 15.756 | 15.319 | +2.8% |
| 160 | 20.387 | 19.928 | +2.3% |
| 256 | 24.252 | 23.621 | +2.6% |

## Validation

These commands use the [build configuration in the README](../README.md#build--test). The model replay checks record digests so a second build can be compared with the same test source, inputs and device. The long runs, 5,608-row logit comparison and two non-indexed state sweeps used the build immediately before extending the same schedule to indexed decode. The indexed comparison and final fixed-input sweep include that extension.

```sh
model=/mnt/nvme0n1/rwkv7-g1n-7.2b-20261212-ctx65536.pth
cmake --build build-vulkan -j12
cmake --build build-vulkan -j12 --target rwkv_vulkan_fp16_projection_test \
  rwkv_vulkan_w8a16_projection_test rwkv_vulkan_wkv_decode_test rwkv_vulkan_prefill_replay_test
./build-vulkan/rwkv_vulkan_fp16_projection_test
./build-vulkan/rwkv_vulkan_w8a16_projection_test
./build-vulkan/rwkv_vulkan_wkv_decode_test
./build-vulkan/rwkv_vulkan_prefill_replay_test "$model"
./build-vulkan/rwkv_vulkan_prefill_replay_test "$model" --state-sweep
./build-vulkan/rwkv_vulkan_prefill_replay_test "$model" --indexed-sweep
for batch in 1 4 128 256; do
  ./build-vulkan/rwkv_vulkan_prefill_replay_test "$model" --decode-soak "$batch" 1080
done
```

- The [projection test](../test/fp16_projection_test.cpp) checks finite BF16 boundaries and compares all FP32 partials and final FP16 outputs against the original dense shader at B1–7, including guard regions. It covers mixed signs of zero, a minimum subnormal, all-active and all-zero blocks, and some K positions where only one input row is active. All seven comparisons passed.
- The standard full-vocabulary sweeps matched the [Wave 45 digests](WAVE45.md#validation) for 3,140 and 2,468 rows. All 10,832 logit rows and 39 full state snapshots in the original state sweep matched SHA-256 `1fd53912f26a002ab83b35dbb5dc1477d28a5554c197b09880a2a59d85230f1c`. A second run replacing the batch list with 1–8, 12 and 15 matched Wave 47 at `f7c24cbd7f3e1dab75775cec490451292cacaaf620c2a9234a801f87c37717d2`.
- The ordinary replay test passed 21 bitwise checks, 36 comparisons between synchronization modes and three final states. The WKV test passed 124 comparisons. W8A16 passed 4,008 projections, 108 paired GEMV comparisons and 17 residual comparisons.
- All 28 CM2 FP16 GEMM, RKV and rank-in shader modules passed `spirv-val --target-env vulkan1.3`. The KN shader also passed Vulkan 1.2 validation with each combination of one or four rows and weight reuse enabled or disabled, after freezing specialization constants.
- The FP16 projection test and `ctest --test-dir build-vulkan --output-on-failure` ran on the default tier and with each of `RWKV_VULKAN_DISABLE_COOP2=1` and `RWKV_VULKAN_DISABLE_COOP=1`. Each CTest run passed 21 tests and skipped the MiSS model and two MTP cases for missing fixtures. All three runs used one NVIDIA device. No AMD or Intel GPU was tested. The existing Trantor linker warning about libcrypto.so.3 and libcrypto.so.4 remains.
- The indexed sweep uses B1–8, B16, B65 and B160 with two extra state slots. Each of 12 decode calls rotates the active slots in descending order. All 3,324 output rows and 11 full state snapshots together matched Wave 47 with SHA-256 `e8e0ffb16158340ca5c861a1ef9932fc0df7c4b47fb91317e116bef694b96729`.
- A separate test used seed 1380668983, 32 prompt tokens per row and 32 changing input vectors for each of B1–7. The 896 full-vocabulary outputs matched bitwise across Wave 47, final Wave 48 with chunk uploads and final Wave 48 with mapped uploads. Concatenated FP32 SHA-256 was `be417fffe3c51ab7a9d8f870f0165c5de3126e499dbc62e25978cdee4c938d9d`.
- On those same 896 rows, CUDA and Vulkan agreed on 893 argmax tokens. Mean per-row cosine was 0.99999978, minimum 0.99999360, maximum absolute logit error 0.25224. Two disagreements occurred at B3 and one at B6. CUDA assigned the two selected tokens equal scores on one row. On the other two, the CUDA margins were 0.0078125 and 0.001953125. B1, B2 and B4 matched CUDA on every argmax. This is a fixed-input test. A different greedy token can change subsequent context.

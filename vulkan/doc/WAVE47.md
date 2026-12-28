# Wave 47 · Sustained FP16 decode

2026-12-28 · NVIDIA RTX PRO 6000 Blackwell Workstation Edition · driver 620.73.04 · Release

The checkpoint is `/mnt/nvme0n1/rwkv7-g1n-7.2b-20261212-ctx65536.pth`. The immediate control is [Wave 46](WAVE46.md). Both builds use dense FFN, FP16 weights, FP32 matrix accumulators, full vocabulary output, synchronous graph replay and no MTP. The timing excludes loading, token generation, sampling and the final readback.

In a 1,080-step B256 run, throughput increased from 2,303 to 10,575 tokens/s, or 76.9% of CUDA throughput. P95 went from 366.82 to 24.43 ms. The median fell by 5.6%. The much larger gain in mean throughput comes from avoiding long slow periods. See [the long runs](#continuous-decode) for the control, ablations and timings.

## Where the time goes

A separate GPU timestamp run of the Wave 46 control used 32 prompt tokens per row, three warmups and ten samples. Enabling `RWKV_VULKAN_PROFILE=1` disables graph replay. The numbers below are microseconds per layer for each projection or state update. The paired FFN projections together accounted for 55% of the B192 GPU time.

| Batch | FFN value | FFN key | RKV | WKV | Attention output |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 147.83 | 106.80 | 84.18 | 49.92 | 44.18 |
| 160 | 242.10 | 141.31 | 97.46 | 66.45 | 56.57 |
| 192 | 243.31 | 144.60 | 99.56 | 88.32 | 58.73 |
| 224 | 251.75 | 162.56 | 124.08 | 112.63 | 64.75 |
| 256 | 206.16 | 166.33 | 127.04 | 137.31 | 66.23 |

## Compute command buffers

The long pauses in [Wave 46](WAVE46.md#diagnosing-the-slow-periods) also occur with a single isolated RKV pipeline. The [NVIDIA Nsight Graphics R560 notes](https://developer.nvidia.com/nsight-graphics-2024_2) describe a debugger-specific difference in handling shader replacement on command buffers recorded for simultaneous use. This suggested an experiment with the recording flag. That observation concerns a different driver and use case. It does not establish the cause of the pauses here.

On discrete NVIDIA devices, [the runtime](../modeling_rwkv7/backend/runtime_compat.cpp) now records the two stream slots and the captured compute command buffer with `VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT`. This flag [permits pending resubmission](https://docs.vulkan.org/refpages/latest/refpages/source/VkCommandBufferUsageFlagBits.html). The backend continues to wait on the same fences before reusing the buffers, updating inputs or resetting pools. It submits no additional concurrent work. The transfer-only graph preparation buffer keeps its one-time flag. Other vendors retain the original flags.

### Isolated RKV test

A temporary harness repeatedly dispatched the existing 128×160 RKV shader at M=256, N=K=4096, one K partition and six rotating weight offsets. Each sample averages 32 dispatches with a single wait. A memory budget query followed each sample outside the timer. Times are microseconds per dispatch. Peak usage is the reported total minus available device memory, including other allocations on the GPU. Each row starts a fresh process.

| Recording | Duration | Samples | Median | Maximum | Samples over 300 µs | Peak MiB |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| One time | 14 s | 3,489 | 114.76 | 4,155.84 | 25 | 5,877 |
| One time, 4 ms idle between samples | 23 s | 2,811 | 117.42 | 4,164.65 | 23 | 5,877 |
| Simultaneous use | 14 s | 3,709 | 117.22 | 188.08 | 0 | 2,349 |
| Simultaneous use | 40 s | 10,558 | 117.66 | 185.20 | 0 | 2,349 |

Each run started at 2,349 MiB. In the first row usage increased after 2.65 seconds and the first sample above 300 µs occurred around 4.19 seconds. In the final row the reported usage stayed at 2,349 MiB. The median did not improve. The benefit was avoiding the extreme slow periods. A separate 25-second trial of the 64×64 KHR kernel with one-time recording also showed a slow period, reaching 1,954.15 µs per dispatch against a 140.18 µs median.

## Choosing the projections

The [host dispatch](../modeling_rwkv7/kernels/linear/projection.cpp) keeps the logical grid for planning Split-K and allocating the workspace. Only after that decision does it select the physical layout. K partitions, accumulation order and FP16 conversion points stay fixed. These projection changes apply to the NV cooperative matrix 2 tier with 256-thread workgroups. Both fallback tiers keep their previous dispatch.

- For M=129–160, FFN key with K=4096, N=16384 and fused squared ReLU can cover all rows with one 160×96 workgroup tile. This reduces 342 workgroups to 171. Each group reads its weights once for the entire batch. The final 64 columns use the existing clamp. A device with a maximum dimension below 160 retains the 96×96 tile.
- For M=129–192, FFN value with K=16384 and N=4096 retains 96×64 tiles and BK=128. Its activation uses a local tile with physical stride K. Its weight uses the full K×N tensor layout and advances the slice each iteration. Two isolated B192 trials measured 174.3 and 174.8 µs per projection, compared with 193.5 µs for two local inputs in the latter trial. The isolated test rotates six 128 MiB weight regions and does not predict end-to-end tail latency.
- At M=256, FFN value and attention output reuse the 128×96 shader already built for FFN key. This covers 4096 output columns in 43 groups, including 64 valid columns in the final group. The two row tiles and two K partitions give 172 workgroups, up from 128. The runtime keeps the original BK=64 boundaries. These tiles previously caused severe long-run regressions with the earlier recording flags.

The [Vulkan proposal](https://docs.vulkan.org/features/latest/features/proposals/VK_NV_cooperative_matrix2.html) describes workgroup matrix multiplication. The [GLSL extension](https://docs.vulkan.org/glslext/latest/glslext/nv/GLSL_NV_cooperative_matrix2.html) specifies tensor views, strides and slicing. The [shared product](../modeling_rwkv7/kernels/linear/shaders/cm2_product.glsl) uses constant clamping for both inputs, including partial tiles.

Before the command buffer change, a separate trial computed FFN value as the transpose of the weight times the transpose of the activation, with a transpose on store. It used the original physical weight layout and needed no extra copy. At B224 it measured 25.158 and 25.301 ms at the median but 40.680 and 38.673 ms on average over 360 steps. The control measured 25.419 and 39.000 ms respectively. The retained path for this range is unchanged.

With the original recording flags, a trial combining a transposed 128×96 FFN key with a 128×96 attention output and a transposed 128×128 FFN value reached a B256 median of 24.304 ms over 360 steps. The mean reached 63.958 ms and P95 reached 272.276 ms. This variant is excluded.

## Continuous decode

The [replay test](../test/prefill_replay_test.cpp) accepts an optional number of measured steps, defaulting to 360. It generates a fresh deterministic vector of IDs at every step, after a 32-token prompt per row and 12 warmups. The recurrent state remains live for the entire run. Throughput divides the batch size by the **mean** step time. P95 uses nearest rank. All times are in milliseconds per step.

```sh
model=/mnt/nvme0n1/rwkv7-g1n-7.2b-20261212-ctx65536.pth
cmake --build build-vulkan --target rwkv_vulkan_prefill_replay_test
for batch in 1 128 256; do
  ./build-vulkan/rwkv_vulkan_prefill_replay_test "$model" --decode-soak "$batch" 1080
done
```

### B256, 1,080 measured steps

Each row is a fresh process on the same GPU. The two intermediate builds use the same transposed 128×128 FFN value shader and differ only in command buffer usage. The second intermediate build sets simultaneous use on all three kinds of command buffers. The final implementation leaves transfer-only preparation unchanged and uses 96-column output tiles. The CUDA test links the same replay source against the CUDA backend.

| Build | Median | Mean | P95 | Maximum | Tokens/s |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Wave 46 | 25.632 | 111.143 | 366.819 | 510.391 | 2,303.3 |
| 128×128, original flags | 25.174 | 106.081 | 407.402 | 550.419 | 2,413.3 |
| 128×128, simultaneous use | 24.764 | 24.780 | 25.000 | 25.612 | 10,330.9 |
| Wave 47 | 24.196 | 24.209 | 24.435 | 24.884 | 10,574.6 |
| CUDA | 18.614 | 18.614 | 18.656 | 18.874 | 13,753.2 |

The two intermediate versions differ by a factor of 4.28 in sustained throughput. Comparing the shorter 360-step runs alone would have missed most of the effect. In the initial 128×128 transpose experiment with original flags, the first three windows of 120 steps averaged 24.54, 24.62 and 24.69 ms. The final three averaged 181.67, 179.72 and 175.38 ms. These are individual runs, and the onset of slow periods varies across processes.

### Other batches, 1,080 measured steps

| Batch and backend | Median | Mean | P95 | Maximum | Tokens/s |
| :--- | ---: | ---: | ---: | ---: | ---: |
| 1 Vulkan | 9.035 | 9.049 | 9.132 | 10.900 | 110.5 |
| 1 CUDA | 8.994 | 8.995 | 8.999 | 9.227 | 111.2 |
| 128 Vulkan | 15.441 | 15.473 | 15.671 | 16.170 | 8,272.5 |
| 128 CUDA | 13.302 | 13.304 | 13.332 | 13.578 | 9,621.0 |

### Changing tokens, 360 measured steps

Each comparison uses one run per version. The Wave 46 B256 control is the last of the three runs in [Wave 46](WAVE46.md#decode-with-changing-tokens). The other controls were measured during this experiment.

| Batch and build | Median | Mean | P95 | Maximum | Tokens/s |
| :--- | ---: | ---: | ---: | ---: | ---: |
| 160 Wave 46 | 21.270 | 26.141 | 69.992 | 119.183 | 6,120.7 |
| 160 Wave 47 | 20.226 | 20.237 | 20.346 | 20.655 | 7,906.4 |
| 192 Wave 46 | 22.200 | 33.149 | 71.203 | 122.562 | 5,792.0 |
| 192 Wave 47 | 21.493 | 21.508 | 21.667 | 21.956 | 8,926.9 |
| 224 Wave 46 | 25.419 | 39.000 | 128.491 | 155.876 | 5,743.6 |
| 224 Wave 47 | 25.351 | 25.352 | 25.421 | 25.521 | 8,835.7 |
| 256 Wave 46 | 25.062 | 39.089 | 110.322 | 163.144 | 6,549.1 |
| 256 Wave 47 | 23.971 | 23.986 | 24.152 | 24.482 | 10,673.0 |

## Fixed-input decode

The [Wave 46 benchmark protocol](WAVE46.md#decode-and-prefill) uses the midpoint of two process medians, each with 12 warmups and 60 measured steps per batch. The control and CUDA numbers use the same runs as Wave 46. The short measurement isolates typical latency and misses the pauses seen in long sessions. The final two columns compare latency, with positive savings indicating improvement and positive gaps indicating slower decode than CUDA.

| Batch | Wave 46 ms | Wave 47 ms | CUDA ms | Saved vs Wave 46 | Gap to CUDA |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 9.095 | 9.043 | 8.994 | +0.6% | +0.5% |
| 4 | 9.430 | 9.378 | 9.324 | +0.5% | +0.6% |
| 8 | 10.099 | 10.056 | 9.368 | +0.4% | +7.4% |
| 16 | 10.180 | 10.128 | 9.557 | +0.5% | +6.0% |
| 32 | 10.704 | 10.635 | 10.230 | +0.6% | +4.0% |
| 64 | 12.602 | 12.588 | 11.561 | +0.1% | +8.9% |
| 96 | 13.693 | 13.668 | 13.019 | +0.2% | +5.0% |
| 128 | 15.438 | 15.425 | 13.299 | +0.1% | +16.0% |
| 160 | 21.261 | 20.200 | 14.584 | +5.0% | +38.5% |
| 192 | 22.110 | 21.527 | 16.200 | +2.6% | +32.9% |
| 224 | 25.326 | 25.288 | 16.738 | +0.2% | +51.1% |
| 256 | 24.903 | 23.956 | 18.380 | +3.8% | +30.3% |

## Accuracy checks

Run the [extended tests](WAVE45.md#testing-a-long-lived-model) on the same checkpoint. Comparisons are bitwise against the original Vulkan outputs. The CUDA backend uses different arithmetic. See the [CUDA numerical comparison](WAVE44.md#numerical-checks) for the fixed input set.

- The two full-vocabulary FP32 output sweeps cover 3,140 and 2,468 rows. Both match the [Wave 45 digests](WAVE45.md#validation).
- The four 360-step comparisons at B160, B192, B224 and B256 each match the corresponding original Vulkan final digest. The standalone WKV test passed all 124 bitwise comparisons of decode state and output.
- The B256 test with 1,080 measured steps produces SHA-256 `a3d4465f3d1c04f3f78880b5d239ba912a788c88781b132f0291cf662785ea75` for Wave 46, the two intermediate builds and Wave 47. This includes the final logits, shift, WKV and elapsed tensors. A final digest alone cannot verify every intermediate step.
- `spirv-val --target-env vulkan1.3` accepted all 28 FP16 CM2 GEMM, RKV and low-rank input shader modules extracted from the generated headers.
- The full state sweep matched the original Vulkan digest `1fd53912f26a002ab83b35dbb5dc1477d28a5554c197b09880a2a59d85230f1c` over 10,832 logit rows and 39 state snapshots. Ordinary replay passed 21 bitwise logits and state comparisons, 36 decode comparisons across synchronization modes and three final state comparisons.
- The [FP16 projection test](../test/fp16_projection_test.cpp) checks every row and the output guards at 25 sizes, including 159, 160 and 161. M=256 also checks the FFN value direct store when no Split-K workspace is provided. The W8A16 test passed 4,008 projections, 108 paired GEMV comparisons and 17 residual comparisons.
- The FP16 projection executable and `ctest --test-dir build-vulkan --output-on-failure` ran on the default tier, with `RWKV_VULKAN_DISABLE_COOP2=1` and with `RWKV_VULKAN_DISABLE_COOP=1`. Each configuration passed 21 CTest cases. The MiSS model and two MTP tests skipped for missing fixtures. All three runs used the same NVIDIA GPU. Physical devices from other vendors remain untested.
- The initial PEFT directory merge test failed while the temporary filesystem had about 200 free inodes. Removing generated shader experiments and archiving earlier scratch files restored space for test fixtures. The isolated retry and subsequent complete suites passed without changes to the PEFT code. The server link still reports the existing Trantor warning about the two libcrypto versions.

# Wave 46 · FP16 tensor addressing and RKV workgroups

2026-12-28 · NVIDIA RTX PRO 6000 Blackwell Workstation Edition · driver 620.73.04 · Release

## Projection changes

The [GEMM](../modeling_rwkv7/kernels/linear/shaders/gemm_f16_cm2.comp) and [three-way RKV](../modeling_rwkv7/kernels/linear/shaders/gemm_f16_cm2_3way.comp) shaders share a [multiply loop](../modeling_rwkv7/kernels/linear/shaders/cm2_product.glsl). It retains constant clamping on every path. The [GLSL extension](https://github.com/KhronosGroup/GLSL/blob/main/extensions/nv/GLSL_NV_cooperative_matrix2.txt) describes tensor dimensions, strides, offsets and clipping. The [NVIDIA example](https://github.com/jeffbolznv/vk_cooperative_matrix_perf/blob/master/shaders/workgroup.comp) and [llama.cpp shader](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-vulkan/vulkan-shaders/mul_mm_cm2.comp) were useful references for workgroup layouts.

For selected 4096- and 16384-wide inputs, each K partition ends on a whole tile. The `LOCAL_K_TILES` builds compute both input layouts before the loop. Each load advances the element offset and retains the original leading dimension. A partial edge tile has a shorter valid extent and a full-sized slice. The hardware fills missing elements with zero. Output stores retain the original bounds. Other shapes keep the full-matrix layouts and slice at each K offset.

[Dispatch](../modeling_rwkv7/kernels/linear/projection.cpp) keeps the existing Split-K plan, FP32 partials and reduction order. The following physical tiles apply to NV cooperative matrix 2 devices supporting 256-thread workgroups. M includes all input rows in a dispatch.

- At M=8–32, three-way RKV, FFN key and attention output use 32×64 tiles with 128 threads. Each workgroup computes half as many columns, doubling the group count without changing the K partition. FFN value keeps its earlier kernel.
- Three-way RKV with K=N=4096 and M=129–256 uses 160 columns when the device supports that dimension. Two row tiles and three projections produce 156 workgroups instead of 258. The last tile covers 96 valid columns. Devices with smaller limits keep 96-column tiles.
- FFN key with squared ReLU retains 96 columns for M=65–256. FFN value and attention output use 64 columns for M=65–255. At M=97–128 they retain the full tensor layouts. At M=256 both retain their original 128-column tiles and full tensor layouts.
- For M=65–256 the physical tile height is 96 at M=65–96 and 129–192, otherwise 128. The two output projections use BK=128 for the 96-row tiles. With one or two splits, both K=4096 and K=16384 retain the original K boundaries.

The KHR cooperative matrix and portable tiers retain their previous kernels. No CUDA dependency, weight conversion or state layout change is required.

## Validation

The checkpoint, model settings and original Vulkan control are listed in [Wave 44](WAVE44.md). The [Wave 45 validation commands](WAVE45.md#testing-a-long-lived-model) apply here. Tests used Release binaries with the model at `/mnt/nvme0n1/rwkv7-g1n-7.2b-20261212-ctx65536.pth`.

- `spirv-val --target-env vulkan1.3` accepted all 26 compiled CM2 GEMM, three-way RKV and rank-in modules extracted from the generated headers.
- The FP16 projection test now checks FFN key, FFN value, attention output and all three RKV outputs at 22 sizes, including 8, 15, 16, 17, 31, 160, 191 and 224 rows. All rows and guard regions matched. The W8A16 test passed 4,008 projections, 108 paired GEMVs and 17 residual comparisons.
- Full-vocabulary FP32 outputs for the two fixed-input sweeps (3,140 and 2,468 rows) matched the [Wave 45 digests](WAVE45.md#validation). The comparison with CUDA remains the one in [Wave 44](WAVE44.md#numerical-checks). Bitwise equality here refers to the Vulkan control.
- The ordinary replay test passed 21 bitwise comparisons of logits and recurrent state, 36 decode comparisons across synchronization modes and three final state checks. The state sweep matched the original digest `1fd53912f26a002ab83b35dbb5dc1477d28a5554c197b09880a2a59d85230f1c` for 10,832 logit rows and 39 state snapshots.
- The FP16 projection test and `ctest --test-dir build-vulkan --output-on-failure` ran with the default capabilities, `RWKV_VULKAN_DISABLE_COOP2=1` and `RWKV_VULKAN_DISABLE_COOP=1` on the same GPU. CTest passed 21 tests in each configuration. The MiSS model and two MTP tests skipped for missing fixtures. Physical devices from other vendors remain untested.

## Decode and prefill

The measurements use one GPU, FP16, dense FFN (`--cmix-sparse off`), graph replay, the complete vocabulary projection, seed 1380668983 and no MTP. The timer covers synchronous model calls and excludes loading and sampling. Temporary builds of the [model benchmark](../../tools/bench_model.cpp) use 32 prompt tokens per row, 12 decode warmups and 60 timed steps. Each process also measures a 1024-token prefill in eight 128-token chunks, with one warmup and nine samples, before decode.

The batches run in three separate processes per pass to distinguish short-run latency from the long-run effects below. Their batch lists are `256,224,192`, `160,128,96,64` and `32,16,8,4,1`. The Wave 46 repeat reverses the order of those three processes. All GPU measurements run serially. The decode cells show the midpoint of two process medians in milliseconds per step. P is the median of six prefill medians in milliseconds per 1024 tokens. Positive savings indicate lower latency than Wave 45. Positive gaps indicate higher latency than CUDA.

| Batch | Wave 45 | Wave 46 | CUDA | Saved vs Wave 45 | Gap to CUDA |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 9.089 | 9.095 | 8.994 | -0.1% | +1.1% |
| 4 | 9.445 | 9.430 | 9.324 | +0.2% | +1.1% |
| 8 | 10.372 | 10.099 | 9.368 | +2.6% | +7.8% |
| 16 | 10.433 | 10.180 | 9.557 | +2.4% | +6.5% |
| 32 | 10.900 | 10.704 | 10.230 | +1.8% | +4.6% |
| 64 | 12.623 | 12.602 | 11.561 | +0.2% | +9.0% |
| 96 | 14.243 | 13.693 | 13.019 | +3.9% | +5.2% |
| 128 | 16.166 | 15.438 | 13.299 | +4.5% | +16.1% |
| 160 | 23.006 | 21.261 | 14.584 | +7.6% | +45.8% |
| 192 | 24.150 | 22.110 | 16.200 | +8.4% | +36.5% |
| 224 | 27.625 | 25.326 | 16.738 | +8.3% | +51.3% |
| 256 | 27.168 | 24.903 | 18.380 | +8.3% | +35.5% |
| P | 127.881 | 122.398 | 128.481 | +4.3% | -4.7% |

The B1 and B4 kernels did not change. Their small timing differences illustrate normal variation. The 1024-token prefill is a separate measurement and does not establish decode parity.

In a separate 120-sample trial, the earlier 32×128 path measured 10.370, 10.394 and 11.001 ms for B8, B16 and B32. The 32×64 candidate measured 10.046, 10.151 and 10.727 ms. A second candidate using BK=128 and wider tiles measured 10.041, 10.117 and 10.673 ms. The retained version keeps BK=64 for all workspace sizes, including fallback Split-K counts. Several single-row FFN variants gave inconsistent end-to-end gains, so they are excluded.

## Decode with changing tokens

The [replay test](../test/prefill_replay_test.cpp) has an opt-in `--decode-soak` mode for a fixed batch of 1–256 rows. It starts with one 32-token prompt per row, then supplies a new deterministic token vector at each of 12 warmups and 360 measured steps. The same state stays live throughout. The timed region excludes token generation and readback. Throughput uses the **mean** step time, so slow steps count in full. P95 is the 342nd sorted sample.

After timing, the test hashes the last full-vocabulary logits and the complete shift, WKV and elapsed buffers. Compare the printed digest across builds using the same checkpoint, backend, batch and seed. The digest checks the final tensors only. The state sweep above covers intermediate values on shorter sequences.

```sh
model=/mnt/nvme0n1/rwkv7-g1n-7.2b-20261212-ctx65536.pth
cmake --build build-vulkan --target rwkv_vulkan_prefill_replay_test
for batch in 128 256; do
  ./build-vulkan/rwkv_vulkan_prefill_replay_test "$model" --decode-soak "$batch"
done
```

The same test source was linked against the Wave 45, Wave 46 and CUDA libraries. Each entry is one independent run. The first two Wave 46 B256 runs preceded the final adjustment for M=97–128. The B256 kernels were unchanged. All three Wave 46 B128 runs used a backend library byte-identical to the final Release archive. Latencies are milliseconds per step.

| Batch | Backend | Median | Mean | P95 | Max | Tokens/s |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: |
| 128 | Wave 45 (1) | 16.119 | 16.135 | 16.203 | 17.741 | 7933 |
| 128 | Wave 45 (2) | 16.055 | 16.065 | 16.173 | 17.737 | 7968 |
| 128 | Wave 45 (3) | 16.117 | 16.134 | 16.277 | 17.786 | 7933 |
| 128 | Wave 46 (1) | 15.475 | 15.492 | 15.565 | 17.370 | 8262 |
| 128 | Wave 46 (2) | 15.465 | 15.490 | 15.572 | 17.185 | 8263 |
| 128 | Wave 46 (3) | 15.462 | 16.007 | 15.555 | 75.189 | 7996 |
| 128 | CUDA | 13.304 | 13.305 | 13.330 | 13.478 | 9620 |
| 256 | Wave 45 (1) | 27.301 | 33.356 | 102.850 | 168.400 | 7675 |
| 256 | Wave 45 (2) | 27.357 | 39.151 | 105.956 | 168.836 | 6539 |
| 256 | Wave 45 (3) | 27.250 | 39.207 | 104.967 | 168.563 | 6529 |
| 256 | Wave 46 (1) | 25.050 | 28.892 | 25.194 | 156.176 | 8861 |
| 256 | Wave 46 (2) | 25.096 | 38.396 | 110.351 | 162.279 | 6667 |
| 256 | Wave 46 (3) | 25.062 | 39.089 | 110.322 | 163.144 | 6549 |
| 256 | CUDA | 18.358 | 18.355 | 18.392 | 18.564 | 13947 |

Pooling all 1,080 timed steps per Vulkan version gives the following sustained throughput. The CUDA runs cover 360 steps per batch.

| Batch | Wave 45 tokens/s | Wave 46 tokens/s | Change | CUDA tokens/s |
| ---: | ---: | ---: | ---: | ---: |
| 128 | 7,945 | 8,172 | +2.9% | 9,620 |
| 256 | 6,875 | 7,220 | +5.0% | 13,947 |

The B128 mean dropped from 16.112 to 15.663 ms. The third Wave 46 run still had a 75.189 ms step. At B256 the mean dropped from 37.238 to 35.459 ms, with large run-to-run changes in mean latency for both versions. Two Wave 46 runs had higher P95 than any Wave 45 run. The pooled measurements do not establish a reliable tail-latency improvement.

The combined final logits and state digests matched across the Vulkan builds, including the B256 alternatives below.

- B128 `8a272dfed497378d4fee098766acc1a28510e57d48df72eddcff777aed5d730d`
- B256 `5e5fe831baacdc4d67d765ffe96e5be3a23b24833e8048d59e703893239c1ddd`

CUDA has different numerical results. Its digest is not the reference for a bitwise Vulkan comparison.

### Choosing B128 output kernels

The first B128 candidate used local tensor layouts for RKV, FFN key and the two output projections. Four 360-step runs measured 16.598, 22.084, 28.218 and 16.481 ms on average. The slowest step was 258.020 ms. The three Wave 45 runs all averaged less than 16.14 ms. This ruled out selecting the candidate based solely on its lower median.

Keeping the original tensor layout for RKV alone gave 15.786 ms on average. Keeping it for FFN key alone gave 15.815 ms. Restoring both output kernels instead gave 15.492 ms in the first trial. The final version uses the latter configuration whenever a single 128-row tile covers M=97–128. All three variants matched the B128 final digest. These trials measure the effects of dispatch choices and do not isolate the underlying cause of slow steps.

### Choosing B256 output tiles

Each trial used the changing-token test above and started in a fresh process. All four alternatives produced the same final digest as the selected configuration. Times are milliseconds per step. These trials compare whole-model behavior, so they cannot attribute a slow step to a single dispatch.

| Configuration | Median | Mean | P95 | Max |
| :--- | ---: | ---: | ---: | ---: |
| 96-column attention output and FFN value, 160-column RKV | 24.118 | 50.911 | 151.512 | 355.340 |
| Same, with shape specialization on the new B256 paths | 24.165 | 64.116 | 291.325 | 314.513 |
| 96-column outputs and 96-column RKV | 25.125 | 63.190 | 232.043 | 351.961 |
| 64-column outputs and 160-column RKV | 26.593 | 92.816 | 326.587 | 525.237 |
| Original 128-column outputs and 160-column RKV | 25.050 | 28.892 | 25.194 | 156.176 |

The final row keeps the original attention output and FFN value pipelines at M=256. The later change to the M=97–128 output path leaves this B256 dispatch unchanged. The first 96-column trial saved about 0.93 ms at the median but cost 22 ms on average in this pair. The maximum latency still warrants further investigation.

## Diagnosing the slow periods

Before restoring the 128-column output kernels for B256, an independent process at each batch size ran a 32-token prompt, 12 warmups and 360 timed steps on one state. The input token vector stays fixed, while the recurrent state advances. These diagnostics also queried the device memory budget every ten steps, outside the measured call. P95 uses nearest rank. Times are milliseconds per step.

| Batch | Median | Mean | P95 | Max | Steps over 40 ms |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 15.509 | 15.533 | 15.654 | 16.930 | 0 |
| 256 | 24.270 | 67.062 | 258.781 | 524.940 | 92 |

The first 212 B256 samples took less than 25 ms each. The median alone misses the impact of the slow periods. These episodes also occurred [before this change](WAVE45.md#latency-investigation). A separate stress test alternating B224 and B256 twice with 180 timed steps at each size produced no CUDA steps over 19 ms.

A temporary test repeatedly dispatched just one clamped 128×160 RKV shader with M=256, N=K=4096 and a single K partition. It used preallocated buffers, rotated six weight offsets and waited after each 32 dispatches. In one 3,200-iteration run the reported used memory grew from 2,349 to 5,960 MiB around iteration 1,435. At iteration 2,862 the per-dispatch average jumped from about 115 µs to 4,230 µs. Changing batch sizes, graph replay and recurrence are unnecessary to reproduce the slow period.

The [NVIDIA forum discussion on Vulkan compute memory](https://forums.developer.nvidia.com/t/383848) and a [related report about robustness](https://forums.developer.nvidia.com/t/386405) describe device loss in other applications. The similar memory growth does not establish a common cause. Enabling robust buffer access or disabling the disk shader cache failed to remove the slow period in isolated tests. Requesting pipeline statistics or disabling pipeline optimization also failed to eliminate the B256 slowdown in model tests. None of these options is enabled by this change.

# Wave 58 · Two FP32 partials for large-batch decode

2026-12-28 · RTX PRO 6000 Blackwell Workstation Edition · driver 620.73.04 · Release · CUDA SM 120

The default path folds existing two-part reductions into normalization at B97–128 and B256. It preserves the order of operations.

Set `RWKV_VULKAN_FFN_SPLIT_K=2` before starting the process to opt in. Leave it unset for the previous accumulation order. The option can change generated tokens, including with greedy sampling.

## Dispatch

At B224 the original FFN value projection took 231.70 µs per layer in a timestamp run. B256 took 172.17 µs plus reduction. The original B224 plan used 128 workgroups. At B256 two partitions of K let each group compute a wider output tile with half as many multiply steps. The [CUTLASS GEMM guide](https://docs.nvidia.com/cutlass/4.3.4/media/docs/cpp/efficient_gemm.html) describes this approach to increasing parallelism. The Vulkan implementation reuses the existing [CM2 shader](../modeling_rwkv7/kernels/linear/shaders/gemm_f16_cm2.comp).

The [planner](../modeling_rwkv7/kernels/linear/projection.cpp) checks the existing finite FFN decode flag, 256-thread Tier 1 plan, K = 16,384, N = 4,096 and 129–255 rows. The [forward paths](../modeling_rwkv7/forward/forward.cpp) pass that flag for ordinary and indexed dense single-token FP16 decode without adapters. Other shapes, multi-token prefill, quantized projections and fallback tiers retain their previous partitioning.

- B129–192 uses 96 × 96 × 64. B193–255 uses 128 × 96 × 64. Each partition has two row tiles and 43 column tiles. The 172 groups cover the tail using the existing constant clamp. At B160 the 96-row tile measured 17.128 ms per model step versus 18.204 ms with 128 rows. At B192 it measured 18.971 versus 19.990 ms. These short tests used 12 warmups and the median of 60 fixed-input calls.
- Both K × N and [cached N × K](WAVE53.md#optional-ffn-cache) use K intervals [0, 8192) and [8192, 16384). Each partial stays FP32 until the two values have been added. FP16 conversion follows the sum.
- [Workspace sizing](../modeling_rwkv7/linear/dispatch.cpp) and dispatch use the same partition calculation. The shared buffer needs 2 × B × 4096 FP32 values plus 256 bytes for alignment, under 8 MiB through B255. If the kernel caller supplies less than two aligned planes, dispatch keeps the original single partition. The mode adds no weight buffers.

## Accuracy

**Local reference.** A temporary instrumented build captured one decode after two prompt tokens per sequence at B160, B192 and B224. Each of the 32 layers ran both projections on identical input and weights, then advanced with the direct output. For layer i we checked the last 32 rows and columns [128i, 128i + 128) against a CPU float64 matrix product of the captured FP16 inputs. This samples 393,216 output elements. The counts below compare against FP16 rounded from the float64 result. RMSE uses the float64 result before rounding.

| Batch | Direct mismatches | Split mismatches | Direct RMSE | Split RMSE | Max error in both |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 160 | 4,092 | 2,207 | 4.70059e-5 | 4.69916e-5 | 0.006988 |
| 192 | 4,197 | 2,270 | 4.40917e-5 | 4.40801e-5 | 0.006251 |
| 224 | 3,916 | 2,169 | 3.68985e-5 | 3.68800e-5 | 0.003811 |

**Full model.** The [Wave 56 sequence](WAVE56.md#accuracy-and-compatibility) produced 9,608 rows of 65,536 FP32 logits over 13 batch sizes, including unchanged B128 and B256. All values were finite. The default result matched Wave 57 byte for byte. With the option enabled both layouts produced SHA-256 `3609c00261ba14c17b355b6bf05d81a3f9f3ca6bb69eec95acb24d68833c24ef`.

| Comparison | Mean cosine | Min cosine | RMS difference | Max difference | Top-1 changes | Ties among changes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Default vs CUDA | 0.9999993152 | 0.99945702 | 0.0089761 | 0.335484 | 35 | 7 |
| Split vs CUDA | 0.9999992698 | 0.99940912 | 0.0089350 | 0.295883 | 31 | 8 |
| Split vs default | 0.9999996518 | 0.99976154 | 0.0066885 | 0.216785 | 26 | 0 |

Fewer local rounding mismatches did not improve every full-model metric. For example, at B255 top-1 differences against CUDA increased from two to four. These tests use fixed token sequences and do not measure task quality.

**Longer sequences.** Before reduction fusion, a second comparison used B160 followed by B224, MT19937 seed 1380668983, 32 prompt tokens per sequence and 256 changing decode inputs per row. We read the full vocabulary at steps 2, 4, 8, 16, 32, 64, 128 and 256. All 3,072 rows were finite. At step 256, the RMS difference against CUDA was 0.005896 for the original path and 0.005864 with the split.

| Comparison | Mean cosine | Min cosine | RMS difference | Max difference | Top-1 changes |
| --- | ---: | ---: | ---: | ---: | ---: |
| Default vs CUDA | 0.9999997696 | 0.99999026 | 0.0062395 | 0.237755 | 5 |
| Split vs CUDA | 0.9999997673 | 0.99998449 | 0.0062172 | 0.212208 | 5 |
| Split vs default | 0.9999998652 | 0.99999590 | 0.0049517 | 0.177641 | 4 |

**Indexed decode.** Before fusion, a temporary build of the [indexed sweep](../test/prefill_replay_test.cpp) used B161, B193 and B225 with 12 changing steps per size and capacity B + 2. Both split layouts reproduced `5702bbb7ace212fdcf3bcd48d8bbdb970d6b78eb151219538fc194e63151f35f` across all 6,948 output rows and the three final state snapshots.

The [FP16 test](../test/fp16_projection_test.cpp) checks the output and both FP32 planes against the corresponding rows of an independent B256 launch. It compares both weight layouts, checks output and workspace guards and verifies direct fallback when the workspace is one byte short or the caller lacks the finite decode flag.

## Fusing the reduction

The FFN and attention projections can already produce two planes at B97–128 and B256. The [forward loop](../modeling_rwkv7/forward/forward.cpp) requests a [deferred residual](../modeling_rwkv7/include/split_k.hpp) for single-token FP16 decode at B97–256, C = 4096 and F = 16384 on Tier 1 with 256-thread workgroups. This also covers the new opt-in partitions. Adapters, indexed decode and prefix capture keep their separate paths. A request only takes effect when the actual partition count matches and the output can use the vector reduction. The final FFN still writes its output directly.

The [residual shader](../modeling_rwkv7/kernels/normalization/shaders/residual.glsl) adds FP32 pairs and packs the sum to FP16 before adding the residual. It preserves the previous rounding point. The [normalization pipelines](../modeling_rwkv7/kernels/normalization/layer_norm.cpp) specialize the plane count. Existing four-plane consumers keep the same pairwise addition order. The two-plane TimeMix path handles both the dense push-constant layout and its indirect fallback.

At B128 the prototype removed 63 reduction dispatches per step, 32 in ChannelMix and 31 in TimeMix. Timestamp profiling went from 389 to 326 dispatches per step. With graph replay, median fixed-input step times at B80 and B96 increased from 12.858 and 13.244 ms to 12.947 and 13.309 ms, respectively. Those sizes keep separate reductions. B128 and B256 decreased from 15.033 and 23.239 ms to 14.906 and 23.005 ms. The default schedule at B129–255 still has one partition and does not use this fusion.

## Sustained decode

The [Wave 49 protocol](WAVE49.md#sustained-decode) uses 32 prompt tokens per sequence, 12 warmups and 1,080 synchronous steps with changing token IDs on a single advancing state. Every step produces 65,536 logits per row. Both backends use FP16, graphs, ordinary weights, `--cmix-sparse off` and no MTP. The timer excludes loading, generating inputs, sampling and final readback. Throughput uses mean step time.

The “Split alone” column isolates the split option before fusion. “Final tok/s” uses fusion plus the split option at B129–255. B128 and B256 use the default settings. The control is a fresh run at B128, [Wave 56](WAVE56.md#sustained-decode) at B129 and B160, and [Wave 57](WAVE57.md#sustained-decode) elsewhere. B129 and B160 use the same kernels in Waves 56 and 57. CUDA follows the same source selection. Each value represents one run. Differences below 1% may be run-to-run variation.

| Batch | Control tok/s | Split alone | Final tok/s | Change | CUDA tok/s | Final / CUDA | Final mean ms | Old P95 ms | Final P95 ms |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 8,516.8 | — | 8,576.6 | +0.70% | 9,616.0 | 89.2% | 14.924 | 15.184 | 15.094 |
| 129 | 7,200.4 | 7,953.7 | 7,959.4 | +10.54% | 9,436.3 | 84.3% | 16.207 | 17.999 | 16.264 |
| 160 | 8,401.1 | 9,304.1 | 9,302.8 | +10.73% | 10,920.5 | 85.2% | 17.199 | 19.112 | 17.367 |
| 192 | 9,089.8 | 10,110.6 | 10,132.5 | +11.47% | 12,087.8 | 83.8% | 18.949 | 21.299 | 19.096 |
| 224 | 9,535.4 | 10,230.5 | 10,265.7 | +7.66% | 13,342.4 | 76.9% | 21.820 | 23.720 | 21.957 |
| 255 | 10,282.2 | 10,929.4 | 10,971.4 | +6.70% | 13,948.8 | 78.7% | 23.242 | 25.018 | 23.375 |
| 256 | 11,061.4 | — | 11,123.4 | +0.56% | 13,840.9 | 80.4% | 23.015 | 23.245 | 23.177 |

At B255 with `RWKV_VULKAN_FFN_TRANSPOSE=1` and `RWKV_VULKAN_FFN_SPLIT_K=2`, the final build sustained 11,260.7 tok/s, 80.7% of CUDA, with a mean of 22.645 ms and P95 of 22.765 ms. Without fusion this case measured 11,268.1 tok/s. The cache adds 4 GiB on the 32-layer checkpoint. Both cached runs matched the ordinary two-part result for the final logits, shift, WKV and elapsed counters.

## Checks and reproduction

- With ordinary weights the seven final runs reproduced their corresponding unfused digests for the last logits, shift, WKV and elapsed counters. At B128 and B256 the reference is the previous Vulkan build. At B129–255 it is the two-part build before fusion. The full-vocabulary sweep after fusion also reproduced both the default and opt-in results byte for byte.
- All 183 generated modules passed `spirv-val --target-env vulkan1.3`. Each of the three tiers passed the FP16 projection test and 21 runnable CTests. One MiSS and two MTP tests lacked fixtures. Capability overrides exercised all three tiers on the same NVIDIA GPU. Other vendors remain untested.
- [TimeMix](../test/tmix_decode_test.cpp) passed 66 bitwise state and output comparisons and [ChannelMix](../test/cmix_decode_test.cpp) passed 230. For two-plane inputs the CPU adds the FP32 values and rounds to FP16 for the explicit residual used by the reference. The regular replay test passed 21 bitwise checks, 36 decode comparisons and three final state checks. W8A16 passed 4,008 projections, 108 paired GEMV comparisons and 17 residual comparisons.
- The local FP64 captures and CUDA comparisons above used temporary diagnostic builds. The commands below exercise the in-tree tests and sustained Vulkan measurements. The checkpoint SHA-256 is `af28887bda33f82a7432e0fcdadd63a9c67ff2690936dc967696c9873cece974`.

```sh
model=/mnt/nvme0n1/rwkv7-g1n-7.2b-20261212-ctx65536.pth
cmake --build build-vulkan -j12
cmake --build build-vulkan -j12 --target rwkv_vulkan_fp16_projection_test \
  rwkv_vulkan_prefill_replay_test rwkv_vulkan_tmix_decode_test \
  rwkv_vulkan_cmix_decode_test rwkv_vulkan_w8a16_projection_test
unset RWKV_VULKAN_DISABLE_COOP2 RWKV_VULKAN_DISABLE_COOP RWKV_VULKAN_FFN_TRANSPOSE RWKV_VULKAN_FFN_SPLIT_K
fp=./build-vulkan/rwkv_vulkan_fp16_projection_test
replay=./build-vulkan/rwkv_vulkan_prefill_replay_test
for tier in default khr fallback
do
  (
    if [ "$tier" = khr ]; then export RWKV_VULKAN_DISABLE_COOP2=1; fi
    if [ "$tier" = fallback ]; then export RWKV_VULKAN_DISABLE_COOP=1; fi
    "$fp"
    ctest --test-dir build-vulkan --output-on-failure
  )
done
RWKV_VULKAN_FFN_SPLIT_K=2 "$fp"
./build-vulkan/rwkv_vulkan_tmix_decode_test
./build-vulkan/rwkv_vulkan_cmix_decode_test
./build-vulkan/rwkv_vulkan_w8a16_projection_test
"$replay" "$model"
for batch in 128 256
do
  "$replay" "$model" --decode-soak "$batch" 1080 off
done
for batch in 129 160 192 224 255
do
  RWKV_VULKAN_FFN_SPLIT_K=2 "$replay" "$model" --decode-soak "$batch" 1080 off
done
RWKV_VULKAN_FFN_SPLIT_K=2 RWKV_VULKAN_FFN_TRANSPOSE=1 "$replay" "$model" --decode-soak 255 1080 off
```

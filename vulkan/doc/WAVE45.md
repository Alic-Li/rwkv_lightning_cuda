# Wave 45 · FP16 low-rank input and state regression

2026-12-28 · NVIDIA RTX PRO 6000 Blackwell Workstation Edition · driver 620.73.04 · G1n 7.2B

## Low-rank input

[Projection dispatch](../modeling_rwkv7/kernels/linear/projection.cpp) retains the [Wave 44 tiles](WAVE44.md#dispatch) and adds one configuration of the existing [WAG/WAGV shader](../modeling_rwkv7/kernels/linear/shaders/linear_wagv_rank_in_cm2.comp). All of these shaders use constant clamping. Dense FP16 inference uses the same weight layout, state type and activation functions as before.

- For K=4096 and 128–256 input rows, a CM2 device supporting 256 invocations per workgroup can use a 32×32 output tile with BK=128 and 256 threads. The old path uses BK=64 with 128 threads. The new path halves the iteration count while retaining the same number of output tiles.
- The host still calculates splits and workspace requirements using the original plan. Each split must span a whole number of 128-element tiles. This preserves the K range of each FP32 partial and the reduction order. Pipeline handles are cached separately by tile and preactivation flag.
- Smaller batches retain the previous shader. In two preliminary sweeps the larger workgroup increased B64 latency from 12.615 to 12.705 ms and from 12.613 to 12.727 ms. At B96 the changes had opposite signs. At B128 both sweeps saved about 0.23 ms and at B256 they saved 0.71–0.76 ms. These trials used a temporary binary that enabled the larger workgroup at every size.
- Other K values, devices limited to 128 threads, the KHR path and the non-cooperative path retain the existing low-rank dispatch.

## Testing a long-lived model

The [replay test](../test/prefill_replay_test.cpp) includes an optional `--state-sweep` mode. It uses dense FP16 inference, seed 1380668983 and one model instance throughout. It needs enough VRAM for batch 256 and several GiB of host memory for state downloads.

1. Create a fresh state at each of B1, 8, 32, 48, 63, 64, 65, 80, 96, 127, 128, 129, 192, 255 and 256. Prefill 128 tokens at B1 or two per row elsewhere, then decode six distinct input vectors. Download the entire logit tensor after each call and the shift, WKV and elapsed buffers at the end of each batch.
2. Process three successive chunks at each length in 64, 65, 96, 128, 128, 129, 192 and 256. Start with a fresh single-row state for each entry and download logits and all three state buffers after every chunk.
3. Report the SHA-256 of the 246 concatenated binary digests. The reference at `3f46ac2` for the checkpoint below is `1fd53912f26a002ab83b35dbb5dc1477d28a5554c197b09880a2a59d85230f1c`. This covers 10,832 full logit rows and 39 state snapshots. The expected digest depends on the model and numerical implementation.

```sh
model=/mnt/nvme0n1/rwkv7-g1n-7.2b-20261212-ctx65536.pth
cmake --build build-vulkan --target rwkv_vulkan_fp16_projection_test \
  rwkv_vulkan_w8a16_projection_test rwkv_vulkan_prefill_replay_test
./build-vulkan/rwkv_vulkan_fp16_projection_test
./build-vulkan/rwkv_vulkan_w8a16_projection_test
./build-vulkan/rwkv_vulkan_prefill_replay_test "$model"
./build-vulkan/rwkv_vulkan_prefill_replay_test "$model" --state-sweep
```

The ordinary replay test now exercises three 64-token chunks followed by three 65-token chunks, then lengths 129 and 193. The [projection test](../test/fp16_projection_test.cpp) checks all elements and a guard row in FFN key, FFN value, attention output and three-way RKV projections at 14 row counts. It also checks 40 K=4096 rank input cases including empty groups, deferred reductions and row counts 127, 128, 129, 256 and 257.

## Experiments excluded from the runtime

The [llama.cpp CM2 shader](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-vulkan/vulkan-shaders/mul_mm_cm2.comp) and the [NVIDIA workgroup example](https://github.com/jeffbolznv/vk_cooperative_matrix_perf/blob/master/shaders/workgroup.comp) motivated tests of explicit stride alignment and unchecked tensor loads. The [Khronos GLSL extension](https://github.com/KhronosGroup/GLSL/blob/main/extensions/nv/GLSL_NV_cooperative_matrix2.txt) describes the clamp modes and clipping behavior.

Some variants passed the numerical tests in isolation but triggered NVIDIA Xid 13 GPU memory faults during the state sweep. A diagnostic build waiting after each dispatch localized one failure to the first layer's 64×80 RKV dispatch on a 65-token chunk. Other failures occurred during B256 decode and on a 96-token chunk. Restricting the path to whole tiles and restoring the original RKV shader each failed to establish repeatable stability. The [NVIDIA Xid catalog](https://docs.nvidia.com/deploy/xid-errors/latest/analyzing-xid-catalog.html) lists multiple possible causes for this exception. The exact cause remains unresolved. The runtime excludes all unchecked variants, including the low-rank and vocabulary paths.

## Validation

On the same GPU, the default configuration and the two fallback configurations each passed the applicable FP16 projection tests. Each CTest run passed 21 cases, with `rwkv_miss_model_test`, `rwkv_mtp_test` and `rwkv_mtp_k6_test` skipped for missing fixtures. The two fallback runs forced the capabilities off in software. Other physical GPUs were not tested.

```sh
ctest --test-dir build-vulkan --output-on-failure
for flag in RWKV_VULKAN_DISABLE_COOP2 RWKV_VULKAN_DISABLE_COOP; do
  env "$flag=1" ./build-vulkan/rwkv_vulkan_fp16_projection_test
  env "$flag=1" ctest --test-dir build-vulkan --output-on-failure
done
```

The default path passed all 56 wide projection cases and all 40 wide rank input cases. All 21 compiled CM2 FP16 GEMM, RKV and rank input modules passed `spirv-val --target-env vulkan1.3`. W8A16 passed 4,008 projections, 108 paired GEMV comparisons and 17 residual checks. The replay test matched all 21 logit and state comparisons, 36 synchronous and asynchronous decode outputs and three final states.

The full sweep matched the control digest above. Two additional fixed-input comparisons used four random decode vectors per batch after the same prompt protocol as the sweep.

- For B1, 48, 64, 96, 128, 192 and 256, the 3,140 full-vocabulary FP32 rows retained SHA-256 `d9e3fcb16040b7d6fbb5b0f544db7f8e689ad089944f1ca7d3db7ce25bdb5837`. Thus the [comparison with CUDA](WAVE44.md#numerical-checks) still applies. The mean cosine was 0.99999936, the minimum was 0.99970913 and 3,125 of 3,140 top tokens matched. Four of the 15 differing picks were exact CUDA ties.
- For B16, 17, 24, 31, 33, 112, 160 and 224, the additional 2,468 rows matched Wave 44 with SHA-256 `d1b92e7501616da62ce0b248875758ad983ac600b201d144968dae778db172c8`.

## Synchronous decode

All four Release binaries ran serially on the same GPU in Wave 45, CUDA, Wave 44 and control order. The control is `3f46ac2`. All runs used the checkpoint above, seed 1380668983, dense FFN, FP16 state, graph replay, no MTP and the full vocabulary projection. Loading and sampling are excluded.

Each run used a temporary driver based on [bench_model.cpp](../../tools/bench_model.cpp) with 32 prompt tokens per row, 12 warmups and 60 samples per batch, descending from 256 rows to 1. The table reports median milliseconds per decode step. P gives the median time for a separate 1024-token prefill in eight 128-token chunks before each sweep, with one warmup and nine samples. Positive savings indicate less time spent in Wave 45. A positive CUDA gap indicates higher latency in Wave 45.

| Batch | Control | Wave 44 | Wave 45 | CUDA | Saved vs control | Saved vs Wave 44 | Gap to CUDA |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 9.053 | 9.073 | 9.069 | 8.994 | -0.2% | 0.0% | +0.8% |
| 4 | 9.415 | 9.424 | 9.433 | 9.351 | -0.2% | -0.1% | +0.9% |
| 8 | 10.321 | 10.313 | 10.328 | 9.359 | -0.1% | -0.1% | +10.4% |
| 16 | 10.386 | 10.370 | 10.399 | 9.547 | -0.1% | -0.3% | +8.9% |
| 32 | 10.889 | 10.883 | 10.893 | 10.189 | 0.0% | -0.1% | +6.9% |
| 64 | 14.316 | 12.634 | 12.606 | 11.564 | +11.9% | +0.2% | +9.0% |
| 96 | 15.786 | 15.239 | 14.225 | 12.865 | +9.9% | +6.7% | +10.6% |
| 128 | 16.928 | 16.884 | 16.114 | 13.310 | +4.8% | +4.6% | +21.1% |
| 160 | 27.168 | 24.766 | 23.216 | 14.586 | +14.5% | +6.3% | +59.2% |
| 192 | 28.025 | 24.753 | 24.366 | 16.238 | +13.1% | +1.6% | +50.1% |
| 224 | 29.896 | 101.933 | 67.842 | 16.781 | — | — | — |
| 256 | 29.208 | 27.897 | 27.082 | 18.422 | +7.3% | +2.9% | +47.0% |
| P | 133.961 | 129.732 | 128.141 | 128.912 | +4.3% | +1.2% | -0.6% |

Wave 45 leaves decode below B128 unchanged from Wave 44. Differences there illustrate run-to-run variation. In particular, the Wave 44 B96 measurement was about 1 ms slower than earlier runs. Its B128 and B160 samples also ran slower than in the previous descending sweep (16.310 and 23.360 ms). The two preliminary pairs above are a better indication of the incremental change at B128. The B224 latency spikes affect both Wave 44 and Wave 45, so the table omits percentage comparisons at that size.

### Repeat in ascending order

The repeat used CUDA, Wave 45, the control and Wave 44 in that order, with the same warmup, sample and prompt settings. Each run finished with three alternating B224 and B256 pairs.

| Batch | Control | Wave 44 | Wave 45 | CUDA |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 9.044 | 9.110 | 9.083 | 8.994 |
| 64 | 14.331 | 12.625 | 12.665 | 11.561 |
| 96 | 15.773 | 14.292 | 14.242 | 12.876 |
| 128 | 16.871 | 16.352 | 19.136 | 13.306 |
| 160 | 27.083 | 23.523 | 23.431 | 14.625 |
| 192 | 28.154 | 24.695 | 24.568 | 16.340 |
| 224 | 29.976 | 28.463 | 28.026 | 16.928 |
| 256 | 29.256 | 27.984 | 67.699 | 18.452 |
| 224 | 30.018 | 28.460 | 122.264 | 16.948 |
| 256 | 29.233 | 28.104 | 85.827 | 18.488 |
| 224 | 29.837 | 28.532 | 55.121 | 16.972 |
| 256 | 29.257 | 28.200 | 85.925 | 18.497 |
| P | 133.762 | 129.401 | 128.280 | 129.023 |

The same Wave 45 executable repeated the entire ascending series later. The three B224 medians were 27.976, 28.038 and 28.072 ms. The three B256 medians were 27.542, 27.605 and 27.657 ms. B128 measured 16.296 ms. This variability precludes a claim of sustained large-batch speedup.

### Latency investigation

- A separate process disabled graph replay using `RWKV_VULKAN_GRAPHS=0` and ran three B224 and B256 pairs without the initial smaller batches. Another process enabled replay and repeated the same sequence. Both used 12 warmups and 60 samples per batch. Disabling replay did not eliminate slow steps. Of 180 B256 samples, seven exceeded 40 ms with replay off and 80 exceeded 40 ms with replay on. The slowest steps were 167.23 and 198.24 ms respectively. B224 remained under 32 ms in both of these runs. The driver did not log an Xid during these tests.
- A temporary binary restored the control RKV and FFN key tiles for 193–256 rows while keeping the BK=128 rank input. Its B224 medians were 29.140, 29.259 and 35.868 ms, and B256 was 28.493, 28.499 and 28.433 ms. This test did not isolate the cause of the spikes.
- A separate `RWKV_VULKAN_PROFILE=1` run with graph replay disabled and barriers around each dispatch measured 206.78 µs for FFN value, 180.82 µs for FFN key, 170.59 µs for three-way RKV, 137.20 µs for WKV and 31.87 µs for low-rank input per layer at B256. Each average covers 320 dispatches. Wave 44 had measured 42.21 µs for low-rank input in an earlier profile. FFN key and value together still accounted for 45% of the measured GPU time in Wave 45.

A final test recorded every step in control, Wave 44 and Wave 45 order, each with replay enabled. Each process ran the sequence B224, B256 three times with 12 warmups and 60 samples per batch. The table pools 180 measurements for each row. P95 is the 172nd sorted observation. All times are milliseconds.

| Version | Batch | Median | P95 | Max | Steps over 40 ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| Control | 224 | 30.024 | 135.928 | 229.064 | 50 |
| Control | 256 | 29.054 | 37.900 | 40.801 | 2 |
| Wave 44 | 224 | 29.017 | 121.678 | 212.035 | 89 |
| Wave 44 | 256 | 30.010 | 111.547 | 173.078 | 39 |
| Wave 45 | 224 | 28.234 | 166.984 | 276.826 | 35 |
| Wave 45 | 256 | 30.552 | 127.442 | 199.293 | 72 |

The spikes also occurred with the original code. Wave 45 had a worse B256 median and more slow steps than the control in this test. The cause and the contribution of each tile choice remain unresolved. The reported 27.082 ms B256 result is specific to the descending sweep. The two prefill measurements were within 1% of CUDA, and the decode measurements do not establish CUDA parity.

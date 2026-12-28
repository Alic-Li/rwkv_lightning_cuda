# Wave 52 · FP16 FFN value at 17–32 decode rows

2026-12-28 · NVIDIA RTX PRO 6000 Blackwell Workstation Edition · driver 620.73.04 · Release · CUDA SM 120

With `--cmix-sparse off` on both backends, B17 sustained 1,724 tokens/s on Vulkan and 1,723 on CUDA. These numbers are effectively tied. At B32, Vulkan reached 98.4% of CUDA throughput. CUDA had lower P95 latency at both batch sizes.

## Implementation

The [Wave 50 offset pass](WAVE50.md#implementation) reuses one weight row when a channel is exactly zero in every sequence. It only runs on verified finite FP16 weights. As the batch grows, fewer channels qualify. The savings depend on the input and recurrent state.

The [matrix shader](../modeling_rwkv7/kernels/linear/shaders/gemm_f16_coop_nn_offsets.comp) now has two compile-time tile sizes. With 17–32 rows, one subgroup computes 32 × 64 outputs, using two 16-row fragments that share each weight fragment. Each step stages 64 K positions. The 8–16 row version keeps its 16 × 32 tile and 128 K positions. Both variants load eight activation vectors and sixteen weight vectors per lane per step. Including padding, shared memory usage is 13,824 bytes for the larger output tile and 14,592 bytes for the smaller one.

The [dispatch](../modeling_rwkv7/kernels/linear/projection.cpp) keeps the existing CM2 capability, shape, buffer alignment, workspace and overlap checks. The five partitions still cover 3,328, 3,328, 3,328, 3,328 and 3,072 K elements. Both variants retain the original order of 16-wide matrix operations and the FP32 Split-K reduction. No new persistent buffers are needed. Portable KHR and non-cooperative routing are unchanged.

## Sustained decode

The [Wave 49 protocol](WAVE49.md#sustained-decode) uses a 32-token prompt, 12 warmup calls and 1,080 timed synchronous steps with changing tokens. Each row below represents one process per backend. Wave 49 used the same B17–32 path as Wave 51. Throughput uses the mean step time and includes the full vocabulary head. It excludes sampling and host readback.

| Batch | Wave 49 tok/s | Wave 52 tok/s | CUDA tok/s | Gain over Wave 49 | Vulkan mean ms | Vulkan P95 ms | CUDA mean ms | CUDA P95 ms |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 17 | 1,670.8 | 1,724.0 | 1,723.1 | 3.2% | 9.861 | 9.946 | 9.866 | 9.874 |
| 32 | 3,010.7 | 3,076.0 | 3,126.8 | 2.2% | 10.403 | 10.551 | 10.234 | 10.243 |

```sh
model=/mnt/nvme0n1/rwkv7-g1n-7.2b-20261212-ctx65536.pth
cmake --build build-vulkan -j12 --target rwkv_vulkan_fp16_projection_test rwkv_vulkan_prefill_replay_test
./build-vulkan/rwkv_vulkan_fp16_projection_test
./build-vulkan/rwkv_vulkan_prefill_replay_test "$model" --state-sweep
./build-vulkan/rwkv_vulkan_prefill_replay_test "$model" --indexed-sweep
for batch in 17 32; do
  ./build-vulkan/rwkv_vulkan_prefill_replay_test "$model" --decode-soak "$batch" 1080 off
done
```

## Tile selection

Preliminary process medians in milliseconds with fixed decode IDs, 12 warmups and 60 measured steps. Each candidate uses 32 rows. The 64 × 64 variant was fastest at every measured batch size.

| Columns × K | B17 | B20 | B24 | B28 | B32 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Original CM2 | 10.176 | 10.261 | 10.382 | 10.487 | 10.734 |
| 32 × 128 | 10.358 | 10.469 | 10.600 | 10.794 | 10.910 |
| 64 × 64 | 9.853 | 10.005 | 10.116 | 10.307 | 10.515 |
| 64 × 128 | 10.526 | 10.582 | 10.762 | 10.839 | 10.922 |

## Fixed-input retest

The final shader also ran in ascending and descending batch order against the original path in Wave 50 and CUDA. All three used `off`. Each value is the midpoint of the two process medians under the [fixed-input protocol](WAVE49.md#fixed-input-sweep). At B17 the short retest was 0.8% behind CUDA, while the changing-input soak was within 0.1%. The B8, B12 and B16 retest took 8.855, 9.189 and 9.442 ms respectively, within 0.4% of [Wave 50](WAVE50.md#fixed-inputs).

| Batch | Wave 50 ms | Wave 52 ms | CUDA ms | Vulkan / CUDA throughput |
| ---: | ---: | ---: | ---: | ---: |
| 17 | 10.173 | 9.941 | 9.863 | 99.2% |
| 20 | 10.238 | 10.025 | 9.941 | 99.2% |
| 24 | 10.369 | 10.149 | 10.054 | 99.1% |
| 28 | 10.477 | 10.324 | 10.131 | 98.1% |
| 32 | 10.676 | 10.444 | 10.209 | 97.8% |

## Validation

- On the default tier the [projection test](../test/fp16_projection_test.cpp) compared every FP32 partial, FP16 output and guard for each batch size from 1 to 32 with the original shader. All comparisons passed, including the B8 in-place case. All 64 sparse partials and their final reduction also matched.
- The full-vocabulary comparison used a single MT19937 generator seeded with 1380668983. Batches 17 through 32 ran in order, each starting with a new state, 32 prompt tokens per sequence and six changing decode inputs. Tokens used the generator output modulo 65,536. All 2,352 FP32 logit rows with `off` matched Wave 48 byte for byte, SHA-256 `f453f9d97c1495346c7d4b87ce3ce07debb6446003efa9313e4fc189c7f5e77e`. Both [Wave 50 comparisons](WAVE50.md#validation) also reproduced their original digests for B8–16 with `off` and B1–16 with `no-fc`.
- On the same B17–32 inputs, CUDA and Vulkan agreed on 2,343 of 2,352 argmax tokens. Three of the nine differences were ties on CUDA. The largest CUDA margin between the two competing tokens was 0.017578125. Mean cosine was 0.99999979, minimum 0.99999580 and largest absolute logit difference 0.21669. A fixed-input comparison does not guarantee identical sampled sequences.
- The sustained runs matched the previous Vulkan final logits, shift, WKV state and elapsed counters. The digests were `f698387de3bbf8e75336d8f11bc7b9f6ce4619a6485d87face582e0d8e54c020` at B17 and `a051fb14e8053671da926a4c3e2d84e5d9408a6c85cf276c84e8909afb9439da` at B32.
- The full sweep through B256 matched [Wave 48](WAVE48.md#validation) across 10,832 rows and 39 full state snapshots, SHA-256 `1fd53912f26a002ab83b35dbb5dc1477d28a5554c197b09880a2a59d85230f1c`. The indexed sweep also matched for 3,324 rows and 11 full state snapshots. Ordinary replay passed 21 bitwise checks, 36 synchronization comparisons and three final state comparisons. W8A16 passed 4,008 projections, 108 paired GEMVs and 17 residual tests.
- All 239 generated shader modules passed SPIR-V validation. The standalone FP16 test and all 21 runnable CTest cases passed on each of the [three tiers](../README.md#build--test). The MiSS model and two MTP tests lacked fixtures. All runs used the same NVIDIA card. AMD and Intel hardware remain untested.

## Remaining costs

A separate `RWKV_VULKAN_PROFILE=1` trace used `no-fc`, a 32-token prompt, three warmups and ten measured steps. Each entry averages 320 invocations. Profiling disables graphs and adds barriers around dispatches. These numbers help identify expensive kernels and cannot be added to predict normal decode latency.

| Batch | FFN key + ReLU² µs | RKV µs | FFN value multiply µs | Offset pass µs |
| ---: | ---: | ---: | ---: | ---: |
| 8 | 90.38 | 67.85 | 43.59 | 2.91 |
| 12 | 91.38 | 68.16 | 46.32 | 4.86 |
| 32 | 93.75 | 70.29 | 78.43 | 4.87 |
| 128 | 106.28 | 84.64 | 148.92 | — |
| 256 | 168.07 | 128.14 | 174.70 | — |

The B8 value multiply and offset pass together took 46.50 µs per layer, down from 87.10 µs in the Wave 48 `off` trace. B8 uses the same Vulkan FFN route in both modes. At B8 and B12 the key and RKV projections together accounted for over half the traced time. At B256, the two FFN projections accounted for 45.1% and the fused WKV kernel another 18.0%.

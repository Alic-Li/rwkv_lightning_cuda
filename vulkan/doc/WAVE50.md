# Wave 50 · FP16 FFN value for 8–16 decode rows

2026-12-28 · NVIDIA RTX PRO 6000 Blackwell Workstation Edition · driver 620.73.04 · Release · CUDA SM 120

This round used the [Wave 49](WAVE49.md) model, inputs, test driver and graph settings. The previous Vulkan path used a regular CM2 multiply at B8–16. The new path reduces weight traffic when some FFN channels are zero across the entire batch. It leaves the B1–7 optimizations in place. At B8 and B16, sustained throughput with `--cmix-sparse off` rose by 9.6% and 8.0% over Wave 49. With `no-fc` the largest gap remains where CUDA still takes its separate sparse route.

## Implementation

1. The [offset pass](../modeling_rwkv7/kernels/linear/shaders/ffn_value_offsets.comp) scans the activations in four-element vectors and ORs the FP32 bits of each channel across the batch. Ignoring the sign bit allows both encodings of zero. Every channel with any nonzero multiplier keeps its own weight offset. An all-zero channel can reuse weight row zero because the loader has checked the entire FP16 weight matrix for finiteness. Repeated weight addresses improve cache reuse. The number of matrix operations stays fixed.
2. The offset table needs 16,384 unsigned integers. The FP16 result at B8 occupies exactly 65,536 bytes. Its storage is idle until the Split-K reduction. The [dispatcher](../modeling_rwkv7/kernels/linear/projection.cpp) uses this space after checking for input overlap. The offset pass completes before the matrix kernel reads the table. The matrix kernel finishes reading the table and writing partials before reduction overwrites it with the final result. There is no additional device allocation.
3. The [matrix kernel](../modeling_rwkv7/kernels/linear/shaders/gemm_f16_coop_nn_offsets.comp) uses one 32-lane subgroup per 16 × 32 output tile. It stages 128 K positions per iteration. Each shared-memory row has one vector of padding, following the layout used by the backend's other cooperative shaders. The 16 × 16 × 16 KHR operations keep increasing K order. Missing rows repeat the last activation row, then only valid rows reach the output.
4. The original CM2 plan divides 256 logical tiles into five partitions. The first four contain 52 tiles of 64 elements, the last has 48. All five lengths are divisible by 128. The partition boundaries, FP32 partial layout, reduction and final rounding remain unchanged.
5. The new selection is restricted to the CM2 tier with FP16 KHR matrix support, 32-lane subgroup size control, at least 16 KiB of shared memory, verified finite weights, contiguous aligned buffers, five splits and K=16,384, N=4,096. The matrix kernel uses 14,592 bytes of shared memory. Unverified weights, insufficient workspace, overlapping input and offset storage, and unsupported shapes or devices retain their prior route. The portable KHR and universal Vulkan tiers have the same routing as before.

The [llama.cpp Vulkan attention shader](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-vulkan/vulkan-shaders/flash_attn_cm2.comp) provided a reference for mapping sparse locations separately from the matrix operation. Here a small table identifies reusable rows. The multiply uses the repository's existing KHR fragment layout.

## Sustained decode

Batch size counts simultaneous sequences. Each process used a 32-token prompt, 12 warmups and 1,080 changing-token synchronous steps. Throughput uses mean step time. The final column divides CUDA mean latency by Vulkan mean latency. Each row is one process per backend. A single step computes all logits and excludes sampling and host readback.

| Mode | Batch | Wave 49 tok/s | Wave 50 tok/s | CUDA tok/s | Vulkan mean ms | Vulkan P95 ms | CUDA mean ms | Vulkan / CUDA |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| off | 8 | 827.2 | 906.8 | 855.7 | 8.822 | 8.891 | 9.349 | 106.0% |
| off | 16 | 1,587.2 | 1,713.6 | 1,675.5 | 9.337 | 9.450 | 9.549 | 102.3% |
| no-fc | 8 | — | 905.6 | 1,079.1 | 8.834 | 8.915 | 7.413 | 83.9% |

## Fixed inputs

The [Wave 49 protocol](WAVE49.md#fixed-input-sweep) uses 12 warmups and 60 measured steps, then takes the midpoint of process medians in ascending and descending batch order. The recurrent state advances on every call. The short sweep uses fixed input IDs. Both the old and new Vulkan runs use FP16. The `off` setting retains the same numerical result with activation-dependent weight traffic. At these batch sizes Vulkan uses the same value projection under either setting, so the two Vulkan columns also illustrate run-to-run variation.

| Batch | Vulkan off ms | CUDA off ms | Ratio | Vulkan no-fc ms | CUDA no-fc ms | Ratio |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | 8.869 | 9.356 | 105.5% | 8.905 | 7.670 | 86.1% |
| 9 | 9.016 | 9.498 | 105.3% | 8.981 | 7.803 | 86.9% |
| 10 | 9.153 | 9.508 | 103.9% | 9.113 | 7.932 | 87.0% |
| 11 | 9.105 | 9.526 | 104.6% | 9.085 | 7.984 | 87.9% |
| 12 | 9.222 | 9.469 | 102.7% | 9.259 | 8.096 | 87.4% |
| 13 | 9.334 | 9.568 | 102.5% | 9.340 | 9.569 | 102.5% |
| 14 | 9.422 | 9.586 | 101.7% | 9.458 | 9.587 | 101.4% |
| 15 | 9.436 | 9.618 | 101.9% | 9.466 | 9.619 | 101.6% |
| 16 | 9.413 | 9.546 | 101.4% | 9.404 | 9.550 | 101.5% |

## Tile sweep

One process median per candidate with `off`. The selected tile had the lowest time at each of the three batch sizes. These preliminary timings were taken before the final dispatch guards and readability changes.

| Columns × K per iteration | B8 ms | B12 ms | B16 ms |
| ---: | ---: | ---: | ---: |
| 16 × 128 | 8.937 | 9.350 | 9.543 |
| 16 × 256 | 9.736 | 10.060 | 10.095 |
| 16 × 64 | 9.198 | 9.654 | 9.865 |
| 32 × 128 | 8.836 | 9.165 | 9.392 |
| 32 × 256 | 9.350 | 9.720 | 9.860 |
| 32 × 32 | 10.316 | 10.786 | 11.018 |
| 32 × 64 | 9.070 | 9.501 | 9.769 |
| 64 × 128 | 9.190 | 9.483 | 9.582 |
| 64 × 32 | 10.029 | 10.427 | 10.613 |
| 64 × 64 | 8.937 | 9.269 | 9.560 |

## Validation

The test commands are in [Wave 49](WAVE49.md#validation). Use `--decode-soak 8 1080 off`, `--decode-soak 16 1080 off` and `--decode-soak 8 1080 no-fc` for the sustained rows. The built-in `--indexed-sweep` also covers B8 and B16.

- The [projection test](../test/fp16_projection_test.cpp) compared every FP32 partial and the entire FP16 output, including guard regions, against the original shaders at M=1–16. The in-place B8 test also matched. The test uses signed zeros, the minimum FP16 subnormal, dense and empty regions, and channels with only one active row.
- The small ordinary state sweep and the 3,324-row indexed sweep matched the [Wave 48 baselines](WAVE48.md#validation). The B8 and B16 sustained `off` runs matched the previous final logits and full state with SHA-256 digests `7e47bf03c40fe97f8eba65d4ef8bd61804b7955ef6619e64372252dc196cd62b` and `500fe7efabb187268bf4a8eeedab65734ee17e814dab5a92d4743f102c20f893`. The B8 `no-fc` digest matched B8 `off` on Vulkan.
- A separate comparison started a single MT19937 generator at seed 1380668983, then processed B8–16 in order with 32 prompt tokens per row followed by 12 changing decode steps. All 1,296 full vocabulary FP32 outputs with `off` matched Wave 48 byte for byte, SHA-256 `f6836fcb2cc0e03b4eb6f624c004425433fcc34258ba630bd86bbcf3e7626b34`. Against CUDA, 1,289 argmax tokens agreed. Four of the other seven rows were ties on CUDA. Mean per-row cosine was 0.99999978, minimum 0.99999435, maximum absolute difference 0.26761.
- The companion `no-fc` comparison started at B1 and continued through B16. All Vulkan logit bits matched Wave 48, SHA-256 `690f8471eb99d6a37184c4c342c1ebc3fc3042d8d8e9002d244b1443c097fa99`. On 1,632 rows, CUDA and Vulkan agreed on 1,625 argmax tokens. Four of the seven differences were ties on CUDA, and the largest CUDA margin between the two choices was 0.01464844. Mean cosine was 0.99999970, minimum 0.99999435 and maximum absolute difference 0.32732. This is one CUDA run. Two B1 CUDA `no-fc` soaks on the same inputs produced different final digests and mean times of 6.61046 and 6.61060 ms. Bitwise regression checks therefore use the previous Vulkan build.
- SPIR-V validation passed for the offset pass targeting Vulkan 1.2 and the KHR multiply targeting Vulkan 1.3. The ordinary replay, W8A16, standalone FP16 projection and three-tier CTest runs repeated the Wave 49 results. The NVIDIA device, missing fixtures and linker warning are unchanged.

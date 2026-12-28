# Wave 55 · Mid-batch FP16 decode

2026-12-28 · RTX PRO 6000 Blackwell Workstation Edition · driver 620.73.04 · Release · CUDA SM 120

At B64 with `--cmix-sparse off`, the optional transpose cache brought Vulkan within 1% of CUDA, slightly ahead in both sustained runs. The cache adds 4 GiB of weights on the G1n 7.2B checkpoint. It remains off by default. CUDA led at B80 and B96 even with the cache enabled.

## Dispatch

The [projection changes](../modeling_rwkv7/kernels/linear/projection.cpp) target Tier 1 on the 4096-channel model. The KHR and non-cooperative paths retain their original implementations. Tile sizes below are M × N × K.

- **Low-rank output at 33–64 rows.** The [WAG/WAGV shader](../modeling_rwkv7/kernels/linear/shaders/linear_wagv_rank_out_cm2.comp) assigns the first workgroup plane to the 480-wide gate. Each group uses 32 × 64 × 128 with 128 threads. Input and weight tensor views start at the tile origin. Constant clamping handles the last row tile and the last K step of ranks 480 and 96. This path requires aligned, preactivated inputs, direct push constants and ranks 128, 128, 480 and optionally 96. The value residual still uses the same FP32 sigmoid and final FP16 store.
- **FFN key at 49–64 rows.** One 64 × 96 × 128 tile covers the rows previously handled by two 32-row tiles. This halves the grid from 342 workgroups to 171, with the same dot product order and fused ReLU². In an isolated comparison with the cache enabled this changed the B64 step from 11.764 to 11.546 ms. At B48 it went from 11.248 to 11.315 ms, so smaller batches retain 32-row tiles.
- **FFN value at 33–96 rows.** With ordinary K × N weights, the 64 × 64 × 128 kernel at 33–64 rows now addresses both input and weight relative to the tile origin. At 65–96 rows the 96 × 64 × 128 kernel uses a local activation tile and a slice of the full weight tensor, as it does at 129–192 rows. In a synthetic benchmark with rotating weight buffers this reduced B80 time from 115.55 to 108.29 µs and B96 from 122.38 to 112.34 µs.

The [optional cache](WAVE53.md#optional-ffn-cache) now covers B33–256 for ordinary and indexed decode without adapters. Its N × K copies use 32 × 96 × 128 at 33–64 and 64 × 96 × 128 at 65–96. The existing routes above 96 rows are unchanged. Model buffers grow from 14,146 to 18,242 MiB. Check the load log for `ffn_value_nk_mib=4096`. State and scratch allocations come on top of this.

At 33–64 rows the N × K logical grid would choose four Split-K partitions instead of the original two. [Dense FFN dispatch](../modeling_rwkv7/linear/dispatch.cpp) computes the workspace size for K × N and limits the cached call to those bytes, even if another operation expanded the shared workspace. This preserves the FP32 partials for K = [0, 8192) and [8192, 16384) and their reduction order. The direct path still works without a workspace.

The [CUTLASS discussion of tiling](https://developer.nvidia.com/blog/cutlass-linear-algebra-cuda/) and [NVIDIA's Vulkan tensor layout examples](https://www.vulkan.org/user/pages/09.events/vulkanised-2025/T47-Jeff-Bolz-NVIDIA.pdf#page=9) informed the experiments. The timing comparisons above are local measurements.

## Sustained decode

The [Wave 49 protocol](WAVE49.md#sustained-decode) uses a 32-token prompt, 12 warmups and 1,080 synchronous steps with changing input IDs and a persistent recurrent state. Each step produces all 65,536 logits. Both backends use FP16, graphs and no MTP. The table uses `--cmix-sparse off` throughout. Throughput is batch size divided by mean step time.

| Batch | Wave 54 tok/s | Default tok/s | Cached tok/s | CUDA tok/s | Default / CUDA | Cached / CUDA |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 48 | 4,168.2 | 4,232.4 | 4,266.6 | 4,330.9 | 97.7% | 98.5% |
| 64 | 5,331.1 | 5,448.5 | 5,574.9 | 5,538.2 | 98.4% | 100.7% |
| 80 | 6,139.3 | 6,216.9 | 6,316.2 | 6,659.7 | 93.4% | 94.8% |
| 96 | 7,175.5 | 7,221.7 | 7,347.7 | 7,458.7 | 96.8% | 98.5% |

The Wave 54 B64 control comes from its [sustained test](WAVE54.md#sustained-decode). The other controls are fresh measurements. Timings use the same shaders and grids as the final build for the measured shapes. Some runs precede the final capability checks or tuning of the uncached 33–64 row value kernel. Each cell uses one run. The B64 repeat below used separate Vulkan and CUDA processes. The first cached Vulkan run had a slower P95 than CUDA, the second a faster one. Both cached runs had a higher maximum step time.

| B64 run | Mean ms | P95 ms | Max ms | tok/s |
| --- | ---: | ---: | ---: | ---: |
| Vulkan default | 11.746 | 11.810 | 13.730 | 5,448.5 |
| Vulkan cached 1 | 11.480 | 11.624 | 13.380 | 5,574.9 |
| CUDA 1 | 11.556 | 11.570 | 11.756 | 5,538.2 |
| Vulkan cached 2 | 11.477 | 11.526 | 13.425 | 5,576.3 |
| CUDA 2 | 11.561 | 11.574 | 11.807 | 5,535.7 |

A separate B64 run with the default `no-fc` setting measured 5,565.6 tok/s for cached Vulkan and 5,538.6 tok/s for CUDA (100.5%). Vulkan selected the dense FFN at this batch size. Small batches use different routing.

## Fixed inputs

[Fixed inputs](WAVE49.md#fixed-input-sweep) use 12 warmups and the median of 60 synchronous decode steps. The same IDs are supplied at every step while the state evolves. Each cell is a single process median with `--cmix-sparse off`. The CUDA column comes from Wave 53.

| Batch | Wave 54 ms | Default ms | Cached ms | CUDA ms |
| ---: | ---: | ---: | ---: | ---: |
| 33 | 11.191 | 11.009 | 10.847 | 10.683 |
| 48 | 11.513 | 11.361 | 11.207 | 11.097 |
| 64 | 12.028 | 11.885 | 11.464 | 11.560 |
| 80 | 13.005 | 12.872 | 12.609 | 12.003 |
| 96 | 13.367 | 13.288 | 13.032 | 12.862 |

At B56, with the new key and gate active, the previous value shader measured 11.918 ms. Local activation addressing alone measured 11.841 ms. Local addressing for both operands measured 11.554 ms. At B64 the last two were close at 11.893 and 11.885 ms respectively. At B80 the cached path took 12.597 ms with only the value changes. Using two 64-row tiles for the FFN key increased that to 12.894 ms, so the single 96-row tile remains in place.

Two alternatives for the cached B97–128 runs changed the RKV and FFN key grids together. At B97, B112 and B128, a 128 × 128 × 64 tile for both measured 13.369, 13.847 and 14.291 ms versus 13.384, 13.832 and 14.359 ms on the control. Using 64 × 160 × 64 for RKV and 64 × 96 × 128 for the key took 13.801, 14.393 and 14.731 ms. The first trial was within 0.5% of the control, and the second slowed all three batches. Both configurations were excluded.

## Validation

- The [projection test](../test/fp16_projection_test.cpp) compares KN and NK outputs and all FP32 partials, including guard space. It checks 16 batch sizes with direct execution and with a shared buffer large enough to permit four splits below B65. Ten additional comparisons cover the 480-wide gate at B33, 47, 48, 63 and 64, including the in-place value residual. The reference runs the general shaders on 4,128 columns with identical inputs and weights in the first 4,096.
- The full-vocabulary test used a single MT19937 generator seeded with 1380668983 and token IDs modulo 65,536. It started a fresh state at each of B33, 40, 47, 48, 49, 56, 63, 64, 65, 80, 96 and 97 with two prompt tokens per sequence and four changing decode inputs. Both Vulkan layouts matched Wave 54 byte for byte on 2,952 rows of FP32 logits, SHA-256 `3435400b679342dbd43aa75b904465a02077a3d536a7167e8038aed97bc09024`.
- Against CUDA, mean row cosine was 0.99999946 and minimum cosine was 0.99988579. All logits were finite. Argmax agreed on 2,943 of 2,952 rows. Of the nine differences, two were tied on at least one backend. The Vulkan optimizations preserve the previous Vulkan results on these inputs, including its existing differences from CUDA.
- With the cache enabled, the [indexed and ordinary sweeps](../test/prefill_replay_test.cpp) reproduced the [previous digests](WAVE53.md#validation) on 3,324 and 10,832 logit rows and 11 and 39 state snapshots respectively. The 1,080-step runs at B48, 64, 80 and 96 compared only the final logits, shifts, WKV and elapsed counters with Wave 54. Both layouts matched. The B64 Vulkan digest was `00ffa3f61a8ec6b34c1d9e0729310a4525c53233eb79c120b819190e03c534cc`.
- Each tier passed the standalone FP16 projection test and 21 runnable CTests. The MiSS model and two MTP tests lacked fixtures. The fallback tests disabled capabilities on the same NVIDIA GPU. Other vendors were not tested. All 178 active modules passed `spirv-val --target-env vulkan1.3`.
- Ordinary replay passed 21 bitwise comparisons, 36 decode comparisons and three state comparisons. W8A16 passed 4,008 projections, 108 paired GEMVs and 17 residual checks.

## Reproduce

Use the [Release build](../README.md#build--test). The CUDA measurements linked the same timing loop to the CUDA backend. Keep the checkpoint, sparse mode, graph setting and input sequence identical on both backends.

```sh
model=/mnt/nvme0n1/rwkv7-g1n-7.2b-20261212-ctx65536.pth
cmake --build build-vulkan -j12 --target rwkv_vulkan_fp16_projection_test rwkv_vulkan_prefill_replay_test
test_bin=./build-vulkan/rwkv_vulkan_prefill_replay_test
unset RWKV_VULKAN_DISABLE_COOP2 RWKV_VULKAN_DISABLE_COOP RWKV_VULKAN_FFN_TRANSPOSE
./build-vulkan/rwkv_vulkan_fp16_projection_test
for cache in 0 1; do
  for batch in 48 64 80 96; do
    RWKV_VULKAN_FFN_TRANSPOSE=$cache "$test_bin" "$model" --decode-soak "$batch" 1080 off
  done
done
RWKV_VULKAN_FFN_TRANSPOSE=1 "$test_bin" "$model" --decode-soak 64 1080 no-fc
RWKV_VULKAN_FFN_TRANSPOSE=1 "$test_bin" "$model" --indexed-sweep
RWKV_VULKAN_FFN_TRANSPOSE=1 "$test_bin" "$model" --state-sweep
```

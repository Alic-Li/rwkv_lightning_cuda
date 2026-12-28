# Wave 54 · FP16 low-rank inputs and FFN key

2026-12-28 · RTX PRO 6000 Blackwell Workstation Edition · driver 620.73.04 · Release · CUDA SM 120

With the G1n 7.2B checkpoint, Vulkan sustained 10.2% more tokens/s than CUDA at B16 and 1.4% more at B32 in the matched dense test. At B64 and B224 it reached 96.3% and 70.2% of CUDA. The largest improvement over the prior Vulkan build was at B224, where a single FFN key tile covers the batch.

## Dispatch

[Projection dispatch](../modeling_rwkv7/kernels/linear/projection.cpp) changes two Tier 1 kernels on the 4096-channel model. The device must support 256-thread CM2 workgroups. Both changes use the existing FP16 weights and FP32 accumulators without an extra weight copy. The KHR and non-cooperative paths retain their existing grids.

- **WAG and WAGV input.** At K = 4096 and M = 16–32 or 128–256, the [rank-in shader](../modeling_rwkv7/kernels/linear/shaders/linear_wagv_rank_in_cm2.comp) uses a 32 × 64 × 128 tile. This replaces 32 × 32 × 64 at M = 16–32 and 32 × 32 × 128 at M = 128–256. Each rank begins on a fresh column tile. This gives 2 + 2 + 8 + 2 = 14 column blocks for ranks 128, 128, 480 and 96. Rounding their sum once would allocate 13 blocks and miss the final half tile. The shader clamps partial loads and stores at each rank boundary.
- **Split-K.** The original logical grid of 26 columns still selects the split count for WAGV. With sufficient workspace, B64, B96 and B224 use four, two and one partitions respectively. The host checks divisibility by 128 times the actual split count before selecting the new pipeline. A partial covers the same K range as before. The existing FP32 workspace, reduction, synchronization and point corrections are unchanged.
- **FFN key with ReLU².** At 193–224 rows the [key shader](../modeling_rwkv7/kernels/linear/shaders/gemm_f16_cm2.comp) uses a 224 × 96 × 64 tile. One workgroup now covers every row of a weight tile, dropping the grid from 342 to 171 groups. Only N = 16384, K = 4096, FP16 output and a single partition qualify. The row count stays dynamic. Devices whose maximum CM2 dimension is below 224 keep the previous tile.

The [Khronos CM2 proposal](https://docs.vulkan.org/features/latest/features/proposals/VK_NV_cooperative_matrix2.html) and [NVIDIA presentation](https://www.vulkan.org/user/pages/09.events/vulkanised-2025/T47-Jeff-Bolz-NVIDIA.pdf#page=6) informed experiments with flexible dimensions and tensor slices. On this card a rotating-weight benchmark measured 146.29 → 135.94 µs for FFN key at B224. WAGV rank-in measured 12.45 → 10.27 µs at B32 and 31.54 → 28.32 µs at B224. These are synthetic kernel measurements. The real model overlaps low-rank inputs with RKV and includes the subsequent reduction where needed.

## Sustained decode

The [Wave 49 protocol](WAVE49.md#sustained-decode) uses a 32-token prompt, 12 warmups and 1,080 synchronous calls with changing inputs. Each call updates the state and produces all 65,536 logits. Throughput uses mean latency. Both backends use graphs, FP16, no MTP and `--cmix-sparse off`. The optional FFN transpose cache is disabled. See [Wave 53](WAVE53.md#sustained-decode) for separate `no-fc` measurements.

| Batch | Wave 53 tok/s | Wave 54 tok/s | Change | CUDA tok/s | Vulkan / CUDA | Vulkan mean ms | Vulkan P95 ms |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | 1,827.3 | 1,846.4 | +1.0% | 1,675.7 | 110.2% | 8.665 | 8.843 |
| 32 | 3,141.6 | 3,169.4 | +0.9% | 3,126.6 | 101.4% | 10.097 | 10.144 |
| 64 | 5,329.5 | 5,331.1 | +0.0% | 5,538.2 | 96.3% | 12.005 | 12.197 |
| 224 | 9,204.0 | 9,363.3 | +1.7% | 13,342.4 | 70.2% | 23.923 | 24.178 |

At B224 the optional [FFN transpose cache](WAVE53.md#optional-ffn-cache) raised throughput to 9,997.6 tok/s, 6.8% above the uncached path and 74.9% of CUDA. Mean step time fell to 22.406 ms and P95 to 22.642 ms. The model allocation grew from 14,146 to 18,242 MiB. This option remains off by default.

Each entry represents one run. The Vulkan controls for B16, B32 and B64 come from [Wave 53](WAVE53.md#sustained-decode). B224 and all CUDA entries use fresh measurements. The B16, B32 and B224 Vulkan timings use the same kernels and grids as the final configuration, taken before restoring the previous route for 33–127 rows. B64 uses the restored route. The 1,080-step readback includes only the last output and final state. A full distribution of per-step numeric differences cannot be inferred from the final digest.

## Fixed inputs

Each entry below is the median of 60 synchronous steps after 12 warmups with fixed decode IDs and an evolving state, using the [same recipe](WAVE49.md#fixed-input-sweep) and the ordinary weight layout. The controls use the Wave 53 backend and its CUDA comparison. Small changes on identical code paths give an indication of run-to-run variability.

| Batch | Wave 53 ms | Wave 54 ms | CUDA ms | Vulkan / CUDA throughput |
| ---: | ---: | ---: | ---: | ---: |
| 16 | 8.843 | 8.720 | 9.549 | 109.5% |
| 24 | 9.982 | 9.845 | 10.070 | 102.3% |
| 32 | 10.240 | 10.129 | 10.181 | 100.5% |
| 33 | 11.198 | 11.167 | 10.683 | 95.7% |
| 48 | 11.497 | 11.486 | 11.097 | 96.6% |
| 64 | 11.999 | 11.962 | 11.560 | 96.6% |
| 80 | 12.994 | 12.956 | 12.003 | 92.6% |
| 96 | 13.401 | 13.356 | 12.862 | 96.3% |
| 128 | 15.055 | 15.073 | 13.304 | 88.3% |
| 160 | 19.918 | 19.854 | 14.611 | 73.6% |
| 192 | 21.424 | 21.378 | 16.319 | 76.3% |
| 193 | 23.158 | 22.686 | 15.500 | 68.3% |
| 208 | 23.769 | 23.360 | 16.035 | 68.6% |
| 224 | 24.532 | 24.059 | 16.900 | 70.2% |
| 256 | 23.741 | 23.666 | 18.563 | 78.4% |

## Other trials

- The 64-column input tile at B33, B48, B64 and B80 added 0.060, 0.073, 0.047 and 0.054 ms per step over the control in a first sweep. The deployed route retains the 32-column tile here. At B96 the two were within 0.002 ms. The 1,080-step B64 comparison confirmed the choice, with 5,306.5 tok/s on the wider tile and 5,331.1 tok/s on the original.
- A four-subgroup rank-out kernel unrolled the 480, 128 and 96 ranks. In a separate trace with graphs off, its average across B16 and B32 was 9.55 µs versus 11.08 µs. B16 sustained 1,827.4 tok/s versus 1,827.3 on the control, while B32 measured 3,134.7 versus 3,141.6. The extra pipeline was removed.
- A fixed 64 × 96 × 128 KN value projection took 24.568 ms per full B224 decode step versus 24.457 for the control. A second binary used the same SPIR-V as the microbenchmark and included the faster key tile. It measured 24.149 ms, essentially even with the key tile alone at 24.148. The default value projection stays unchanged.
- With only the key change active for B224 decode, sustained throughput reached 9,333.4 tok/s. A separate Wave 53 trace at B224 measured FFN value at 252.55 µs per layer, key at 163.70 µs, RKV at 124.37 µs and fused WKV at 111.91 µs. Timestamp barriers and disabled graphs affect these figures.

## Validation

- The [FP16 projection test](../test/fp16_projection_test.cpp) checks 52 wide rank-in cases against CPU dot products. They include the real rank tuple at M = 16, 32 and 33, using direct output, two and four workspace planes and a deferred reduction. Sentinel checks cover empty groups, the leading element before a shifted output and space after every output. The existing FFN key tests include both boundaries of the 224-row tile and M = 225.
- Two runs of the [full-vocabulary comparison](WAVE45.md#validation) reproduced the prior Vulkan digests for 2,468 and 3,140 rows. The first used B16, 17, 24, 31, 33, 112, 160 and 224, two prompt tokens and four decode steps. The same input IDs on CUDA gave mean row cosine 0.99999953, minimum 0.99974821 and 2,457 matching argmax tokens. One of the 11 differing picks was tied on at least one backend. All values were finite. Vulkan and CUDA use different arithmetic schedules.
- The [replay test](../test/prefill_replay_test.cpp) reproduced the [Wave 53 digests](WAVE53.md#validation) for the indexed sweep (3,324 rows, 11 complete states) and the ordinary sweep (10,832 rows, 39 complete states). The final logits, shifts, WKV state and elapsed counters after 1,080 steps matched earlier Vulkan runs at B16, B32, B64 and B224. With and without the optional cache the B224 SHA-256 was `27ccff050e038f732b6265acfda48bbb4e37001ad528ab251f6662b3610f225a`.
- Ordinary replay passed 21 bitwise comparisons, 36 decode comparisons and three final state comparisons across synchronization modes. W8A16 passed 4,008 projections, 108 paired GEMVs and 17 residual tests.
- All 177 active SPIR-V modules passed `spirv-val --target-env vulkan1.3`. On each of the three tiers, 21 runnable CTest cases and the standalone FP16 projection test passed. One MiSS test and two MTP tests lacked fixtures. These runs used the same NVIDIA card with the [tier overrides](../README.md#build--test). AMD and Intel hardware remain untested.

## Reproduce

Use the [Vulkan Release build](../README.md#build--test). The CUDA comparison linked the same timing loop to the CUDA backend. Use the same checkpoint, sparse mode and generation settings on both backends.

```sh
model=/mnt/nvme0n1/rwkv7-g1n-7.2b-20261212-ctx65536.pth
cmake --build build-vulkan -j12 --target rwkv_vulkan_fp16_projection_test rwkv_vulkan_prefill_replay_test
test_bin=./build-vulkan/rwkv_vulkan_prefill_replay_test
unset RWKV_VULKAN_FFN_TRANSPOSE RWKV_VULKAN_DISABLE_COOP2 RWKV_VULKAN_DISABLE_COOP
./build-vulkan/rwkv_vulkan_fp16_projection_test
for batch in 16 32 64 224; do
  "$test_bin" "$model" --decode-soak "$batch" 1080 off
done
RWKV_VULKAN_FFN_TRANSPOSE=1 "$test_bin" "$model" --decode-soak 224 1080 off
"$test_bin" "$model" --indexed-sweep
"$test_bin" "$model" --state-sweep
```

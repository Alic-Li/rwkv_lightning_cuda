# Wave 44 · 7.2B FP16 projections

[Wave 45](WAVE45.md) adds a low-rank input kernel to these projections and expands the state and boundary tests.

2026-12-28 · NVIDIA RTX PRO 6000 Blackwell Workstation Edition · driver 620.73.04 · Vulkan CM2 and CUDA SM 120 · Release

The control is commit `3f46ac2`. All runs used `rwkv7-g1n-7.2b-20261212-ctx65536.pth` (SHA-256 `af28887bda33f82a7432e0fcdadd63a9c67ff2690936dc967696c9873cece974`), dense FFN, FP16 state, graph replay and seed 1380668983. These are synchronous model timings with the vocabulary projection. Loading, sampling, HTTP and MTP are outside the measurement.

## Dispatch

[FP16 projection dispatch](../modeling_rwkv7/kernels/linear/projection.cpp) selects seven additional builds of the existing [GEMM](../modeling_rwkv7/kernels/linear/shaders/gemm_f16_cm2.comp) and [RKV](../modeling_rwkv7/kernels/linear/shaders/gemm_f16_cm2_3way.comp) shaders. They use 256 invocations on the cooperative matrix 2 path. The row count M includes all tokens in the projection, so prefill can also use these tiles.

| M | RKV, K=N=4096 | FFN key with ReLU², K=4096, N=16384 | FFN value, K=16384, N=4096 |
| --- | --- | --- | --- |
| 33–64 | 64×96 | unchanged | 64×64, BK=128 |
| 65–96 | 96×96 | 96×96 | 96×64, BK=128 |
| 97–128 | 128×96 | 128×96 | unchanged |
| 129–192 | 96×96 | 96×96 | 96×64, BK=128 |
| 193–256 | 128×96 | 128×96 | unchanged |

- With 96 columns, RKV has 43 groups per matrix along N and FFN key has 171, up from 32 and 128. The last tile is partial in both cases. Row tiles of height 96 replace height 128 only where the grid height stays the same.
- For FFN value at M=33–64 one 64-row tile replaces two 32-row tiles, eliminating a repeated read of each weight. At M=65–96 and 129–192 the shader computes fewer padded rows. At K=16384 the one- and two-way splits end on multiples of 128. Doubling BK therefore keeps the original K boundaries. Workspace planning, FP32 partials, reduction order and rounding are unchanged.
- At M=64 the 4096×4096 attention output projection uses dynamic dimensions. This avoids a slow shape specialization on this GPU.
- The smaller M=8–32 RKV trial had inconsistent benefits across sizes. Its original path remains in place. The KHR and non-cooperative fallbacks are unchanged.

## Numerical checks

The [projection test](../test/fp16_projection_test.cpp) uses the actual 4096 and 16384 dimensions at M=33, 64, 65, 96, 97, 128, 129, 192, 193 and 256. Two nonzero activations straddle the midpoint of K. The CPU reference checks every column, all three RKV groups, squared ReLU and an extra guard row. All seven new modules passed `spirv-val --target-env vulkan1.3`.

On the default tier and each of `RWKV_VULKAN_DISABLE_COOP2=1` and `RWKV_VULKAN_DISABLE_COOP=1`, the FP16 projection executable passed and CTest passed 21 cases. The three fixture-dependent cases skipped on each tier were `rwkv_miss_model_test`, `rwkv_mtp_test` and `rwkv_mtp_k6_test`. The real-model replay test passed 13 prefill/decode comparisons and 36 sync/async decode comparisons with three matching final states.

An independent driver checked the control and candidate with B=1, 8, 32, 48, 63, 64, 65, 80, 96, 127, 128, 129, 192, 255 and 256. It used a fresh state per batch, a 128-token prompt for B1 or two tokens per row otherwise, then six new random token vectors. It also checked three successive single-row chunks at each length in the sequence 64, 65, 96, 128, 128, 129, 192, 256, starting with a fresh state at each entry. SHA-256 matched for all 10,832 full logit rows and all 39 shift, WKV and elapsed-counter snapshots.

A separate fixed-input comparison used batches 1, 48, 64, 96, 128, 192 and 256. Each batch started from a fresh state with a 128-token prompt for B1 or two tokens per row otherwise. Four decode steps used new token IDs from the same seeded generator. The 3,140 complete 65,536-element FP32 logit rows were byte-identical between the two Vulkan builds. The concatenated SHA-256 was `d9e3fcb16040b7d6fbb5b0f544db7f8e689ad089944f1ca7d3db7ce25bdb5837`.

Both Vulkan builds had the same differences from CUDA. Mean row cosine similarity was 0.99999936, minimum 0.99970913 and overall RMS error 0.0086055. Argmax agreed on 3,125 of 3,140 rows. On the other 15 rows CUDA's top score exceeded the score for Vulkan's pick by at most 0.014649, with four exact ties. The first mismatch occurred at B48, step 4, zero-based row 9. CUDA tied token IDs 69 and 96 and selected 69 under first-index argmax. Vulkan selected 96.

## Decode

Each batch used a 32-token prompt per row and a fixed vector of distinct decode IDs. The table reports one sweep per binary in control, CUDA, candidate order. The temporary driver used [bench_model.cpp](../../tools/bench_model.cpp) with 12 warmups and 60 measured steps. Times are median milliseconds per step. Positive savings denote a reduction from the control. Positive gaps denote higher latency than CUDA. Changes at B1–32 illustrate run-to-run variability on unchanged decode paths.

| Batch | Control | Vulkan | CUDA | Saved | Gap to CUDA |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 9.167 | 9.093 | 8.998 | +0.8% | +1.0% |
| 4 | 9.539 | 9.524 | 9.339 | +0.2% | +2.0% |
| 8 | 10.506 | 10.493 | 9.375 | +0.1% | +11.9% |
| 16 | 10.486 | 10.498 | 9.557 | -0.1% | +9.9% |
| 32 | 11.001 | 10.965 | 10.236 | +0.3% | +7.1% |
| 48 | 12.376 | 12.171 | 11.060 | +1.7% | +10.0% |
| 63 | 12.829 | 12.729 | 11.539 | +0.8% | +10.3% |
| 64 | 14.335 | 12.662 | 11.596 | +11.7% | +9.2% |
| 65 | 15.128 | 13.484 | 11.773 | +10.9% | +14.5% |
| 80 | 15.463 | 13.877 | 12.009 | +10.3% | +15.6% |
| 96 | 15.751 | 14.260 | 13.043 | +9.5% | +9.3% |
| 112 | 16.452 | 15.999 | 12.867 | +2.8% | +24.3% |
| 128 | 16.816 | 16.472 | 13.420 | +2.0% | +22.7% |
| 192 | 27.794 | 24.766 | 16.286 | +10.9% | +52.1% |
| 256 | 29.197 | 27.825 | 18.597 | +4.7% | +49.6% |

## Prefill and repeat measurements

Each prefill used a fresh single-row state, eight 128-token chunks and one warmup. The first run used [rwkv_prefill_bench](../../tools/calibration/prefill_bench.cpp). The second used the same prefill loop with nine repeats immediately before a second decode sweep. Times are medians in milliseconds for 1024 tokens.

| Samples | Control | Vulkan | CUDA | Saved | Gap to CUDA |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 3 | 134.628 | 129.954 | 129.470 | +3.5% | +0.4% |
| 9 | 134.780 | 130.755 | 129.263 | +3.0% | +1.2% |

The repeat ran in candidate, CUDA, control order with the same decode warmup and sample counts.

| Batch | Control | Vulkan | CUDA | Saved | Gap to CUDA |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 9.066 | 9.117 | 9.004 | -0.6% | +1.3% |
| 64 | 14.253 | 12.580 | 11.568 | +11.7% | +8.7% |
| 96 | 15.910 | 14.276 | 12.895 | +10.3% | +10.7% |
| 128 | 16.832 | 16.238 | 13.313 | +3.5% | +22.0% |
| 192 | 28.209 | 24.621 | 16.224 | +12.7% | +51.8% |
| 256 | 29.226 | 27.597 | 18.313 | +5.6% | +50.7% |

The B63 to B64 step fell from 1.506 to −0.067 ms in the first sweep. B64 saved 11.7% in both sweeps. The savings are smaller at B128, where the FFN value projection retains its original tile. B192 and B256 still take about 1.5 times as long as CUDA. Prefill and single-row decode were close to CUDA in both runs. Neither measurement establishes a Vulkan lead.

## Running the repository tests

From the repository root with a Release Vulkan build, the following commands run the projection checks, model replay and the standard benchmark drivers. The stock decode driver uses three warmups and ten samples. The longer sweeps above used temporary copies with the counts described in each section.

```sh
model=/mnt/nvme0n1/rwkv7-g1n-7.2b-20261212-ctx65536.pth
cmake --build build-vulkan --target rwkv_model_bench rwkv_prefill_bench \
  rwkv_vulkan_fp16_projection_test rwkv_vulkan_prefill_replay_test
./build-vulkan/rwkv_vulkan_fp16_projection_test
./build-vulkan/rwkv_vulkan_prefill_replay_test "$model"
./build-vulkan/rwkv_model_bench "$model" --cmix-sparse off \
  --batches 1,4,8,16,32,48,63,64,65,80,96,112,128,192,256
./build-vulkan/rwkv_prefill_bench "$model" --cmix-sparse off
```

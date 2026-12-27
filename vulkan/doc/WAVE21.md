# Wave 21 decode measurements

2026-12-27 · RTX PRO 6000 Blackwell Workstation Edition · PCI `0000:01:00.0` · [Wave 20 model and accuracy protocol](WAVE20.md)

## Latency per decode step

Each entry is the median of three separate runs of `rwkv_model_bench` in milliseconds. Each run used a 32-token prompt, three warmups, ten measured steps, seed 1380668983, default graphs and `--cmix-sparse off`. The batch lists were `16,32,64,128` for W8A16 and `8,16,32,64,128` for FP16. The baseline is the saved Wave 20 binary corresponding to `6c6898d`. CUDA used the same model files and batch lists. GPU utilization was checked before and after each process. A preliminary sweep with additional batch sizes produced an outlier of 20.087 ms for baseline W8A16 B128. The entire preliminary sweep is excluded from the table.

| Mode | Batch | Wave 20 | Wave 21 | CUDA | Vulkan latency drop | Time above CUDA |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| W8A16 | 16 | 5.187 | 4.519 | 3.030 | 12.9% | 49.1% |
| W8A16 | 32 | 5.143 | 4.435 | 3.562 | 13.8% | 24.5% |
| W8A16 | 64 | 6.609 | 5.114 | 4.539 | 22.6% | 12.7% |
| W8A16 | 128 | 9.336 | 6.921 | 5.846 | 25.9% | 18.4% |
| FP16 | 8 | 5.296 | 5.284 | 4.332 | 0.2% | 22.0% |
| FP16 | 16 | 5.700 | 5.629 | 4.468 | 1.2% | 26.0% |
| FP16 | 32 | 6.034 | 5.975 | 4.732 | 1.0% | 26.3% |
| FP16 | 64 | 6.627 | 6.560 | 5.244 | 1.0% | 25.1% |
| FP16 | 128 | 8.253 | 8.231 | 6.343 | 0.3% | 29.8% |

The W8A16 gains were consistent across runs. Small changes near 1% can reflect run-to-run variation. FP16 prefill at 1024 tokens in eight 128-token chunks took 72.831 ms in the regression run. At the same length and chunk size, W8A16 prefill took 78.108 ms on Wave 20, 59.535 ms on Wave 21 and 75.739 ms on CUDA. Each prefill number uses one warmup and the median of three timed repetitions. The W8A16 replay test matched logits and recurrent state bitwise across all 13 steps. Decode remains behind CUDA.

## Implementation and profiling

- With aligned NK weights and 16 rows, one subgroup owns a 16×16 result and reads two eight-row input bands. The grid subdivides each original 64-column tile into four physical workgroups after planning the K partitions.
- For 32 rows, eight subgroups cover 32×64. Each invocation pair stages adjacent K tiles. The two halves are consumed in the original order, including the odd tail. Devices limited to smaller workgroups retain the 128-thread CoopMat1 fallback. The producer shares its source with three-way RKV and retains the original FP32 accumulation.
- With 64 or 128 rows the 64×64 kernel feeds a single weight fragment to two sets of activation rows. Each subgroup writes both FP32 fragments to disjoint shared memory. The kernel requires 20 KiB shared memory and 256 threads per workgroup. RKV averaged 29.72 µs at B64 and 39.84 µs at B128 in the first trial, down from 43.65 and 48.20 µs. B256 retains the existing Split-K target and separate RKV launches.
- Independent rank-in work can follow RKV without an intervening barrier when the FFN buffer can hold the partials. The first rank-in dispatch supplies the barrier before rank-out consumes V. The optimization is limited to eligible uniform forward calls with 16–128 rows.
- For eligible projections with 8–128 rows, the following residual add and normalization consume four aligned partial planes directly. The FP32 pairwise sum and the intermediate FP16 rounding match the standalone reduction. The final FFN and adapter paths retain their own reductions.
- With `RWKV_VULKAN_PROFILE=1`, W8A16 B16 RKV dropped from 33.64 to 21.75 µs and FFN key with ReLU² from 39.11 to 25.96 µs. For B16 and B32, folding moved one reduction per layer into the following norm, removing 416 dispatches across 13 steps. The profiled process went from 6,685 to 6,269 dispatches. Timestamp instrumentation inserts its own barriers and disables graph replay.
- A four-slot rolling prefetch slowed B16. Direct cooperative loads of activations and the one-subgroup B32 variant were also slower. None of these variants are enabled.

## Numerical checks

All 125 built shader variants passed SPIR-V validation. Each of the default, `RWKV_VULKAN_DISABLE_COOP2=1` and `RWKV_VULKAN_DISABLE_COOP=1` CTest runs passed 21 runnable tests. Each skipped the same three model-dependent tests as Wave 20. The optional projection test passed 328 exact cases at B16, B32, B64 and B128 and four new bitwise residual comparisons on each tier. An early B32 candidate passed CTest but failed the separate K=32 projection check. Correcting the address mapping for adjacent K tiles resolved the mismatch.

For both FP16 and W8A16, 943 rows of 65,536 logits and three 64-token greedy runs matched the saved Wave 20 outputs byte for byte on the default tier. An additional W8A16 comparison rebuilt `6c6898d` from a clean archive, added B64 and B256 to the same ordered batch list and repeated the full test. All 2,223 rows and 192 greedy tokens matched exactly. This preserves [the existing numerical differences from CUDA](WAVE20.md#validation). Other GPU models were not tested.

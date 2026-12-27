# Wave 23 small-batch decode

2026-12-27 · RTX PRO 6000 Blackwell Workstation Edition · PCI `0000:01:00.0` · [Wave 22 model and benchmark protocol](WAVE22.md)

## Low-rank projections

The non-split rank-in GEMV uses only the 120-byte prefix of the parameter block. That prefix now travels in push constants on all tiers. Rank-out GEMV also receives its 144-byte parameters directly where supported, retaining the previous buffer-backed path below that limit. The three-group and four-group launches share the same dispatch code. Split-K metadata and cooperative matrix parameter layouts are unchanged.

With W8A16 B1, the rank-in average fell from 7.31 to 7.12 µs and rank-out from 7.01 to 6.40 µs in separate profiled runs. A trial that compacted the group grid to avoid idle workgroups took 6.51 µs for rank-out and was discarded.

### Back-to-back measurements

Each pair used the same batch list `1,4,8`. The first and third pairs ran CUDA first and the middle pair ran Vulkan first. Each process used the standard 32-token prompt, seed 1380668983, default graphs, three warmups and ten timed decode steps with `--cmix-sparse off`. Entries are milliseconds per step.

| Mode | Batch | Vulkan run 1 | Run 2 | Run 3 | Vulkan median | CUDA median |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| W8A16 | 1 | 2.422 | 2.412 | 2.417 | 2.417 | 2.433 |
| W8A16 | 4 | 2.855 | 2.863 | 2.861 | 2.861 | 2.830 |
| W8A16 | 8 | 3.975 | 3.954 | 3.928 | 3.954 | 2.883 |
| FP16 | 1 | 4.328 | 4.338 | 4.343 | 4.338 | 3.958 |
| FP16 | 4 | 4.530 | 4.525 | 4.502 | 4.525 | 4.298 |
| FP16 | 8 | 5.163 | 5.193 | 5.180 | 5.180 | 4.353 |

The three CUDA W8A16 B1 measurements were 2.43359, 2.43347 and 2.43323 ms. Vulkan was faster in all three pairs, with 0.69% lower median latency. This narrow lead applies to this model, device and benchmark configuration. Other batches and FP16 still trail CUDA.

## W8A16 RKV synchronization

At 8–12 rows the W8A16 path uses separate GEMVs for R, K and V. Their two-accumulator order differs from the smaller three-way kernel. The new path keeps the separate GEMVs and removes intervening barriers when the planner can rule out Split-K. The next independent rank-in can provide the final barrier under the existing Wave 22 guard. Any shape that might reuse partial storage keeps the original synchronization.

These medians compare three fresh runs per binary on `1,4,8,12,16` with the same settings as above. The control includes the low-rank changes in `59ac36f`. Only B8 and B12 use the additional optimization in this table.

| W8A16 batch | Control | Final | CUDA | Vulkan latency drop | Time above CUDA |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 2.405 | 2.417 | 2.434 | -0.5% | -0.7% |
| 4 | 2.870 | 2.858 | 2.831 | 0.4% | 0.9% |
| 8 | 3.938 | 3.564 | 2.881 | 9.5% | 23.7% |
| 12 | 5.045 | 4.692 | 2.955 | 7.0% | 58.7% |
| 16 | 4.134 | 4.116 | 3.030 | 0.4% | 35.8% |

## Checks

All 127 shader variants passed SPIR-V validation. The default, CoopMat1 and non-cooperative tiers each passed 21 runnable CTests and skipped the same three model-dependent cases as [Wave 22](WAVE22.md). The optional tests passed 576 exact W8A16 projections, four bitwise residual comparisons and 11 exact FP16 projections per tier. Added coverage includes M=8 and M=12 with both independent GEMVs and split scratch reuse.

On the default tier both FP16 and W8A16 matched the saved Wave 21 logits and greedy sequences byte for byte using the Wave 22 protocol, 2,223 full rows and 192 generated tokens per mode. After the additional RKV synchronization change, the W8A16 comparison was repeated with identical results. Both models passed all 13 steps of state and logits replay on all three tiers after the low-rank changes. The fallback for devices limited to 128 bytes of push constants was compiled and validated as SPIR-V. It was not exercised on hardware. The [previous differences from CUDA](WAVE20.md#validation) still apply.

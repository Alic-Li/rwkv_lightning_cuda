# Wave 22 decode measurements

2026-12-27 · NVIDIA RTX PRO 6000 Blackwell Workstation Edition · PCI `0000:01:00.0`

## End-to-end latency

The [Wave 20 model](WAVE20.md) and its W8A16 quantization ran on both backends. Each entry in milliseconds is the median of three separate `rwkv_model_bench` processes using the same ordered batch list, default graphs, 32 prompt tokens, three warmups, ten timed steps, seed 1380668983 and `--cmix-sparse off`. Each process ran alone with GPU utilization checked before and after. The control used the Wave 21 kernels plus the exit guard in `026557d`. CUDA was measured again in this round.

| Mode | Batch | Control | Wave 22 | CUDA | Vulkan latency drop | Time above CUDA |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| W8A16 | 1 | 2.555 | 2.440 | 2.434 | 4.5% | 0.3% |
| W8A16 | 4 | 3.011 | 2.904 | 2.835 | 3.5% | 2.4% |
| W8A16 | 8 | 4.035 | 4.026 | 2.884 | 0.2% | 39.6% |
| W8A16 | 16 | 4.514 | 4.135 | 3.032 | 8.4% | 36.4% |
| W8A16 | 32 | 4.453 | 3.983 | 3.569 | 10.6% | 11.6% |
| W8A16 | 64 | 5.116 | 5.010 | 4.544 | 2.1% | 10.2% |
| W8A16 | 128 | 6.912 | 6.767 | 5.855 | 2.1% | 15.6% |
| W8A16 | 256 | 11.849 | 11.808 | 10.432 | 0.3% | 13.2% |
| FP16 | 1 | 4.460 | 4.351 | 3.959 | 2.4% | 9.9% |
| FP16 | 4 | 5.884 | 4.544 | 4.278 | 22.8% | 6.2% |
| FP16 | 8 | 5.312 | 5.239 | 4.330 | 1.4% | 21.0% |
| FP16 | 16 | 5.606 | 5.572 | 4.468 | 0.6% | 24.7% |
| FP16 | 32 | 5.974 | 5.910 | 4.733 | 1.1% | 24.9% |
| FP16 | 64 | 6.591 | 6.483 | 5.252 | 1.6% | 23.4% |
| FP16 | 128 | 8.278 | 8.152 | 6.410 | 1.5% | 27.2% |
| FP16 | 256 | 13.117 | 13.023 | 8.849 | 0.7% | 47.2% |

W8A16 B1 came within 0.3% of CUDA. The data do not establish an overall decode win. W8A16 B8 and B16 and FP16 B128 and B256 still have substantial gaps. The FP16 prefill regression run took 72.252 ms for 1,024 tokens in eight 128-token chunks, with one warmup and three timed repetitions.

## Changes and experiments

- FP16 KN GEMV stages the whole four-row split once when the weights and outputs are aligned, N covers full 512-column workgroups, and each split fits within 512 K values. It reads 32 weight vectors ahead and preserves the FP32 FMA order. Empty splits still write zero partials. The B4 FFN down projection fell from 72.40 to 37.16 µs per dispatch. The 128-thread grid and 512 columns per group are unchanged.
- For W8A16 B16, a single subgroup stages four adjacent 32-wide K tiles together. It consumes only valid tiles near a split boundary. The original logical K partition is unchanged. Using the same four-tile staging for B32 increased end-to-end latency to 4.93–4.95 ms in two trials and was discarded.
- W8A16 B32 uses four subgroups per 32×32 output tile with 10 KiB shared memory. The 32×64 trial used eight subgroups. Each invocation now loads two activation bands 16 rows apart. RKV fell from 23.89 to 21.55 µs, FFN key with ReLU² from 27.31 to 25.19 µs and the other narrow projections from 19.69 to 17.64 µs. B64 and B128 keep the 64×64 tile.
- Fused one-token WKV passes its 144-byte parameter block directly on devices with enough push constant space. Smaller limits retain the uploaded parameter buffer. Independent vector reads now precede the shared state transpose. FP16 B128 WKV averaged 36.89 µs in the control, 35.40 µs with direct parameters and 33.71 µs with early reads.
- For FP16 B128, loading preactivated rank-out fragments directly from device memory increased the profiled average from 17.90 to 20.29 µs. Staging two adjacent 32-wide tiles in shared memory instead took 17.32 µs. The end-to-end difference was small.
- Small uniform batches can now defer the trailing RKV barrier on the CM2 tier. Before 16 rows, fused rank-in GEMV needs no split scratch and reads independent inputs. Its own barrier runs before rank-out can read V. Adapter paths retain their prior dependencies. With the same Wave 22 kernels before this change, FP16 B4 took 4.70 ms and W8A16 B1 took 2.53 ms. Two trials with overlap took 4.56 ms and 2.44 ms respectively.

Per-dispatch timings come from separate `RWKV_VULKAN_PROFILE=1` runs. Profiling changes synchronization and disables graph replay. The rank-out average includes 32 prompt dispatches alongside 416 decode dispatches. End-to-end decisions use uninstrumented runs. Changes around 1% can reflect run-to-run variation.

## Validation

All 126 shader variants passed SPIR-V validation. Each tier passed 21 runnable CTests with the same three model-dependent tests skipped as in [Wave 21](WAVE21.md). The [optional projection tests](../README.md#build--test) passed 11 exact FP16 KN cases, 328 exact W8A16 cases and four bitwise residual comparisons on each tier. The KN cases include empty trailing splits, a full 512-element split, a split exceeding that capacity, K and N tails, and partial row groups.

On the default tier, FP16 and W8A16 each matched the saved Wave 21 outputs byte for byte for 2,223 rows of 65,536 logits and three 64-token greedy runs. The full-logit sample used batches 1, 4, 8, 12, 16, 32, 34, 64, 128 and 256, each with 32 prompt tokens and three forced decode steps, plus the first logits of the greedy runs. The 13-step fresh versus reused workspace replay matched logits, shift, recurrent state and elapsed counters bitwise for both models on all three tiers. The comparison preserves the [pre-existing numerical differences from CUDA](WAVE20.md#validation). Other devices and lower push constant limits were not tested.

## Exit stability

Two full FP16 control sweeps on `9ad3b01` printed timings but crashed during process shutdown. The backtraces involved Vulkan teardown and NVIDIA compiler workers. Both existing exit registrations remain in place. On Linux with glibc, a main-thread TLS destructor re-registers device shutdown ahead of late process exit handlers after pipeline initialization. Three fresh control sweeps with the initial CM2 guard exited normally. A later FP16 replay with CM2 disabled failed during device teardown with an NVIDIA compiler worker in the abort stack. The guard was extended to all tiers after the timed sweeps. All fallback replays then completed and exited normally. This is evidence from a single system and cannot rule out an intermittent driver failure.

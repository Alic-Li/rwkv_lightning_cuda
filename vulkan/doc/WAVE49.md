# Wave 49 · FP16 decode at small batch sizes

2026-12-28 · NVIDIA RTX PRO 6000 Blackwell Workstation Edition · driver 620.73.04 · Release · CUDA SM 120

The checkpoint is `/mnt/nvme0n1/rwkv7-g1n-7.2b-20261212-ctx65536.pth`. The Vulkan control is [Wave 48](WAVE48.md). With `--cmix-sparse off`, B5 and B7 improved by 28.2% and 27.1% in sustained throughput over that control. B1–7 now lead CUDA in the short test with that setting. CUDA still leads with the default `no-fc` routing. At B8 the Vulkan value projection switches to a full matrix multiply. This is the largest remaining step in latency in the small-batch sweep.

## What changed

**FFN value at B1–7.** In a graph-disabled profile with barriers around each dispatch, the old FFN value shader took 29.17 µs per layer at B4 and 68.44 µs at B5. Each average covers 320 dispatches. At B5 the number of K partitions falls from 32 to eight. Each workgroup then traverses 2,048 positions, up from 512. Calculating and loading zero products for a whole group of rows became expensive.

The new [KN shader](../modeling_rwkv7/kernels/linear/shaders/gemv_f16_kn_compact.comp) processes one input row and 128 columns per 32-lane subgroup. It visits 256 activations at a time. Ballot and exclusive bit counts give each nonzero half a position in a 1 KiB shared array. The lower 16 bits hold the activation and the upper 16 bits hold its original K index. Each lane prefetches 16 four-column weight vectors, then accumulates in the original order. This replaces the previous shared offsets in the generic shader.

The [CUDA sparse kernel](../../cuda/modeling_rwkv7/kernels/mixing/sparse_ffn.cu) also uses ballot ranks. Here the [dense dispatch](../modeling_rwkv7/kernels/linear/projection.cpp) retains its existing FP32 partials, split boundaries and reduction. It uses no atomics. The [loader check](WAVE48.md#dense-ffn-value) ensures that a zero activation cannot encounter an infinite weight. Both signs of zero are omitted and even the smallest nonzero FP16 subnormal is retained. Padding adds at most 15 zero products with weight row zero per tile. With `off`, the sparse FFN implementation stays disabled but this dense kernel does data-dependent work. Its timing depends on the activations.

**Default single-row FFN.** The [sparse route](../modeling_rwkv7/kernels/mixing/sparse_ffn.cpp) uses a separate build of the same shader. It rounds the squared ReLU to FP16 before testing for zero. Within a 256-element tile, the old two 32-lane subgroups contributed stripes starting at 0, 64, 128, 192 and then 32, 96, 160, 224. The new subgroup follows that sequence. Padding skips the FMA because this path has no finite-weight prerequisite. The [64-plane sum](../modeling_rwkv7/kernels/mixing/shaders/cmix_sparse_sum64.comp) assigns one channel to each invocation and adds the FP16 partials in order in FP32. The final rounding remains FP16.

Both versions require the top Vulkan tier with 32-lane subgroup size control, ballot support, aligned weights and the exact 16,384 × 4,096 shape. The dense version also requires the original 8 or 32 splits and a verified weight set. Ordinary and indexed FP16 decode opt in without adapters. Generic GEMV and sparse shader fallbacks remain available. The sparse routing thresholds, weight format, recurrent state and CUDA sources are unchanged.

**Low-rank output.** On the CM2 tier with 4,096 channels, [the rank-out shader](../modeling_rwkv7/kernels/linear/shaders/linear_wagv_rank_out_f16.comp) reuses activations across two long-rank output columns per subgroup at B2–7 and four at B8. The existing four-column mapping at B9–15 stays in place. Each column keeps its original 32-lane dot products. Ranks up to 128 keep eight lanes per column. The dispatch checks alignment, supported ranks and push constant capacity before using either specialization.

## Sustained decode

The [replay test](../test/prefill_replay_test.cpp) uses a 32-token prompt per row, 12 warmups and 1,080 synchronous graph-replayed calls on one advancing state. Each call consumes one new token per row from a deterministic generator. The model computes full vocabulary logits. The timer excludes model loading, sampling, input generation and final host readback. Throughput divides the batch size by mean step time. MTP is off. Each row represents one run per backend.

### Both backends with `off`

| Batch | Wave 48 tok/s | Wave 49 tok/s | CUDA tok/s | Vulkan / CUDA | Vulkan mean ms | P95 ms | Max ms |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 145.8 | 149.0 | 111.2 | 134.0% | 6.711 | 6.764 | 8.589 |
| 4 | 519.3 | 548.8 | 427.7 | 128.3% | 7.288 | 7.380 | 7.975 |
| 5 | 522.7 | 670.1 | 537.6 | 124.6% | 7.462 | 7.605 | 9.390 |
| 7 | 709.6 | 901.6 | 748.1 | 120.5% | 7.764 | 7.849 | 9.649 |

B1 and B4 controls come from Wave 48. Both B5 and B7 controls were measured in this round. With the new FFN alone, B5 and B7 sustained 661.3 and 887.1 tokens/s. Adding the rank-out change raised them to 670.1 and 901.6.

### Both backends with `no-fc`

Vulkan uses the separate sparse path at B1 by default and the dense projection for the other rows here. CUDA applies its own sparse routing. Equal command-line settings can select different arithmetic. Each backend uses the same inputs as in the first table.

| Batch | Vulkan mean ms | Vulkan P95 ms | Vulkan tok/s | CUDA mean ms | CUDA tok/s | Vulkan / CUDA |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 6.652 | 6.712 | 150.3 | 6.610 | 151.3 | 99.4% |
| 5 | 7.436 | 7.514 | 672.4 | 7.201 | 694.4 | 96.8% |
| 7 | 7.760 | 7.864 | 902.0 | 7.359 | 951.2 | 94.8% |

## Fixed-input sweep

Each process warmed up 12 times and measured 60 synchronous steps per batch. Decode IDs stay fixed while the recurrent state advances. Values are the midpoint of two process medians in opposite batch orders. The last column measures the throughput ratio for `no-fc`. Small differences within a percent can vary between runs.

| Batch | Wave 48 off ms | Wave 49 off ms | CUDA off ms | Wave 49 no-fc ms | CUDA no-fc ms | Vulkan / CUDA |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 6.913 | 6.875 | 8.992 | 6.788 | 6.757 | 99.5% |
| 2 | 7.650 | 7.199 | 9.255 | 7.193 | 7.059 | 98.1% |
| 3 | 7.772 | 7.424 | 9.241 | 7.375 | 7.202 | 97.6% |
| 4 | 7.756 | 7.458 | 9.360 | 7.457 | 7.343 | 98.5% |
| 5 | 9.630 | 7.646 | 9.300 | 7.635 | 7.439 | 97.4% |
| 6 | 9.734 | 7.778 | 9.337 | 7.775 | 7.542 | 97.0% |
| 7 | 9.937 | 7.987 | 9.350 | 7.982 | 7.653 | 95.9% |
| 8 | 9.874 | 9.677 | 9.361 | 9.664 | 7.668 | 79.3% |
| 12 | 9.961 | 9.894 | 9.465 | 9.908 | 8.097 | 81.7% |
| 16 | 10.082 | 10.087 | 9.549 | 10.098 | 9.547 | 94.5% |

## Validation

```sh
model=/mnt/nvme0n1/rwkv7-g1n-7.2b-20261212-ctx65536.pth
cmake --build build-vulkan -j12
cmake --build build-vulkan -j12 --target rwkv_vulkan_fp16_projection_test \
  rwkv_vulkan_w8a16_projection_test rwkv_vulkan_wkv_decode_test rwkv_vulkan_prefill_replay_test
./build-vulkan/rwkv_vulkan_fp16_projection_test
./build-vulkan/rwkv_vulkan_prefill_replay_test "$model" --indexed-sweep
for mode in off no-fc; do
  for batch in 1 4 5 7; do
    ./build-vulkan/rwkv_vulkan_prefill_replay_test "$model" --decode-soak "$batch" 1080 "$mode"
  done
done
```

- The [projection test](../test/fp16_projection_test.cpp) compared the full FP32 workspace and FP16 output at all seven batch sizes with the original GEMV, including guards. Test tiles had 0, 1, 15, 16, 17, 255 and 256 active entries. Inputs include both zero signs and the smallest nonzero half. The sparse test matched all 64 FP16 partials and the final sum against row zero of the generic two-row launch. Setting an unused weight in row zero to infinity tests the padding guard.
- The 4,096-wide rank-out check alternated the two pipeline specializations. All seven comparisons against a 4,097-channel reference and all seven in-place residual checks passed.
- The [Wave 48 comparison](WAVE48.md#validation) of 896 full-vocabulary outputs across B1–7 matched byte for byte. SHA-256 remained `be417fffe3c51ab7a9d8f870f0165c5de3126e499dbc62e25978cdee4c938d9d`. Thus the original CUDA comparison on these inputs still has 893/896 matching argmax tokens and a mean cosine of 0.99999978. This does not establish identical generated sequences across backends.
- The small-batch state sweep (B1–8, 12, 15) and indexed sweep (3,324 logit rows, 11 state snapshots) both matched the corresponding Wave 48 digests. The ordinary replay test passed 21 bitwise comparisons, 36 synchronization comparisons and three final state comparisons.
- All four sustained `off` runs matched the previous Vulkan final logits, shift, WKV and elapsed counter digests. B5 and B7 also matched these digests under `no-fc`. B1 with `no-fc` matched the separate sparse control at `bc83f21482ebc54a463ebe74099361ca42a6ac897371ca819910441a28ba7d88`. These long-run checks sample the final state only.
- WKV passed 124 bitwise checks. W8A16 passed 4,008 projections, 108 paired GEMVs and 17 residual checks. SPIR-V validation passed on 28 CM2 shaders, the three rank-out GEMV builds, both compact kernels and the 64-plane reduction.
- The default tier and the two forced fallbacks in the [README](../README.md#build--test) each passed the standalone FP16 test and all 21 runnable CTest cases. Missing fixtures skipped the MiSS model and two MTP cases. All three runs used one NVIDIA GPU. Physical AMD and Intel devices remain untested. The Trantor link warning about libcrypto.so.3 and libcrypto.so.4 remains.

## Other trials

The [NVIDIA shared-memory guide](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#shared-memory-and-memory-banks) motivated tests of a transposed activation layout and XOR indexing in the rank-out shader. The XOR layout measured 7.655 ms at B5 against 7.638 without it. Both took about 7.98 ms at B7. Transposition with four columns took 7.676 ms at B5. The selected two-column version keeps the existing shared layout. Fetching four, eight or sixteen weight vectors in rank-in also failed to improve the B5–7 sweep. These figures are individual process medians.

# Native SB6 asymmetric W4/W6A16

[简体中文](SB6.md) · [Quantization guide](README.md) · [Measured results](VALIDATION.md)

SB6 uses asymmetric group quantization inspired by [RafaelUI/rwkv-quant](https://github.com/RafaelUI/rwkv-quant). RWKV Lightning uses its own RWKVQ archive encoding and separate CUDA and HIP kernels. Existing row-wise W8 archives use their original encoding.

## Archive format

The magic is `RWKVQ\0\1\0`. Dtypes 0, 1 and 2 represent BF16, FP16 and W8. Dtypes 4 and 6 represent `kInt4Asym` and `kInt6Asym`. Readers reject retired dtypes 3 and 5.

Weights remain in NK order with `quant_group_size=32`. Each row is padded independently to groups of 32. Multibyte fields are little-endian.

| Offset | Content | Format |
|---:|---|---|
| 0–15 | Low four bits of 32 codes. Even columns occupy the low nibble. | W4, W6 |
| 16–19 | uint32 with code bit 4 at bit position j for code j. | W6 |
| 20–23 | uint32 with code bit 5 at bit position j for code j. | W6 |

Eight groups form a 256-weight superblock. The final superblock is padded independently and the archive scales region holds 16 bytes of metadata per superblock.

| Offset | Content |
|---:|---|
| 0–1 | Finite nonnegative FP16 `d` |
| 2–3 | Finite signed FP16 `dm` |
| 4–9 | Eight unsigned six-bit `qs[g]` at bit `6*g` |
| 10–15 | Eight unsigned six-bit `qm[g]` in the same packing |

`scale_count = N * ceil(K/256) * 8` counts raw uint16 words. On load, each group's parameters expand to `half2(s,m)` with `s=round_fp16(d*qs)`, `m=round_fp16(dm*qm)` and ties-to-even rounding. For aligned matrices, the quantized portion uses 4.5 or 6.5 bits per weight on disk and 5 or 7 on the device. Archive size also includes floating-point tensors and padding. All groups share the sign of `dm`. The encoder selects the sign of the largest-magnitude group offset and scores the actual error after projecting opposite-sign offsets to zero.

## Activation weighting and least squares

`tools/calibration/sb6.py` tries the original endpoint pair and 20 perturbations on each endpoint independently (0.70 to 1.20 in 0.025 increments, excluding 1.0). It fixes the initial integer codes, solves weighted least squares for scale and offset, projects candidates onto the SB6 and FP16 grids, re-encodes and selects the superblock with minimum weighted error.

The input weight is measured activation `E[x²]`. The scorer normalizes the entire superblock together and preserves relative energy between groups. Zero-energy groups use uniform weights. Padding is excluded from fitting and error estimates. A degenerate solve uses the initial candidate. A positive scale is at least the smallest FP16 subnormal and expansion overflow is rejected.

## CUDA execution

`quant/gemmv/rwkv_asym_a16.cu` templates both bit widths. When M > 4 and K/N are aligned, the kernel generates MMA B operands in registers, inserts packed codes into the FP16 mantissa and dequantizes with `__hsub2` and `__hfma2`. SM75 uses m16n8k8 and SM80+ uses m16n8k16. Irregular shapes use masked WMMA. Neither path materializes a full dequantized matrix.

For M ≤ 4, GEMV accumulates `s*sum(q*x)+m*sum(x)` per group in FP32. With K divisible by 256 and enough workspace, input-group sums are reused across output rows. The minimum workspace covers split-K partials. An extra `M*ceil(K/32)*sizeof(float)` enables the group-sum cache. Use separate workspace per concurrent stream. Kernels enqueue on the caller's stream and support CUDA Graph. MMA rounds dequantized values to FP16, while GEMV uses the FP32 grouped expression.

## ROCm / HIP execution

The [HIP implementation](../hip/quant/rwkv_asym_a16.hip) exposes W4/W6 projections and MTP draft head gathering through a [dedicated interface](../hip/quant/rwkv_asym_a16.hip.hpp). Both operations share NK unpacking. Projections default to one split. For multiple splits, allocate separate FP32 workspace per concurrent stream. Row gathering requires an input width divisible by 32 and prevalidated vocabulary IDs. See [HIP kernels and tests](../hip/doc/quantization/w8a16.md).

## Export and tests

Run the [calibration tools](../tools/calibration/README.md), then export through `rwkv_quantize --format w4a16_asym` or `--format w6a16_asym` with `--calibrated manifest.json`. The default W4 policy leaves layer 0 attention output in BF16. W6 quantizes every target projection by default. Embedding and low-rank weights remain floating point.

`rwkv_sb6_kernels_test` tests packing, metadata, row gathering, projections, CUDA MMA, irregular dimensions, split-K, multiple streams and graph capture. `rwkv_quantized_model_test` compares a nonzero two-layer model with independently expanded FP16 weights. Python tests cover least-squares fitting, projected error, tails and archive compatibility.

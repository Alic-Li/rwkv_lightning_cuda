# Apple M5 W8A16 benchmarks

Model `rwkv7-g1n-1.5b-translator.w8a16.rwkvq` (SHA-256 `ed20aba9116420ed8ce4bc8b085e0a759aaa4527a9bfd5e0094f2269291d659e`).

## Zero-copy Metal projections on KosmicKrisp

Release build based on `8d439d3`, Apple M5 (8 GPU cores), macOS 27.2.1,
SDK 27.2 and KosmicKrisp Vulkan 1.4.370. The device log showed `vk14=1`,
`sync2=1`, `fma16=1` and `hints=1`. Timings include the Vulkan fence waits,
Metal encoding and completion waits, and the remaining Vulkan layers.

On the standard pass, auto prefill was **2.30–3.27×** faster for single
calls and **1.94–2.08×** faster for the eight-chunk prompt. Auto improved
B64 decode by 52% dense and 29% with `no-fc`. The first pass also showed
lower throughput at several smaller batch sizes. The alternating-order
repeat below shows much smaller differences there. Auto matched 2,017 of
2,020 greedy choices. All three mismatches occurred in B64 decode.

### What runs on the GPU

The driver returned zero external memory feature bits for `MTLBUFFER` with
storage, transfer and device-address usage. The direct export probe got a
heap object and the direct import property query returned
`VK_ERROR_INVALID_EXTERNAL_HANDLE`. The supported `MTLHEAP` query returned
both importable and exportable bits. Importing a shared placement heap gave
the Vulkan buffer and its Metal view identical GPU addresses. Writes through
either mapping were visible through the other. After Vulkan teardown and
release of the view, the probe saw only its own heap reference.

Slabs keep one retained Metal view. The allocator accounts for the Vulkan
memory requirement once, including guard space. Operand lookup checks the
BDA interval and byte range. A batch resolves all operands before touching
the stream. A failed lookup leaves the operation on Vulkan. The two APIs
use synchronous handoffs on coherent memory. This costs enough to keep
small decode batches on the existing graph path.

The MPP W8 kernel uses a 32×128 output tile, four SIMD groups, dynamic K,
FP32 accumulation and `relaxed_precision=false`. The cooperative tensor
epilogue applies per-column scale and optional ReLU² before the half store.
A separate relaxed-precision build passed the dyadic tests, but the
benchmarks and default pipeline use strict accumulation. The simdgroup
kernel uses 32×64 tiles, stages signed bytes as half in shared memory and
accumulates in FP32. Neither allocates a global FP32 result.
At 128 or more rows the MPP path can batch the FP16 rank-in products with
W8 R/K/V. It rounds the rank-in sums to half before tanh and sigmoid.
Rank-out and the recurrent kernels remain on Vulkan.

In short tuning runs (one warmup and four samples), moving from 64×64 to
32×128 reduced dense 8×256 latency from 802.5 to 730.6 ms. With the latter
tile, adding FP16 rank-in measured 720.9 and 739.5 ms around a W8-only
control of 778.6 ms. The dense FFN key and value share one command buffer.
With `no-fc` the sparse pre-activation route retains its Vulkan value kernel
through 64 rows. Larger prompts use the dense Metal pair with KN value weights.

### How to read the results

All throughput numbers are **total tokens per second**. The standard model
benchmark uses a 32-token prompt, three warmups and the median of ten
iterations. Prompt rows are single calls except the explicit 8×128 row,
which uses the prefill benchmark's one warmup and median of three.
The main sweep ran pure Vulkan before auto for each sparsity setting.
The separate single-call 1×1024 run reversed that order. GPU clocks
and thermals were uncontrolled. Both forced modes used separate
runs on the same build with an eight-row threshold.
The auto and forced MPP routes are identical for prefill.

Auto selected MPP on this M5. It retains Vulkan decode graphs through B40
and executes eligible projections eagerly from 48 rows. The smaller decode
rows can still use Metal during prompt processing. Forcing a pipeline lowers
the minimum to eight rows. B1 and B4 decode stay on Vulkan in every column.
In the initial tuning sweep, dense B32 measured 552 versus 570 tok/s
on Vulkan. B40 improved to 694 versus 610 tok/s, but sparse B40 was tied
at 626 tok/s. B48 was the first clear gain for both, so auto uses a
common conservative cutoff. The forced columns below are later runs. Forced simdgroup
did not show a reliable win here. The older Apple GPU fallback has not
been benchmarked on M1–M4.

### Throughput with `off`

| Batch or shape | Vulkan | Auto | Auto speedup | Forced MPP | Forced simdgroup |
|---|---:|---:|---:|---:|---:|
| 1 | 79.4 | 75.4 | 0.95× | 75.8 | 72.1 |
| 4 | 250.0 | 237.5 | 0.95× | 230.9 | 242.3 |
| 8 | 408.6 | 388.1 | 0.95× | 163.5 | 96.4 |
| 12 | 421.0 | 393.5 | 0.93× | 242.1 | 141.1 |
| 16 | 502.7 | 446.3 | 0.89× | 294.2 | 185.4 |
| 24 | 526.4 | 465.5 | 0.88× | 439.2 | 266.6 |
| 32 | 549.7 | 484.1 | 0.88× | 528.9 | 341.5 |
| 40 | 588.9 | 529.4 | 0.90× | 683.8 | 296.1 |
| 48 | 611.0 | 818.9 | 1.34× | 816.3 | 352.2 |
| 64 | 660.9 | 1006.3 | 1.52× | 1029.6 | 450.8 |
| 1×256 | 770.3 | 1933.5 | 2.51× | — | 642.2 |
| 4×256 | 802.0 | 2503.7 | 3.12× | — | 705.3 |
| 8×256 | 792.8 | 2569.8 | 3.24× | — | 696.8 |
| 1×1024 | 682.4 | 2233.4 | 3.27× | — | 638.5 |
| 1×1024 (8×128) | 755.4 | 1568.1 | 2.08× | — | 556.6 |

### Throughput with `no-fc`

| Batch or shape | Vulkan | Auto | Auto speedup | Forced MPP | Forced simdgroup |
|---|---:|---:|---:|---:|---:|
| 1 | 94.8 | 92.7 | 0.98× | 95.8 | 71.3 |
| 4 | 255.1 | 231.9 | 0.91× | 270.2 | 240.5 |
| 8 | 428.7 | 373.5 | 0.87× | 176.7 | 107.6 |
| 12 | 439.4 | 393.7 | 0.90× | 250.4 | 149.2 |
| 16 | 463.3 | 430.3 | 0.93× | 307.4 | 200.4 |
| 24 | 518.6 | 490.5 | 0.95× | 405.0 | 287.5 |
| 32 | 522.6 | 508.6 | 0.97× | 500.8 | 345.6 |
| 40 | 574.0 | 488.9 | 0.85× | 612.3 | 319.7 |
| 48 | 604.8 | 629.6 | 1.04× | 692.6 | 387.4 |
| 64 | 617.6 | 793.8 | 1.29× | 846.2 | 468.9 |
| 1×256 | 805.2 | 1850.2 | 2.30× | — | 650.0 |
| 4×256 | 800.8 | 2342.6 | 2.93× | — | 701.0 |
| 8×256 | 819.2 | 2373.1 | 2.90× | — | 720.4 |
| 1×1024 | 815.2 | 2349.2 | 2.88× | — | 647.6 |
| 1×1024 (8×128) | 782.4 | 1516.3 | 1.94× | — | 594.9 |

### Numerical comparison

Each cell reports **matching greedy choices / total, maximum absolute logit
difference, relative L2**. Relative L2 is the norm of the difference divided
by the reference norm over the entire shape. Inputs use MT19937 seed
1380668983. Each decode batch starts from a fresh 32-token prompt and runs
four fixed-input steps. The four prefill shapes use fresh states and one
call per shape. The test compares all 65,536 logits of each active row and
rejects nonfinite values. Even a small decode batch can have a different
starting state because its prompt has 32 times as many projection rows.

#### `off`

| Batch or shape | Auto | Forced simdgroup |
|---|---:|---:|
| 1 | 4/4, 0, 0 | 4/4, 0.046875, 0.0052064 |
| 4 | 16/16, 0.039062, 0.0031743 | 16/16, 0.035156, 0.0023682 |
| 8 | 32/32, 0.046875, 0.0038372 | 32/32, 0.046875, 0.0031082 |
| 12 | 48/48, 0.0625, 0.0020932 | 48/48, 0.0625, 0.0022081 |
| 16 | 64/64, 0.0625, 0.00247 | 64/64, 0.0625, 0.0022983 |
| 24 | 96/96, 0.0625, 0.0029207 | 96/96, 0.0625, 0.0024676 |
| 32 | 128/128, 0.046875, 0.0027055 | 127/128, 0.0625, 0.0025958 |
| 40 | 160/160, 0.0625, 0.0032448 | 160/160, 0.0625, 0.0028023 |
| 48 | 192/192, 0.046875, 0.0032067 | 192/192, 0.0625, 0.002958 |
| 64 | 254/256, 0.078125, 0.0031004 | 255/256, 0.056641, 0.0026265 |
| 1×256 | 1/1, 0.023438, 0.0023179 | 1/1, 0, 0 |
| 4×256 | 4/4, 0.03125, 0.0032456 | 4/4, 0, 0 |
| 8×256 | 8/8, 0.03125, 0.0029262 | 8/8, 0, 0 |
| 1×1024 | 1/1, 0.030518, 0.004747 | 1/1, 0, 0 |

Auto matched 1008/1010 (99.80%).
Forced simdgroup matched 1008/1010 (99.80%).

#### `no-fc`

| Batch or shape | Auto | Forced simdgroup |
|---|---:|---:|
| 1 | 4/4, 0, 0 | 4/4, 0.03125, 0.0031225 |
| 4 | 16/16, 0.046875, 0.0023964 | 16/16, 0.09375, 0.0031289 |
| 8 | 32/32, 0.0625, 0.0037095 | 32/32, 0, 0 |
| 12 | 48/48, 0.046875, 0.0026211 | 48/48, 0.0625, 0.0024005 |
| 16 | 64/64, 0.0625, 0.0023671 | 63/64, 0.0625, 0.0028415 |
| 24 | 96/96, 0.0625, 0.0028278 | 95/96, 0.0625, 0.0027342 |
| 32 | 128/128, 0.068359, 0.0030979 | 128/128, 0.0625, 0.0027555 |
| 40 | 160/160, 0.0625, 0.0034322 | 160/160, 0.0625, 0.0027556 |
| 48 | 192/192, 0.0625, 0.0034837 | 192/192, 0.054688, 0.0032647 |
| 64 | 255/256, 0.085938, 0.0036152 | 254/256, 0.09375, 0.0033006 |
| 1×256 | 1/1, 0.023438, 0.0023179 | 1/1, 0, 0 |
| 4×256 | 4/4, 0.03125, 0.0032456 | 4/4, 0, 0 |
| 8×256 | 8/8, 0.03125, 0.0029262 | 8/8, 0, 0 |
| 1×1024 | 1/1, 0.030518, 0.004747 | 1/1, 0, 0 |

Auto matched 1009/1010 (99.90%).
Forced simdgroup matched 1006/1010 (99.60%).

### Decode repeat with reversed order

A separate repeat ran auto, disabled, disabled, auto for each sparsity
mode. Each entry is the mean of two run medians in milliseconds per
decode step. Compare the two timing passes for variability, especially
below B48 where both use Vulkan for the timed step.

| Batch | off Vulkan | off auto | no-fc Vulkan | no-fc auto |
|---|---:|---:|---:|---:|
| 1 | 14.57 | 14.39 | 10.67 | 9.88 |
| 4 | 19.69 | 19.78 | 16.65 | 15.86 |
| 8 | 23.44 | 23.14 | 20.12 | 19.18 |
| 12 | 34.34 | 33.90 | 28.91 | 30.30 |
| 16 | 39.81 | 38.59 | 35.78 | 34.50 |
| 24 | 57.55 | 54.28 | 49.94 | 48.17 |
| 32 | 68.38 | 68.43 | 63.15 | 62.99 |
| 40 | 78.84 | 78.33 | 73.53 | 70.35 |
| 48 | 89.94 | 61.32 | 81.43 | 71.77 |
| 64 | 110.52 | 64.08 | 102.11 | 76.39 |

### Regression coverage

The allocator, memory policy, CMix, FP16 projection, W8A16 projection, WKV,
TimeMix and real-model replay tests passed in auto, forced simdgroup and disabled
modes. The W8 test keeps the original 4,008 exact projections, 108 paired
GEMV comparisons and 17 residual checks. Explicit splits continue to test
Vulkan. An extra direct Metal test requires shared-slab resolution and
checks odd 129×37×73 products in NK and KN with both epilogues, the FP16
rank-in product when available, and capture followed by two changed-input
replays. A separate allocator probe saw all 24 Metal views release, at
most two heaps still live after each burst, and zero live after teardown.

The replay test checked 21 bitwise output and state comparisons, then 36
immediate versus deferred decode outputs and three final states per mode.
The additional runs used `--indexed-sweep`, `--decode-soak 8 24 off` and
`--decode-soak 64 24 no-fc`. The indexed and soak tests read back active
logits and state for hashing. Their hashes can differ across kernels.
With Metal disabled the full reference files matched the pre-change
build byte for byte in both sparsity modes. The W8 projection test also
passed with Metal disabled and the Vulkan API capped at 1.2.

### Reproduction

Build the targets in the [Vulkan README](../README.md). Set `MODEL` to
the checkpoint above. Run each selection in a fresh process with the same
inputs. The reference file contains raw FP32 values and takes about
253 MiB per sparsity mode. Use a new path for each reference.

```sh
cd build-vulkan
unset RWKV_VULKAN_DISABLE_METAL_MATMUL RWKV_VULKAN_METAL_MATMUL_MODE
for sparse in off no-fc; do
  for mode in off auto mpp simdgroup; do
    export RWKV_VULKAN_METAL_MATMUL_MODE="$mode"
    ./rwkv_model_bench "$MODEL" --cmix-sparse "$sparse" --batches 1,4,8,12,16,24,32,40,48,64
    ./rwkv_model_bench "$MODEL" --cmix-sparse "$sparse" --batches 1,4,8 --prefill-tokens 256
    ./rwkv_model_bench "$MODEL" --cmix-sparse "$sparse" --batches 1 --prefill-tokens 1024
    ./rwkv_prefill_bench "$MODEL" --cmix-sparse "$sparse"
  done
  unset RWKV_VULKAN_METAL_MATMUL_MODE
  ref=$(mktemp)
  RWKV_VULKAN_DISABLE_METAL_MATMUL=1 ./rwkv_vulkan_prefill_replay_test "$MODEL" --save-logits "$ref" "$sparse"
  ./rwkv_vulkan_prefill_replay_test "$MODEL" --compare-logits "$ref" "$sparse"
  RWKV_VULKAN_METAL_MATMUL_MODE=simdgroup ./rwkv_vulkan_prefill_replay_test "$MODEL" --compare-logits "$ref" "$sparse"
  rm "$ref"
done
```

## Wave 2 on KosmicKrisp

This pass measures the same model on the 8-core M5. The driver reports Vulkan
1.4.370, 32-lane subgroups, 32 KiB of shared memory and no cooperative
matrices. The original column is a fresh Release build of `fdad234d72f3`
before Wave 1. The other columns use the same Wave 2 executable with
`RWKV_VULKAN_DISABLE_VK14=1` (1.2) and with the switch unset (1.4). The
device reported `vk14=0, sync2=0, fma16=0, hints=0` and
`vk14=1, sync2=1, fma16=1, hints=1` respectively.

The measurements below are **milliseconds / total tokens per second**.
The original run preceded tuning. The final runs alternated 1.4 and 1.2 by
sparsity mode. GPU clocks were uncontrolled. Results vary across runs and
the historical Wave 1 measurements below were taken separately. Use the
original column for cumulative gains and the adjacent 1.2 and 1.4 columns to
judge the runtime switch.

### Decode

The prompt had 32 tokens. Each run used three warmups and the median of ten
iterations. B1 and B4 showed high variance, so the table uses the median of
seven run medians for each of those cells. The extra samples use
`--batches 1,4,1,4,1,4` with process order original, 1.4, 1.2, 1.2, 1.4,
original for each sparsity mode. Other cells use a single run median.

| Shape | off original | off 1.2 | off 1.4 | no-fc original | no-fc 1.2 | no-fc 1.4 |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 14.17 / 70.6 | 14.18 / 70.5 | 14.43 / 69.3 | 11.38 / 87.9 | 10.69 / 93.5 | 11.00 / 90.9 |
| 4 | 21.09 / 189.7 | 20.15 / 198.5 | 20.93 / 191.1 | 19.09 / 209.6 | 16.89 / 236.8 | 17.72 / 225.7 |
| 8 | 30.13 / 265.5 | 21.01 / 380.8 | 20.91 / 382.6 | 27.92 / 286.5 | 20.77 / 385.1 | 20.09 / 398.2 |
| 12 | 40.43 / 296.8 | 32.14 / 373.3 | 31.93 / 375.8 | 34.73 / 345.5 | 30.68 / 391.1 | 29.12 / 412.1 |
| 16 | 42.99 / 372.2 | 36.43 / 439.2 | 38.18 / 419.0 | 40.60 / 394.0 | 33.93 / 471.5 | 33.42 / 478.8 |
| 24 | 63.11 / 380.3 | 50.73 / 473.1 | 51.63 / 464.8 | 59.92 / 400.5 | 47.56 / 504.7 | 46.34 / 517.9 |
| 32 | 68.41 / 467.8 | 64.12 / 499.0 | 65.26 / 490.3 | 68.43 / 467.6 | 62.30 / 513.6 | 60.63 / 527.8 |
| 40 | 123.18 / 324.7 | 73.92 / 541.2 | 79.01 / 506.2 | 110.36 / 362.5 | 69.14 / 578.5 | 70.60 / 566.6 |
| 48 | 125.20 / 383.4 | 85.56 / 561.0 | 86.22 / 556.7 | 118.05 / 406.6 | 79.49 / 603.9 | 84.35 / 569.1 |
| 64 | 131.11 / 488.1 | 105.72 / 605.4 | 104.05 / 615.1 | 124.24 / 515.1 | 100.33 / 637.9 | 99.23 / 645.0 |

### Prefill

The 256-token rows use one prefill call in `rwkv_model_bench` with three
warmups and ten timed iterations. The 1024-token rows use
`rwkv_prefill_bench` with its fixed eight 128-token chunks, one warmup and
three timed iterations. The numerical check also covers a single 1024-token call.

| Shape | off original | off 1.2 | off 1.4 | no-fc original | no-fc 1.2 | no-fc 1.4 |
|---|---:|---:|---:|---:|---:|---:|
| 1×256 | 403.79 / 634.0 | 392.81 / 651.7 | 410.82 / 623.1 | 423.41 / 604.6 | 323.99 / 790.2 | 348.25 / 735.1 |
| 4×256 | 1616.49 / 633.5 | 1394.05 / 734.6 | 1608.38 / 636.7 | 1681.57 / 609.0 | 1257.73 / 814.2 | 1278.40 / 801.0 |
| 8×256 | 3189.86 / 642.0 | 2915.63 / 702.4 | 3433.84 / 596.4 | 3344.01 / 612.4 | 2741.65 / 747.0 | 2557.87 / 800.7 |
| 1×1024 (8×128) | 1789.44 / 572.2 | 1477.93 / 692.9 | 1621.97 / 631.3 | 1772.30 / 577.8 | 1562.05 / 655.5 | 1280.50 / 799.7 |

Against the rebuilt original, 1.4 dense decode improved by 44.1% at B8,
55.9% at B40 and 26.0% at B64. Sparse B1 improved by 3.4%, while dense
B1 lost 1.8%. On 1.4 the sparse mode beat dense at every measured decode
batch and prefill shape. On 1.2 the chunked prompt was slower with sparsity
enabled. The 1.4 dense 8×256 result was 7.1% below the original in the
final pass. The two API modes trade places across shapes. There is no
consistent end-to-end gain from the API switch alone.

#### Timing sensitivity

These are the earlier benchmark medians before the final small-decode
kernel changes. Those changes do not affect the measured prefill shapes.
In this pass the 1.2 runs preceded the 1.4 runs.

| First prefill pass (ms) | off 1.2 | off 1.4 | no-fc 1.2 | no-fc 1.4 |
|---|---:|---:|---:|---:|
| 1×256 | 411.96 | 349.96 | 345.85 | 341.11 |
| 4×256 | 1438.20 | 1403.44 | 1323.36 | 1291.51 |
| 8×256 | 2860.59 | 2768.22 | 2625.77 | 2539.17 |
| 1×1024 (8×128) | 1433.08 | 1430.51 | 1278.17 | 1272.64 |

For another check, a temporary copy of the benchmark used one warmup and
four samples with the same seed. It measured 256 tokens at B1, B4 and B8
and also one unchunked 1024-token call at B1. Dense ran in order original,
1.2, 1.4 and sparse ran in reverse. The table uses the same ms / tok/s units.

| Single prefill | off original | off 1.2 | off 1.4 | no-fc original | no-fc 1.2 | no-fc 1.4 |
|---|---:|---:|---:|---:|---:|---:|
| 1×256 | 461.59 / 554.6 | 365.07 / 701.2 | 345.78 / 740.3 | 442.32 / 578.8 | 316.28 / 809.4 | 321.89 / 795.3 |
| 4×256 | 1659.81 / 616.9 | 1354.23 / 756.1 | 1326.20 / 772.1 | 1669.06 / 613.5 | 1281.05 / 799.3 | 1206.50 / 848.7 |
| 8×256 | 3468.44 / 590.5 | 2672.37 / 766.4 | 2683.16 / 763.3 | 3356.73 / 610.1 | 2553.71 / 802.0 | 2425.08 / 844.5 |
| 1×1024 (single) | 1699.16 / 602.7 | 1470.97 / 696.1 | 1349.68 / 758.7 | 1685.15 / 607.7 | 1340.52 / 763.9 | 1206.36 / 848.8 |

The shorter runs showed gains over the original at all four shapes in both
modes. Dense 8×256 on 1.4 ranged from 596 to 763 tok/s across the standard
and control runs. That spread limits the conclusions about incremental
performance over Wave 1.

In a final interleaved test on the same 1.4 runtime, the general 1.2 shader
and the 1.4 full-tile specialization at K=N=2048 took 286.5 → 283 µs at
M64, 1023.5 → 1011 µs at M256 and 4023 → 3990.5 µs at M1024. These are
medians of four run medians per shader. W8 projection remains the largest
prefill cost. An exact faster dot product and WKV decode with unchanged
state rounding are the main open performance problems.

### Correctness

The reference probe used the model and snapshot helpers from
`test/prefill_replay_test.cpp`. For each sparsity setting, start with
`std::mt19937(1380668983u)` and consume token IDs in order via
`rng() % vocab_size`. Reset state for each shape. Run three consecutive
single-token steps at each batch in table order, then one 256-token call at
each of B1, B4 and B8, one 1024-token call and eight 128-token chunks at B1.
Compare all 65,536 FP32 logits for every output row, and hash the shift,
WKV state and elapsed counters after each shape. This gives 747 decode and
22 prefill decisions per mode. Relative L2 is the norm of the concatenated
logit differences divided by the reference norm.

| Reference | Runtime | Sparse | Greedy matches | Max absolute error | Relative L2 |
|---|---|---|---:|---:|---:|
| Wave 1 | 1.2 | off | 769/769 | 0 | 0 |
| Wave 1 | 1.4 | off | 769/769 | 0 | 0 |
| Wave 1 | 1.2 | no-fc | 769/769 | 0 | 0 |
| Wave 1 | 1.4 | no-fc | 769/769 | 0 | 0 |
| Original | 1.2 | off | 769/769 | 0.1484375 | 0.000314214 |
| Original | 1.4 | off | 769/769 | 0.1484375 | 0.000314214 |
| Original | 1.2 | no-fc | 769/769 | 0.09375 | 0.000244313 |
| Original | 1.4 | no-fc | 769/769 | 0.09375 | 0.000244313 |

All 15 logits and final-state digests per setting matched Wave 1 in both
runtime modes. The original binary produced different logits at B8 decode,
8×256 and chunked 1024. Final-state hashes differed from the original
only at B8 decode and chunked 1024. Worst per-shape relative L2 against the original
was 0.004381 dense and 0.004439 sparse, both on chunked 1024.

Both modes passed the allocator, W8A16 projection, FP16 projection, WKV
decode, TimeMix decode, ChannelMix decode and model prefill replay tests.
The original 4,008 exact W8 cases, 108 paired and 17 residual checks remain.
The FP16 test adds three bitwise comparisons against the odd-column fallback.
ChannelMix now covers both 512 and 2048 channels with guards. The tests
recorded 140 WKV, 92 TimeMix and 230 ChannelMix comparisons. Replay gave 21
bitwise logits/state matches, 36 matching decode outputs and three matching
final states across synchronization modes.

`spirv-val` passed on all 219 modules embedded by the model benchmark using
the build's target environments (128 Vulkan 1.2, 90 Vulkan 1.3 and one
Vulkan 1.4). Disassembly confirmed
`OpAssumeTrueKHR`. A compiler probe that rejected the 1.4 target selected
the 1.2 fallback for the blocked shader. A host-only check using
both the bundled and installed Vulkan headers exercised 1,536 capability
combinations per header set, including cases with both cooperative flags. The 1.3 cooperative shader targets and Tier 1/2
kernel selection remain unchanged in normal operation. The explicit 1.2
override excludes features that require 1.3. Testing used one M5, so
older ICDs, discrete and other integrated GPUs, and cooperative hardware
still need native verification.

### What the measurements support

- Tier 3 selection now uses capabilities. The blocked W8 kernels cover both
  weight layouts and grouped R/K/V. The W8 split target is 128 workgroups
  for eligible integrated GPUs and 280 for discrete GPUs. The existing
  120-group cutoff, K and workspace limits still apply. Apple-specific
  WKV and normalization choices stay separate.
- On large unsplit 64-row tiles the 1.4 variant uses the host's divisibility
  guarantees to omit split and tail handling. The 1.2 path retains the
  general kernel. Both use FP32 dot products.
- A chain of 4,000 dependent 32-lane storage increments took 1.326 µs per
  dispatch with legacy barriers and 1.315 µs with synchronization2. Each
  figure is the median of four interleaved process medians, each from 13
  samples. Every lane ended at 52,000. The difference is within the spread.
- Moving the whole tiled WAG(V) path down to B12 reduced B32 dense decode
  from 64.04 to 57.43 ms in a trial, but changed three greedy decisions
  across B12 and B32. The selected 8-row output shader preserves the
  original FP32 activation and reduction order. At C=2048 and ranks
  96/64/256/32, the 4-row → 8-row times in µs were 79 → 75 at B8,
  114 → 128 at B12, 148 → 129 at B16, 218 → 190 at B24 and 286 → 247 at B32.
  B8 and B12 retain the small path. Above 32 rows the fused tiled input
  and output passes remain. A subgroup rotate trial gave mixed results.
- A 16-byte KN weight load lets a group reuse its compacted features
  over 1024 channels. The original 4-byte and new 16-byte versions gave
  identical FP32 partials at C=2048 and F=8192. With about 11% active keys,
  4-byte → 16-byte times in µs were 21.2 → 19.2 at B1, 70.4 → 52.4 at B4
  and 120.6 → 95.5 at B8. A repeat gave 14.1 → 12.6, 45.8 → 49.6 and
  103.0 → 94.8. The B4 advantage is uncertain. Unaligned and narrow
  matrices retain the original fallback. Larger batches can bypass
  partials entirely.
- Small NK GEMV already reads 16 bytes at a time. On K=N=2048, signed
  byte unpack took 32.7 µs at B1 versus 39.7 and 28.9 µs for the original.
  At B4 the corresponding times were 45.9 versus 49.3 and 49.9 µs.
  The half-FMA variant changed 1,397 of 2,048 outputs at B1 and 5,619 of
  8,192 at B4. It took 31.4 and 55.5 µs. The original path remains.
- In WKV decode, grouping additional heads or using native half FMA
  changed output or state in the faster trials. On a 32-head 256-token
  prefill probe the original took 546–574 µs. Extended half subgroup
  shuffle and explicit half FMA took 651 and 664 µs and failed the
  bitwise check. The released WKV kernels retain the existing arithmetic.

### W8 experiments

Cached NK projection at K=N=2048, measured as 2MNK divided by median wall
time over five samples, in TFLOP/s. These are diagnostic shader runs.
Clock drift is visible in the two reference samples.

| Register tile or change | M64 | M256 | M1024 |
|---|---:|---:|---:|
| FP32 8×4 reference, first | 1.97 | 2.21 | 2.20 |
| 8×8, BN64 | 1.40 | 1.95 | 2.07 |
| 8×8, BN128 | 1.41 | 1.89 | 1.98 |
| 8×4, contiguous vec4 FMA | 1.81 | 2.03 | 2.03 |
| 8×8, contiguous vec4 FMA | 1.31 | 1.81 | 1.85 |
| 16-byte X and Q loads | 1.83 | 1.90 | 1.95 |
| 16-byte loads and vec4 | 1.77 | 1.93 | 1.97 |
| Double-buffered shared tiles | 1.94 | 2.05 | 2.04 |
| Double buffer and 16-byte loads | 1.79 | 1.88 | 1.89 |
| Explicit shared layout | 1.86 | 2.02 | 2.01 |
| FP32 8×4 reference, repeat | 1.79 | 1.96 | 1.90 |
| Half accumulation, BK8 | 2.37 | 2.49 | 2.58 |
| Half accumulation, BK16 | 2.39 | 2.47 | 2.54 |
| Half accumulation, BK32 | 1.95 | 2.05 | 2.24 |
| Native half OpFmaKHR, BK16 | 1.99 | 2.53 | 2.48 |
| Native half vec4 OpFmaKHR, BK16 | 2.20 | 2.34 | 2.43 |

The experimental 1.4 shader used signed weights divided by 128 and
`OpFmaKHR` within each group of 16 products. It promoted the partial sum
to FP32 and multiplied by 128 before adding it to the outer sum. Scaling
each weight is exact. The half sums still round, and an arbitrary set of
large activations can overflow the partial. The unchanged W8 test failed
at M12, K32, N64, index 3 with expected −0.440918 and actual −0.44165.
The trial was removed. The enabled device feature does not change W8 accumulation precision.

| Dense shape | FP32 1.4 | FP16 subtile trial |
|---|---:|---:|
| 12 | 31.93 / 375.8 | 30.45 / 394.1 |
| 16 | 38.18 / 419.0 | 38.58 / 414.7 |
| 24 | 51.63 / 464.8 | 50.33 / 476.9 |
| 32 | 65.26 / 490.3 | 62.05 / 515.7 |
| 40 | 79.01 / 506.2 | 73.06 / 547.5 |
| 48 | 86.22 / 556.7 | 80.48 / 596.4 |
| 64 | 104.05 / 615.1 | 96.80 / 661.2 |
| 1×256 | 410.82 / 623.1 | 313.08 / 817.7 |
| 4×256 | 1608.38 / 636.7 | 1272.29 / 804.8 |
| 8×256 | 3433.84 / 596.4 | 2657.61 / 770.6 |

The trial used the same FP32 activation and reduction strategy as the
selected low-rank kernel. These timings come from separate runs. Dense 1.4 prefill varied considerably
between the two FP32 runs, so this comparison is indicative. Each
accuracy cell below gives **greedy matches · max absolute logit error ·
relative L2** against Wave 1. The released kernels had zero error in every
cell against that reference.

| Shape | FP16 experiment off | FP16 experiment no-fc |
|---|---:|---:|
| 1 | 3/3 · 0 · 0 | 3/3 · 0 · 0 |
| 4 | 12/12 · 0 · 0 | 12/12 · 0 · 0 |
| 8 | 24/24 · 0 · 0 | 24/24 · 0 · 0 |
| 12 | 36/36 · 0.882812 · 0.00697094 | 35/36 · 0.15625 · 0.00233551 |
| 16 | 48/48 · 0.382812 · 0.00248716 | 48/48 · 1.29688 · 0.00455949 |
| 24 | 71/72 · 0.1875 · 0.00196935 | 72/72 · 0.3125 · 0.00210783 |
| 32 | 95/96 · 0.800781 · 0.00285217 | 94/96 · 0.757812 · 0.00262463 |
| 40 | 120/120 · 0.21875 · 0.00208614 | 119/120 · 0.304688 · 0.00220724 |
| 48 | 144/144 · 2.03223 · 0.00576321 | 142/144 · 2.65625 · 0.00917856 |
| 64 | 192/192 · 0.40625 · 0.00220978 | 192/192 · 0.78125 · 0.00241682 |
| 1×256 | 1/1 · 0.046875 · 0.00384411 | 1/1 · 0.046875 · 0.00471788 |
| 4×256 | 4/4 · 0.0556641 · 0.00772771 | 4/4 · 0.0449219 · 0.00631897 |
| 8×256 | 8/8 · 0.078125 · 0.00598348 | 8/8 · 0.046875 · 0.00283335 |
| 1×1024 (single) | 1/1 · 0.046875 · 0.0117114 | 1/1 · 0.0488281 · 0.0157364 |
| 1×1024 (8×128) | 8/8 · 0.0371094 · 0.00434016 | 8/8 · 0.0341797 · 0.00506827 |
| Combined | 767/769 · 2.03223 · 0.00355929 | 763/769 · 2.65625 · 0.00467543 |

### Reproduction and files

Use the Wave 1 commands below with the same model. Start a fresh process for
each mode. Leave `RWKV_VULKAN_DISABLE_VK14` unset for the default and set
it to `1` for the fallback. The application log always shows the physical
API version. The flags beside it identify which features are enabled.

Wave 2 changes within `vulkan/` cover the following files.

- Runtime declarations in `include/rwkv/vulkan/{vk_api.h,vk_dispatch.hpp}`,
  device setup in `modeling_rwkv7/backend/runtime_compat.cpp` and shader
  builds in `modeling_rwkv7/CMakeLists.txt`.
- W8 selection and math in `quant/rwkv_quantized.cpp` and
  `quant/shaders/w8a16_blocked.comp`.
- Under `modeling_rwkv7/`, routing in `forward/forward.cpp`,
  `linear/dispatch.cpp`, `include/linear.hpp` and `include/sparse_ffn.vk.hpp`.
  Kernel changes in `kernels/linear/projection.cpp`,
  `kernels/linear/shaders/linear_wagv_rank_out_rows.comp`,
  `kernels/mixing/sparse_ffn.cpp` and
  `kernels/mixing/shaders/cmix_sparse_down_partials.comp`.
- `test/cmix_decode_test.cpp`, `test/fp16_projection_test.cpp`,
  `README.md` and this report.

## Wave 1 historical measurements

Measured on an 8-core Apple M5 GPU with KosmicKrisp, 32-lane subgroups, 32 KiB of workgroup memory and no cooperative matrix support. All timings use the same model and machine. The baseline is the pre-change executable from the working tree at `fdad234d72f3`, including the existing query-pool adjustment. The earlier user-supplied numbers were collected separately.

- Model `rwkv7-g1n-1.5b-translator.w8a16.rwkvq`
- SHA-256 `ed20aba9116420ed8ce4bc8b085e0a759aaa4527a9bfd5e0094f2269291d659e`
- Release build, seed 1380668983. Each cell gives **milliseconds / tokens per second** across the batch. The changes in throughput use unrounded times.

### Decode

`rwkv_model_bench` uses a 32-token prompt, three warmups and ten timed iterations. B4 through B64 use the median of three benchmark medians. The first runs were separated by development time. Two further runs interleaved old and new binaries in opposite orders to reduce bias from clock and temperature changes. The first B1 trial of the wider rank-out kernel lost 2.4% dense and 5.7% sparse. After restoring the original single-row path, B1 was retimed separately. The first three medians were 77.7 → 79.0 tok/s dense and 95.0 → 87.9 tok/s sparse. To check the variance with identical single-row shaders, the table includes all 13 samples per binary and mode, adding two interleaved processes with five B1 measurements each (`--batches 1,1,1,1,1`). This last change only applies to single-row low-rank projection and leaves the other measured shapes unchanged.

| Batch | off before | off after | Δ tok/s | no-fc before | no-fc after | Δ tok/s |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 13.02 / 76.8 | 12.80 / 78.1 | +1.8% | 10.35 / 96.6 | 10.76 / 92.9 | -3.8% |
| 4 | 18.88 / 211.9 | 18.85 / 212.2 | +0.1% | 16.49 / 242.5 | 15.65 / 255.6 | +5.4% |
| 8 | 33.15 / 241.3 | 21.29 / 375.7 | +55.7% | 30.03 / 266.4 | 19.82 / 403.6 | +51.5% |
| 12 | 43.98 / 272.9 | 32.18 / 372.9 | +36.7% | 36.99 / 324.4 | 29.79 / 402.8 | +24.2% |
| 16 | 47.11 / 339.6 | 37.59 / 425.7 | +25.3% | 42.88 / 373.2 | 34.34 / 466.0 | +24.9% |
| 24 | 68.75 / 349.1 | 51.22 / 468.6 | +34.2% | 61.12 / 392.7 | 49.46 / 485.2 | +23.6% |
| 32 | 73.59 / 434.8 | 65.49 / 488.6 | +12.4% | 68.99 / 463.8 | 59.55 / 537.3 | +15.8% |
| 40 | 129.03 / 310.0 | 74.73 / 535.2 | +72.7% | 113.43 / 352.6 | 67.63 / 591.5 | +67.7% |
| 48 | 130.34 / 368.3 | 84.06 / 571.0 | +55.1% | 117.34 / 409.1 | 78.11 / 614.5 | +50.2% |
| 64 | 134.42 / 476.1 | 103.28 / 619.7 | +30.2% | 127.78 / 500.8 | 97.02 / 659.6 | +31.7% |

### Prefill

The first four rows use a single prefill call per sample in `rwkv_model_bench` with three warmups and ten timed iterations. The last row uses `rwkv_prefill_bench` with its default 128-token chunks, one warmup and three timed iterations. Each prefill result is one benchmark run. Small differences may reflect run-to-run variation.

| Shape | off before | off after | Δ tok/s | no-fc before | no-fc after | Δ tok/s |
|---|---:|---:|---:|---:|---:|---:|
| 1×256 | 420.90 / 608.2 | 326.83 / 783.3 | +28.8% | 375.13 / 682.4 | 298.80 / 856.8 | +25.5% |
| 4×256 | 1639.41 / 624.6 | 1298.97 / 788.3 | +26.2% | 1424.57 / 718.8 | 1147.19 / 892.6 | +24.2% |
| 8×256 | 3040.06 / 673.7 | 2536.43 / 807.4 | +19.9% | 2984.95 / 686.1 | 2369.60 / 864.3 | +26.0% |
| 1×1024 | 1614.69 / 634.2 | 1304.81 / 784.8 | +23.7% | 1529.95 / 669.3 | 1249.02 / 819.8 | +22.5% |
| 1×1024 in 8 chunks | 1587.68 / 645.0 | 1328.92 / 770.6 | +19.5% | 1575.32 / 650.0 | 1248.94 / 819.9 | +26.1% |

### Reproduction

Run from the project root after a Release build with the Vulkan backend and tests enabled. Set `w` to the model path.

```sh
for mode in off no-fc; do
  ./build-vulkan/rwkv_model_bench "$w" --cmix-sparse "$mode" --batches 1,4,8,12,16,24,32,40,48,64
  ./build-vulkan/rwkv_model_bench "$w" --cmix-sparse "$mode" --batches 1,4,8 --prefill-tokens 256
  ./build-vulkan/rwkv_model_bench "$w" --cmix-sparse "$mode" --batches 1 --prefill-tokens 1024
  ./build-vulkan/rwkv_prefill_bench "$w" --cmix-sparse "$mode"
done
```

### What changed

- macOS filters devices by KosmicKrisp driver name. The startup line reports the driver. The new compute routes require Apple vendor ID 0x106b, subgroup size 32 and Tier 3. Existing cooperative paths and the cross-vendor Vulkan fallback remain available outside macOS.
- The small NK projection keeps up to eight input rows in one workgroup along M. It loads a weight once per K partition. Larger projections use 12, 16, 24, 32, 40, 48 or 64 rows per tile and FP32 accumulators. The 64-row shader computes an 8×4 register tile. KN vectors load four adjacent weights. R, K and V share the dispatch grid and a grouped reduction.
- Apple W8 Split-K targets 128 workgroups. On a cached 2048×2048 NK projection at B16 the unsplit and four-way times were 137 and 93 µs. With K=8192 at B8 the one- and two-way times were 349 and 258 µs. The sweep covered each B from 1 to 64 and M of 256, 512 and 1024. Four partitions still help on narrow grids. At B16 the grouped RKV reduction reduces 120 reduction dispatches to 72 per decode step.
- Two tiled WAG(V) passes per layer replace the large-row sequence of individual projections, activations and residual gating. A shared half tile preserves the intermediate rounding. The target model bypasses generic FP16 GEMM for these shapes.
- Sparse W8 value projection uses a single subgroup for 512 columns with 16-byte weight loads from 32 rows upward. The 1.5B model avoids a 16 MiB temporary at B64. For large prefill it consumes the already squared keys and visits nonzeros in ascending order in each partition. The explicit sparse row overrides still apply.

### Where time goes

A temporary probe recorded real dispatch arguments, replayed each kernel group separately with compute barriers and synchronized at the end of each group. These wall times include replay and synchronization overhead. They give a breakdown of the major costs, with different cache behavior from an uninterrupted forward pass. Values are in milliseconds. The W8 prefill column excludes the vocabulary head and the baseline low-rank column excludes standalone activation and gating.

| Dense prefill | W8 before → after | Low-rank before → after | WKV before → after | Layer norms after |
|---|---:|---:|---:|---:|
| 1×256 | 340.2 → 289.1 | 28.1 → 14.5 | 9.2 → 9.1 | 1.6 |
| 4×256 | 1376.4 → 1174.1 | 85.4 → 53.0 | 18.1 → 17.6 | 6.9 |
| 8×256 | 3022.9 → 2392.2 | 185.7 → 112.0 | 33.2 → 34.6 | 13.6 |
| 1×1024 | 1574.9 → 1191.7 | 91.8 → 54.8 | 37.5 → 37.3 | 6.1 |

| Dense decode | W8 including head | Low-rank | WKV | Layer norms | W8 reductions |
|---|---:|---:|---:|---:|---:|
| 8 | 17.25 | 2.58 | 1.01 | 0.28 | 0.07 |
| 16 | 28.30 | 4.72 | 2.40 | 0.35 | 0.33 |
| 32 | 47.83 | 9.63 | 4.84 | 0.41 | 0.82 |
| 40 | 58.17 | 4.91 | 5.97 | 0.65 | 0.91 |
| 64 | 86.44 | 4.88 | 6.64 | 0.89 | 1.65 |

Standalone barrier time could not be separated from dispatch time. The largest remaining opportunity is W8 projection throughput, followed by small-batch low-rank projection and WKV decode. Changing the prefill WKV workgroup geometry saved a few milliseconds but changed state digests, so the original geometry remains. Further work should target bandwidth and FP32 instruction throughput before relaxing synchronization.

### Accuracy and coverage

All seven native Vulkan tests passed on this device. The W8 test recorded 4,008 exact projections, 108 bitwise paired checks and 17 bitwise residual checks. FP16 includes a bitwise comparison of tiled WAGV against separate half-rounded projections, activations and gate. WKV, TimeMix and ChannelMix recorded 140, 92 and 230 bitwise comparisons. The allocator test passed. Replay produced 21 bitwise logits/state matches and matched 36 decode outputs and three states across synchronization modes. All 16 affected modules compiled for Vulkan 1.2 with optimization and passed `spirv-val`.

The original revision failed three decode suites on this driver. For Apple, indexed short-row ChannelMix now uses the same reduction layout as contiguous decode, and TimeMix avoids the constant-width split prefetch variant. WKV uses the column kernel on small grids. The large aligned W8 grid retains the paired arithmetic for model parity. Its FP32 epilogue can differ from the packed kernel by a half-precision rounding step. The small-head WKV tests exercise the column route on Apple. Four additional comparisons exercise the aligned paired route at 32 heads with ordinary and indexed state.

A separate before/after probe used the replay test's snapshot helpers, a fresh state per batch and three decode steps each for B=1,4,5,8,9,12,16,24,32,40,48,64, followed by fresh 1×256 prefill. One `mt19937` stream per mode generated token IDs modulo vocabulary size in that order. Each digest covers the 65,536 FP32 logits per row at every step and the final shift, WKV and elapsed state. All 790 greedy selections per mode matched. The 1×256 digest for both modes before and after was `95628870cc5a561304d006c5e0b2997b64bc1df3b895cd4d0b761cee18df38c4`. Only B5 and B8 changed digests. Their eight-row NK kernel accumulates FP32 products in a different order.

| Batch | Mode | Greedy matches | Max abs. logit error | Relative L2 |
|---|---|---:|---:|---:|
| 5 | off | 15/15 | 0.09375 | 0.00173847 |
| 5 | no-fc | 15/15 | 0.09375 | 0.00158028 |
| 8 | off | 24/24 | 0.125 | 0.00185576 |
| 8 | no-fc | 24/24 | 0.125 | 0.00172653 |

A second probe reset the seed for each prefill shape and checked all requested sizes against an independent build of the original revision. For each mode, 1×256, 4×256 and single-call 1×1024 matched bitwise for all logits and state. The following cases changed. The chunked case includes one set of logits after each of eight calls.

| Shape | Mode | Greedy matches | Max abs. logit error | Relative L2 | Final state bitwise |
|---|---|---:|---:|---:|---|
| 1×1024 chunked | off | 8/8 | 0.04687500 | 0.00382033 | no |
| 8×256 | off | 8/8 | 0.00390625 | 0.00001410 | yes |
| 1×1024 chunked | no-fc | 8/8 | 0.03125000 | 0.00444555 | no |
| 8×256 | no-fc | 8/8 | 0.00390625 | 0.00001410 | yes |

All 8×256 greedy selections and chunk endpoints matched. The eight-row vocabulary projection uses the new GEMV summation order. For 128-token chunks, eligible projections switch from four to two K partitions, which can change the recurrent state. These checks sample fixed prompts and do not establish equivalence on arbitrary text.

The generic FP16 planner remains unchanged. On a separate 2048×2048 FP16 projection, B16 took 194 µs with one split, 175 with two and 174 with four. At B64 the corresponding times were 434, 461 and 424 µs. The fused WAGV path removes those generic low-rank dispatches from this workload. Cooperative matrix hardware and non-Apple devices were unavailable for performance or runtime verification.

### Files

Paths below are relative to `vulkan/`.

- Driver selection and device capabilities live in `include/rwkv/vulkan/vk_dispatch.hpp`, `modeling_rwkv7/backend/vk_api.cpp` and `modeling_rwkv7/backend/runtime_compat.cpp`.
- W8 planning and shaders are in `quant/rwkv_quantized.cpp`, `quant/shaders/w8a16_blocked.comp` and `quant/shaders/quant_reduce.comp`.
- Kernel builds and routing use `modeling_rwkv7/CMakeLists.txt`, `modeling_rwkv7/forward/forward.cpp`, `modeling_rwkv7/linear/dispatch.cpp`, `modeling_rwkv7/include/linear.hpp` and `modeling_rwkv7/include/sparse_ffn.vk.hpp`.
- Under `modeling_rwkv7/kernels/`, changes cover `linear/projection.cpp`, `linear/shaders/linear_wagv_tiled.comp`, `mixing/sparse_ffn.cpp`, `mixing/shaders/cmix_sparse_w8_rows.comp`, `normalization/layer_norm.cpp`, `normalization/shaders/add_layer_norm_cmix_mix_f16.comp` and `wkv/rwkv7_wkv_fp16_v2.cpp`.
- Tests and documentation include `test/cmix_decode_test.cpp`, `test/fp16_projection_test.cpp`, `test/wkv_decode_test.cpp`, `README.md` and this report.

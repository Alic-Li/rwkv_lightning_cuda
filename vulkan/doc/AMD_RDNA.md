# AMD Radeon Pro W7900 Vulkan projections

## Measurement

All timings use a Radeon Pro W7900 with RADV NAVI31. The default subgroup
has 64 lanes. Compute pipelines can request 32. This device has 64 KiB
of workgroup memory and KHR FP16 cooperative matrices. It lacks CM2.
The before column uses the preserved `ef5dc70` binaries. The final column
uses the local Vulkan sources including the RADV rounding fixes on the
`bb3c358` checkout. Both used the same host and model files.

- Decode uses `rwkv_model_bench`, 32 prompt tokens per row, three warmups
  and the median of ten synchronized steps. Latency is per batch.
- Prefill uses `rwkv_prefill_bench`, one 1,024-token prompt in eight
  chunks of 128, one warmup and the median of three runs. Latency is
  for the whole prompt.
- Both use seed 1380668983. Each table compares one sweep per binary.
  Small changes near 1% should be treated as run-to-run variation.
- Tier 3 uses `RWKV_VULKAN_DISABLE_COOP=1` on both binaries. The device
  still reports `discrete=1`. These measurements exercise the fallback
  shaders. They cannot predict iGPU throughput or validate the integrated
  memory bandwidth and split policy.

| Model | Checkpoint |
|:--|:--|
| 7.2B FP16 | `rwkv7-g1l-7.2b-20261031-ctx34304.pth` |
| 7.2B W8A16 | `rwkv7-g1l-7.2b-20261031-ctx34304.w8a16.rwkvq` |
| 2.9B FP16 | `rwkv7-g1k-2.9b-20260930-ctx25600.pth` |
| 1.5B W8A16 | `rwkv7-g1n-1.5b-translator.w8a16.rwkvq` |

## Dispatch decisions

The KHR NK shaders rotate the starting K tile by seven 32-element tiles
per neighboring column group, wrapping within the selected partition.
This spreads reads across different offsets of power-of-two weight rows.
Every tile contributes once. The FP32 summation order changes, so
bitwise identity to the old model outputs is not guaranteed.

- In a 4096-to-16384 B16 projection sweep with rotating weight buffers,
  staggered 16×64 loads reduced W8 time from about 215 to 109 µs and
  FP16 from 305 to 204 µs. Four tiles of lookahead worked well. Two
  did not give consistent gains.
- On the 7.2B W8 model, switching aligned NK projections to KHR at B5
  gave 13.19 ms at B8 in a tuning run. Waiting until B9 took 16.14 ms.
  Both dimensions must be at least 2048 for the earlier AMD crossover.
  The staged tiles cover 16×64 and 32×64, then 64×128 or 64×64 depending
  on column alignment. KN stayed on the original kernel after 16×64, 32×64, 64×64 and
  64×128 trials.
- For large W8 NK grids, discrete AMD uses one partition for grouped R/K/V
  and expansions. For standalone grids below 192 blocks, square projections
  use three partitions and long contractions above 32 rows use six,
  subject to K and workspace limits. Integrated devices count physical
  workgroups across projections and use the existing 80-group target
  and 40-block cutoff.
- FP16 uses 16×64, 32×64 and 64×64 staged NK projections, including
  three-way R/K/V. The existing KHR KN path was competitive. The new
  shader variants target Vulkan 1.2.
- Tier 3 keeps large NK projections on GEMV through 32 rows. At B8 on
  the 1.5B model, the 8-row blocked W8 kernel took 20.41 ms compared
  with 4.06 ms on the original path. Paired wave32 GEMV took 3.90 ms
  in a tuning run. It also reduced B32 from 13.28 to 10.49 ms. Explicit
  splits preserve the generic GEMV reduction for small batches.
- The combined B1/8/16/32/64/128 profile included prompt work and model
  loading. Projections dominated. Fused WKV decode accounted for about
  4% of GPU time. Alternative wave32 WKV kernels showed mixed results,
  so their schedules are unchanged.

## Correctness checks

The local and remote builds each validated 262 embedded SPIR-V modules using the configured
target for each module. The new KHR variants target Vulkan 1.2. The counts
were 189 at Vulkan 1.2, 72 at Vulkan 1.3 and one at Vulkan 1.4.

| W7900 executable | KHR | Cooperative matrices disabled |
|:--|:--|:--|
| `rwkv_vulkan_sampling_test` | Pass | Not run |
| `rwkv_vulkan_sb6_projection_test` | Pass | Pass |
| `rwkv_vulkan_w8a16_projection_test` | Pass | Pass |
| `rwkv_vulkan_fp16_projection_test` | Existing RADV discrepancy | Pass |

The FP16 KHR test checks the new staged NK paths at widths 4096 and
2560, including partial row tiles and output guards. Both pass. The test
then exits at the original KN case M=64, K=640, N=128, four splits,
row 8, column 76. The expected zero becomes 2.38419e-7.

A separate diagnostic continued through the original FP16 suite after
the first mismatch. It found more existing KN and rank projection
differences on RADV. Comparing the logged mismatches with the original
projection implementation showed that eight-way rank-in splitting
changed near-zero results at width 2560. Keeping the original AMD
partition count made the diagnostic logs identical. The standard tests
still check exact equality. The new AMD FP16 cases use same-sign dyadic
products within a dot and alternate signs across columns to exercise
both branches of ReLU² without cancellation or halfway squares.

## Reproduction

Run the following for each binary directory, checkpoint and mode.
For the smaller models omit B12. For Tier 3 export
`RWKV_VULKAN_DISABLE_COOP=1` before running both commands.

```sh
"$BIN/rwkv_model_bench" "$MODEL" --cmix-sparse "$MODE" --batches 1,4,8,12,16,32,64,128
"$BIN/rwkv_prefill_bench" "$MODEL" --cmix-sparse "$MODE"
```

## Throughput and latency

A separate five-repeat Tier 3 B1 check on the same decode paths gave
median rates of 118.73 → 118.67 tok/s for FP16 and 411.70 → 411.02 tok/s
for W8. The tables retain the original measurements from each full sweep.

### 7.2B FP16, `off`, Tier 2

| Workload | Before tok/s | Final tok/s | Change | Before ms | Final ms |
|:--|--:|--:|--:|--:|--:|
| B1 | 50.3 | 50.5 | +0.2% | 19.864 | 19.818 |
| B4 | 192.4 | 192.3 | -0.1% | 20.786 | 20.802 |
| B8 | 274.2 | 359.4 | +31.1% | 29.176 | 22.258 |
| B12 | 393.7 | 524.9 | +33.3% | 30.481 | 22.862 |
| B16 | 512.4 | 670.5 | +30.8% | 31.224 | 23.863 |
| B32 | 947.7 | 1160.6 | +22.5% | 33.767 | 27.572 |
| B64 | 1618.5 | 2081.5 | +28.6% | 39.544 | 30.747 |
| B128 | 2111.2 | 2482.3 | +17.6% | 60.630 | 51.565 |
| Prefill | 2497.6 | 2838.9 | +13.7% | 409.997 | 360.707 |

### 7.2B FP16, `no-fc`, Tier 2

| Workload | Before tok/s | Final tok/s | Change | Before ms | Final ms |
|:--|--:|--:|--:|--:|--:|
| B1 | 66.4 | 66.7 | +0.5% | 15.064 | 14.993 |
| B4 | 240.2 | 241.7 | +0.6% | 16.655 | 16.553 |
| B8 | 311.0 | 426.3 | +37.1% | 25.723 | 18.767 |
| B12 | 392.6 | 523.4 | +33.3% | 30.562 | 22.926 |
| B16 | 511.3 | 674.3 | +31.9% | 31.295 | 23.727 |
| B32 | 947.3 | 1161.0 | +22.6% | 33.779 | 27.563 |
| B64 | 1616.1 | 2088.6 | +29.2% | 39.601 | 30.643 |
| B128 | 2110.8 | 2496.6 | +18.3% | 60.640 | 51.269 |
| Prefill | 2501.4 | 2842.1 | +13.6% | 409.367 | 360.292 |

### 7.2B W8A16, `off`, Tier 2

| Workload | Before tok/s | Final tok/s | Change | Before ms | Final ms |
|:--|--:|--:|--:|--:|--:|
| B1 | 93.4 | 93.7 | +0.3% | 10.711 | 10.675 |
| B4 | 324.3 | 324.5 | 0.0% | 12.333 | 12.328 |
| B8 | 430.2 | 607.2 | +41.2% | 18.596 | 13.174 |
| B12 | 469.4 | 873.7 | +86.1% | 25.565 | 13.735 |
| B16 | 543.2 | 1079.8 | +98.8% | 29.456 | 14.818 |
| B32 | 949.0 | 1596.3 | +68.2% | 33.721 | 20.047 |
| B64 | 1664.4 | 2365.9 | +42.1% | 38.452 | 27.051 |
| B128 | 2292.4 | 2870.8 | +25.2% | 55.837 | 44.587 |
| Prefill | 2671.1 | 3407.0 | +27.6% | 383.366 | 300.556 |

### 7.2B W8A16, `no-fc`, Tier 2

| Workload | Before tok/s | Final tok/s | Change | Before ms | Final ms |
|:--|--:|--:|--:|--:|--:|
| B1 | 116.4 | 120.1 | +3.2% | 8.591 | 8.326 |
| B4 | 379.8 | 385.8 | +1.6% | 10.531 | 10.367 |
| B8 | 511.6 | 676.6 | +32.3% | 15.638 | 11.823 |
| B12 | 557.1 | 906.2 | +62.7% | 21.539 | 13.241 |
| B16 | 664.2 | 1070.5 | +61.2% | 24.088 | 14.947 |
| B32 | 1034.5 | 1573.9 | +52.2% | 30.934 | 20.331 |
| B64 | 1697.9 | 2270.3 | +33.7% | 37.693 | 28.191 |
| B128 | 2392.3 | 2670.0 | +11.6% | 53.506 | 47.939 |
| Prefill | 2784.3 | 3167.7 | +13.8% | 367.772 | 323.265 |

### 2.9B FP16, `off`, Tier 2

| Workload | Before tok/s | Final tok/s | Change | Before ms | Final ms |
|:--|--:|--:|--:|--:|--:|
| B1 | 119.0 | 117.8 | -1.0% | 8.402 | 8.486 |
| B4 | 446.0 | 441.1 | -1.1% | 8.969 | 9.069 |
| B8 | 654.4 | 760.7 | +16.2% | 12.225 | 10.517 |
| B16 | 1222.0 | 1405.3 | +15.0% | 13.094 | 11.385 |
| B32 | 2126.1 | 2330.6 | +9.6% | 15.051 | 13.730 |
| B64 | 3700.4 | 3865.0 | +4.4% | 17.295 | 16.559 |
| B128 | 5485.0 | 5574.6 | +1.6% | 23.336 | 22.961 |
| Prefill | 6255.5 | 6449.4 | +3.1% | 163.695 | 158.775 |

### 1.5B W8A16, `off`, Tier 2

| Workload | Before tok/s | Final tok/s | Change | Before ms | Final ms |
|:--|--:|--:|--:|--:|--:|
| B1 | 409.5 | 404.0 | -1.3% | 2.442 | 2.475 |
| B4 | 1302.7 | 1302.5 | 0.0% | 3.071 | 3.071 |
| B8 | 1968.7 | 2299.6 | +16.8% | 4.064 | 3.479 |
| B16 | 2197.2 | 4056.4 | +84.6% | 7.282 | 3.944 |
| B32 | 3571.3 | 5874.9 | +64.5% | 8.960 | 5.447 |
| B64 | 5736.7 | 8178.9 | +42.6% | 11.156 | 7.825 |
| B128 | 8147.0 | 10712.4 | +31.5% | 15.711 | 11.949 |
| Prefill | 10059.5 | 13084.7 | +30.1% | 101.795 | 78.259 |

### 2.9B FP16, `off`, Tier 3

| Workload | Before tok/s | Final tok/s | Change | Before ms | Final ms |
|:--|--:|--:|--:|--:|--:|
| B1 | 119.6 | 119.0 | -0.5% | 8.363 | 8.402 |
| B4 | 445.8 | 444.1 | -0.4% | 8.973 | 9.006 |
| B8 | 296.3 | 837.4 | +182.6% | 26.998 | 9.554 |
| B16 | 576.5 | 1019.8 | +76.9% | 27.755 | 15.689 |
| B32 | 953.6 | 1235.9 | +29.6% | 33.558 | 25.892 |
| B64 | 1134.5 | 1699.7 | +49.8% | 56.415 | 37.653 |
| B128 | 1577.5 | 2039.1 | +29.3% | 81.141 | 62.774 |
| Prefill | 1659.1 | 2177.7 | +31.3% | 617.212 | 470.227 |

### 1.5B W8A16, `off`, Tier 3

| Workload | Before tok/s | Final tok/s | Change | Before ms | Final ms |
|:--|--:|--:|--:|--:|--:|
| B1 | 410.9 | 409.9 | -0.2% | 2.434 | 2.440 |
| B4 | 1302.7 | 1304.4 | +0.1% | 3.071 | 3.067 |
| B8 | 1968.1 | 2094.1 | +6.4% | 4.065 | 3.820 |
| B16 | 1432.7 | 2691.7 | +87.9% | 11.168 | 5.944 |
| B32 | 2372.9 | 3074.4 | +29.6% | 13.486 | 10.408 |
| B64 | 1954.0 | 2688.3 | +37.6% | 32.754 | 23.807 |
| B128 | 3136.8 | 3279.2 | +4.5% | 40.806 | 39.034 |
| Prefill | 3456.7 | 4307.0 | +24.6% | 296.235 | 237.753 |

# Wave B FP16 decode on RTX PRO 6000 Blackwell

On the default weights, 7.2B B256 improved by **8.60%** and 2.9B B256 by **12.96%**. The new rates reach 89.43% and 79.08% of the measured CUDA rates respectively. The largest remaining relative deficits include 7.2B B224 and 2.9B B256. This run did not achieve CUDA parity across the grid.

## Decode throughput

The figures below are tokens/s from Release `rwkv_model_bench` on the same RTX PRO 6000 Blackwell Workstation Edition. Before uses the existing Vulkan working tree at the start of the experiment. After uses the updated backend. CUDA uses a separate Release build for SM 120. All three use the same 32-token prompts, three warmups, median of ten samples and seed 1380668983. The baseline and CUDA columns each use one full grid. To check the timing variation observed during tuning, the after column takes the median of three runs. Each run repeats the same batch list in the same order in one process per model and mode. Individual readings are included below.

Sub-percent changes are inconclusive. The original 7.2B B12 samples were unusually slow. A repeat of the original executable on a shorter grid measured 1206.21 tok/s dense and 1348.33 with no-fc. Against those repeats, B12 was 3.1% lower for dense and 0.2% higher for no-fc.

The models are `rwkv7-g1n-7.2b-20261212-ctx65536.pth` and `rwkv7-g1m-2.9b-dsh-zh-v3-merged.pth`. Dense means `--cmix-sparse off`. The sparse grid uses `--cmix-sparse no-fc`. No packed or transposed weight cache was enabled. The Vulkan loader reported the same 14,146 MiB and 5,802 MiB before and after. These are model load figures, excluding transient workspace.

### 7.2B dense

| Batch | Vulkan before | Vulkan after | Change | CUDA | After / CUDA |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 109.586 | 109.521 | -0.06% | 111.215 | 98.48% |
| 4 | 420.485 | 415.977 | -1.07% | 429.931 | 96.75% |
| 7 | 662.552 | 662.745 | +0.03% | 748.104 | 88.59% |
| 8 | 809.349 | 806.946 | -0.30% | 853.958 | 94.49% |
| 12 | 1130.81 | 1168.31 | +3.32% | 1266.69 | 92.23% |
| 13 | 1293.51 | 1276.9 | -1.28% | 1358.23 | 94.01% |
| 16 | 1607.27 | 1465.32 | -8.83% | 1674.64 | 87.50% |
| 32 | 3018.5 | 2790.14 | -7.57% | 3124.86 | 89.29% |
| 48 | 4216.85 | 4250.14 | +0.79% | 4356.11 | 97.57% |
| 64 | 5450.82 | 5459.25 | +0.15% | 5543.54 | 98.48% |
| 96 | 7355.96 | 7384.58 | +0.39% | 7571.59 | 97.53% |
| 128 | 8994.72 | 9218.15 | +2.48% | 9584.44 | 96.18% |
| 160 | 9201.25 | 9494.75 | +3.19% | 10989.4 | 86.40% |
| 192 | 9608.76 | 10392.9 | +8.16% | 12002.6 | 86.59% |
| 224 | 10508.8 | 10613.7 | +1.00% | 13426.3 | 79.05% |
| 256 | 11519.4 | 12509.7 | +8.60% | 13988.4 | 89.43% |

### 7.2B no-fc

| Batch | Vulkan before | Vulkan after | Change | CUDA | After / CUDA |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 145.844 | 145.169 | -0.46% | 148.487 | 97.77% |
| 4 | 522.482 | 526.358 | +0.74% | 548.561 | 95.95% |
| 7 | 856.598 | 865.693 | +1.06% | 919.826 | 94.11% |
| 8 | 949.302 | 940.467 | -0.93% | 1045.21 | 89.98% |
| 12 | 1213.02 | 1351.02 | +11.38% | 1486.2 | 90.90% |
| 13 | 1255.54 | 1287.22 | +2.52% | 1357.81 | 94.80% |
| 16 | 1603.11 | 1438.38 | -10.28% | 1676.03 | 85.82% |
| 32 | 3021.39 | 2975.39 | -1.52% | 3124.44 | 95.23% |
| 64 | 5429.36 | 5477.15 | +0.88% | 5537.14 | 98.92% |
| 128 | 8864.66 | 9162.34 | +3.36% | 9581.86 | 95.62% |

### 2.9B dense

| Batch | Vulkan before | Vulkan after | Change | CUDA | After / CUDA |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 239.126 | 242.026 | +1.21% | 252.42 | 95.88% |
| 4 | 904.642 | 906.351 | +0.19% | 930.58 | 97.40% |
| 8 | 1587.69 | 1631.44 | +2.76% | 1828.7 | 89.21% |
| 16 | 3159.71 | 3165.88 | +0.20% | 3573.79 | 88.59% |
| 32 | 5783.84 | 5840.32 | +0.98% | 6754.31 | 86.47% |
| 64 | 10226.2 | 10244.4 | +0.18% | 12188.7 | 84.05% |
| 128 | 16117.1 | 16255 | +0.86% | 20177.1 | 80.56% |
| 256 | 20228.1 | 22849.1 | +12.96% | 28894.4 | 79.08% |

<details>
<summary>Individual Vulkan measurements after tuning, in tokens/s</summary>

| Model | Batch | First | Second | Third |
| --- | ---: | ---: | ---: | ---: |
| 7.2B dense | 1 | 109.743 | 109.521 | 109.173 |
| 7.2B dense | 4 | 420.62 | 415.977 | 415.246 |
| 7.2B dense | 7 | 676.031 | 658.406 | 662.745 |
| 7.2B dense | 8 | 777.315 | 806.946 | 828.432 |
| 7.2B dense | 12 | 1168.31 | 1134.66 | 1201.66 |
| 7.2B dense | 13 | 1273.8 | 1276.9 | 1283.14 |
| 7.2B dense | 16 | 952.151 | 1597.37 | 1465.32 |
| 7.2B dense | 32 | 2445.7 | 2790.14 | 3054.27 |
| 7.2B dense | 48 | 4189.88 | 4252.06 | 4250.14 |
| 7.2B dense | 64 | 5415.21 | 5489.62 | 5459.25 |
| 7.2B dense | 96 | 7384.58 | 7294.32 | 7395.97 |
| 7.2B dense | 128 | 9218.15 | 8416.31 | 9228.43 |
| 7.2B dense | 160 | 9571.12 | 9490.52 | 9494.75 |
| 7.2B dense | 192 | 10362.6 | 10499.2 | 10392.9 |
| 7.2B dense | 224 | 10646.2 | 10613.7 | 10606.8 |
| 7.2B dense | 256 | 12620.7 | 12509.7 | 12484.3 |
| 7.2B no-fc | 1 | 145.394 | 136.71 | 145.169 |
| 7.2B no-fc | 4 | 532.734 | 483.83 | 526.358 |
| 7.2B no-fc | 7 | 890.096 | 817.198 | 865.693 |
| 7.2B no-fc | 8 | 956.843 | 869.98 | 940.467 |
| 7.2B no-fc | 12 | 1359.96 | 1284.73 | 1351.02 |
| 7.2B no-fc | 13 | 1304.4 | 1226.28 | 1287.22 |
| 7.2B no-fc | 16 | 1599.36 | 1204.82 | 1438.38 |
| 7.2B no-fc | 32 | 2985.41 | 2975.39 | 2874.34 |
| 7.2B no-fc | 64 | 5421.6 | 5477.15 | 5493.63 |
| 7.2B no-fc | 128 | 9231.65 | 9162.34 | 9049.96 |
| 2.9B dense | 1 | 242.026 | 240.745 | 242.978 |
| 2.9B dense | 4 | 908.483 | 906.208 | 906.351 |
| 2.9B dense | 8 | 1648.29 | 1628.33 | 1631.44 |
| 2.9B dense | 16 | 3286.55 | 3165.7 | 3165.88 |
| 2.9B dense | 32 | 5933.21 | 5695.58 | 5840.32 |
| 2.9B dense | 64 | 10486.1 | 10244.4 | 9362.36 |
| 2.9B dense | 128 | 16255 | 16336.1 | 16117.4 |
| 2.9B dense | 256 | 22849.1 | 22926 | 22577.2 |

</details>

### Repeated small batches

The 7.2B dense grid shows regressions of 8.83% at B16 and 7.57% at B32. No-fc B16 fell 10.28%. In contrast, summed dense GPU timestamps per step were 10.717 → 10.716 ms at B16 and 11.217 → 11.245 ms at B32. The cause of the end-to-end variation remains unresolved.

During a separate no-fc check, the original executable and the candidate with the 32×128 transposed shader disabled each ran 20 cycles of B8, B16 and B32. The table reports the median of 20 throughput readings per batch per process. Both versions showed intermittent delays. The original executable ranged from 1,485.07 to 3,065.47 tok/s at B32. No sustained improvement at these sizes is established. The final build drops the disabled shader entirely.

| Batch | Original | Candidate run 1 | Candidate run 2 |
| --- | ---: | ---: | ---: |
| 8 | 960.115 | 956.246 | 931.7445 |
| 16 | 1614.75 | 1609.345 | 1576.845 |
| 32 | 3040.51 | 3049.895 | 2971.61 |

## GPU timings

The Vulkan figures are mean milliseconds per decode step across 32 layers plus the head. A temporary timing harness collected `RWKV_VULKAN_PROFILE=1` timestamps over six steps after a one-token prompt and three warmups. Only decode was counted. Profiling changes synchronization and disables graph replay. Independent dispatches can overlap in the throughput test, especially the two FFN value dispatches at B160 and B224. Do not sum these entries to predict graph latency.

CUDA events use `RWKV_PROFILE=1` on the benchmark with a 32-token prompt. The figures are the mean of the ten timed decode iterations, omitting prefill and warmups. Events and pipeline timestamps have different boundaries. The cross-backend differences are indicative only. In particular, the Vulkan rank-out dispatch measured 0.560 ms before tuning, far below the supplied 1.31 ms phase figure. The timing here does not establish a 2.3× rank-out deficit.

Vulkan RKV includes its own reduction. CUDA RKV uses the three-way event when available and otherwise sums receptance, key and value. Rank in includes rank reduction. Rank out covers the rank-out dispatch. All Vulkan timings in these tables use the retained shader selection.

| Model | Batch | Projection | Vulkan before | Vulkan after | Change | CUDA | After − CUDA |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 7.2B | 256 | Key | 5.259 | 4.133 | -1.126 | 3.222 | +0.911 |
| 7.2B | 256 | Value | 5.029 | 4.419 | -0.610 | 3.695 | +0.724 |
| 7.2B | 256 | Attention | 1.727 | 1.722 | -0.005 | 1.250 | +0.472 |
| 7.2B | 256 | RKV | 3.530 | 3.559 | +0.029 | 3.310 | +0.249 |
| 7.2B | 256 | Rank in | 1.127 | 1.123 | -0.004 | 0.772 | +0.351 |
| 7.2B | 256 | Rank out | 0.560 | 0.492 | -0.069 | 0.595 | -0.103 |
| 7.2B | 256 | Head | 0.628 | 0.496 | -0.132 | 0.433 | +0.063 |
| 7.2B | 256 | WKV | 4.393 | 4.372 | -0.021 | 4.915 | -0.543 |
| 7.2B | 128 | Key | 3.370 | 3.119 | -0.252 | 3.094 | +0.025 |
| 7.2B | 128 | Value | 3.730 | 3.803 | +0.073 | 3.200 | +0.603 |
| 7.2B | 128 | Attention | 1.283 | 1.139 | -0.144 | 0.955 | +0.185 |
| 7.2B | 128 | RKV | 2.702 | 2.441 | -0.261 | 2.886 | -0.445 |
| 7.2B | 128 | Rank in | 0.827 | 0.855 | +0.028 | 0.790 | +0.065 |
| 7.2B | 128 | Rank out | 0.438 | 0.439 | +0.000 | 0.473 | -0.034 |
| 7.2B | 128 | Head | 0.378 | 0.379 | +0.001 | 0.347 | +0.032 |
| 7.2B | 128 | WKV | 1.622 | 1.598 | -0.024 | 1.662 | -0.064 |
| 2.9B | 256 | Key | 2.570 | 2.012 | -0.558 | 1.449 | +0.563 |
| 2.9B | 256 | Value | 2.674 | 2.012 | -0.662 | 1.506 | +0.506 |
| 2.9B | 256 | Attention | 1.268 | 0.818 | -0.450 | 0.710 | +0.108 |
| 2.9B | 256 | RKV | 2.104 | 1.776 | -0.328 | 1.832 | -0.055 |
| 2.9B | 256 | Rank in | 0.736 | 0.736 | -0.001 | 0.498 | +0.237 |
| 2.9B | 256 | Rank out | 0.342 | 0.330 | -0.012 | 0.373 | -0.042 |
| 2.9B | 256 | Head | 0.401 | 0.312 | -0.089 | 0.281 | +0.031 |
| 2.9B | 256 | WKV | 2.651 | 2.647 | -0.004 | 2.423 | +0.224 |

### Pipeline detail

Each cell gives the new time in ms and the signed change from the measured baseline in parentheses. Reduce includes separate projection reductions. Other includes norm, mixing, residual folds and bookkeeping. For 2.9B B8–64 the regular NT dispatches mix FFN key and attention output in the aggregate. The attention column combines them for both runs. A dash marks that shared measurement.

### 7.2B dense GPU time

| Batch | Key | Value | Attention | RKV | Rank in | Rank out | Head | WKV | Reduce | Other |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 7 | 2.829 (+0.003) | 2.995 (+0.001) | 0.856 (+0.007) | 2.123 (-0.057) | 0.420 (-0.071) | 0.354 (-0.001) | 0.322 (+0.000) | 0.269 (-0.009) | 0.148 (-0.002) | 0.435 (+0.004) |
| 8 | 2.817 (-0.063) | 2.779 (+0.015) | 0.819 (+0.000) | 2.130 (-0.065) | 0.386 (-0.013) | 0.361 (+0.005) | 0.320 (+0.000) | 0.260 (+0.001) | 0.005 (+0.000) | 0.468 (-0.002) |
| 12 | 2.836 (+0.002) | 2.787 (+0.010) | 0.824 (+0.002) | 2.136 (+0.002) | 0.447 (-0.021) | 0.427 (-0.001) | 0.322 (+0.001) | 0.296 (-0.002) | 0.005 (+0.000) | 0.472 (-0.004) |
| 16 | 2.837 (-0.005) | 2.804 (+0.012) | 0.830 (-0.003) | 2.127 (-0.004) | 0.632 (+0.001) | 0.330 (+0.001) | 0.322 (+0.000) | 0.359 (+0.002) | 0.005 (+0.000) | 0.470 (-0.005) |
| 32 | 2.877 (+0.000) | 2.975 (+0.004) | 0.829 (+0.006) | 2.157 (+0.005) | 0.660 (+0.006) | 0.353 (+0.004) | 0.327 (+0.000) | 0.588 (+0.003) | 0.005 (+0.000) | 0.475 (-0.002) |
| 64 | 3.027 (-0.005) | 3.557 (+0.009) | 0.877 (-0.001) | 2.332 (-0.004) | 0.664 (-0.009) | 0.367 (+0.003) | 0.335 (-0.001) | 0.888 (-0.006) | 0.005 (+0.000) | 0.481 (-0.008) |
| 128 | 3.119 (-0.252) | 3.803 (+0.073) | 1.139 (-0.144) | 2.441 (-0.261) | 0.855 (+0.028) | 0.439 (+0.000) | 0.379 (+0.001) | 1.598 (-0.024) | 0.005 (+0.000) | 0.536 (+0.002) |
| 160 | 3.950 (+0.013) | 4.349 (-4.766) | 1.816 (+0.014) | 2.983 (-0.010) | 0.877 (+0.027) | 0.475 (+0.051) | 0.419 (+0.001) | 2.137 (-0.012) | 0.005 (+0.005) | 0.541 (-0.014) |
| 192 | 4.331 (+0.006) | 4.299 (-2.182) | 1.874 (+0.008) | 3.179 (+0.002) | 0.885 (+0.022) | 0.476 (+0.046) | 0.480 (+0.010) | 2.824 (-0.019) | 0.005 (+0.005) | 0.626 (+0.049) |
| 224 | 5.020 (+0.018) | 4.987 (-5.269) | 1.924 (+0.006) | 3.500 (-0.061) | 1.091 (-0.002) | 0.490 (+0.004) | 0.619 (+0.004) | 3.578 (+0.015) | 0.005 (+0.005) | 0.686 (+0.002) |
| 256 | 4.133 (-1.126) | 4.419 (-0.610) | 1.722 (-0.005) | 3.559 (+0.029) | 1.123 (-0.004) | 0.492 (-0.069) | 0.496 (-0.132) | 4.372 (-0.021) | 0.005 (+0.000) | 0.684 (-0.001) |

### 7.2B no-fc GPU time

| Batch | Key | Value | Attention | RKV | Rank in | Rank out | Head | WKV | Reduce | Other |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 7 | 2.828 (-0.003) | 1.072 (+0.000) | 0.855 (-0.009) | 2.123 (+0.004) | 0.419 (-0.073) | 0.353 (-0.002) | 0.322 (+0.000) | 0.266 (-0.004) | 0.119 (-0.011) | 0.419 (-0.011) |
| 8 | 2.828 (-0.002) | 1.505 (-0.009) | 0.826 (-0.003) | 2.169 (+0.006) | 0.412 (+0.001) | 0.355 (+0.001) | 0.323 (-0.001) | 0.278 (-0.006) | 0.005 (+0.000) | 0.470 (-0.009) |
| 12 | 2.851 (+0.004) | 1.705 (+0.002) | 0.835 (-0.009) | 2.169 (+0.002) | 0.461 (-0.023) | 0.425 (+0.001) | 0.324 (-0.001) | 0.308 (-0.005) | 0.005 (+0.000) | 0.471 (-0.005) |
| 16 | 2.838 (-0.042) | 2.801 (+0.001) | 0.833 (-0.058) | 2.198 (+0.007) | 0.634 (+0.002) | 0.333 (+0.002) | 0.323 (-0.002) | 0.357 (-0.070) | 0.005 (+0.000) | 0.473 (+0.005) |
| 32 | 2.874 (-0.044) | 2.974 (-0.006) | 0.826 (-0.066) | 2.159 (-0.048) | 0.655 (+0.015) | 0.351 (-0.004) | 0.326 (-0.006) | 0.584 (-0.001) | 0.005 (+0.000) | 0.474 (+0.004) |

### 2.9B dense GPU time

| Batch | Key | Value | Attention | RKV | Rank in | Rank out | Head | WKV | Reduce | Other |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 7 | 1.215 (-0.006) | 1.836 (+0.003) | 0.422 (-0.003) | 1.002 (-0.014) | 0.309 (-0.046) | 0.294 (+0.003) | 0.206 (+0.000) | 0.229 (+0.001) | 0.154 (+0.005) | 0.405 (+0.003) |
| 8 | — | 1.274 (+0.004) | 1.747 (+0.003) | 1.079 (-0.133) | 0.291 (-0.001) | 0.301 (+0.001) | 0.212 (+0.000) | 0.229 (+0.001) | 0.223 (-0.003) | 0.400 (-0.010) |
| 12 | — | 1.278 (+0.010) | 1.756 (+0.000) | 1.105 (-0.103) | 0.357 (+0.000) | 0.295 (-0.004) | 0.213 (+0.000) | 0.232 (+0.000) | 0.221 (-0.015) | 0.403 (-0.009) |
| 16 | — | 1.355 (+0.073) | 1.770 (+0.002) | 1.114 (-0.073) | 0.572 (-0.001) | 0.224 (+0.001) | 0.213 (-0.001) | 0.289 (-0.003) | 0.239 (-0.001) | 0.404 (+0.002) |
| 32 | — | 1.338 (-0.010) | 1.774 (+0.002) | 1.172 (-0.132) | 0.575 (+0.001) | 0.224 (+0.003) | 0.218 (+0.000) | 0.433 (+0.008) | 0.305 (+0.015) | 0.452 (+0.009) |
| 64 | — | 1.478 (-0.003) | 2.069 (-0.015) | 1.176 (-0.225) | 0.613 (+0.001) | 0.297 (+0.001) | 0.226 (-0.001) | 0.625 (+0.002) | 0.166 (+0.000) | 0.533 (-0.002) |
| 128 | 1.467 (-0.253) | 1.895 (-0.010) | 0.545 (-0.314) | 1.406 (-0.438) | 0.773 (-0.013) | 0.296 (+0.000) | 0.256 (-0.001) | 1.069 (+0.006) | 0.005 (+0.000) | 0.617 (+0.077) |
| 160 | 1.612 (-0.849) | 2.869 (-0.012) | 1.109 (-0.001) | 1.561 (-0.338) | 0.711 (-0.012) | 0.334 (-0.023) | 0.369 (-0.005) | 1.329 (+0.005) | 0.005 (-0.311) | 0.494 (-0.002) |
| 192 | 1.660 (-0.867) | 2.886 (-0.007) | 1.207 (+0.007) | 1.593 (-0.408) | 0.719 (-0.012) | 0.291 (-0.001) | 0.380 (-0.006) | 1.675 (+0.007) | 0.005 (-0.311) | 0.547 (+0.022) |
| 224 | 1.975 (-0.624) | 2.903 (-0.004) | 1.238 (+0.001) | 1.759 (-0.310) | 0.738 (-0.005) | 0.366 (+0.009) | 0.391 (-0.003) | 2.146 (-0.003) | 0.005 (-0.312) | 0.548 (+0.004) |
| 256 | 2.012 (-0.558) | 2.012 (-0.662) | 0.818 (-0.450) | 1.776 (-0.328) | 0.736 (-0.001) | 0.330 (-0.012) | 0.312 (-0.089) | 2.647 (-0.004) | 0.005 (+0.000) | 0.670 (+0.038) |

### CUDA event timings

| Model | B | Key | Value | Attention | RKV | Rank in | Rank out | Head | WKV |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 7.2B dense | 7 | 2.844 | 2.855 | 0.811 | 2.123 | 0.312 | 0.309 | 0.331 | 0.246 |
| 7.2B dense | 8 | 2.812 | 2.810 | 0.784 | 2.130 | 0.313 | 0.306 | 0.331 | 0.249 |
| 7.2B dense | 12 | 2.846 | 2.879 | 0.800 | 2.124 | 0.315 | 0.308 | 0.332 | 0.313 |
| 7.2B dense | 16 | 2.854 | 2.825 | 0.788 | 2.133 | 0.316 | 0.308 | 0.332 | 0.372 |
| 7.2B dense | 32 | 3.096 | 2.989 | 0.806 | 2.218 | 0.314 | 0.326 | 0.341 | 0.572 |
| 7.2B dense | 64 | 2.889 | 3.030 | 1.178 | 2.741 | 0.383 | 0.417 | 0.349 | 0.902 |
| 7.2B dense | 128 | 3.094 | 3.200 | 0.955 | 2.886 | 0.790 | 0.473 | 0.347 | 1.662 |
| 7.2B dense | 160 | 3.073 | 3.133 | 1.292 | 3.473 | 0.708 | 0.427 | 0.353 | 2.317 |
| 7.2B dense | 192 | 3.198 | 3.940 | 1.104 | 3.235 | 0.781 | 0.492 | 0.354 | 2.851 |
| 7.2B dense | 224 | 3.352 | 3.430 | 1.187 | 3.085 | 0.764 | 0.507 | 0.372 | 4.039 |
| 7.2B dense | 256 | 3.222 | 3.695 | 1.250 | 3.310 | 0.772 | 0.595 | 0.433 | 4.915 |
| 7.2B no-fc | 7 | 2.809 | 1.092 | 0.779 | 2.100 | 0.313 | 0.297 | 0.330 | 0.246 |
| 7.2B no-fc | 8 | 2.812 | 1.117 | 0.778 | 2.105 | 0.313 | 0.297 | 0.331 | 0.248 |
| 7.2B no-fc | 12 | 2.850 | 1.431 | 0.822 | 2.110 | 0.316 | 0.344 | 0.332 | 0.318 |
| 7.2B no-fc | 16 | 2.850 | 2.840 | 0.787 | 2.130 | 0.316 | 0.308 | 0.332 | 0.374 |
| 7.2B no-fc | 32 | 3.098 | 3.030 | 0.811 | 2.219 | 0.315 | 0.329 | 0.341 | 0.571 |
| 2.9B dense | 7 | 1.230 | 1.222 | 0.392 | 0.983 | 0.246 | 0.194 | 0.212 | 0.203 |
| 2.9B dense | 8 | 1.238 | 1.237 | 0.393 | 0.989 | 0.243 | 0.194 | 0.213 | 0.223 |
| 2.9B dense | 12 | 1.216 | 1.290 | 0.396 | 1.011 | 0.243 | 0.218 | 0.213 | 0.248 |
| 2.9B dense | 16 | 1.218 | 1.271 | 0.397 | 1.025 | 0.244 | 0.214 | 0.215 | 0.299 |
| 2.9B dense | 32 | 1.230 | 1.312 | 0.429 | 1.058 | 0.245 | 0.234 | 0.221 | 0.418 |
| 2.9B dense | 64 | 1.297 | 1.340 | 0.463 | 1.090 | 0.308 | 0.260 | 0.229 | 0.643 |
| 2.9B dense | 128 | 1.291 | 1.405 | 0.581 | 1.136 | 0.563 | 0.312 | 0.225 | 1.050 |
| 2.9B dense | 160 | 1.330 | 1.823 | 0.568 | 1.590 | 0.490 | 0.308 | 0.241 | 1.278 |
| 2.9B dense | 192 | 1.387 | 1.433 | 0.590 | 1.693 | 0.497 | 0.314 | 0.240 | 1.627 |
| 2.9B dense | 224 | 1.417 | 1.462 | 0.661 | 1.716 | 0.484 | 0.350 | 0.249 | 1.967 |
| 2.9B dense | 256 | 1.449 | 1.506 | 0.710 | 1.832 | 0.498 | 0.373 | 0.281 | 2.423 |

## Remaining work

- **7.2B B256.** The FFN key and value still cost about 0.91 and 0.72 ms more than the corresponding CUDA events. Attention output adds about 0.47 ms. The fused WKV kernel saves about 0.54 ms. On B224, key and value each still take about 5 ms. Reducing the work in the final partially occupied tiles is a higher priority than further head tuning.
- **2.9B B256.** Key and value account for about 1.07 ms of remaining GPU time versus CUDA. Rank input costs about 0.24 ms more. Small and mid-sized batches still trail CUDA even where narrower RKV and attention tiles help.
- **Small batches.** The two row groups at B7 do not translate to twice the measured NK time. At 7.2B B7, the FFN key is close to CUDA. The dense value multiply, reductions and low-rank input merit more attention. At B8 and B12 with no-fc, sparse value gathering remains expensive. A 16-column gather did not help.

## What changed

- The aligned cooperative-matrix shaders select the load mode at compile time. Whole weight tiles use undefined clamping. Partial row groups retain zero padding on the activation. A shifted last column tile stays in bounds, with the preceding store clipped to avoid overlap. The host checks shape and alignment before using masked strides. The original clamped pipelines remain available.
- At 7.2B B256 the 128×192×64 key uses 172 workgroups. The aligned 128×96×64 value also fits 172 groups with two K partitions. The FP32 head uses 128×192×64. For narrower aligned projections, the planner uses 64×128×128 or transposed 96×128 and 128×128 products, including three-way RKV. It preserves the logical K boundaries when changing physical tiles.
- The forward pass can overlap RKV with rank input at additional widths and can fold the actual supported partial count into the next residual operation. It retains standalone reductions for unsupported counts. The small rank-input kernel now handles aligned widths and partial groups of four rows.
- Eligible Tier 1 FFN value decode at 16384 → 4096 and B129–255 defaults to two K partitions. Set `RWKV_VULKAN_FFN_SPLIT_K=1` before startup to reproduce the earlier summation order. The generic projection and insufficient-workspace fallbacks remain available.
- The runtime requests synchronization2 on Vulkan 1.3 or newer when supported. The Vulkan 1.2 cap retains the earlier barrier API. Where the extension and feature are available, pipeline robustness is disabled for storage and uniform buffers. No isolated throughput gain is attributed to the runtime switches. The test device exposed 1.4.357. A native 1.3-only implementation was unavailable.

## Experiments

- On the 7.2B B256 key, a separate screen measured 5.242 ms originally, 5.034 with 128×256×64, 9.850 with 256×128×64 and 4.196 with aligned 128×192×64. At that last shape, 2×, 4× and 8× unrolling took 4.664, 4.269 and 4.175 ms. The wider tile with fewer groups did not win, and manual unrolling offered no reliable advantage. For the 2.9B B256 key, transposed 128×128×64 took 2.026 ms versus 2.537 originally and 3.067 for 128×128×128. These screens informed the choices. The tables use separate end-to-end runs.
- Two mixed candidate sweeps encountered device loss. A later stress test with the 32×128 transposed value variant also produced NVIDIA Xid 13 MMU faults in three separate processes. Two failures occurred after 14 batches cycling through B8, B16 and B32 on the 7.2B no-fc workload. The original executable completed 60 batches. With that variant removed, two fresh runs completed 60 batches each on the same sequence. The specific driver or memory-access cause remains unconfirmed. The variant was removed for both model widths. No CM2 shader with a 16-row tile was used.
- Staging the rank-out residual through shared memory removed global reads from the cooperative callback but was slower than the existing KHR path. At 2.9B B256 the best staged candidate took 0.538 ms versus 0.336 ms. The larger K tile for general rank input also lost on the smaller checkpoint. Both experiments were dropped. The transposed rank-out variant for B5–12 also lost on the 7.2B no-fc grid, so standard weights retain their existing rank-out dispatch.
- At B7 the eight-row NK GEMV barely changed key time on 7.2B (2.831 to 2.792 ms). The KN variants took 9.090 and 18.762 ms versus 2.985. Routing NK and RKV through 32-row CM2 reduced 7.2B dense throughput to 635 tok/s. The narrower sparse gather also lost. B1–4 retain their previous kernels.
- Coherent mapped replay inputs gave inconsistent results across the two models. On 7.2B they moved B8 from 833.37 to 833.92 tok/s and B256 from 12,571.9 to 12,566.4. The original graph upload, fences and asynchronous slot handling remain in place.

## Accuracy

A temporary harness based on the replay test captured raw FP32 logits on Vulkan and CUDA. For each of B1, 4, 5, 6, 7, 8, 12, 13, 16, 32, 48, 64, 96, 128, 160, 192, 224 and 256 it used 32 prompt tokens and three changing decode inputs. It also captured the last logits of B1, 4 and 8 at 256 tokens and B1 at 1024 tokens. MT19937 seed 1380668983 advanced across cases. Each dense checkpoint contributed 3,830 rows of 65,536 logits. RMS and maximum absolute error use every element. Cosine and top-1 use complete rows.

| Model | Vulkan | Top-1 vs CUDA | Mean cosine | Min cosine | RMS | Max absolute |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 7.2B | Before | 3815/3830 | 0.999999506 | 0.999052713 | 0.0071838 | 0.642921 |
| 7.2B | After | 3812/3830 | 0.999999507 | 0.999052713 | 0.0071356 | 0.642921 |
| 2.9B | Before | 3814/3830 | 0.999998982 | 0.999908269 | 0.0063818 | 0.800550 |
| 2.9B | After | 3814/3830 | 0.999998982 | 0.999908269 | 0.0063818 | 0.800550 |

All logits were finite. Relative L2 error against CUDA was 0.00123824 for 7.2B and 0.00186694 for 2.9B. The 2.9B output matched the previous Vulkan run byte for byte. On 7.2B all three greedy changes and all logit differences were confined to B160, B192 and B224 in this sample. The overall RMS error improved slightly and three fewer greedy selections agreed with CUDA. This is a real tradeoff for users who depend on exact token selection. The original one-partition setting passed the projection test as well. A temporary 7.2B capture helper stalled after closing a complete output file. The capture was repeated in a fresh process.

## Regression checks

The final clean Release build completed. The system linker warned that libtrantor's dependency on libcrypto.so.3 might conflict with libcrypto.so.4. All 227 compiled SPIR-V modules passed `spirv-val` with their declared target environments (162 Vulkan 1.2, 64 Vulkan 1.3 and one Vulkan 1.4). All checks used the NVIDIA ICD on device 0. The GPU was checked for idle before timing.

| Configuration | FP16 projection | TimeMix | ChannelMix | WKV | CTest passed / skipped / failed |
| --- | --- | --- | --- | --- | --- |
| Tier 1, CM2 | Pass | Pass | Pass | Pass | 21 / 3 / 0 |
| Tier 2, `RWKV_VULKAN_DISABLE_COOP2=1` | Pass | Pass | Pass | Pass | 21 / 3 / 0 |
| Tier 3, `RWKV_VULKAN_DISABLE_COOP=1` | Pass | Pass | Pass | Pass | 21 / 3 / 0 |
| Vulkan 1.2 cap, `RWKV_VULKAN_DISABLE_VK14=1` | Pass | Pass | Pass | Pass | 21 / 3 / 0 |

The skipped tests were `rwkv_miss_model_test`, `rwkv_mtp_test` and `rwkv_mtp_k6_test`. The capped run reported CM2, vk14 and sync2 disabled. The expanded projection test covers both widths, partial rows, shifted column stores, workspace guards and 92 exact wide rank-input comparisons. TimeMix, ChannelMix and WKV reported 92, 230 and 140 bitwise matches respectively.

The 7.2B model-backed variable-length and indexed test agreed on all 17 reported argmax comparisons. Its lowest cosine was 0.99999961 and maximum absolute difference was 0.11417675. Standard prefill replay matched logits and recurrent state for 21 steps, 36 decode outputs and three final states across sync modes.

| 7.2B sweep | SHA-256 |
| --- | --- |
| `--wide-sweep` | `2020f2aa145fac992d8ac3a3114063ce0c415fb78718976a8fe806c5ec3f1802` |
| `--ffn-sweep` | `25d0bf108e22779afafe709885c0b45c77e258e70d649a9318d7ea8f8b906a27` |
| `--indexed-sweep` | `aba3d02fae002511ea700fa89fb9ed7a12ddbe0ad6dcc5695d518e697110949a` |

The wide sweep reproduced the [Wave 62 two-partition digest](WAVE62.md#accuracy-and-compatibility). The FFN and indexed digests also matched controls that used the original executable with `RWKV_VULKAN_FFN_SPLIT_K=2` to separate the planned summation change from dispatch or replay errors.

## Reproduction

Run the grids serially. Set `bench` to each Release binary and keep the weight-cache options unset. The extra Vulkan test executables are explicit build targets.

```bash
export VK_DRIVER_FILES=/usr/share/vulkan/icd.d/nvidia_icd.json
export VK_ICD_FILENAMES="$VK_DRIVER_FILES" RWKV_VULKAN_DEVICE=0 RWKV_VULKAN_ALLOW_INTEGRATED=0
export CUDA_VISIBLE_DEVICES=0
big=/mnt/nvme0n1/rwkv7-g1n-7.2b-20261212-ctx65536.pth
small=/home/alic-li/RWKV-Duplex/models/rwkv7-g1m-2.9b-dsh-zh-v3-merged.pth
bench=./build-vulkan/rwkv_model_bench
nvidia-smi
"$bench" "$big" --cmix-sparse off --batches 1,4,7,8,12,13,16,32,48,64,96,128,160,192,224,256
"$bench" "$big" --cmix-sparse no-fc --batches 1,4,7,8,12,13,16,32,64,128
"$bench" "$small" --cmix-sparse off --batches 1,4,8,16,32,64,128,256
cmake --build build-vulkan --target rwkv_vulkan_fp16_projection_test rwkv_vulkan_tmix_decode_test rwkv_vulkan_cmix_decode_test rwkv_vulkan_wkv_decode_test rwkv_vulkan_prefill_replay_test
ctest --test-dir build-vulkan --output-on-failure
RWKV_TEST_MODEL_PATH="$big" ctest --test-dir build-vulkan -R '^rwkv_varlen_parity_test$' -V
probe=./build-vulkan/rwkv_vulkan_prefill_replay_test
"$probe" "$big"
"$probe" "$big" --wide-sweep
"$probe" "$big" --ffn-sweep
"$probe" "$big" --indexed-sweep
```

# Wave C · Vulkan W8A16 decode

## Results

The largest measured drops disappeared, but Vulkan still trails CUDA in 40 of 56 comparisons. On 7.2B, dense B8 and B12 improved 33.0% and 73.6%, B96 and B128 improved 39.7% and 30.6%, and B256 improved 19.6%. With `no-fc`, B96 and B128 gained 72.4% and 53.7%. Forced Tier 2 gained 71.6% at dense B12 and 59.0% at `no-fc` B128.

On 2.9B, B192 improved 60.9% dense and 62.1% with `no-fc`. Some small batches regressed, most visibly dense B7 (−5.4%). The largest remaining CUDA gaps are 7.2B `no-fc` B64 (86.5% of CUDA) and dense B128 (88.0%). In a diagnostic 7.2B `no-fc` B64 run during tuning, sparse FFN down-projection and reduction consumed 14.7% of GPU time. At B128, W8 projections consumed 66.8% and recurrent WKV 14.1%.

## Method

All measurements used device 0, an idle-checked discrete RTX PRO 6000 Blackwell Workstation Edition with driver 620.73.04. Both Vulkan ICD variables selected `/usr/share/vulkan/icd.d/nvidia_icd.json`, with `RWKV_VULKAN_DEVICE=0` and `RWKV_VULKAN_ALLOW_INTEGRATED=0`. GPU jobs ran serially.

The tables use fresh runs of `rwkv_model_bench MODEL --cmix-sparse MODE --batches 1,4,5,6,7,8,12,16,32,64,96,128,192,256`. Each entry uses the median of 10 decode timings after three warmups, a 32-token prompt and seed 1380668983. Before is the saved Vulkan Release binary at `3587699`. After is the clean Release build. CUDA is the requested existing `build/rwkv_model_bench` (CMake cache lists Debug). CUDA tuned the 7.2B checkpoint and used the existing 2.9B tuning cache. Small differences can reflect run-to-run variation.

- 7.2B, C=4096, F=16384, `rwkv7-g1n-7.2b-20261212-ctx65536.w8a16.rwkvq`
- 2.9B, C=2560, F=10240, `rwkv7-g1n-2.9b-native-audio-v2.1.1-w8a16.rwkvq`

### 7.2B decode in tokens/s

| B | Off before | Off after | CUDA off | vs CUDA | No-fc before | No-fc after | CUDA no-fc | vs CUDA |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 202.531 | 203.133 | 195.64 | 103.8% | 242.66 | 243.71 | 249.543 | 97.7% |
| 4 | 713.894 | 720.543 | 745.397 | 96.7% | 837.784 | 843.778 | 897.07 | 94.1% |
| 5 | 800.466 | 883.947 | 928.798 | 95.2% | 937.871 | 1015.81 | 1094.13 | 92.8% |
| 6 | 871.407 | 1057.04 | 1109.3 | 95.3% | 1059.98 | 1196.37 | 1289.6 | 92.8% |
| 7 | 912.887 | 1240.21 | 1288.99 | 96.2% | 1142.04 | 1372.98 | 1474.14 | 93.1% |
| 8 | 1052.63 | 1399.64 | 1465.79 | 95.5% | 1266.19 | 1561.94 | 1696.17 | 92.1% |
| 12 | 1169.81 | 2030.91 | 2150.4 | 94.4% | 1402.42 | 2184.84 | 2439.19 | 89.6% |
| 16 | 2626.98 | 2694.38 | 2820.85 | 95.5% | 2854.37 | 2853.42 | 3141.43 | 90.8% |
| 32 | 4745.37 | 5024.61 | 5126.68 | 98.0% | 4801.86 | 4877.58 | 5335.09 | 91.4% |
| 64 | 7525.18 | 7837.57 | 8695.9 | 90.1% | 7304.84 | 7532.51 | 8707.13 | 86.5% |
| 96 | 5957.15 | 8321.45 | 8995.85 | 92.5% | 4971.29 | 8569.42 | 8964.63 | 95.6% |
| 128 | 7284.99 | 9513.09 | 10809 | 88.0% | 6395.15 | 9831.1 | 10757.7 | 91.4% |
| 192 | 10278.7 | 10356.5 | 11118.8 | 93.1% | 10491.7 | 10564.9 | 11104.1 | 95.1% |
| 256 | 9179.65 | 10975.9 | 11722 | 93.6% | 9203.64 | 11108.4 | 11707.2 | 94.9% |

At or above CUDA in 1 of 28 cases. Median throughput relative to CUDA was 93.8%.

### 2.9B decode in tokens/s

| B | Off before | Off after | CUDA off | vs CUDA | No-fc before | No-fc after | CUDA no-fc | vs CUDA |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 427.549 | 430.711 | 404.45 | 106.5% | 491.302 | 488.686 | 502.131 | 97.3% |
| 4 | 1538.64 | 1522.75 | 1406.52 | 108.3% | 1688.27 | 1704.34 | 1588.01 | 107.3% |
| 5 | 1842.85 | 1835.6 | 1737.07 | 105.7% | 1976.79 | 1984.54 | 1945.96 | 102.0% |
| 6 | 2167.16 | 2144.22 | 2075.2 | 103.3% | 2310.18 | 2338.79 | 2298.88 | 101.7% |
| 7 | 2437.96 | 2305.21 | 2403.06 | 95.9% | 2575.5 | 2516.96 | 2645.65 | 95.1% |
| 8 | 2807.92 | 2740.71 | 2734.4 | 100.2% | 3020.77 | 2995.6 | 2728.71 | 109.8% |
| 12 | 3621.78 | 3935.62 | 3998.96 | 98.4% | 3756.23 | 4248.98 | 3955.63 | 107.4% |
| 16 | 5148.18 | 5194.16 | 5195.83 | 100.0% | 5211.74 | 5382.47 | 5328.19 | 101.0% |
| 32 | 9134.29 | 9166.84 | 8800.27 | 104.2% | 8588.25 | 8835.62 | 9165.49 | 96.4% |
| 64 | 13100.7 | 14450.8 | 13844.3 | 104.4% | 13010.2 | 14242 | 14093.2 | 101.1% |
| 96 | 16945 | 16928.6 | 18095.9 | 93.5% | 15376.3 | 17166.3 | 18083.4 | 94.9% |
| 128 | 19590.6 | 20056.6 | 21466.3 | 93.4% | 18445.5 | 20195.2 | 21462.9 | 94.1% |
| 192 | 13655.1 | 21964.7 | 22213.6 | 98.9% | 13725.8 | 22248.4 | 22224.5 | 100.1% |
| 256 | 22592.8 | 23050.5 | 24330.7 | 94.7% | 23124.8 | 23274.9 | 24324.9 | 95.7% |

At or above CUDA in 15 of 28 cases. Median throughput relative to CUDA was 100.2%.

### 7.2B forced Tier 2 in tokens/s

| B | Off before | Off after | No-fc before | No-fc after |
|---:|---:|---:|---:|---:|
| 1 | 198.568 | 199.199 | 237.934 | 239.063 |
| 4 | 695.557 | 701.217 | 816.829 | 821.414 |
| 5 | 769.266 | 848.052 | 893.994 | 981.25 |
| 6 | 837.195 | 1023.22 | 1011.16 | 1149.23 |
| 7 | 871.615 | 1179.9 | 1076.15 | 1306.12 |
| 8 | 991.259 | 1350.69 | 1124.05 | 1485.8 |
| 12 | 1151.05 | 1974.79 | 1319.54 | 2110.14 |
| 16 | 2425.81 | 2468.64 | 2599.12 | 2579.59 |
| 32 | 4063.01 | 4222.78 | 4067.76 | 4071.58 |
| 64 | 6874.04 | 7466.56 | 6792.84 | 7303.61 |
| 96 | 5601.81 | 7996.46 | 4745.8 | 8276.69 |
| 128 | 6977.08 | 9502.02 | 6150.24 | 9776.49 |
| 192 | 10077.5 | 10087.4 | 10286.4 | 10347.3 |
| 256 | 8810.59 | 10606.1 | 8857.69 | 10684.3 |

## Tile boundaries and stress coverage

An additional sweep checked all integer batches B1–256 on both models in both modes, using a one-token prompt and checking every logit after three decode steps. At 7.2B B33–47, automatic Split-K counted two row tiles where the narrow shader used one. The final planner correction affects only these row counts. The sweep was repeated at B32–49 for all four combinations. The earlier throughput and raw-logit grids above exclude B33–47.

A separate standard 10-repeat benchmark confirmed that tile boundaries still cost throughput, particularly at B65, B129 and B193. The table keeps the original B222 outliers. In two reordered no-fc checks, B222 reached 10,230.2 and 10,151.1 tokens/s on 7.2B and 21,917.1 and 20,832.7 on 2.9B. Those runs were consistent with B221 and B223. The cause of the intermittent stalls is unresolved.


| B | 7.2B off | 7.2B no-fc | 2.9B off | 2.9B no-fc |
|---:|---:|---:|---:|---:|
| 32 | 5032.56 | 4914.92 | 9164 | 9062.55 |
| 33 | 4852.59 | 4903.97 | 8498.17 | 8417.82 |
| 40 | 5706.63 | 5697.77 | 9970.66 | 9777.71 |
| 47 | 6401.47 | 6389.18 | 11271.6 | 11106.7 |
| 48 | 6733.92 | 6586.99 | 11672.1 | 11336.8 |
| 49 | 6106.21 | 6093.48 | 11966.1 | 11541.8 |
| 64 | 7815.49 | 7529.43 | 14397.2 | 13999 |
| 65 | 6486.22 | 6495.35 | 12485.4 | 12297.9 |
| 96 | 8337.75 | 8459.76 | 16760 | 16566.5 |
| 97 | 8208.16 | 8337.37 | 16446.3 | 16421.3 |
| 98 | 8073.58 | 8179.14 | 16557 | 16679.7 |
| 128 | 9511.5 | 9744.88 | 19785.1 | 20039.3 |
| 129 | 7966.96 | 8123.19 | 16670.9 | 16789.6 |
| 162 | 9223.94 | 9392.1 | 19626.4 | 19156.7 |
| 177 | 9779.12 | 10006.2 | 20753.3 | 20422.9 |
| 178 | 9795.53 | 10010.9 | 20883.9 | 19882.8 |
| 192 | 10321.5 | 10528.1 | 21745.3 | 21245.4 |
| 193 | 9239.77 | 9261.62 | 19157.9 | 18677.9 |
| 221 | 9988.15 | 9940.04 | 20949.1 | 20343 |
| 222 | 10024.8 | 9020.66 | 20915.6 | 9489.89 |

## Dispatch decisions

- The old paired GEMV read five 512-element chunks unconditionally. The new specialization guards the last stripe for any K divisible by 512. It uses signed unpack on partial stripes and keeps packed half conversion for full two-column stripes. Using signed unpack everywhere reduced 2.9B B8 to 2,612.97 tokens/s. The portable KN fallback stages 128 K values per pair of barriers and loads four columns when aligned. Odd strides retain scalar loads.
- NVIDIA NK switches to KHR at M=5 when both dimensions are at least 3072 and at M=9 otherwise. This avoids repeated four-row passes on wide matrices. The table below compares dense crossover trials in tokens/s. The 7.2B GEMV trial used a four-chunk prototype. The 2.9B control used the original five-chunk kernel.

| Trial | B4 | B5 | B6 | B8 |
|---|---:|---:|---:|---:|
| 7.2B GEMV | 707.829 | 796.14 | 941.321 | 1240.81 |
| 7.2B KHR | 688.603 | 860.691 | 1025.75 | 1387.15 |
| 2.9B GEMV | 1538.64 | 1842.85 | 2167.16 | 2807.92 |
| 2.9B KHR | 1421.12 | 1719.7 | 2049.77 | 2690.01 |

- The previous narrow NK kernel covered at most two row bands. The new KHR shader shares 32×64, 64×128, 96×64 and 128×128 tiles between aligned NK and KN projections with bounded prefetch. Split-K accounts for the physical grid, grouped R/K/V and the FP32 workspace. Grouped projections run through B256. Scales are applied in FP32 after each K accumulation. Split partials stay FP32 through reduction, with ReLU² after reduction.
- With `no-fc`, dense FFN value projections now use the same fast kernel on the single KN allocation. Previously they missed the NK fast path even above the sparse threshold. Sparse row limits are unchanged. NVIDIA uses wider sparse loads from B32 when alignment permits, and batches eight partial loads while preserving addition order.
- W8A16 CM2 remains opt-in via `RWKV_VULKAN_W8_CM2=1`. Both CM2 shaders now fetch scales directly with bounds checks. Grouped CM2 also supports Split-K. Aligned, unclamped experiments tested conversion, scalar decode and vector decode on NK and KN with BK=64 and tiles from 32×64 to 128×192. The 96- and 192-column experiments used divisible widths 4032 and 16320. No CM2 tile used 16 rows. Only clamped conversion ships.
- On rotating weights at B128, the NK 4096→16384 projection took 86.23 µs with KHR 64×128 versus 294.66 µs with CM2 128×128 conversion, 608.61 µs with scalar decode and 274.71 µs with vector decode. For KN 16384→4096 with four partitions, KHR took 83.73 µs versus 258.35 µs with CM2 conversion. These are shader trials including submission, excluding separate reduction.

## Raw FP32 logits against CUDA

The benchmark capture used identical random 32-token prompts and three teacher-forced decode steps with seed 1380668983 reset at each batch. Batches were 1, 4, 5, 6, 7, 8, 12, 13, 16, 32, 48, 64, 96, 128, 160, 192, 224 and 256. Each row below covers 3,816 predictions over 65,536 logits each. Cosines are per prediction. RMS and maximum use all entries.

| Model | Mode | Vulkan | Mean cosine | Min cosine | RMS | Max abs | Top-1 |
|---|---|---|---:|---:|---:|---:|---:|
| 7.2B | off | before | 0.999999757 | 0.999991402 | 0.0064906 | 0.296875 | 3806/3816 |
| 7.2B | off | after | 0.999999752 | 0.999994024 | 0.0065266 | 0.25 | 3807/3816 |
| 7.2B | no-fc | before | 0.999999748 | 0.999991402 | 0.0066492 | 0.296875 | 3806/3816 |
| 7.2B | no-fc | after | 0.999999744 | 0.999994024 | 0.0066598 | 0.25 | 3808/3816 |
| 2.9B | off | before | 0.999999812 | 0.999989669 | 0.0072228 | 0.09375 | 3808/3816 |
| 2.9B | off | after | 0.999999817 | 0.999996381 | 0.0071640 | 0.09375 | 3812/3816 |
| 2.9B | no-fc | before | 0.999999807 | 0.999989669 | 0.0072684 | 0.09375 | 3806/3816 |
| 2.9B | no-fc | after | 0.999999812 | 0.999996381 | 0.0072107 | 0.09375 | 3810/3816 |

<details>
<summary>Per-batch comparison with CUDA</summary>

Each cell gives mean cosine / RMS / maximum absolute error / top-1 matches.

| B | 7.2B off | 7.2B no-fc | 2.9B off | 2.9B no-fc |
|---|---|---|---|---|
| 1 | 0.999999843 / 0.002986 / 0.039062 / 3/3 | 0.999999456 / 0.005304 / 0.050781 / 3/3 | 0.999999822 / 0.010856 / 0.0625 / 3/3 | 0.999999805 / 0.005629 / 0.03125 / 3/3 |
| 4 | 0.99999981 / 0.005981 / 0.140625 / 12/12 | 0.999999606 / 0.010103 / 0.171875 / 12/12 | 0.999999855 / 0.006556 / 0.0625 / 12/12 | 0.99999978 / 0.007686 / 0.0625 / 12/12 |
| 5 | 0.999999796 / 0.006598 / 0.09375 / 15/15 | 0.999999618 / 0.009111 / 0.171875 / 15/15 | 0.999999863 / 0.005464 / 0.0625 / 15/15 | 0.999999744 / 0.009877 / 0.09375 / 15/15 |
| 6 | 0.99999977 / 0.006287 / 0.085938 / 18/18 | 0.999999506 / 0.009327 / 0.125 / 18/18 | 0.999999787 / 0.006526 / 0.03125 / 18/18 | 0.999999691 / 0.007113 / 0.046875 / 18/18 |
| 7 | 0.999999817 / 0.006421 / 0.070312 / 21/21 | 0.9999995 / 0.008674 / 0.15625 / 21/21 | 0.99999985 / 0.007385 / 0.039062 / 21/21 | 0.999999754 / 0.007052 / 0.046875 / 21/21 |
| 8 | 0.999999741 / 0.006152 / 0.15625 / 24/24 | 0.999999604 / 0.008163 / 0.09375 / 24/24 | 0.999999812 / 0.008665 / 0.0625 / 24/24 | 0.999999739 / 0.008246 / 0.0625 / 24/24 |
| 12 | 0.99999967 / 0.008175 / 0.171875 / 36/36 | 0.99999958 / 0.009438 / 0.140625 / 36/36 | 0.999999827 / 0.006328 / 0.03125 / 36/36 | 0.999999785 / 0.007971 / 0.0625 / 36/36 |
| 13 | 0.999999774 / 0.007708 / 0.125 / 39/39 | 0.99999974 / 0.007433 / 0.117188 / 39/39 | 0.999999806 / 0.00776 / 0.0625 / 39/39 | 0.999999787 / 0.009308 / 0.0625 / 38/39 |
| 16 | 0.999999727 / 0.006964 / 0.109375 / 48/48 | 0.999999691 / 0.008121 / 0.158203 / 48/48 | 0.999999802 / 0.006412 / 0.039062 / 48/48 | 0.999999783 / 0.007849 / 0.0625 / 48/48 |
| 32 | 0.99999974 / 0.007438 / 0.125 / 96/96 | 0.999999708 / 0.006719 / 0.140625 / 96/96 | 0.99999982 / 0.007682 / 0.09375 / 95/96 | 0.999999833 / 0.006513 / 0.0625 / 96/96 |
| 48 | 0.999999727 / 0.006601 / 0.140625 / 144/144 | 0.999999723 / 0.006837 / 0.171875 / 144/144 | 0.999999841 / 0.006912 / 0.0625 / 144/144 | 0.999999834 / 0.006721 / 0.0625 / 144/144 |
| 64 | 0.999999762 / 0.006333 / 0.15625 / 191/192 | 0.999999753 / 0.007124 / 0.171875 / 192/192 | 0.999999829 / 0.006893 / 0.0625 / 192/192 | 0.999999827 / 0.007601 / 0.09375 / 191/192 |
| 96 | 0.999999754 / 0.006291 / 0.15625 / 286/288 | 0.999999754 / 0.006291 / 0.15625 / 286/288 | 0.999999823 / 0.006994 / 0.0625 / 288/288 | 0.999999821 / 0.006451 / 0.0625 / 288/288 |
| 128 | 0.999999745 / 0.006473 / 0.25 / 384/384 | 0.999999745 / 0.006473 / 0.25 / 384/384 | 0.999999825 / 0.007173 / 0.0625 / 384/384 | 0.999999812 / 0.007349 / 0.0625 / 383/384 |
| 160 | 0.999999745 / 0.006275 / 0.1875 / 478/480 | 0.999999745 / 0.006275 / 0.1875 / 478/480 | 0.999999824 / 0.007021 / 0.0625 / 479/480 | 0.999999824 / 0.007021 / 0.0625 / 479/480 |
| 192 | 0.999999768 / 0.006827 / 0.15625 / 575/576 | 0.999999768 / 0.006827 / 0.15625 / 575/576 | 0.999999823 / 0.007153 / 0.09375 / 575/576 | 0.999999823 / 0.007153 / 0.09375 / 575/576 |
| 224 | 0.999999735 / 0.006474 / 0.179688 / 670/672 | 0.999999735 / 0.006474 / 0.179688 / 670/672 | 0.999999801 / 0.007532 / 0.09375 / 672/672 | 0.999999801 / 0.007532 / 0.09375 / 672/672 |
| 256 | 0.999999769 / 0.006375 / 0.1875 / 767/768 | 0.999999769 / 0.006375 / 0.1875 / 767/768 | 0.999999806 / 0.00706 / 0.070312 / 767/768 | 0.999999806 / 0.00706 / 0.070312 / 767/768 |

</details>

All logits were finite. Top-1 matched CUDA on 15,237/15,264 predictions (99.82%), up from 15,226. RMS rose slightly on 7.2B and fell slightly on 2.9B. Different accumulation partitions can change greedy choices.

## Verification

The clean Release build succeeded with the existing libtrantor warning about libcrypto.so.3 and libcrypto.so.4. `spirv-val` passed all 232 generated modules using their declared targets (167 Vulkan 1.2, 64 Vulkan 1.3 and one Vulkan 1.4). All fallback configurations used the same physical NVIDIA card.

| Configuration | W8A16 projection | FP16 projection | CMix decode | CTest passed / skipped / failed | MiSS direct |
|---|---|---|---|---|---|
| Tier 1 default | Pass | Pass | Pass | 23 / 1 / 0 | Pass |
| Tier 2 `RWKV_VULKAN_DISABLE_COOP2=1` | Pass | Pass | Pass | 23 / 1 / 0 | Pass |
| Tier 3 `RWKV_VULKAN_DISABLE_COOP=1` | Pass | Pass | Pass | 23 / 1 / 0 | Pass |
| 1.2 cap `RWKV_VULKAN_DISABLE_VK14=1` | Pass | Pass | Pass | 23 / 1 / 0 | Pass |

The standard CTest run passed 21 and skipped three per configuration. The table shows reruns with `RWKV_TEST_MODEL_PATH` pointing at 7.2B W8A16 and `RWKV_TEST_MTP_PATH` at `7.2B_mtp.safetensors`. The remaining test, `rwkv_miss_model_test`, needs positional arguments missing from CTest. It ran directly with a local tiny model, adapter and scratch output. The cap reported vk14, sync2 and CM2 disabled.

- Each W8A16 run, including a fifth with `RWKV_VULKAN_W8_CM2=1`, passed 9,738 exact projections, 252 bitwise aligned comparisons and 17 residual checks. Additional guards cover KN widths 64, 65 and 128, and both layouts at M=193, K=3072, N=3200 with 1, 4, 5 and 8 partitions. CMix passed 230 bitwise comparisons and 16 sparse guard checks per configuration.
- Both W8A16 checkpoints passed `rwkv_vulkan_prefill_replay_test` with 21 bitwise logits/state matches, 36 matching decode outputs and three matching final states apiece. Both also completed `--mid-sweep` and `--wide-sweep`. The latter passed with W8 CM2 explicitly enabled as well.
- After the B33–47 change, both models repeated the mid-batch sweep and the affected KHR configurations passed the guarded W8A16 suite again. All four configurations passed the standard CTest rerun with the same three fixture skips.

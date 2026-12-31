# Wave D · SB6 W4 and W6 decode

Default and forced Tier 2 exceeded CUDA at every measured batch on both 7.2B models. W4 B4 was the closest default result at 803.574 versus 796.123 tokens/s. Small differences can reflect timing variability. Tier 3 improved at every batch but trails CUDA from B8 onward.

## Measurement

The baseline is the saved pre-Wave-D Release binary at `3587699` with uncommitted Wave C. After is a clean Vulkan Release build. CUDA is the existing `build/rwkv_model_bench` (Debug cache). Each table uses fresh runs, including B256. The 7.2B checkpoints were `/mnt/nvme0n1/rwkv7-g1n-7.2b-20261212.sb6_w{4,6}.rwkvq`.

`rwkv_model_bench MODEL --cmix-sparse off --batches 1,4,8,16,32,64,128,256` used a 32-token prompt, seed 1380668983, three warmups and the median of ten decode times. GPU jobs ran serially after idle checks on device 0, RTX PRO 6000 Blackwell Workstation Edition, driver 620.73.04. Both ICD variables selected `/usr/share/vulkan/icd.d/nvidia_icd.json` with `RWKV_VULKAN_DEVICE=0` and `RWKV_VULKAN_ALLOW_INTEGRATED=0`. All fallbacks were forced on that card.

### W4 decode in tokens/s

| B | Default before | Default after | Speedup | CUDA | After / CUDA | T2 before | T2 after | T3 before | T3 after |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 212.319 | 269.826 | 1.27× | 264.286 | 102.1% | 210.953 | 264.821 | 210.703 | 269.211 |
| 4 | 436.588 | 803.574 | 1.84× | 796.123 | 100.9% | 434.737 | 805.527 | 432.173 | 805.63 |
| 8 | 406.71 | 1235.25 | 3.04× | 1042.93 | 118.4% | 419.056 | 1208.98 | 414.03 | 600.612 |
| 16 | 787.96 | 2297.24 | 2.92× | 2013.75 | 114.1% | 790.486 | 2205.24 | 490.19 | 1132.64 |
| 32 | 1516.13 | 4256.64 | 2.81× | 3026.66 | 140.6% | 1461.64 | 3617.1 | 676.392 | 1759.12 |
| 64 | 2818.01 | 7721.55 | 2.74× | 4993.32 | 154.6% | 2758.21 | 7317.76 | 696.146 | 1941.71 |
| 128 | 3452.98 | 9401.5 | 2.72× | 6849.7 | 137.3% | 3422.16 | 8945.39 | 725.126 | 2412.57 |
| 256 | 3822.77 | 9981.48 | 2.61× | 7203.02 | 138.6% | 3711.57 | 9692.57 | 741.454 | 2487.97 |

### W6 decode in tokens/s

| B | Default before | Default after | Speedup | CUDA | After / CUDA | T2 before | T2 after | T3 before | T3 after |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 173.226 | 206.279 | 1.19× | 201.373 | 102.4% | 172.233 | 204.793 | 171.951 | 206.461 |
| 4 | 389.872 | 672.155 | 1.72× | 634.388 | 106.0% | 387.59 | 671.726 | 383.546 | 669.459 |
| 8 | 378.608 | 1128.06 | 2.98× | 707.083 | 159.5% | 381.487 | 1115.58 | 375.16 | 551.323 |
| 16 | 717.588 | 2175.04 | 3.03× | 1372.55 | 158.5% | 716.722 | 2059.78 | 441.851 | 1016.38 |
| 32 | 1372.03 | 3440.03 | 2.51× | 2146.11 | 160.3% | 1341 | 3107.2 | 636.184 | 1664.58 |
| 64 | 2583.91 | 6178.32 | 2.39× | 3785.93 | 163.2% | 2518.79 | 5877.21 | 643.936 | 1880.69 |
| 128 | 3180.04 | 8237.46 | 2.59× | 5266.18 | 156.4% | 3150.42 | 7995.07 | 672.246 | 2350.07 |
| 256 | 3524.91 | 8766.74 | 2.49× | 5728.42 | 153.0% | 3469.08 | 8650.68 | 677.108 | 2419.33 |

## Dispatch and rounding

- At B1 each subgroup shares one activation vector and group sum between two columns. B2–4 cache FP32 activation sums after any Split-K partials. Four lanes reduce each 32-code dot with XOR shuffles. This preserves CUDA's small-batch FP32 scale and offset arithmetic.
- For aligned M ≥ 5, both cooperative tiers use KHR. Each pair of integer codes enters the mantissas of two half values at 1024. An exact subtraction and FP16 FMA round the dequantized weights once. W6 reads both high planes as words. The double-buffered kernel prefetches up to four K groups. NVIDIA W4 uses 32×64 through B32, W6 uses 16×64 through B16 then 32×64. Larger tiles are 64×64 and 128×128 when resources permit.
- Tier 3 stages a 32-element K group for 16, 32 or 64 rows and 64 columns with FP32 accumulation. Ragged and unaligned inputs retain a bounds-checked path. The software half converter is confined to devices without shader FP16.
- Equal-width R/K/V share the dispatch and, when needed, a grouped FP32 reduction. The planner counts all three grids and caps partials at the available workspace. The discrete matrix target is four workgroups per reference SM (752 total), with 48 on integrated devices. ReLU² follows the FP16 projection rounding, after reduction when split.
- A separate B128, K4096, N16384 trial rotated six weight buffers over 13 submissions per kernel, with one split and 128×128 output tiles. Median microseconds per projection including submission were 110.619 KHR vs 293.490 CM2 for W4 and 129.009 vs 322.974 for W6. The first output matrix matched bitwise for each width. The slower CM2 scalar decode prototype was discarded.

## FP32 logits against CUDA

The capture used the benchmark prompt and repeated its fixed decode token per row for three steps. Each model and configuration covers 1,542 predictions at B1, 4, 5, 8, 16, 32, 64, 128 and 256. Each prediction has 65,536 logits. Cosines are per prediction. RMS and maximum absolute error use all entries. All values were finite.

| Model | Vulkan | Mean cosine | Min cosine | RMS | Max abs | Top-1 matches |
|---|---|---:|---:|---:|---:|---:|
| W4 | Before | 0.999998950 | 0.999864598 | 0.0076341 | 0.21875 | 1538/1542 |
| W4 | Default | 0.999998897 | 0.999886431 | 0.0077413 | 0.1875 | 1536/1542 |
| W4 | Tier 2 | 0.999998783 | 0.999858011 | 0.0077553 | 0.21875 | 1538/1542 |
| W4 | Tier 3 | 0.999999000 | 0.999904736 | 0.0078377 | 0.234375 | 1535/1542 |
| W4 | 1.2 cap | 0.999998783 | 0.999858011 | 0.0077553 | 0.21875 | 1538/1542 |
| W6 | Before | 0.999998968 | 0.999858538 | 0.0076867 | 0.21875 | 1539/1542 |
| W6 | Default | 0.999999029 | 0.999888515 | 0.0078660 | 0.25 | 1540/1542 |
| W6 | Tier 2 | 0.999999090 | 0.999888515 | 0.0079067 | 0.25 | 1539/1542 |
| W6 | Tier 3 | 0.999998985 | 0.999811744 | 0.0079114 | 0.28125 | 1539/1542 |
| W6 | 1.2 cap | 0.999999090 | 0.999888515 | 0.0079067 | 0.25 | 1539/1542 |

Default top-1 agreement changed from 1,538 to 1,536 for W4 and 1,539 to 1,540 for W6. RMS rose slightly on both. Binary16 dequantization passed bitwise checks. Different projection reduction orders can change final logits and greedy choices.

<details>
<summary>Default path by batch against CUDA</summary>

| B | W4 mean cosine | W4 RMS | W4 max abs | W4 top-1 | W6 mean cosine | W6 RMS | W6 max abs | W6 top-1 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.999992493 | 0.0071465 | 0.033203125 | 3/3 | 0.999973402 | 0.0086022 | 0.07421875 | 3/3 |
| 4 | 0.999999772 | 0.0061298 | 0.09765625 | 12/12 | 0.999999693 | 0.0083672 | 0.064453125 | 12/12 |
| 5 | 0.999999735 | 0.0069789 | 0.09375 | 15/15 | 0.999999749 | 0.0093654 | 0.1875 | 15/15 |
| 8 | 0.999999527 | 0.0071238 | 0.09375 | 24/24 | 0.999999514 | 0.0077639 | 0.125 | 24/24 |
| 16 | 0.999999337 | 0.0082788 | 0.0859375 | 47/48 | 0.999999022 | 0.0078089 | 0.10546875 | 47/48 |
| 32 | 0.999999613 | 0.0068000 | 0.171875 | 95/96 | 0.999999701 | 0.0076209 | 0.09765625 | 96/96 |
| 64 | 0.999998950 | 0.0077406 | 0.171875 | 191/192 | 0.999999039 | 0.0081249 | 0.15625 | 192/192 |
| 128 | 0.999998507 | 0.0079255 | 0.13189697 | 383/384 | 0.999998751 | 0.0081505 | 0.21875 | 384/384 |
| 256 | 0.999998937 | 0.0077814 | 0.1875 | 766/768 | 0.999999143 | 0.0076461 | 0.25 | 767/768 |

</details>

## Verification

The Release build completed with `cmake --build build-vulkan --clean-first`. The linker repeated the existing libtrantor warning about libcrypto.so.3 and .4. All 242 shader modules passed `spirv-val` at their build targets (177 Vulkan 1.2, 64 Vulkan 1.3, one Vulkan 1.4). All new SB6 shaders target Vulkan 1.2. The two W8 reduction modules matched their original compiled bytes.

`ctest --test-dir build-vulkan --output-on-failure` used `RWKV_TEST_MODEL_PATH` set to the W4 model and `RWKV_TEST_MTP_PATH=/mnt/nvme0n1/7.2B_mtp.safetensors`. CTest includes `rwkv_sb6_kernels_test`. The additional Vulkan projection tests run directly. CTest skips `rwkv_miss_model_test` because it needs positional arguments. Direct runs supplied a tiny model, adapter and scratch output.

| Configuration | CTest passed / skipped / failed | SB6 bitwise | W8 projection | MiSS direct |
|---|---:|---|---|---|
| Tier 1 default | 23 / 1 / 0 | Pass | Pass | Pass |
| Tier 2 `RWKV_VULKAN_DISABLE_COOP2=1` | 23 / 1 / 0 | Pass | Pass | Pass |
| Tier 3 `RWKV_VULKAN_DISABLE_COOP=1` | 23 / 1 / 0 | Pass | Pass | Pass |
| 1.2 cap `RWKV_VULKAN_DISABLE_VK14=1` | 23 / 1 / 0 | Pass | Pass | Pass |

- `rwkv_vulkan_sb6_projection_test` checks raw half bits using one-hot inputs, subnormal results, rounding ties, grouped R/K/V, output guards, forced splits and the FP16 boundary before ReLU².
- `rwkv_vulkan_prefill_replay_test MODEL` passed on each checkpoint with 21 bitwise logits/state matches, 36 matching decode outputs and three matching final states.
- Hardware coverage was limited to the RTX PRO 6000. The Vulkan 1.2 cap disabled vk14, sync2 and CM2. No separate integrated GPU or macOS testing was performed.
- All captured Tier 2 logits matched the 1.2 cap byte for byte. A separate test binary forced the SB6 dispatcher to use its software half converter on the same GPU and passed the bitwise projection test.

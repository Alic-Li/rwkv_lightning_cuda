# Wave 51 · Single-row TimeMix prefetch

2026-12-28 · NVIDIA RTX PRO 6000 Blackwell Workstation Edition · driver 620.73.04 · Release · CUDA SM 120

The model and benchmark protocol are the same as [Wave 49](WAVE49.md#sustained-decode). [Wave 50](WAVE50.md) covers the 8–16 row projections. This change targets ordinary B1 decode on the CM2 tier.

## TimeMix

Each 256-thread workgroup handles one 4,096-channel row in the [fused residual, layer normalization and six-way TimeMix shader](../modeling_rwkv7/kernels/normalization/shaders/add_layer_norm_tmix_mix6_f16.comp). Each lane owns two vectors of eight FP16 values. The previous version issued the normalization weight, bias, previous shift and six coefficient loads after computing the variance. Prefetching the nine vectors for each half of the row allows these loads to overlap the mean and variance reductions.

The mean and variance now have separate shared arrays in the specialized shader. Each reduction uses the original subgroup sum, one barrier and the original ascending sum over subgroup partials. Two trailing barriers can be dropped because no later writer reuses those arrays. The normalization formula, FP16 conversion before mixing, output rounding and shift update are unchanged.

[Dispatch](../modeling_rwkv7/kernels/normalization/layer_norm.cpp) requires one row, C=4096, aligned 16-byte vectors, direct push constants, no slot indices and an ordinary residual. This limits register pressure to the single-row path. Both original TimeMix shader binaries matched their pre-change SPIR-V byte for byte. No CUDA code was changed.

## Reproduction

```sh
model=/mnt/nvme0n1/rwkv7-g1n-7.2b-20261212-ctx65536.pth
cmake --build build-vulkan -j12
cmake --build build-vulkan -j12 --target rwkv_vulkan_tmix_decode_test \
  rwkv_vulkan_cmix_decode_test rwkv_vulkan_prefill_replay_test
./build-vulkan/rwkv_vulkan_tmix_decode_test
./build-vulkan/rwkv_vulkan_cmix_decode_test
for mode in no-fc off no-fc; do
  ./build-vulkan/rwkv_vulkan_prefill_replay_test "$model" --decode-soak 1 1080 "$mode"
done
```

## B1 results

Each measurement covers 1,080 synchronous decode steps after 12 warmups. The last column uses the mean time. The CUDA `off` control is from [Wave 47](WAVE47.md#continuous-decode). The two CUDA `no-fc` measurements were made in this round.

| Mode | Backend | Mean ms | Median ms | P95 ms | Max ms | Tokens/s |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| no-fc | Wave 49 | 6.65205 | 6.64455 | 6.71237 | 8.41912 | 150.330 |
| no-fc | Wave 51 run 1 | 6.61987 | 6.60807 | 6.68677 | 8.56870 | 151.060 |
| no-fc | Wave 51 run 2 | 6.61186 | 6.60730 | 6.65661 | 8.48868 | 151.243 |
| no-fc | CUDA run 1 | 6.61046 | 6.61120 | 6.63541 | 6.84551 | 151.275 |
| no-fc | CUDA run 2 | 6.61060 | 6.61138 | 6.63555 | 6.87593 | 151.272 |
| off | Wave 49 | 6.71083 | 6.70193 | 6.76393 | 8.58852 | 149.013 |
| off | Wave 51 | 6.66674 | 6.65917 | 6.70577 | 8.57432 | 149.998 |
| off | CUDA | 8.99496 | 8.99409 | 8.99912 | 9.22706 | 111.173 |

With `no-fc`, the mean of the two Vulkan step times was 6.61587 ms. CUDA averaged 6.61053 ms. The 0.08% gap is too small to call a reliable lead. Vulkan had the lower median in both runs and a longer tail. With `off`, Vulkan sustained 34.9% more tokens/s than CUDA. Replaying fixed input IDs for three sets of 60 steps gave a median of medians of 6.743 ms with `no-fc` and 6.795 ms with `off`. The activation distribution changes the weight traffic in the FFN.

## Validation

- All three TimeMix shader modules passed `spirv-val --target-env vulkan1.2`. The [TimeMix test](../test/tmix_decode_test.cpp) compares the dense and indexed routes over two updates with guards on the shift and seven output arrays. Each of the default, forced KHR and forced non-cooperative configurations passed 56 TimeMix comparisons, 224 ChannelMix comparisons and all 21 runnable CTest cases. Three cases lacked the MiSS and MTP fixtures. All runs used the same NVIDIA card.
- The B1–7 `off` replay matched all 896 full vocabulary rows from [Wave 49](WAVE49.md#validation) byte for byte.
- The B1–16 `no-fc` replay matched the [Wave 50 reference](WAVE50.md#validation) on all 1,632 rows, SHA-256 `690f8471eb99d6a37184c4c342c1ebc3fc3042d8d8e9002d244b1443c097fa99`.
- The final logits, shift, WKV state and elapsed counters matched the previous Vulkan digests for the 1,080-step B1 runs. Both `no-fc` runs produced `bc83f21482ebc54a463ebe74099361ca42a6ac897371ca819910441a28ba7d88`. The `off` run produced `0e23092308cf03aae2a46ff832a1e6df7ca8c699bb1e58f59571a45187a4f7d3`.

# Wave 64 · FP16 feed-forward projections during decode

2026-12-28 · NVIDIA RTX PRO 6000 Blackwell Workstation Edition · driver 620.73.04 · Release · CUDA SM 120

## Projection schedules

The [dispatcher](../modeling_rwkv7/kernels/linear/projection.cpp) selects these schedules for the Tier 1 cooperative matrix path with 256-thread workgroups. Matching shapes in prefill can also use them. They keep the model layout, K partitions, FP32 accumulation order and workspace sizes. No extra weight cache or runtime option is required.

- **FFN value, 129–160 rows.** For one K partition with the ordinary 16,384 × 4,096 weight, two 64 × 64 row tiles cover the first 128 rows. A 32 × 128 tile handles the last 1–32 rows. This gives 128 + 32 independent workgroups, up from 64 + 64. Both dispatches write disjoint ranges and use a single output barrier. The same code handles 193–224 rows with two 96 × 64 tiles before the tail.
- **FFN key, 161–192 rows.** One 192 × 96 tile replaces two 96 × 96 tiles per group of columns. Each weight tile is read by one group instead of two. The 171 groups cover 16,384 columns, with 64 active columns in the last group. K stays at 4,096 and the squared ReLU still runs in FP32. A device with a maximum matrix dimension below 192 keeps the old grid.

The new weight load in [cm2_product.glsl](../modeling_rwkv7/kernels/linear/shaders/cm2_product.glsl) uses `gl_CooperativeMatrixClampModeUndefinedNV` only for the 32 × 128 tail and the 96 × 64 prefix of the two-dispatch FFN value schedule. The [Khronos GLSL specification](https://docs.vulkan.org/glslext/latest/glslext/nv/GLSL_NV_cooperative_matrix2.html) requires all accesses in this mode to remain in bounds. The host selects these modules only for a single partition and fixed K × N. The shader rejects a column width that does not divide 4,096 or a K tile size that does not divide every partition of 16,384. Both shapes use BK = 128. Input loads and output stores retain constant clamping, including at a single-row tail. The 64 × 64 prefix at 129–160 rows keeps its earlier local weight addressing.

## Candidate tests

The tile choices use the workgroup limits discussed in the [NVIDIA Vulkanised presentation](https://www.vulkan.org/user/pages/09.events/vulkanised-2025/T47-Jeff-Bolz-NVIDIA.pdf#page=5). The [llama.cpp CM2 shader](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-vulkan/vulkan-shaders/mul_mm_cm2.comp) provided examples of separate clamp modes for the two inputs and loop control. A rotating-weight test with 192 rows found that adding `[[dont_unroll]]` to the transposed 96 × 64 multiply increased the median from 177.68 to 322.40 µs. The deployed loop is unchanged.

Two experiments illustrate why the final choices depend on the full decode step.

- At B192, omitting weight clamping in the transposed value kernel lowered isolated time from 178.77 to 158.72 µs. In a model sweep the same change increased the B161, B176 and B192 average by 0.13 ms per step. The transposed value shader stays unchanged. The new 192-row key instead measured 19.786, 20.503 and 20.996 ms against controls averaging 20.025, 20.631 and 21.220 ms. The key comparison used medians of 50 calls after 12 warmups with a 32-token prompt. The token IDs stayed fixed while the state advanced.
- In a short sweep of the two-dispatch value schedules, the old B224 step took 22.047 and 22.265 ms in two controls. Omitting weight clamping only for the tail took 21.818 ms. With the new fixed prefix and tail it took 21.512 ms. At B160 the 64 × 64 local prefix and the new tail took 17.755 ms. Changing the prefix to a full weight slice without clamping took 18.332 ms. The short sweeps used a one-token prompt, four warmups and the median of ten fixed-input calls.

## Measurements

The [soak test](../test/prefill_replay_test.cpp) ran with the same 7.2B checkpoint, dense FFN (`off`), ordinary FP16 weights, graph replay and no MTP. Each batch starts with fresh state and a 32-token prompt per row, followed by 12 warmups and 1,080 synchronous decode calls. MT19937 restarts at seed 1380668983 per batch. Input IDs change at each step. Timing excludes loading, prefill, sampling, input generation and final state readback. Throughput uses the mean step time. The measurements used a local copy of the test loop that selected only the first and last batch of each range to reuse a model load. The CUDA build ran the same loop. GPU jobs were serialized.

| Batch | Wave 63 tok/s | Wave 64 tok/s | Gain | CUDA tok/s | Vulkan / CUDA | Mean ms | Old p95 ms | New p95 ms |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 129 | 7,414.7 | 7,536.1 | +1.64% | 9,384.4 | 80.30% | 17.1177 | 17.5535 | 17.4078 |
| 160 | 8,704.2 | 8,881.1 | +2.03% | 10,880.9 | 81.62% | 18.0157 | 18.5473 | 18.2639 |
| 161 | 8,110.8 | 8,082.2 | -0.35% | 11,161.8 | 72.41% | 19.9204 | 20.1210 | 20.1969 |
| 192 | 9,078.4 | 9,136.2 | +0.64% | 11,937.6 | 76.53% | 21.0154 | 21.3784 | 21.2506 |
| 193 | 8,947.4 | 9,186.5 | +2.67% | 12,455.6 | 73.75% | 21.0090 | 21.8181 | 21.2584 |
| 224 | 9,896.2 | 10,154.0 | +2.60% | 13,172.2 | 77.09% | 22.0603 | 22.8967 | 22.2806 |

The two-stage row schedule alone reached 7,457.2 tok/s at B129 and 8,769.0 at B160. The table includes the weight load change. B161 and B192 used a build with the key change before enabling full weight loads for the separate 129–160 and 193–224 schedules. Their single-partition value kernel did not change. All six CUDA throughputs are higher.

The B161 soak shows a 0.35% regression. A separate same-process comparison tested whether the key schedule consistently regressed at that boundary. It used fresh state, a 32-token prompt, 12 warmups and 180 timed calls with changing tokens per batch. Three pairs ran in old/new, new/old and old/new order. Each pair covered 161, 176 and 192 rows. All nine new measurements were faster than their paired controls. Average step times were 20.032 → 19.900 ms, 20.636 → 20.471 ms, 21.276 → 21.023 ms, respectively. This supports keeping the single 192-row schedule across that range. Treat the B161 gain as uncertain.

## Accuracy and compatibility

All six sustained runs reproduced the corresponding Wave 63 SHA-256 digest over the final logits, shift, WKV state and elapsed counters. An independent host comparison with the [wide sweep inputs](WAVE62.md#accuracy-and-compatibility) checked the full model at 13 batch sizes with two prompt tokens and four changing decode inputs per row. All 9,608 rows of 65,536 FP32 logits were finite. The 2,518,679,552 output bytes matched Wave 63 exactly, with SHA-256 `0de2308277bae1ca184ba40ba52601ee6cc0269032bf7e4c0851bb7ad69d7867`.

Against CUDA, both versions had mean cosine similarity 0.9999993152, minimum cosine 0.99945702, RMS difference 0.0089761 and maximum absolute difference 0.335484. Top-1 differed from CUDA on 35 of 9,608 rows. These comparisons check numerical equivalence to the previous Vulkan build and quantify the existing gap to CUDA on this sequence.

The [projection test](../test/fp16_projection_test.cpp) adds complete random output and workspace checks for the KN and NK value weights at 144 and 159 rows. At 129 and 159 rows it also checks that a workspace one byte short of two aligned planes falls back to direct evaluation. All 196 shader modules passed `spirv-val --target-env vulkan1.3`. Of these, 193 matched the Wave 63 archive byte for byte. Two modules are new and the existing 32 × 128 value module changed. Separate test compiles confirmed that the full weight path rejects a width of 96 and a partition count of three with BK = 128.

The default and optional two-way Split-K projection tests each passed 44 bitwise transpose and workspace comparisons. The checkpoint `--wide-sweep` reproduced the [previous hashes](WAVE62.md#accuracy-and-compatibility) in both modes. Ordinary checkpoint replay gave 21 bitwise matches for logits and state, 36 matching decode outputs and three matching final states across synchronization modes. The W8A16 test passed 4,008 exact projections, 108 paired GEMV checks and 17 residual checks.

On the same GPU, the default path, `RWKV_VULKAN_DISABLE_COOP2=1` and `RWKV_VULKAN_DISABLE_COOP=1` each passed the FP16 projection test, 92 TimeMix checks, 230 ChannelMix checks and 136 WKV checks. Each tier passed 21 CTests. Three optional tests skipped on each tier (MiSS, MTP and MTP K6). The linker still warned about the possible conflict between libtrantor's libcrypto.so.3 dependency and libcrypto.so.4.

## Reproduce

Use the [Release build](../README.md#build--test). The following commands run the measured batches individually.

```bash
model=/mnt/nvme0n1/rwkv7-g1n-7.2b-20261212-ctx65536.pth
unset RWKV_VULKAN_DISABLE_COOP2 RWKV_VULKAN_DISABLE_COOP RWKV_VULKAN_FFN_TRANSPOSE
unset RWKV_VULKAN_FFN_SPLIT_K RWKV_VULKAN_GEMV_CACHE RWKV_VULKAN_GEMM_CACHE
cmake --build build-vulkan -j12 --target rwkv_vulkan_prefill_replay_test rwkv_vulkan_fp16_projection_test
fp=./build-vulkan/rwkv_vulkan_fp16_projection_test
replay=./build-vulkan/rwkv_vulkan_prefill_replay_test
"$fp"
RWKV_VULKAN_FFN_SPLIT_K=2 "$fp"
"$replay" "$model" --wide-sweep
RWKV_VULKAN_FFN_SPLIT_K=2 "$replay" "$model" --wide-sweep
for batch in 129 160 161 192; do
  "$replay" "$model" --decode-soak "$batch" 1080 off
done
```

Checkpoint SHA-256 `af28887bda33f82a7432e0fcdadd63a9c67ff2690936dc967696c9873cece974`

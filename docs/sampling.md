# CUDA and HIP sampling parity

[中文](sampling.zh-CN.md) · [HTTP generation parameters](../rwkv_lightning_api_doc.en.md#generation-parameters)

[CUDA](../src/utils/sampling.cu) and [HIP](../hip/sampling.hip) each use a local `sampling.h` and the same [per-row API](../src/inference/rwkv_sampler.cpp). Neither backend links libtorch. The reference is BlinkDL/Albatross's [sampler](https://github.com/BlinkDL/Albatross/blob/545dd1870ea6cf424d7f7d4da16b7f87491405db/faster3a_2607/app4b.py#L327-L343) and [FP16 history update](https://github.com/BlinkDL/Albatross/blob/545dd1870ea6cf424d7f7d4da16b7f87491405db/faster3a_2607/app4b.py#L533-L556).

## Sampling order

1. Subtract `alpha_frequency × count` from each logit, then subtract the fixed presence penalty. Round each subtraction to FP16. Prompt tokens do not contribute to either history.
2. Select the top K adjusted logits, then apply temperature and softmax. Keep the shortest descending prefix whose cumulative probability reaches top P. Multiply the random draw by the retained mass and return the first token whose cumulative probability reaches that value.
3. Update the [FP16 histories](../include/rwkv/inference/sampling_history.hpp). Multiply all counts by `alpha_decay` and round, then increment the sampled count and round again. Set the sampled token's presence penalty to `alpha_presence`. Both penalties apply from the first occurrence. Only the counts decay.

Nonpositive temperature, K equal to 1 or nonpositive P selects greedy decoding without advancing the RNG. Positive temperatures have a floor of 0.2. K defaults to 500. Nonpositive K uses the full vocabulary. Native ties favor the lower token ID.

## Reproduce the long decode

Run from the repository root with a Release build configured with `RWKV7_FAST_BUILD_TESTS=ON`. Use the same weights and pinned upstream source on both devices. Each trace takes about 6 GiB, so allow more than 12 GiB for both. Only the offline checker requires NumPy and a GPU-enabled PyTorch installation. If the ROCm loader cannot locate the libraries, set `LD_LIBRARY_PATH=/opt/rocm/lib:$LD_LIBRARY_PATH` in the test shell.

```bash
set -e
BUILD_DIR=build
MODEL=/path/to/rwkv7-g1l-7.2b-20261031-ctx34304.pth
RUN=$(mktemp -d "$BUILD_DIR/sampler.XXXXXX")
curl -fsSL https://raw.githubusercontent.com/BlinkDL/Albatross/545dd1870ea6cf424d7f7d4da16b7f87491405db/faster3a_2607/app4b.py -o "$RUN/app4b.py"
cmake --build "$BUILD_DIR" --target rwkv_sampler_test rwkv_inference_engine_test rwkv_sampler_trace
ctest --test-dir "$BUILD_DIR" -R '^rwkv_(sampler|inference_engine)_test$' --output-on-failure
for profile in default strong; do
  "$BUILD_DIR/test/rwkv_sampler_trace" "$MODEL" "$profile" "$RUN/$profile.bin"
  python3 test/inference/check_albatross.py "$RUN/app4b.py" "$RUN/$profile.bin"
done
```

The [recorder](../test/inference/sampler_trace.cu) uses batch size 1, FP16 model and WKV state, dense FFN and no MTP. It repeats the repository's `README_zh.md` and appends a Chinese report request for 24,576 prompt tokens in chunks of 1,024. It seeds native Philox with 123456 and decodes 8,192 steps, continuing past stop tokens. Each record contains the 65,536 raw logits, both histories, relative top-K weights, the random draw and the sampled ID.

The [PyTorch checker](../test/inference/check_albatross.py) verifies the upstream SHA-256, extracts the sampler, supplies the recorded draw and exposes intermediate results. It maintains independent FP16 histories from zero using the reference tokens. It reconstructs the native distribution by descending weight and ascending ID for ties, normalizing in double precision. Tokens, full histories, top-K membership, top-P cutoff and retained order must match exactly. Maximum absolute errors for softmax, the cumulative distribution (CDF) and probabilities after truncation must each be below `1e-5`.

## Results after merging the kernels

On 2026-12-22 we ran `rwkv7-g1l-7.2b-20261031-ctx34304.pth` at temperature 1 and K = 500. The following settings are in `top_p / alpha_presence / alpha_frequency / alpha_decay` order.

- `default` uses the service defaults of `0.5 / 1 / 0.1 / 0.99`.
- `strong` uses `0.75 / 0.5 / 0.8 / 0.996`.

| GPU and PyTorch | Profile | Matching tokens | Max abs softmax error | Max abs CDF error | Max abs probability error after truncation |
|---|---|---:|---:|---:|---:|
| RTX PRO 6000 Blackwell · 2.14.0+cu130 | `default` | 8192/8192 | 5.091e-07 | 9.839e-07 | 9.005e-08 |
| RTX PRO 6000 Blackwell · 2.14.0+cu130 | `strong` | 8192/8192 | 5.419e-07 | 9.831e-07 | 1.394e-07 |
| MI250 · 2.15.0+rocm10.0 | `default` | 8192/8192 | 4.339e-07 | 8.755e-07 | 7.763e-08 |
| MI250 · 2.15.0+rocm10.0 | `strong` | 8192/8192 | 3.664e-07 | 7.153e-07 | 1.373e-07 |

All four runs had zero error in presence and count histories. Top-K sets, top-P cutoffs and retained order matched at every step. Each backend supplied its own logits and draws to Albatross. This checks sampling with identical inputs. Independent random streams, differences in model forward passes and changes to tie ordering can still produce different text.

The following SHA-256 digests identify the inputs. Changes to the prompt source change the test sequence.

```text
ce81c2d568bc9fc8c9f7b8ddb47da070d88bf179827b311f221e1e6c5148af91  rwkv7-g1l-7.2b-20261031-ctx34304.pth
e6dee3d4e31b4d5c40ac99508ac6c701ceef4bed681bf2167ce9a908552bca89  assets/rwkv_vocab_v20230424.txt
42c7765c7389fbba941d3166693a8ade3fcef1864d990d7681769039de246e43  README_zh.md
```

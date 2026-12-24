# NoRA-init tuning and dynamic inference

This implements the **random NoRA-init** variant of
[Normalized Low-Rank Adaptation](https://arxiv.org/abs/2608.31036)
([project and reference implementation](https://spherelab.ai/NoRA/)).

For each selected frozen linear weight, `Y = base(X) + (X @ A.T) @ B.T`:

- `A[rank, in]` starts from seeded uniform random values. Each **column** is
  L2-normalized along the rank dimension, once, in FP32.
- `B[out, rank]` starts at zero. Both A and B receive gradients and Adam updates.
- `alpha = rank` is required, so `alpha/rank = 1`. A different CLI alpha is rejected.
- No constant/block-identity initialization, frozen A, or repeated normalization.
- Base weights and initial recurrent state remain frozen. Forward factors are
  BF16; masters, parameter gradients, Adam moments and latent products are FP32.

The six target names, masked JSONL format, sequential gradient accumulation,
learning-rate schedule and chunk/state passing follow MiSS. Input activations
for dA are reconstructed from the existing chunk tape and saved incoming shifts.
One input/latent-adjoint workspace is shared across layers, avoiding an extra
full activation per layer and projection. No dense base dW or delta-W is created.

CUDA training and inference kernels use `include/rwkv/runtime/nora_gemm.cuh`.
HIP training (`hip/bf16/nora/`) and inference (`hip/modeling_rwkv7/adapters/nora/nora_kernels.hip`) use
their own tiled product and fused kernels in `hip/include/rwkv/hip/nora_gemm.hpp`.
Adapter views, serialization, the trainer and request/cache lifecycle reuse
the MiSS infrastructure. A non-null A selects NoRA.

## Build and training

`RWKV7_STATE_TUNING=ON` builds `rwkv_nora_tune`; with Drogon it also builds
`rwkv_nora_tune_server`. Both are included in runtime/release bundles.

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=120
cmake --build build -j 4

./build/rwkv_nora_tune \
  --model /mnt/nvme0n1/rwkv7-g1k-7.2b-20260930-ctx25600.pth \
  --vocab ./assets/rwkv_vocab_v20230424.txt \
  --data /mnt/nvme0n1/no22/segments-2-2.jsonl \
  --output train-2-2-g1k/g1k-nora-r16-lr2e-5-e2 \
  --targets all --ctx 16384 --chunk 8192 --wkv_tape \
  --batch-size 8 --warmup-steps 10 --save-every 186 \
  --rank 16 --alpha 16 --lr 0.00002 --lr-final 0.000002 --epochs 2
```

`--alpha` defaults to rank. `--seed` defaults to 1234 and controls random A
initialization. Rank 1–1024 is supported, including nonmultiples of input width.
The example above is a launch configuration, not a measured memory/throughput
result. Training an existing model does not require running a conversion script.

### TOML configuration and command-line overrides

Both `rwkv_nora_tune` and `rwkv_nora_tune_dp` accept `--config`. Existing
command lines work without a file. Save this example as `train.toml`:

```toml
schema_version = 1

[nora]
model = "base.pth"
data = "train.jsonl"
output = "run-01"
rank = 16
batch_size = 8
ctx = 16384
chunk = 8192
lr = 2e-5
lr_final = 2e-6
epochs = 2
```

```bash
./build/rwkv_nora_tune --config train.toml --check-config
./build/rwkv_nora_tune --config train.toml --rank 32 --print-effective-config=json
./build/rwkv_nora_tune --config train.toml --rank 32
```

The first two commands exit before launching workers or initializing a GPU.
The checks validate settings without reading the model or dataset. JSON includes
the resolved options and their sources. Paths in TOML are relative to the
configuration file. Command-line paths are relative to the working directory.

Use canonical long options from `--help` as keys, converting hyphens to
underscores. Use TOML booleans for flags. Unknown keys and duplicate settings
within a source are errors. Explicit CLI settings take priority over TOML,
then `RWKV_MAX_GRAD_NORM` and `RWKV_NORA_FAST_BF16`, then built-in defaults.
For example, `--no-nora-fast-bf16` overrides both a true file setting and
an environment opt-in. Omitted alpha follows the final rank. Initialization
defaults below are derived after overrides.

See the [multi-GPU example](../../configs/training/nora-mi250.toml) and
[CPU-only checks and offline dependency setup](../../test/nora_config/README.md).
DP-only options, including `devices`, require the DP binary.

### Initialization and optimizer options

Three `--lora-init` modes are supported on `rwkv_nora_tune` / `rwkv_nora_tune_dp`:

- `--lora-init paper` (default): legacy unit-column initialization (`||A[:,k]||_2 = 1.0`),
  defaulting to `--lr-a-mult 1.0 --adam-eps 1e-8` for full backward compatibility.
- `--lora-init ortho`: Haar-random row-orthonormal initialization (`A A^T = I_r`,
  `||A||_2 = 1.0`, `cond(A) = 1.0`) constructed in FP64 via 2-pass Modified
  Gram-Schmidt (falls back to `scaled` when `rank > d_in`). Eliminates the
  `sqrt(d_in / r)` spectral inflation of unit-column `A` that causes BF16
  quantization stalling of `A` on wide projections (`d_in = 4096..14336`).
  Defaults to `--lr-a-mult 2.0 --adam-eps 1e-10` unless overridden.
- `--lora-init scaled`: column-normalized initialization with
  `||A[:,k]||_2 = sqrt(r / d_in)` so `E[A A^T] = I_r` (also defaults to
  `--lr-a-mult 2.0 --adam-eps 1e-10`).

`--lr-a-mult <float>` scales the Adam learning rate of `A` relative to `B`
(`0` freezes `A` while keeping `B` trainable). `--adam-eps <float>` overrides
Adam's epsilon (e.g. `1e-10` prevents damping smaller `dA` gradients in early steps).
All three settings are stored in `checkpoint.json` and validated on `--resume`
(legacy NoRA checkpoints without these keys resume cleanly under default `paper`).

## Checkpoints and inference packages

`checkpoint-N/{checkpoint.json,training.pth}` stores both factors' FP32 masters,
gradients and Adam moments, plus the frozen initial state and exact run progress.
Use the same configuration with `--resume checkpoint-N` and a new output path.
MiSS checkpoints cannot resume NoRA training and vice versa.

Successful training writes `adapter-final.pth` containing BF16 tensors named
`blocks.N.<target>.B` and `.A`, and embedded `archive/nora.json`. The manifest
uses `method=nora`, `layout=low_rank_ba`, `initialization=nora_init`, rank, alpha,
scale, base fingerprint and content digest. A/B shapes and native bytes are both
validated and hashed. No initialization is reapplied when loading trained A.

An exported PTH or a standalone `checkpoint-N/training.pth` can be registered
or uploaded using the existing inference API:

```bash
curl http://127.0.0.1:8848/v1/adapters \
  -H 'Content-Type: application/json' \
  -d '{"adapter_id":"nora-r16","path":"/absolute/path/adapter-final.pth"}'
```

Then pass `adapter_id` (and optionally `adapter_version`) in generation requests.
`adapter_scale` remains the explicit inference override supported by MiSS;
training and the package's default scale are always 1. The loader automatically
selects NoRA for FP16, W8A16 and SB6 W4/W6 bases. Quantized bases require the matching
source provenance sidecar, as with MiSS.

RAM/GPU/staging budgets account for **both** factors. GPU admission uploads a
single contiguous allocation; cache hits reuse it during prefill/decode.
Versions, scales and base identity isolate session states. MiSS and NoRA packages
can coexist in the same registry. See [the adapter API](../../docs/http-api.md).

## Online tuning server

```bash
./build/rwkv_nora_tune_server --model model.pth \
  --vocab ./assets/rwkv_vocab_v20230424.txt \
  --rank 16 --alpha 16 --targets all --port 8850 \
  --chunk 256 --ctx 4096 --output nora-online-output
```

The default port is 8850. `--adapter adapter-final.pth` cold-loads both A and B;
rank/alpha/targets can be inferred from the package. `--resume` accepts a policy
publication directory saved with `checkpoint:true`. `/health` reports `mode=nora`.
`/v1/completions`, `/v1/train`, `/v1/publish`, signed advantages, actor snapshots,
reference policy, versioned prefix caching and restore follow the
[online RL API](../../docs/online-rl.md). Each train request supplies its learning
rate. The state tuning server can also use a frozen NoRA adapter.

## Validation

```bash
ctest --test-dir build --output-on-failure
python tools/check_nora.py --build build --work /tmp/nora-acceptance
python tools/check_miss_http.py --method nora --build build --work /tmp/nora-acceptance
python test/training/online_rl_http_test.py --modes nora --build build \
  --model /tmp/nora-acceptance/tiny.pth --vocab /tmp/nora-acceptance/vocab.txt \
  --adapter /tmp/nora-acceptance/learn/adapter-final.pth --work /tmp/nora-online-acceptance
```

Use an environment with PyTorch for the independent oracle. Tests cover tiled
and scratch-free forward, dA/dB/dX against a double-precision reference, rank 1
and rank larger than input, random unit-column initialization, first-step zero dA,
second-step nonzero dA, two-layer autograd across all six targets, chunking,
batch accumulation, bitwise resume, loss decrease, dynamic quantized inference,
concurrent versions, cache eviction/reload, checkpoint uploads and HTTP lifecycle.

On RTX PRO 6000 Blackwell, the two-layer test loss fell from 5.2132 to 2.5217
in 16 updates. Full-model autograd, exact resume, all three inference formats,
and online rollout/train/publish/cache/restore checks passed. The supplied 7.2B
training command has not been launched as part of these tests.

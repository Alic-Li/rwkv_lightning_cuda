# Running the server

[English](run.md) | [简体中文](run.zh-CN.md) | [Back to README](../README.md)

For online training, use the separate [MiSS, State and NoRA online RL servers](online-rl.md); their startup flags and API differ from the inference server below.

## Run server

```bash
./build/rwkv_lighting_cuda \
  --model-path /path/to/model.pth \
  --vocab-path /path/to/rwkv_vocab_v20230424.txt \
  --host 127.0.0.1 \
  --port 8000 \
  --chunk-size 128 \
  --chunk-load
```

`--chunk-size` controls prompt prefill chunking and defaults to `128` when omitted.
`--decode-batch-size` caps active continuous decode rows (default `64`). See [continuous batching](continuous-batching.md).
`--state-db-path` defaults to `rwkv_sessions.db` in the current working directory.
The W8A16 tuning cache is per-service-instance local state: unless `--tune-cache`
is provided, it is stored alongside the state database (also in the current working
directory by default). Keep the cache and state database together when deploying a
service, or set an explicit cache path.
`--chunk-load` avoids reading the complete `.pth` file or a complete large tensor into
host memory before the CUDA upload. It uses a persistent model-file stream and two
reusable 32 MiB pinned buffers to overlap disk reads, CUDA copies, and preprocessing.
Four complete transformer layers are uploaded and finalized as one batch, reducing
load-time synchronization. On Linux, consumed file-cache pages are marked reclaimable
after each read. Omit the flag to keep the original whole-file loading behavior.
Generation requests enter a FIFO admission queue. The server dynamically refreshes the
available prefill batch-size limit from free VRAM and admits requests when capacity is
available. `/v1/server/status` reports `prefill_queue` and all `active_requests` while
retaining `active_request` for compatibility.

The server binds to `127.0.0.1` by default. Use `--host 0.0.0.0` only when
you intentionally want to listen on all IPv4 interfaces.

<a id="mtp"></a>

## Optional OpenMOSE MTP on CUDA

For AMD GPUs, see [ROCm / HIP setup](#mtp-hip).

Pair the [OpenMOSE 7.2B sidecar](https://huggingface.co/OpenMOSE/RWKV7-MTP-Exp/tree/main/RWKV7-G1l-7.2B-20261031)
with RWKV7-G1l-7.2B-20261031 in PTH or W8A16 format. Check the release yourself since a standalone sidecar
can lack base model metadata.

The CUDA server includes native MTP without LibTorch or a separate build flag. See [model architecture, CUDA implementation and state commits](mtp.md).

**Build and verify** from the repository root after replacing both file paths. Check that the native attention test and both single-row and batched dense K=3 tests all pass. Missing model variables can cause skips.

```bash
MODEL=/path/to/rwkv7-g1l-7.2b-20261031-ctx34304.pth
MTP=/path/to/7.2B_mtp.safetensors
cmake -S . -B build-mtp -DCMAKE_BUILD_TYPE=Release -DRWKV7_FAST_BUILD_TESTS=ON
cmake --build build-mtp --target rwkv_lighting_cuda rwkv_mtp_test rwkv_mtp_batch_test rwkv_mtp_attention_test -j 8
RWKV_TEST_MODEL_PATH="$MODEL" RWKV_TEST_MTP_PATH="$MTP" RWKV_GPU_EMBEDDING=1 \
  ctest --test-dir build-mtp -R '^rwkv_mtp(_attention|_batch)?_test$' --no-tests=error --output-on-failure
```

**Start the server** in the same shell. The environment settings apply only to this invocation.

```bash
RWKV_GPU_EMBEDDING=1 \
  ./build-mtp/rwkv_lighting_cuda --model-path "$MODEL" \
  --mtp-path "$MTP" --mtp-max-batch-size 32 --mtp-k 3 --mtp-stats \
  --vocab-path assets/rwkv_vocab_v20230424.txt --cmix-sparse off \
  --host 127.0.0.1 --port 18000 --state-db-path build-mtp/mtp.db
```

**Check a request** from another terminal with a single raw completion. This fixed-length test disables stop tokens and can produce repetitive output.

```bash
curl -fsS http://127.0.0.1:18000/v1/batch/completions \
  -H 'Content-Type: application/json' \
  -d '{"contents":["English: Hello\n\nChinese:"],"max_tokens":256,"top_k":1,"alpha_presence":0,"alpha_frequency":0,"stop_tokens":[],"stream":false}'
```

Look for the load message and segment statistics in the server log. Counts below are illustrative and depend on the input.

```text
[mtp] /path/to/7.2B_mtp.safetensors K=3 taps=9,19 target=G1l-7.2B-20261031
[mtp] sweeps=93 accepted=163 tokens=256 hits_by_depth=77,50,36 batch=1
```

Here, 93 main passes and 77, 50 and 36 hits at successive depths yield 93 + 163 = 256 committed tokens, or 2.75 tokens per pass. Measure speedup by dividing observed tokens/s with MTP by tokens/s without it under the same conditions.

- Pass `--mtp-path "$MTP"` at startup to load the drafter. Omit it to disable MTP. Empty paths, missing files and combining a sidecar with `--wkv32` are errors. All dynamically loaded models share these settings. HTTP cannot override them. The server ignores the legacy variables `RWKV_MTP_PATH`, `RWKV_MTP_K` and `RWKV_MTP_STATS`.
- `--mtp-max-batch-size` sets the inclusive active-row limit for a pure decode group (1–128, default 32). At the default, 33 rows use regular decode and MTP becomes eligible again at 32. The scheduler limit `--decode-batch-size` is independent. For 128 rows set `--decode-batch-size 128 --mtp-max-batch-size 128`. WKV prefixes alone need 8 GiB at K=3 for that batch.
- `--mtp-k` sets draft depth (1–8, default 3). Only the first three depths were trained. Keep GPU embedding, FP16 WKV and hybrid scheduling. Mixed prefill, adapters or `RWKV_HYBRID_VARLEN=0` use regular execution. Draft history starts cold after membership changes or cache restore.
- `--cmix-sparse on` aliases the default `no-fc` and logs `cmix_sparse=no-fc`. Sparse dispatch depends on row count and weight type. Use `--cmix-sparse off` for dense baselines.
- `--mtp-stats` reports each uninterrupted decode segment. Both backends count `tokens = batch × sweeps + accepted`. Warmup can produce short records. The original sampler uses full main logits. Verification rounding can change near ties.
- Enable `RWKV_DECODE_STATS=1` on both servers. Divide total tokens by total seconds from `[decode-request]` to include scheduling, shrinking batches and state export while excluding prefill. For steady full batches, use `[decode-window]` records matching the target batch size. Timing restarts on membership changes and uses synchronized sampling boundaries after 16 initial passes. Sum tokens and seconds separately across matching windows before dividing.

**Dense regression** runs before starting the server. For HIP use the device environment below and set BUILD to build-hip. The two RWKV_TEST variables only supply test fixtures. The HTTP test starts its own servers to check 32/33, dynamic loading at 2/3 and ignored legacy variables. With ample VRAM replace `--default-limit` with `--large` for 128 rows.

```bash
BUILD=build-mtp
export RWKV_TEST_MODEL_PATH="$MODEL" RWKV_TEST_MTP_PATH="$MTP"
export RWKV_GPU_EMBEDDING=1
"$BUILD/test/rwkv_mtp_batch_test" --default-limit
python3 test/e2e/mtp_cli_test.py --server "$BUILD/rwkv_lighting_cuda" --model "$MODEL" --mtp-path "$MTP"
```

<a id="strict-batch-parity"></a>

### Strict batch parity on CUDA and HIP

Pass `--strict-batch-parity` at startup for an unquantized base model. This applies to direct and dynamic loading. It defaults to off. Using `--cmix-sparse off` alone keeps the fast dense path. Strict mode disables sparse FFN automatically and rejects explicit `--cmix-sparse on` or `no-fc`. Check for `cmix_sparse=off strict_batch_parity=on` in the startup log.

Use `BUILD=build-mtp` or `BUILD=build-hip` with the device environment and model paths for that backend. Strict mode can reduce throughput. Omit the flag for default performance measurements.

```bash
"$BUILD/rwkv_lighting_cuda" --model-path "$MODEL" --strict-batch-parity \
  --vocab-path assets/rwkv_vocab_v20230424.txt --host 127.0.0.1 --port 18000
```

Add `--wkv32` for ordinary decoding with FP32 state. For K=3 MTP use `--mtp-path "$MTP" --mtp-k 3` with FP16 WKV. Compare main-model logits for identical input histories on the same device, build and WKV precision. This does not cover cross-device or cross-precision comparisons, adapters or random sampling.

CUDA fixes K partitioning and FP32 accumulation order for linear and FFN projections. HIP uses fixed 32-row hipBLAS tiles, pads the tail, disables atomic reductions and aligns LayerNorm reductions across prefill, decode and verification. Both backends use the same FP32 WKV update order for single and multiple rows in strict mode.

Stop the server before running these model tests. The batch test repeats a 16-token prompt and compares every logit in every row at BS=4, 8, 16 and 32 against BS=1. The 512 steps include the first prediction after prefill. MTP tests require the sidecar and check for zero relative L2 error in strict mode. The `--default-limit` run probes the first, middle and last of 32 rows.

```bash
cmake --build "$BUILD" --target rwkv_dense_projection_test rwkv_dense_batch_parity_test \
  rwkv_mtp_test rwkv_mtp_batch_test -j 8
export RWKV_TEST_MODEL_PATH="$MODEL" RWKV_TEST_MTP_PATH="$MTP"
"$BUILD/test/rwkv_dense_projection_test"
"$BUILD/test/rwkv_dense_batch_parity_test" 512
"$BUILD/test/rwkv_dense_batch_parity_test" --wkv32 512
"$BUILD/test/rwkv_mtp_test" --strict-batch-parity
"$BUILD/test/rwkv_mtp_batch_test" --strict-batch-parity --default-limit
```

<a id="mtp-hip"></a>

## OpenMOSE MTP on ROCm / HIP

This example targets MI250 (gfx90a). Adjust the GPU index, architecture and ROCm paths for your device. Use the same G1l weights and HTTP protocol as CUDA. Set `RWKV_HIP_GPU_EMB=1` and keep `RWKV_HIP_VARLEN` and `RWKV_HYBRID_VARLEN` enabled.

```bash
MODEL=/path/to/rwkv7-g1l-7.2b-20261031-ctx34304.pth
MTP=/path/to/7.2-mtp.safetensors
export HIP_VISIBLE_DEVICES=0 RWKV_HIP_GPU_EMB=1
export LD_LIBRARY_PATH="/opt/rocm/lib:/usr/local/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
cmake -S . -B build-hip -G Ninja -DRWKV_GPU_BACKEND=HIP -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CXX_COMPILER=/opt/rocm/llvm/bin/clang++ -DCMAKE_HIP_COMPILER=/opt/rocm/llvm/bin/clang++ \
  -DCMAKE_HIP_COMPILER_ROCM_ROOT=/opt/rocm -DCMAKE_HIP_ARCHITECTURES=gfx90a \
  -DCMAKE_PREFIX_PATH=/opt/rocm -DRWKV7_FAST_BUILD_TESTS=ON
cmake --build build-hip --target rwkv_lighting_cuda rwkv_mtp_attention_test rwkv_mtp_test rwkv_mtp_batch_test -j 8
RWKV_TEST_MODEL_PATH="$MODEL" RWKV_TEST_MTP_PATH="$MTP" \
  ctest --test-dir build-hip -R '^rwkv_mtp(_attention|_batch)?_test$' --no-tests=error --output-on-failure
./build-hip/rwkv_lighting_cuda --model-path "$MODEL" --chunk-load --cmix-sparse off \
  --mtp-path "$MTP" --mtp-max-batch-size 32 --mtp-k 3 --mtp-stats \
  --vocab-path assets/rwkv_vocab_v20230424.txt --host 127.0.0.1 --port 18000 \
  --state-db-path build-hip/mtp.db
```

Reuse the [single-row request and statistics above](#mtp). Restart to change K. For this model, `gpu_emb_mib=512` confirms GPU embedding residency. On MI250, `--cmix-sparse on` enables sparse FFN down projection for FP16 G1l with BSZ 1–8 or single-sequence MTP K=1–8. At K=3, set `RWKV_HIP_GRAPH_LOG=1` to check for `verify_rows=4`. Compare with `RWKV_HIP_DECODE_GRAPH=0` for eager execution. See [HIP implementation](mtp.md#hip).

## Run on Windows

```powershell
cd .\build\bundle
$env:PATH = "$PWD\lib;$env:PATH"
.\rwkv_lighting_cuda.exe `
  --model-path C:\models\model.pth `
  --vocab-path .\rwkv_vocab_v20230424.txt `
  --host 127.0.0.1 `
  --port 8000
```

## Dynamic model loading

By default, `--model-path` remains the path to one `.pth` or `.rwkvq` file and the original
single-model startup behavior is unchanged. To load models on demand, make it a
directory and add `--enable-dynamic-loading`:

```bash
./build/rwkv_lighting_cuda \
  --model-path /path/to/models \
  --enable-dynamic-loading \
  --chunk-load \
  --vocab-path /path/to/rwkv_vocab_v20230424.txt
```

The directory's top-level `.pth` and `.rwkvq` files are exposed by `GET /v1/models`; their
file names without the extension are the model IDs. The response identifies the current
`loaded` model and every `available` model. Load or switch models explicitly:

```bash
curl -sS -X POST "http://127.0.0.1:8000/v1/model/load" \
  -H "Content-Type: application/json" \
  --data '{"model":"rwkv7-g1i-7.2b-20260805-ctx16384"}'
```

Inference requests always use the already loaded model: their `model` field is
kept only for OpenAI compatibility and does not trigger a load or switch.
Concurrent inference shares that loaded model. Different load requests are FIFO
queued; a switch waits for active inference to finish, releases the old model
from VRAM, and then loads the selected model.

## Standalone state tuning (CUDA)

With `RWKV7_STATE_TUNING=ON` (the default for CUDA builds), the standalone
`rwkv_state_tune` binary trains only `blocks.N.att.time_state` from JSONL rows
of the form `{"text":"..."}`, or `{"segments":[{"text":"...","train":false}, ...]}`
to compute loss only on selected segments such as assistant replies:

```bash
./build/rwkv_state_tune \
  --model /path/to/model.pth \
  --data /path/to/train.jsonl \
  --output ./state_output \
  --ctx 512 \
  --chunk 128 \
  --epochs 1 \
  --max-steps 10000 \
  --lr 0.0005 \
  --lr-final 0.0005 \
  --warmup-steps 10 \
  --save-every 100 \
  --batch-size 8
```

Training uses the independent native BF16 backbone and rejects quantized base
weights. A row exceeding `--ctx` prediction positions is rejected. `--chunk` controls checkpoint/recompute length with reverse state
gradient propagation. `--batch-size N` accumulates N variable-length samples
per optimizer update. Checkpoints contain only state tensors and can be uploaded to the
existing inference backend. See the [State Tuning guide](../src/state_tuning/README.md) for masked
`segments` format and implementation details.

## MiSS adapter tuning and serving

The same build also provides `rwkv_miss_tune`. It freezes the base model and
trains only MiSS `D[out,rank]` matrices for the selected attention and FFN
linears. The trainer supports chunked state passing, gradient accumulation,
periodic resumable checkpoints, and a separate inference export:

```bash
./build/rwkv_miss_tune \
  --model /path/to/model.pth \
  --data /path/to/train.jsonl \
  --output ./miss_output \
  --vocab ./assets/rwkv_vocab_v20230424.txt \
  --rank 16 --alpha 16 --targets all \
  --ctx 4096 --chunk 1024 --batch-size 8 --epochs 1 \
  --lr 0.0001 --lr-final 0.00001 --warmup-steps 10 \
  --save-every 100 --wkv_tape
```

Register or upload `miss_output/adapter-final.pth` (or a checkpoint's
`training.pth`) through `POST /v1/adapters`, then add
`adapter_id` and optional `adapter_version` or `adapter_scale` to a generation
request. Registration validates the package in CPU RAM; its complete weights
are uploaded to GPU once on the first request. See the
[MiSS guide](../src/miss/README.md) for checkpoint/resume, package identity,
cache budgets, profiling, and validation.

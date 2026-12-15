# Continuous batching

[简体中文](continuous-batching.zh-CN.md) · [Run the server](run.md)

The inference server runs one persistent scheduler for the loaded model on its CUDA or HIP device. Use independent backend processes for multiple devices. Dynamic model switching waits for requests holding the current model before releasing it.

```bash
./build/rwkv_lighting_cuda \
  --model-path /path/to/model.pth \
  --vocab-path assets/rwkv_vocab_v20230424.txt \
  --chunk-size 128 --decode-batch-size 64
```

`--decode-batch-size` limits active decode rows across all requests and adapters. It defaults to 64 and must be positive. Rows wait for free slots and a large request can enter in several groups. Prefill admission still uses its own GPU-memory limit. Model weights, queued state, prefix-cache entries, adapters and workspace also consume memory.

## Scheduler and state

- Each round admits ready rows, runs at most one prefill chunk, then advances active decode rows. Long prompts are split across rounds.
- Base, MiSS and NoRA rows share a model forward pass. Adapter leases, scales and initial state remain bound to each row.
- Sampling parameters, random state, repetition history, stop settings and output buffers are maintained per row. Rows originating in one HTTP request inherit its generation parameters.
- State, logits and sampling history move when batch membership changes. Finished rows release their slots for waiting rows.
- EOS is excluded from saved recurrent state. The final emitted token, including one that completes a stop string or reaches the length limit, advances state before export.
- Request workers run network callbacks. A slow SSE consumer can yield its slot and later resume from saved recurrent and sampling state. Cancellation removes the request's rows at a scheduler step boundary.

See the [engine module map](../src/README.en.md#inference-engine). Follow [Scheduler::loop](../src/inference/engine_modules/scheduler.cpp) for admission and scheduling, [slots.cpp](../src/inference/engine_modules/slots.cpp) for slot ownership and [hybrid.cpp](../src/inference/engine_modules/hybrid.cpp) for mixed batches.

## Verify and benchmark

```bash
ctest --test-dir build \
  -R 'rwkv_(sampler|inference_engine|prompt_cache|continuous_batching)_test' \
  --output-on-failure

python test/e2e/string_stop_http_test.py --url http://127.0.0.1:8000

python tools/bench_continuous_http.py \
  --urls http://127.0.0.1:8000 http://127.0.0.1:8001 \
  --tokens 256 --repeats 3 --output build/continuous-benchmark.json
```

The benchmark tests 1, 8 and 32 concurrent single-row requests and one 64-row request. It generates a fixed number of tokens per row and reports median end-to-end throughput, including queueing, prefill and HTTP overhead. Compare identical model and server settings. For text-by-text regression, `--cmix-sparse off` avoids variation from the default sparse FFN reductions. Different batch shapes can still change floating-point rounding.

See [benchmarks](benchmark.md) for recorded measurements.

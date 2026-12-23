# Source layout

[简体中文](README.md) · [Project README](../README.md)

| Directory | Responsibility |
|---|---|
| `app/` | Training CLI and inference server entry points. Shared CLI logic lives in `tune_modules/`. |
| `training/` | Training orchestration, chunk and tape lifetimes, adapter parameters and optimizer calls. `adapter_checkpoint.cpp` handles resume and export. |
| `model_train/bf16/` | BF16 RWKV model and block forward/backward execution, CUDA training kernels and workspace layout. |
| `../hip/model_train/bf16/` | HIP model and block execution, including WKV workspace sizing. |
| `../hip/bf16/` | HIP BF16 GPU primitives, backward operators, loss and optimizer kernels. |
| `../cuda/modeling_rwkv7/`, `../hip/modeling_rwkv7/` | Model weight loading, forward execution, state management and inference kernels. |
| `io/` | PTH archives, tensors and fingerprints. The BF16 loader streams frozen weights, the state reader/writer handles state PTHs, and the adapter writer encodes adapter archives. |
| `miss/`, `nora/` | Adapter algorithms and their inference and BF16 training kernels. |
| `state_tuning/` | Dataset parsing and State Tuning documentation. |
| `inference/` | Inference engine, tokenizer and sampler interfaces. |
| `server/` | Inference HTTP API, routing, caches and resource management. |
| `online_rl/`, `*_tune_server/` | Shared online training service and mode-specific entry points. |
| `utils/` | Tokenization, sampling and related primitives. |

## Inference engine

[rwkv_inference_engine.cpp](inference/rwkv_inference_engine.cpp) initializes the engine, creates the scheduler on demand and reports workspace usage. [Scheduler types](inference/engine_modules/scheduler.hpp) are private to the engine. Callers use the [public API](../include/rwkv/inference/rwkv_inference_engine.hpp).

| Code | Responsibility |
| --- | --- |
| [generation](inference/engine_modules/generation.cpp) · [prompt](inference/engine_modules/prompt.cpp) | Single, batch and streaming entry points, prompt formatting and tokenization |
| [prompt_cache](inference/engine_modules/prompt_cache.cpp) | Prefix lookups and transfers of state and logits between host and device |
| [request](inference/engine_modules/request.cpp) · [scheduler](inference/engine_modules/scheduler.cpp) | Request submission and callbacks on caller threads, admission and group scheduling on the GPU worker |
| [prefill](inference/engine_modules/prefill.cpp) · [slots](inference/engine_modules/slots.cpp) | Prefill batching, workspace reclamation, slot growth and state migration |
| [hybrid](inference/engine_modules/hybrid.cpp) · [decode](inference/engine_modules/decode.cpp) | Mixed prefill/decode, MTP verification, sampling, stop conditions and legacy decode |
| [Sampler](inference/rwkv_sampler.cpp) · [CUDA](utils/sampling.cu) · [HIP](../hip/sampling.hip) | Per-row sampling, FP16 presence and count histories, and RNG state. See the [long-decode check](../docs/sampling.md). |
| [json_schema_constraint](inference/json_schema_constraint.cpp) | JSON Schema constrained decoding byte DFA (implements `TokenConstraint`, independent of HTTP routing) |

## Training CLI

[rwkv_tune.cpp](app/rwkv_tune.cpp) invokes the parser, launches ranks when needed and starts the training session. [app/CMakeLists.txt](app/CMakeLists.txt) shares `rwkv_tune_data` across State, MiSS, NoRA and their `_dp` variants. Each target compiles mode-specific sources separately. See the [executor modules](training/README.md#executor-layout) for lower-level execution.

| Code | Responsibility |
| --- | --- |
| [options](app/tune_modules/options.cpp) · [session](app/tune_modules/session.cpp) | Argument validation, setup, epoch loop and asynchronous prefetch |
| [batch](app/tune_modules/batch.cpp) · [micro_batches](app/tune_modules/micro_batches.cpp) | Map JSONL segments to tokens, weights and labels, then group by order or length |
| [step](app/tune_modules/step.cpp) · [distributed](app/tune_modules/distributed.cpp) | Backward pass and optimizer updates. Only `_dp` targets compile rank partitioning and gradient reduction |
| [checkpoint](app/tune_modules/checkpoint.cpp) · [metrics](app/tune_modules/metrics.cpp) | Resume, periodic saves, final export, progress and JSONL metrics |

## Build and dependencies

`src/CMakeLists.txt` assembles inference targets. With `RWKV7_STATE_TUNING` enabled, `training/CMakeLists.txt` builds the training library and `app/CMakeLists.txt` adds training CLIs. CLIs and online services call the executor, which runs the model's forward and backward passes and invokes GPU operators.

The `rwkv_bf16_training` static library exports the `rwkv::training` target. Training and inference compile the common I/O and tokenizer sources they use. Both reuse WKV state-passing implementations under `cuda/` or `hip/`. For a HIP build, CMake marks shared training GPU sources as HIP where needed. Public BF16 training headers live in `include/rwkv/bf16_training/`.

See the [training guide](training/README.md) for precision, weight loading, dataset format and numerical tests.

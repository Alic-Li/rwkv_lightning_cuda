# Source layout

[简体中文](README.md) · [Project README](../README.md)

| Directory | Responsibility |
|---|---|
| `app/` | Executable entry points. `rwkv_tune.cpp` shares argument parsing and the training loop across State, MiSS and NoRA. `rwkv_fast_server.cpp` starts the inference service. |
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

## Build and dependencies

`src/CMakeLists.txt` assembles inference targets. With `RWKV7_STATE_TUNING` enabled, `training/CMakeLists.txt` builds the training library and `app/CMakeLists.txt` adds training CLIs. CLIs and online services call the executor, which runs the model's forward and backward passes and invokes GPU operators.

The `rwkv_bf16_training` static library exports the `rwkv::training` target. Training and inference compile the common I/O and tokenizer sources they use. Both reuse WKV state-passing implementations under `cuda/` or `hip/`. For a HIP build, CMake marks shared training GPU sources as HIP where needed. Public BF16 training headers live in `include/rwkv/bf16_training/`.

See the [training guide](training/README.md) for precision, weight loading, dataset format and numerical tests.

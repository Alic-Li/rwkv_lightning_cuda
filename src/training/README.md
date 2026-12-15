# Native BF16 training backbone

`rwkv_state_tune`, `rwkv_miss_tune`, and `rwkv_nora_tune` share the entry point
[`src/app/rwkv_tune.cpp`](../app/rwkv_tune.cpp) and link `rwkv_bf16_training`
(`rwkv::training`), independently of `rwkv7_fast_backend_core`.
This directory owns training orchestration and the training library build;
see [the source layout](../README.en.md) for model, kernel and I/O ownership. The existing
FP16 inference backend remains unchanged and serves base or offline-merged
checkpoints directly, while accepting BF16 state files. The legacy FP16 training sidecar has been removed. The layer forward/reverse
implementations preserve its execution order; the linear, normalization, mixing and activation primitives
implement the same RWKV ordering with BF16 inputs and outputs.

## CLI and resume

The [CLI module map](../README.en.md#training-cli) covers the single-device and
data-parallel binaries. [Session](../app/tune_modules/session.cpp) owns the
epoch loop. While one batch trains, [BatchReader](../app/tune_modules/batch.cpp)
may already be reading the next one. [Checkpoint](../app/tune_modules/checkpoint.cpp)
saves the consumed batch's `end_row`, including skipped JSONL records. Resuming
from the reader's live cursor would skip prefetched samples. The
[batch test](../../test/training/tune_batch_test.cpp) checks this boundary,
EOS and RKL alignment, context limits and micro-batch grouping.

## Executor layout

The [public API](../../include/rwkv/bf16_training/executor.hpp) is shared by
offline training and online RL. [executor.cpp](executor.cpp) routes calls
through a private [workspace](executor_modules/executor_impl.hpp). Each module
is compiled separately into `rwkv::training`.

| Module | Responsibility |
| --- | --- |
| [workspace](executor_modules/workspace.cpp) | Own device buffers and pinned staging slots, synchronize transfers and reset recurrent state |
| [tape](executor_modules/tape.cpp) | Allocate storage behind the block tape views shared by training and decoding |
| [activation_cache](executor_modules/activation_cache.cpp) | Size the window pool and bind full, selective or replay tapes |
| [forward](executor_modules/forward.cpp) | Run single-lane forward, prefill single or packed lanes with optional frozen features, read logits and score tokens |
| [chunk_plan](executor_modules/chunk_plan.cpp) | Validate inputs, align targets and metadata, and pack samples into lanes without updating device state |
| [window_backward](executor_modules/window_backward.cpp) | Plan windows, save boundaries, replay in reverse window order and reduce state gradients |
| [output_head](executor_modules/output_head.cpp) | Select active rows, tile the output head and compute CE, span RKL and RL gradients |
| [batch_decoder](executor_modules/batch_decoder.cpp) | Manage rollout rows, snapshots, sampling and CUDA Graphs independently of the training workspace |
| [profile](executor_modules/profile.cpp) | Aggregate window and span counters for `RWKV_PROFILE_SUMMARY` |

Both backward entry points feed the same replay path. A chunk's targets,
weights and optional metadata refer to the next token, while its document
start flags refer to the input token. The
[chunk planner test](../../test/training/executor_chunk_plan_test.cpp)
checks this alignment without loading a model.

## Precision

- Frozen model weights, embeddings, activations, shifts, dLogits, dX, MiSS
  forward D and intermediate sequence gradients: BF16 throughout training.
- GEMM accumulation, reduction, normalization statistics, loss, WKV recurrent
  state and its adjoints: FP32.
- Trainable master state/D, accumulated parameter gradients and optimizer
  moments: FP32. Base dW is never computed.
- No loss scaling is used or exposed in the CLI. Token-weighted mean loss and
  gradients remain normalized across all samples/chunks. Resume requires the
  current checkpoint configuration exactly; legacy fields are not migrated.

WKV is **not forked here**. CUDA directly compiles and calls
[`cuda/modeling_rwkv7/training/wkv/rwkv7_statepassing_clampw.cu`](../../cuda/modeling_rwkv7/training/wkv/rwkv7_statepassing_clampw.cu) and
[its shape helper](../model_train/bf16/rwkv7_statepassing_clampw.cpp), selecting
`IoType::BF16`. HIP uses the existing corresponding HIP operator. The shared
operator retains its FP16 specialization, but training execution only selects
BF16. Its standalone interface is `include/rwkv/runtime/rwkv_training_wkv.hpp`;
the inference backend does not include it.

## Loading and memory

The loader always opens the PTH archive in streaming mode. It loads one tensor
at a time, in layer order, using two bounded 8 MiB pinned buffers. Native BF16
storage is copied directly. FP32 or FP16 *input archives* are converted directly
to BF16 before H2D; there is no FP16 model/activation copy in the training path
and no full-model FP32 host allocation. Noncontiguous or malformed base tensors
are rejected explicitly. FFN value weights are transposed on GPU with at most
one tensor of temporary GPU storage. The normalized BF16 embedding lookup table
remains in CPU RAM (512 MiB for the 7.2B model). `--chunk-load` remains accepted;
streaming is now unconditional. Quantized base archives are inference-only.

## Chunk training and artifacts

`--batch-size` samples are accumulated before each update; `--micro-bsz` of them
run together as packed lanes (rows concatenated without padding, per-lane
offsets for token shift and WKV). `--chunk` bounds activation tapes per lane. WKV tape sharing across layers through recomputation is always enabled;
`--wkv_tape` is accepted as a compatibility no-op.
WKV state, attention/FFN shifts and their adjoints pass between chunks without
detaching; v_first gradients propagate between layers. All samples/chunks finish
before the optimizer updates parameters.

State exports (`state-step-*.pth`, `state-final.pth`) contain BF16
`blocks.N.att.time_state` in `[H,V,K]` layout. State master parameters remain
FP32 while training. As before, these state-only PTHs do not include optimizer
state and are not resumable optimizer checkpoints.

MiSS exports `adapter-final.pth` with BF16 `D[out,rank]` and embedded MiSS metadata
(`dtype=bfloat16`). Resumable directories remain
`checkpoint-N/{checkpoint.json,training.pth}`; master D, gradients, Adam moments
and initial state remain FP32 for exact resume. The configuration identifies
`training_dtype=bfloat16`. FP16-backbone checkpoints are rejected for BF16 exact
resume instead of silently changing the numerical model.

The inference server accepts BF16 state exports and supports registering [MiSS](../miss/README.md) and [NoRA](../nora/README.md) inference packages at `POST /v1/adapters`. To deploy a standalone checkpoint with an adapter baked in, use [`rwkv_peft_weight_merge`](../../docs/peft-weight-merge.md).

## JSONL datasets and training objectives

The standalone State, MiSS and NoRA CLIs, including the data-parallel variants, accept one JSON object per line. Use `{"text":"..."}` for standard next-token training on the whole row. To mask prompt tokens or choose an objective per segment, use `segments`.

```json
{"segments":[{"text":"User: Hi\n\nAssistant:","train":false},{"text":" Hello!","train":true,"weight":1.0}]}
```

| Segment field | Effect |
|---|---|
| `text`, `train` | Required string and boolean. Each segment is tokenized separately. Masked segments remain in context. |
| `weight` or `advantage` | Optional aliases for the same signed value. Positive values weight SFT cross-entropy, zero masks the segment, and negative values apply soft Unlikelihood with loss `abs(weight) * p(target)`. The default weight is 1. |
| `teacher_logp` | Optional nonpositive teacher log probability summed over the segment's text span. With a positive weight, training uses Reverse-KL. Set the per-token advantage clip with `--rkl-clip` (default 2 nats). If a span crosses a chunk or output-head tile, the trainer divides the teacher log probability over its tokens. |
| `end_target: 0` | Adds EOS supervision at the next position after a nonempty trained segment. That position must exist and be masked. |

The initial token has no preceding token to predict it. A row with more than `--ctx` prediction positions fails validation before trailing masked positions are removed. Split oversized rows into appropriate context buckets before training.

## Validation

`rwkv_bf16_training_test` checks native WKV finite differences and chunk adjoints,
BF16 normalization backward, and tiny softmax gradients at a 262144-token batch
normalizer without loss scaling. `tools/check_miss.py` checks BF16 full-model
PyTorch gradients, all six targets, shared tapes, chunk/accumulation consistency,
loss decrease, exact BF16 checkpoint resume/export, and streamed source
conversion. CUDA is exercised locally; HIP execution requires
an AMD GPU and must not be inferred from CUDA results.

NoRA-init shares the trainer and chunk executor. See [NoRA](../nora/README.md) for random A initialization, both-factor gradients, checkpoint layout and launch examples.

## Multi-GPU data parallel training

Linux builds with NCCL (CUDA) or RCCL (HIP) also provide `rwkv_state_tune_dp`,
`rwkv_miss_tune_dp`, and `rwkv_nora_tune_dp`. `--devices 0,1,2,3` launches one
process per GPU; `--batch-size` remains global and `--micro-bsz` is per GPU.
Gradients are summed after normalization by the global trained-token count.
Boundary checkpoints are reserved once and reused to stabilize VRAM usage.
See [NCCL/RCCL multi-GPU training](NCCL_DP.en.md) for build options, launch examples, checkpoint
semantics, profiling, and the multi-GPU acceptance test.

# Persistent BF16 online RL servers

English | [简体中文 / full API examples](online-rl.zh-CN.md)

Online RL supports three modes, one server each, all with the same HTTP API:

| Mode | Server | Trains | Frozen | Default port |
|---|---|---|---|---|
| MiSS | `rwkv_miss_tune_server` | MiSS `D` | initial state | 8848 |
| State | `rwkv_state_tune_server` | initial `time_state` | adapter (MiSS or NoRA) | 8849 |
| NoRA | `rwkv_nora_tune_server` | NoRA A/B factors | initial state | 8850 |

All three accept a cold-start adapter and state, retain Adam in memory, and share one
BF16 backbone between actor snapshots and the learner within each process.
`/health` reports `mode` as `miss`, `state` or `nora`. NoRA uses NoRA-init (random
column-normalized A, zero B) and requires `alpha/rank = 1`; see
[NoRA-init](../src/nora/README.md). Each process loads its own backbone. Choose one
for each training run.
The original inference server and training CLIs remain separate.

## Build or use a release

From the source checkout, with the project's CUDA and Drogon dependencies installed:

```bash
cmake -S . -B build -G Ninja -DRWKV7_STATE_TUNING=ON
cmake --build build --parallel 2 --target rwkv_miss_tune_server rwkv_state_tune_server rwkv_nora_tune_server
```

GitHub Actions builds and packages all three servers on Linux and Windows with CUDA
12.9 and 13.2. Extract the entire release directory, including runtime libraries,
`rwkv_vocab_v20230424.txt`, `tools/online_rl.py`, and `docs/`. The examples below
run from that directory. For a source build, use `./build/<binary>` and
`--vocab ./assets/rwkv_vocab_v20230424.txt` instead. Always pass the vocabulary
explicitly in a release: the compiled default refers to the build machine.

## Start a server

MiSS (Linux shell):

```bash
./rwkv_miss_tune_server \
  --model /path/to/model.pth \
  --adapter /path/to/adapter.pth --state /path/to/state.pth \
  --vocab ./rwkv_vocab_v20230424.txt \
  --host 127.0.0.1 --port 8848 \
  --chunk 64 --ctx 4096 --max-batch 8 \
  --prefix-cache-capacity "vram:0G,ram:2G" --keep-versions 2 \
  --output ./online-rl-output/miss
```

State (Linux shell):

```bash
./rwkv_state_tune_server \
  --model /path/to/model.pth \
  --adapter /path/to/adapter.pth --state /path/to/state.pth \
  --vocab ./rwkv_vocab_v20230424.txt \
  --host 127.0.0.1 --port 8849 \
  --chunk 64 --ctx 4096 --max-batch 8 \
  --prefix-cache-capacity "vram:0G,ram:2G" --keep-versions 2 \
  --output ./online-rl-output/state
```

NoRA (Linux shell; without `--adapter` it starts from NoRA-init, rank must equal alpha):

```bash
./rwkv_nora_tune_server \
  --model /path/to/model.pth --state /path/to/state.pth \
  --vocab ./rwkv_vocab_v20230424.txt \
  --rank 16 --alpha 16 --targets all \
  --host 127.0.0.1 --port 8850 \
  --chunk 64 --ctx 4096 --max-batch 8 \
  --prefix-cache-capacity "vram:0G,ram:2G" --keep-versions 2 \
  --output ./online-rl-output/nora
```

Windows PowerShell (single-line commands avoid shell-specific continuations):

```powershell
.\rwkv_miss_tune_server.exe --model C:\models\model.pth --adapter C:\models\adapter.pth --state C:\models\state.pth --vocab .\rwkv_vocab_v20230424.txt --host 127.0.0.1 --port 8848 --chunk 64 --ctx 4096 --max-batch 8 --output .\online-rl-output\miss
.\rwkv_state_tune_server.exe --model C:\models\model.pth --adapter C:\models\adapter.pth --state C:\models\state.pth --vocab .\rwkv_vocab_v20230424.txt --host 127.0.0.1 --port 8849 --chunk 64 --ctx 4096 --max-batch 8 --output .\online-rl-output\state
.\rwkv_nora_tune_server.exe --model C:\models\model.pth --state C:\models\state.pth --vocab .\rwkv_vocab_v20230424.txt --rank 16 --alpha 16 --targets all --host 127.0.0.1 --port 8850 --chunk 64 --ctx 4096 --max-batch 8 --output .\online-rl-output\nora
```

Run only the command for your chosen mode. Omit `--adapter` to initialize MiSS D
at zero, NoRA with NoRA-init (or use no adapter in State mode); omit `--state` for zero initial state.
Cold adapters supply rank/alpha/targets and must match the base model.
`--help` lists all startup flags without loading a model.
No server accepts startup `--lr` anymore. Every `POST /v1/train` request
must supply `learning_rate`; the server has no default or sticky learning rate.

`--ctx` limits complete history; oversized requests are rejected, never silently
truncated. `--chunk` controls checkpoint/recompute blocks without detaching gradients.
The batch limit applies to both rollout and train requests. Prompts of one rollout
request are decoded together as one batch (see below); training samples still run
one after another, and rollout and training share one GPU worker. Prefix snapshots
reside on CPU and are isolated by policy version. The default `--gemm-mode bf16`
uses BF16 Tensor Core GEMMs for both rollout and training, with FP32 accumulation
and reduced-precision reductions disabled. Fixed 32-row tiles are retained to
limit numerical drift, without pedantic accumulation. Different batch/chunk
shapes can introduce BF16 rounding differences, including different samples for
the same seed. `--gemm-mode strict` restores the legacy fixed 32-row, pedantic
path for bitwise comparisons. `--resume DIR` restores a checkpoint (see below);
use the same GEMM mode recorded in its `policy.json` for numerical continuity.

After model loading each backend process reserves both prefix snapshot arenas.
`--prefix-cache-capacity "vram:6G,ram:1G"` configures VRAM L1 and RAM L2.
The default is `vram:0G,ram:2G`. G, M and K are binary units. B specifies bytes.
Zero disables a tier. Each enabled tier must fit at least one snapshot.
New entries use L1 when available. Its least recently used entry moves to L2
under pressure. L2 hits promote to L1, and a full L2 evicts its oldest entry.
Policy versions share capacity and remain isolated by identity. Retirement
invalidates their entries and makes the slots available for reuse.

Each snapshot holds FP32 WKV state, BF16 shifts and FP32 logits, occupying
`L*H*64*64*4 + L*2*C*2 + vocab*4` bytes. Each tier fits a whole number of
snapshots. The arena reserves the full configured byte count including any
remainder. A fixed host digest index, models, requests and training workspaces
also contribute to process memory usage.

`/health.cache` reports `scope`, `eviction_policy`, `capacity`,
`effective_capacity`, `memory_limit_bytes`, `entry_bytes`, `cached_prefixes`,
`used_bytes`, `allocated_slots`, `allocated_bytes`, `free_slots`, `hits`, `misses`,
`evictions`, `retired_prefixes` and `skipped_inserts`. Byte counts describe tensor
storage. `allocated_bytes` includes free slots retained for reuse, so it need not
drop on retirement, but never exceeds the budget. Each `policies[]` item adds
`cache_bytes` and `cache_enabled`. Top-level `reference_cached_prefixes`,
`reference_cache_bytes` and `reference_cache_enabled` expose the reference cache;
while reference is retained, these overlap its policy counters, not extra storage.

Both modes directly reuse `cuda/modeling_rwkv7/training/wkv/rwkv7_statepassing_clampw.cu`: BF16 sequence
inputs/outputs and gradients, FP32 recurrent state and state adjoints. `/health`
reports the GEMM mode, kernel and dtypes. Prefill computes only the final output
head. Checkpoint sweeps and masked-only chunks skip unnecessary output heads,
while all preceding context retains full recurrent/shift backpropagation.
Zero-weight samples and loss-free trailing suffixes skip computation; State
gradients accumulate on GPU. Client metrics include rollout/train/publish times
and training token throughput. CUDA has been validated; HIP numerical and
performance behavior needs separate validation.
`rollout_loss` independently reconstructs the objective from sampled logprobs
and advantages; `loss_abs_error` compares it with the learner loss without
additional GPU work.

GPU memory, estimated from the allocation code (not measured; add about 1 GiB for
the CUDA context). 2.9B assumes 32 layers, C=2560; 7.2B assumes 32 layers, C=4096.

| Part | Formula | 2.9B | 7.2B |
|---|---|---|---|
| BF16 backbone | ~2 bytes/parameter | ~5.8 GB | ~14.4 GB |
| Chunk-boundary checkpoints | `ceil((longest sample-1)/chunk) × (L·H·16 KiB + L·2·C·2 B)` | 20.3 MiB each | 32.5 MiB each |
| ctx 8192, chunk 64 / 128 | | ~2.5 / ~1.3 GiB | ~4.1 / ~2.0 GiB |
| Learner + actor activations | `2 × chunk × L × ~42·C bytes` | ~0.45 GB at chunk 64 | ~0.7 GB at chunk 64 |
| Batched decode, B prompts | `B × L·H·16 KiB` + `B × L × ~42·C bytes` | ~0.8 GB at B=32 | ~1.2 GB at B=32 |
| MiSS rank 16, all targets | ~18 bytes/parameter | ~0.2 GB | ~0.35 GB |

Checkpoints follow the longest sample trained so far, not `--ctx` itself. For long
contexts a larger `--chunk` trades fewer checkpoints for larger activations; at ctx
8192, chunk 128 needs less memory than 64.

## Run the Python loop

Wait for `ready`, then use a second terminal:

```bash
curl http://127.0.0.1:8848/health
uv run --with tqdm python tools/online_rl.py \
  --url http://127.0.0.1:8848 --data /path/to/segments.jsonl \
  --steps 10 --group-size 4 --max-turns 2 --max-tokens 1024 \
  --temperature 1.0 --lr 2e-5 --seed 1234 --timeout 3600 \
  --save --metrics ./miss-online-metrics.jsonl
```

For State use port `8849`, client `--lr 0.01`, and a separate metrics file; for NoRA use port `8850`.
The example client's `--lr` is required and is sent in every train request;
custom loops can schedule that field independently for each optimizer step.
Python needs only `tqdm`;
HTTP uses the standard library. Each JSONL record has this structure:

```json
{"segments":[{"text":"User: question\nAssistant:","train":false},{"text":"reference answer","train":true}]}
```

Both Server and client default to string stops: `</tool_call>`, `</answer>`, and
`\n\nUser:`. The Server's `--max-tokens 1024` is a per-turn safety cap against
runaway repetition, not a target response length. The client inherits both
settings from `/health`. Override the cap with `--max-tokens` (legacy alias:
`--max-new-tokens`) or the strings with `--stop '["</tool_call>", "\n\nUser:"]'`;
`--stop '[]'` explicitly disables stops. The same JSON option configures Server
defaults. Restart an old Server before using the updated client.

The client budgets actual history lengths instead of assuming every turn fills
its cap. A truncated episode keeps its sampled tokens/logprobs and receives no
further replayed observations. Rewards still come from the judge. Metrics include
`finish_reasons`, `matched_stops`, `truncated_samples`, `truncation_reasons`, and
`completed_turns`; the progress bar shows the number of truncated samples.

Nontraining segments are observations; training segments provide reference answers
for generated assistant turns. The default judge is token unigram F1, a plumbing
example rather than a task-specific reward. Replace it with `--judge module:function`;
the callable accepts generated and reference token-ID lists and returns a scalar.
Tool observations are replayed from data; the example does not execute tool calls.
For real tool environments, tokenize each observation separately with `/v1/tokenize`
and append its IDs to the history (never re-tokenize the whole text), keep generated
tokens as returned, and send `turns` with `loss_mask` 0 for the prompt and observations
and 1 for generated turns. A complete multi-turn GRPO skeleton is in the
[Chinese guide](online-rl.zh-CN.md#真实工具环境的多轮示例).

`--steps` counts processed batches, not optimizer updates. Equal group rewards
produce zero advantages and skip Adam. `--smoke` explicitly shortens the prompt
and may inject synthetic advantages; use it only for plumbing tests. Progress and
append-only JSONL metrics report reward mean/std, loss, gradient norm, learning rate,
step, throughput, and cache reuse. Full histories over server `ctx` are skipped.

`--algorithm` selects how group rewards become advantages (default `grpo`):

| Value | Advantage | Effective loss divisor |
|---|---|---|
| `grpo` | `(r - mean) / std` | trained tokens in the batch |
| `dr_grpo` | `(r - mean) · N / (G · max_tokens · turns)` | constant `G · max_tokens · turns` |

`dr_grpo` follows [Dr. GRPO](https://arxiv.org/abs/2503.20783): no std
normalization and no length-dependent normalization. The server always divides
by the batch's trained-token count `N`, so the client multiplies each advantage
by `N / budget`; the net divisor is the constant `budget = group-size ×
max-tokens × turns of the row`. Only the client changes; the `/v1/train` API is
the same. Gradients are typically much smaller than under `grpo` (no 1/std and a
divisor ≥ N), so retune `--lr` upward. Metrics record `algorithm`.

## API and policy lifecycle

All POST bodies are JSON. Use the opaque `policy_version` returned by the server.

| Endpoint | Purpose |
|---|---|
| `GET /health` | Current policy, learner step, published step and limits |
| `POST /v1/tokenize`, `/v1/detokenize` | Convert text to/from token IDs |
| `POST /v1/completions` | Batch prompts; return generated token IDs and aligned FP32 logprobs |
| `POST /v1/logprobs` | Teacher-forced logprobs of token sequences under a policy |
| `POST /v1/train` | One update or one DP part with required `learning_rate`, tokens/turns, loss masks and signed advantages |
| `POST /v1/publish` | Publish the updated actor; optionally export files or a full checkpoint |

Sampling uses plain softmax(logits / temperature); logprobs reflect that temperature.
Use the same temperature for training. Top-k/top-p are not offered: training CE uses
the full tempered softmax, so truncated sampling would no longer match it.

`learning_rate` is required in **every** training request, including the first
request after `--resume`. It must be a finite number in `1e-12..10`; missing or
invalid values return HTTP 400 without an optimizer update. Each request sets
only that step's LR, while Adam moments and the step counter persist. The response
echoes the LR actually used. This lets the client implement warmup or decay using
the current optimizer step without restarting the server. For example:

```python
lr = learning_rate_for_step(health["step"] + 1)
train = call("/v1/train", {"policy_version": version, "learning_rate": lr,
                         "temperature": 1.0, "samples": samples})
```

All prompts of a completions request are prefilled one by one (with the prefix
cache) and then decoded together, one forward per step. Strict mode reproduces
batch=1 logits bit for bit; BF16 Tensor Core mode permits rounding differences.
Row `i` samples from its own random stream seeded by
`(seed, i)`. String stops directly reuse the inference engine's `TextStopMatcher`:
after each token, match only the suffix of generated raw bytes, retaining at most
the longest stop's byte length. Matching spans token/UTF-8 boundaries, excludes
the prompt, is case-sensitive, and resolves overlapping suffixes in request
order. A substring inside a token does not trigger a stop. The matching token
stays in `tokens`, `logprobs`, text and the cached state. Use token IDs for
multi-turn histories.

Omitting stop rules uses Server defaults. `stop: []` disables them, including
token 0. Explicit `stop_token_ids` or `stop_token_sequences` selects the legacy
numeric path instead; combining either with `stop` returns 400, even with empty
arrays. The string list supports up to 16 strings, each 1–256 UTF-8 bytes.
`matched_stop` reports the matched rule.

Each row can generate at most `min(max_tokens, ctx - prompt_length)` tokens.
Reaching that budget returns `finish_reason: "length"`, `truncated: true`, and
`truncation_reason: "max_tokens"` or `"context_length"`. Existing history is never
trimmed; prompts exceeding `ctx` are rejected. A string hit on the last allowed
token takes precedence and returns `finish_reason: "stop"`, `truncated: false`.
`max_tokens: 0` remains prefill-only and is not marked truncated. `/health` exposes
`default_stop` and `default_max_tokens`; a completion's `max_tokens` reports its
effective per-row capacity.

The startup policy stays available as `reference_version` in `/health` and is never
retired. `/v1/logprobs` scores `sequences` under any live policy with the same
forward and reductions as training (`len(tokens)-1` values each), which lets a client
fold a KL penalty against the reference into per-token advantages. The loss is signed-advantage CE normalized
by the number of selected predictable tokens, by default. Token-aligned `behavior_logprobs` (or `old_logprobs`) enable importance
ratios; `ppo_clip_low`, `ppo_clip_high` and `tis_cap` control clipping.
`ref_logprobs` with positive `kl_beta` enables the k3 KL penalty (`kl_exp_cap`
bounds its exponential). Use the sampling temperature for these logprobs.
Group normalization (GRPO or Dr. GRPO) is done by the client; see `--algorithm`.
Masked observations still carry gradients across chunks and turns. Training never
uses inference prefix snapshots. Collect rollouts, judge, train once, publish,
then collect fresh rollouts. With the default `--max-policy-lag 0`, a second update before publication is rejected (409).
See the [full request/response examples](online-rl.zh-CN.md#http-api).

## Split actors and DP adapter learners

A dedicated actor accepts a pinned `policy_version` together with
`continuous: true` for live refill. Check `pinned_continuous` in health first.
Send one prompt per request and use a stable per-generation seed. The decoder
checks the expected version on admission and drains admitted requests before
swapping weights. The response includes `continuous`, `refilled` and
`peak_width`. Historical versions still use the serialized path.

For a logical update spanning multiple DP requests, require
`gradient_accumulation` on all learners. Every rank sends every part in order,
including `samples: []` for empty peers. In addition to regular training fields,
set `policy_step`, `expected_step`, `enforce_rl_metrics: true` and the same
`global_trained_tokens` for the whole update. A two-part example uses
`"accumulation": {"id":"2e2727c1f0174ad28933845f9f071aca","index":0,"count":2}`
followed by index 1. Generate a fresh 32-character lowercase hex ID per update.
Keep all optimizer controls fixed. Normalize advantages before partitioning.

Only the final part reduces gradients, checks the aggregate RL statistics,
clips gradients and runs Adam. Earlier parts report `updated: false` and
`accumulated_tokens`. A fresh first part clears any abandoned gradient.
After a rejected part restart the whole update. On transport failure check all
ranks and the current step before retrying. A missing peer can stall collectives.
Checkpoints store completed updates only. `enforce_rl_metrics` checks IS coverage
against selected **nonzero-advantage** targets and the clipping fraction against
that same count (limit 30%). With KL enabled, reference coverage must match
**all selected** targets, including zero advantages; mean k3 is limited to 0.2.
Expected coverage is independent of whether logprobs were supplied, so missing
active behavior/reference metadata is still rejected before Adam. Final replies
expose `expected_is_tokens` and `expected_kl_tokens` alongside observed counts.
The loss denominator remains all selected predictable tokens (`global_trained_tokens`
for DP); diagnostic counts never rescale the gradient.

Zero-advantage parts are allowed when they contain selected targets. They keep
previously accumulated gradients; a fresh first part still clears abandoned
gradients. If the whole update has zero advantages and no KL term, it returns
`updated: false` without advancing Adam or the step. A zero final part still
commits gradients from earlier nonzero parts exactly once.

`--cache-nora-b` pre-expands the BF16 B factors on dedicated NoRA actors and
frozen references. Memory overhead is four bytes per B element.
`--cache-aligned-prefixes` stores complete recurrent blocks.
For reference scoring, `suffix_head: true` with `score_from` omits output
projection before the first target. Check numeric drift when changing GEMM shapes.

`prefix_tree: true` on `/v1/train` shares aligned, unscored prefixes within
one request for adapter training with `--micro-bsz 1`. It sums fork adjoints
before replaying the shared prefix; no training state survives an update.
It falls back to ordinary backward when the estimated savings are below 20%.
On `/v1/logprobs`, `score_from` is an array of first target indices (one per
sequence, in `[1, len(sequence)-1]`); the response contains only those suffix
logprobs. Scoring can share prefixes without enabling training prefix trees.

### Retain activations across RL chunks

Set `RWKV_RL_TAIL_CACHE_CHUNKS` in the learner environment before startup.
The default (0) keeps the original single-chunk cache. Value 1 reuses that
cache for the last chunk of each eligible replay window. Value 2 also saves
the previous chunk in a separate set of per-layer buffers, including NoRA
latents, incoming shifts, WKV initial states and a separate v_first.

This path needs RL metrics, one unpacked lane, no document boundaries,
stride 1 and a full set of cached layers. Other windows use normal replay.
If the second allocation would breach the VRAM reserve the executor keeps
only the last chunk. Check for `RL penultimate cache ready` in the log.
The extra allocation is about 7.1 GiB per learner on the 7.2B rank-64 model
at chunk 1024. Recheck memory headroom when changing the model or chunk size.
The adapter gradient reduction order and optimizer precision are unchanged.

### CUDA and HIP NoRA continuation decoding

On a dedicated NoRA actor, keep the training PTH in `--model` and optionally add
`--decode-model PATH` with the same PTH for FP16 inference or its W8A16 archive
and source fingerprint sidecar. Use `--cache-aligned-prefixes` with a VRAM-only
cache. Both backbones must fit. CUDA and HIP expose the same option and health fields;
`backbone_loads` is 2 when continuation decoding is enabled. BF16 prefill supplies the first prediction
and every cached block. The decoder imports FP32 WKV and converts the two
shift vectors per layer to FP16. It never writes continuation state back
to the prefix cache.

Sync the learner snapshot before sampling. Check `decode_ready`, `decode_model`
and `policy_version` in health on each actor. Use the same decode configuration
across actors. Send pinned continuous requests with positive generation limits.
This path only serves continuous generation. Keep the returned token IDs
and behavior log probabilities together. The BF16 scoring endpoint measures
a different distribution. Validate drift at the intended temperature and width.

For the 7.2B rank-64 MI250 test we used `RWKV_HIP_ADAPTER_OPT=1`,
`RWKV_ADAPTER_STAGING_MIB=1024` and `RWKV_ADAPTER_GPU_MIB=1600`.
These environment settings are HIP-specific; CUDA does not require
`RWKV_HIP_ADAPTER_OPT`. Budget for the incoming adapter and the previous lease during publication.
Omit `--decode-model` to keep the original BF16 path.

## Save and recover

`--save` in the Python client requests exports on publication. A returned directory
contains `state.pth`, `adapter.pth` when applicable, and `policy.json`. Restarting with
`--adapter <export>/adapter.pth --state <export>/state.pth` restores parameters but
resets Adam and the server step counter. Omit adapter if none was exported.

Publishing with `"checkpoint": true` (implies `save`) also writes `training/`: for
MiSS/NoRA the `rwkv_miss_tune`/`rwkv_nora_tune` checkpoint (FP32 master, gradient, Adam m/v, initial state,
step); for State the FP32 state, Adam m/v and step. Restart with `--resume <directory>`
to continue with the same optimizer state and step; adapter and state default to the
files in that directory. MiSS/NoRA resume checks rank, alpha, targets and the backbone.

External sampling: `/v1/train` checks only `policy_version`, so tokens sampled by
`rwkv_lighting_cuda` with the exported adapter (registered per step through
`POST /v1/adapters`, by path or multipart upload) are accepted. Its kernels are not
bit-identical to this server, and training applies no importance correction, so such
batches are slightly off-policy; compare with `/v1/logprobs` if you rely on it.

The server disables Drogon's default 60-second idle connection timeout for long GPU
jobs. The client's `--timeout` defaults to 3600 seconds. If a request disconnects,
do not blindly retry training: it may already have updated parameters. Check
`/health`; if `step > published_step`, publish that exact step before continuing:

```bash
curl -X POST http://127.0.0.1:8848/v1/publish \
  -H 'Content-Type: application/json' \
  -d '{"expected_step":3,"save":true}'
```

Use `"checkpoint":true` instead of `"save":true` to be able to `--resume` with Adam state.
Replace `3` with the observed step. The client refuses to start with an unpublished
update. After confirming which data rows completed, use `--start-row 4 --steps 7`
to process seven further batches starting at dataset line four; this is an explicit
cursor, not automatic checkpoint recovery. Missing response metrics are not fabricated.
Updating the server executable requires restarting the process.

CI validates compilation, CPU tests, bundled dependencies and relocated `--help`.
Hosted runners have no GPU; GPU training is not exercised there. Local HTTP tests
in `test/training/online_rl_http_test.py` cover all three modes when run with `--modes miss state nora`. `--check-idle-timeout` adds a
75-second silent-connection check per mode.

## Server source layout

`src/online_rl/server.cpp` preserves the public `run()` entry point.
`server_modules/` contains independently compiled implementations shared by the
ordinary and NCCL server targets:

| Module | Responsibility |
| --- | --- |
| `options.cpp` | CLI defaults, parsing and validation |
| `runtime.cpp` | GPU/model lifetime, initialization, health and tokenization |
| `actor.cpp` | Prefill, generation, stop rules and policy scoring |
| `learner.cpp` | Sample validation, gradient accumulation, RL gate and optimizer updates |
| `policy.cpp` | Snapshots, publication and training checkpoints |
| `weight_sync.cpp` | Layout identity, snapshot transport and NoRA factor expansion |
| `prefix_cache.cpp` | Recurrent checkpoint lookup, restoration and storage |
| `continuous_batching.cpp` | Admission, compaction, refill and one decode step |
| `worker.cpp` | Bounded queues and exclusive GPU execution |
| `http.cpp` | Drogon/POSIX transport and route dispatch |

`runtime.hpp` declares the shared state owner; only the worker executes its
mutable GPU operations. HTTP headers stay in `http.cpp`. `actor_decode.hpp`
provides the CUDA/HIP inference-backbone bridge; `hip_actor_decode.hpp` retains
its old internal type alias. This split changes compilation boundaries, not
policy publication or collective ordering.


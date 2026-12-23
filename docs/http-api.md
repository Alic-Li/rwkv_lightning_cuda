# HTTP API examples

The adapter endpoints and generation adapter fields also accept [NoRA-init packages](../src/nora/README.md). Method selection is automatic from the manifest; both A and B count toward cache budgets.

[English](http-api.md) | [简体中文](http-api.zh-CN.md) | [Back to README](../README.md)

This page covers the native inference service. For Launcher Client/Agent control, authentication and backend forwarding, see the [integration guide](../RWKV_Lightning_CUDA_Launcher/docs/integration-guide.en.md).

See the [endpoint reference](../rwkv_lightning_api_doc.en.md) for all request and response fields. The examples below
assume the server is running on port `8000`.
If the server was started with `--password`, pass either a Bearer token header or the `password` field in JSON:

```bash
AUTH_HEADER=() # No server password
# With a server password, replace the line above with:
# AUTH_HEADER=(-H "Authorization: Bearer your-password")
```

Run the examples in Bash after setting `AUTH_HEADER` in the same terminal.
Run the serial endpoint smoke test from the repository root:

```bash
./test/e2e/api_endpoints_test.sh

# Custom host, port, or password:
BASE_URL=http://127.0.0.1:8000 PASSWORD=rwkv7_7.2b ./test/e2e/api_endpoints_test.sh
```

## Service status

Check whether the backend is running, which model is loaded, supported capabilities, active request, and paused requests.

```bash
curl -sS "${AUTH_HEADER[@]}" "http://127.0.0.1:8000/v1/server/status"
```

## Model list

OpenAI-compatible model list endpoint.

```bash
curl -sS "${AUTH_HEADER[@]}" "http://127.0.0.1:8000/v1/models"
```

## Token count

Count tokens for raw text.

```bash
curl -sS "${AUTH_HEADER[@]}" -X POST "http://127.0.0.1:8000/v1/tokens/count" \
  -H "Content-Type: application/json" \
  --data '{"text":"hello RWKV"}'
```

Count tokens for chat messages after applying the backend chat prompt template.

```bash
curl -sS "${AUTH_HEADER[@]}" -X POST "http://127.0.0.1:8000/v1/tokens/count" \
  -H "Content-Type: application/json" \
  --data '{"messages":[{"role":"user","content":"hello"}]}'
```

## Initial state files: upload, list, and delete

See [uploaded states and model compatibility](state-upload-compatibility.md) for tensor requirements and upload lifetime.

Upload a serialized RWKV state first, then pass the returned filename as `state_id`
to a chat request. Uploaded files are validated as PyTorch state archives and
kept in a process-local temporary directory. They are removed explicitly with
the delete endpoint or automatically when the server exits. The upload limit
is 512 MiB. State tensors stored as either PyTorch `bfloat16` or `float32` are
supported; they are converted to the configured WKV runtime precision while
loading.

```bash
curl -sS "${AUTH_HEADER[@]}" -X POST "http://127.0.0.1:8000/v1/state/upload" \
  -F "file=@./state01.pth"
```

The response's `state_id` and `filename` are the original basename without its
extension plus a UUID-v7: `state01.pth` becomes
`state01-01a1086e-6d3a-744f-b79d-7e67754de680`. `original_filename` preserves the
original basename (POSIX and Windows paths are stripped). Repeated uploads of
the same filename get distinct IDs and never overwrite an existing file.
Empty/invalid archives, missing/duplicate layers, invalid shapes/dtypes or
storage ranges return HTTP 400. Use the **returned** ID in generation requests:

```bash
curl -sS "${AUTH_HEADER[@]}" -X POST "http://127.0.0.1:8000/v1/chat/completions" \
  -H "Content-Type: application/json" \
  --data '{
    "messages":[{"role":"user","content":"Continue from the supplied state."}],
    "state_id":"state01-01a1086e-6d3a-744f-b79d-7e67754de680",
    "stream":false,
    "max_tokens":8
  }'
```

Omit `state_id` to use the normal zero-initialized state. All inference
endpoints accept the same string field: `/v1/chat/completions`,
`/v1/batch/completions`, `/translate/v1/batch-translate`, and
`/state/chat/completions`. Every endpoint above also accepts `state_id`
through an `X-RWKV-State-Id` request header instead of the JSON body; conflicting
values across channels return HTTP 400, while repeating the same value is
accepted (`/v1/state/delete` additionally accepts `?state_id=...` in the query
string under the same rule). For a batch
request, the uploaded state is copied
to every batch slot before its prompt is evaluated. On the stateful endpoint,
an explicit uploaded state takes precedence over the cached `session_id`
state for that request, and the resulting state is cached back into the
session afterward. Chat requests carrying `state_id` default to the classic
`User`/`Assistant` prompt without a think prefix, matching typical state-tuning
data. An explicit `think_type` overrides this behavior; `think_type:"none"`
also disables the prefix explicitly.

### List and delete uploaded states

Listing also accepts `POST`; deletion also accepts `POST`. A successful deletion
returns HTTP 200 with `state_id` and `deleted:true`; a missing state returns
HTTP 404 with `deleted:false`. Missing or conflicting IDs return HTTP 400.
Listing returns `object:"list"` and a `data` array containing `state_id`,
`filename`, `original_filename`, `size_bytes` (file bytes), `tensor_count`,
`layers`, `heads`, `head_size`, `created` (Unix seconds), `created_ms` (Unix
milliseconds), and `uploaded_at` (RFC 3339 UTC, e.g. `2026-10-05T08:30:00.123Z`).
The upload response contains the same fields. Lists are newest first by
`created_ms`, with ID ordering for ties.
These files are separate from the session cache managed by `/state/status`
and `/state/delete`.

```bash
curl -sS "${AUTH_HEADER[@]}" "http://127.0.0.1:8000/v1/state/list"

curl -sS "${AUTH_HEADER[@]}" -X DELETE "http://127.0.0.1:8000/v1/state/delete" \
  -H "Content-Type: application/json" \
  --data '{"state_id":"state01-01a1086e-6d3a-744f-b79d-7e67754de680"}'
```

When `--password` is enabled, use an `Authorization: Bearer ...` header for the
multipart upload request.

## MiSS adapter lifecycle and request fields

Register a server-side PTH path or upload a local PTH using multipart form data.
Both `adapter-final.pth` and new checkpoint `training.pth` files are supported.
Legacy two-file inference directories also work. Registration returns
`{"adapter_id":"task-a","version":"<content SHA-256>"}`. Registration
validates and caches the package in CPU RAM; it does not upload weights to GPU.

```bash
curl -sS "${AUTH_HEADER[@]}" -X POST "http://127.0.0.1:8000/v1/adapters" \
  -H "Content-Type: application/json" \
  --data '{"adapter_id":"task-a","path":"/absolute/path/miss_output/checkpoint-100/training.pth"}'

curl -sS "${AUTH_HEADER[@]}" -X POST "http://127.0.0.1:8000/v1/adapters" \
  -F 'adapter_id=task-a' -F 'file=@miss_output/adapter-final.pth'

curl -sS "${AUTH_HEADER[@]}" "http://127.0.0.1:8000/v1/adapters"
```

All generation endpoints accept `adapter_id`, optional `adapter_version`, and
optional `adapter_scale`. The first request uploads the complete adapter to the
GPU; prefill and decode reuse it without per-layer or per-token transfers.

New PTH files carry their manifest inside the archive. Old training checkpoints
need the sibling `checkpoint.json`; for remote upload add
`-F 'metadata=@miss_output/checkpoint-100/checkpoint.json'` alongside the PTH.
Upload staging files are removed after registration; only D in its declared BF16/FP16 precision remains cached; BF16 D is converted once in pinned staging on GPU admission.
Use bearer-header authentication for multipart uploads when password protection
is enabled. HTTP request-body limits also apply to uploaded checkpoint files.

```json
{
  "adapter_id": "task-a",
  "adapter_version": "sha256-content-version",
  "adapter_scale": 1.0
}
```

Omit `adapter_version` to bind the latest registered version at request
admission. `adapter_scale` is the absolute effective scale override. Stateful
sessions are isolated by base-model lifetime, adapter content version, scale,
initial state, and WKV precision, so an incompatible cached state is rejected.
Deletion removes the registration while existing request handles remain valid.
It does not remove files on disk. Omit `adapter_version` to delete every version
of the ID, or include it to delete only that version. The response is
`{"deleted":true}`, including when the ID or version does not exist. Deleting
the latest version falls back to the most recently registered remaining version:

```bash
curl -sS "${AUTH_HEADER[@]}" -X DELETE "http://127.0.0.1:8000/v1/adapters" \
  -H "Content-Type: application/json" \
  --data '{"adapter_id":"task-a"}'
```

The `data` array contains `id`, `version`, and `manifest` for each registered
version. Top-level metrics are `ram_hits`, `gpu_hits`, `gpu_misses`, `uploads`,
`h2d_ms`, `ram_bytes`, `gpu_bytes`, and `gpu_peak_bytes`.
The list response includes RAM/GPU hits, misses, uploads, H2D time, resident
bytes, and adapter GPU peak bytes. Package format and cache-budget details are
in the [MiSS guide](../src/miss/README.md).

## Chat completions

OpenAI-style chat endpoint. Use `stream:false` for one JSON response.

`choices[].finish_reason` is `stop` when a configured stop token is sampled,
and `length` when `max_tokens` is exhausted. Sampling a stop token on the final
allowed step still returns `stop`. Each batch choice has its own reason. SSE
content chunks use `finish_reason:null`; the final chunk has an empty `delta`
and the actual reason, followed by `[DONE]`. Explicit server stop/pause also
uses `stop`. The gateway forwards these values unchanged. This applies to
chat, batch, State chat, and resumed generation; `stop_tokens` remains the
numeric-token stopping mechanism. All generation endpoints additionally support text stops below.

```bash
curl -sS "${AUTH_HEADER[@]}" -X POST "http://127.0.0.1:8000/v1/chat/completions" \
  -H "Content-Type: application/json" \
  --data '{
    "messages":[{"role":"user","content":"Say hello in one short sentence."}],
    "think_type":"fast",
    "stream":false,
    "max_tokens":8,
    "temperature":1.0,
    "top_k":5,
    "top_p":0.3,
    "alpha_presence":0.2,
    "alpha_frequency":0.2,
    "alpha_decay":0.99,
    "stop_tokens":[0,261,24281],
    "chunk_size":1
  }'
```

`think_type` controls the assistant think prefix for chat-message prompts:
`none`, `fast`, `free`, `preferChinese`, `en`, `enShort`/`en_short`, and
`enLong`/`en_long`. `fast` uses a short closed think prefix and does not force
reasoning. The other modes force reasoning by masking tokens `111` and `754`
on the second and third generated tokens. If `think_type` is omitted,
`enable_think:true` or `think:true` maps to `free`; otherwise the default is
`fast`.

Use `stream:true` for SSE chunks. The stream ends with `data: [DONE]`.

```bash
curl -sS "${AUTH_HEADER[@]}" -N -X POST "http://127.0.0.1:8000/v1/chat/completions" \
  -H "Content-Type: application/json" \
  --data '{
    "messages":[{"role":"user","content":"Say hello in one short sentence."}],
    "think_type":"fast",
    "stream":true,
    "stream_options":{"include_usage":true},
    "max_tokens":8,
    "temperature":1.0,
    "top_k":5,
    "top_p":0.3,
    "alpha_presence":0.2,
    "alpha_frequency":0.2,
    "alpha_decay":0.99,
    "stop_tokens":[0,261,24281],
    "chunk_size":1
  }'
```

The final JSON chunk has empty `choices` and the request's `usage`. If you send `model`, use the loaded ID from `/v1/models`. See [text completions, Responses and JSON Schema](../rwkv_lightning_api_doc.en.md#text-completions-and-responses).

## Request stop conditions: token IDs and strings

`/v1/chat/completions`, `/v1/batch/completions`, `/state/chat/completions`,
`/translate/v1/batch-translate`, and `/v1/server/resume` accept either `stop_tokens: [0, ...]` (the existing
numeric-token path) or `stop: ["</tool_call>", "\nUser:"]`. Providing both keys,
even empty or null, returns HTTP 400. `stop` must be an array of non-empty
strings. Omitting both preserves the default token stops; `stop: []` disables
configured stops, including the default token stops.

Text mode checks the suffix of each row's generated decoded bytes after every
token, independently of `chunk_size`. Each row retains at most the longest
stop's byte length, so matches can span tokens and UTF-8 byte boundaries.
Matching is exact and case-sensitive, covers only generated text, and uses
request order if multiple strings match the same suffix. The stop string is
included in output and its tokens count toward generated tokens. A hit on the
last allowed token still reports `stop`.

On a hit, the row finishes immediately with `finish_reason: "stop"` and
`matched_stop: "</tool_call>"` in its choice. SSE flushes that row's pending text
and sends an empty `delta` with these fields immediately, before waiting for
other rows. `matched_stop` is omitted for token stops, cancellation, and length
limits. Translation responses expose these fields in `translations[]`. Dynamic-model
chat and batch routes support the same options. Resume inherits the paused stop
configuration and decoded tail when neither stop key is supplied, including
matching across the pause boundary. An explicit stop key replaces the configuration
and resets that tail. Finished rows stop producing text; the existing fixed-size backend
batch retains their slots until all rows finish.

String-stop request example (omit `stop_tokens`):

```json
{
  "messages": [{"role": "user", "content": "Reply and end with </tool_call>."}],
  "max_tokens": 256,
  "stream": false,
  "stop": ["</tool_call>", "\nUser:"]
}
```

## Batch completions

Generate independent continuations for multiple prompts. Each streamed chunk uses `choices[].index` to identify the slot.

```bash
curl -sS "${AUTH_HEADER[@]}" -X POST "http://127.0.0.1:8000/v1/batch/completions" \
  -H "Content-Type: application/json" \
  --data '{
    "contents":["English: Hello\n\nChinese:","English: Good morning\n\nChinese:"],
    "state_id":"state01-01a1086e-6d3a-744f-b79d-7e67754de680",
    "stream":false,
    "max_tokens":8,
    "temperature":1.0,
    "top_k":5,
    "top_p":0.3,
    "alpha_presence":0.2,
    "alpha_frequency":0.2,
    "alpha_decay":0.99,
    "stop_tokens":[0,261,24281],
    "chunk_size":1
  }'
```

```bash
curl -sS "${AUTH_HEADER[@]}" -N -X POST "http://127.0.0.1:8000/v1/batch/completions" \
  -H "Content-Type: application/json" \
  --data '{
    "contents":["English: Hello\n\nChinese:","English: Good morning\n\nChinese:"],
    "state_id":"state01-01a1086e-6d3a-744f-b79d-7e67754de680",
    "stream":true,
    "max_tokens":8,
    "temperature":1.0,
    "top_k":5,
    "top_p":0.3,
    "alpha_presence":0.2,
    "alpha_frequency":0.2,
    "alpha_decay":0.99,
    "stop_tokens":[0,261,24281],
    "chunk_size":1
  }'
```

### Sampled-token logprobs (`logprobs: true`)

`/v1/batch/completions` accepts `"logprobs": true` (boolean, default `false`) to return per-token natural log-probabilities for the generated tokens in `choices[0].logprobs` (`prompt_token_ids`, `token_ids`, `token_logprobs`; delivered on the final SSE event when `stream: true`). It requires a single non-empty stateless prompt (`contents` length 1, no `state_id`) and neutral sampling (`temperature: 1.0`, `top_p: 1.0`, `top_k: 0` or `>= vocab_size`, `alpha_presence: 0`, `alpha_frequency: 0`, `force_reasoning: false`).

## Token scoring (`POST /v1/score`)

Teacher-forced log-probability scoring for a single stateless `prompt` and target continuation (either `completion` text or exact `token_ids`). Supports `adapter_id` and password auth.

```bash
curl -sS "${AUTH_HEADER[@]}" -X POST "http://127.0.0.1:8000/v1/score" \
  -H "Content-Type: application/json" \
  --data '{
    "prompt":"User: 1+1=?\n\nAssistant:",
    "completion":" 2"
  }'
```

Request rules (`src/server/router/batch_routes.cpp`):
- `prompt`: required non-empty string; `state_id` must be omitted and `stream` must be `false`.
- Provide **exactly one** of `completion` (UTF-8 string, tokenized independently) or `token_ids` (array of `1..65536` integers in `[0, vocab_size)` for exact token-boundary replay).
- Neutral sampling is applied by default (`temperature: 1`, `top_p: 1`, `top_k: 0`, `alpha_presence: 0`, `alpha_frequency: 0`, `force_reasoning: false`); overriding with non-neutral sampling returns HTTP `400`. `stop` and `stop_tokens` are ignored.
- Response (`object: "score"`): `choices[0].logprobs` contains `prompt_token_ids`, `token_ids`, and `token_logprobs` (natural log-probabilities for each target token).

## Batch translation

Compatibility endpoint for batch translation-style prompts.

```bash
curl -sS "${AUTH_HEADER[@]}" -X POST "http://127.0.0.1:8000/translate/v1/batch-translate" \
  -H "Content-Type: application/json" \
  --data '{
    "source_lang":"English",
    "target_lang":"Chinese",
    "text_list":["Hello","Good morning"],
    "state_id":"state01-01a1086e-6d3a-744f-b79d-7e67754de680"
  }'
```

## Stateful completions

Use `session_id` to reuse and update a saved RWKV state. This endpoint accepts exactly one prompt in `contents`. `session_id` may also be passed through an `X-RWKV-Session-Id` request header (also honored by `/state/delete`); conflicting values between the body and the header return HTTP 400, while repeating the same value is accepted.

```bash

curl -sS "${AUTH_HEADER[@]}" -X POST "http://127.0.0.1:8000/state/chat/completions" \
  -H "Content-Type: application/json" \
  --data "{
    \"session_id\":\"api-test\",
    \"contents\":[\"User: remember the word albatross.\\nAssistant: <think>\\n</think>\\n\"],
    \"stream\":false,
    \"max_tokens\":8,
    \"temperature\":1.0,
    \"top_k\":5,
    \"top_p\":0.3,
    \"alpha_presence\":0.2,
    \"alpha_frequency\":0.2,
    \"alpha_decay\":0.99,
    \"stop_tokens\":[0,261,24281],
    \"chunk_size\":1
  }"
```

```bash
curl -sS "${AUTH_HEADER[@]}" -N -X POST "http://127.0.0.1:8000/state/chat/completions" \
  -H "Content-Type: application/json" \
  --data "{
    \"session_id\":\"api-test\",
    \"contents\":[\"User: continue.\\nAssistant: <think>\\n</think>\\n\"],
    \"stream\":true,
    \"max_tokens\":8,
    \"temperature\":1.0,
    \"top_k\":5,
    \"top_p\":0.3,
    \"alpha_presence\":0.2,
    \"alpha_frequency\":0.2,
    \"alpha_decay\":0.99,
    \"stop_tokens\":[0,261,24281],
    \"chunk_size\":1
  }"
```

List cached sessions:

```bash
curl -sS "${AUTH_HEADER[@]}" -X POST "http://127.0.0.1:8000/state/status" \
  -H "Content-Type: application/json" \
  --data '{}'
```

Delete a cached session:

```bash
curl -sS "${AUTH_HEADER[@]}" -X POST "http://127.0.0.1:8000/state/delete" \
  -H "Content-Type: application/json" \
  --data "{\"session_id\":\"api-test\"}"
```

## Stop, pause, and resume

Stop the active generation. If no request is active, the response still returns `ok:true` with `stopped:false`.

```bash
curl -sS "${AUTH_HEADER[@]}" -X POST "http://127.0.0.1:8000/v1/server/stop" \
  -H "Content-Type: application/json" \
  --data '{}'
```

Pause the active generation and save the current state. The response contains `request_id` when a request was paused.

```bash
curl -sS "${AUTH_HEADER[@]}" -X POST "http://127.0.0.1:8000/v1/server/pause" \
  -H "Content-Type: application/json" \
  --data '{}'
```

Resume a paused generation by `request_id`. The response is an SSE stream.

```bash
curl -sS "${AUTH_HEADER[@]}" -N -X POST "http://127.0.0.1:8000/v1/server/resume" \
  -H "Content-Type: application/json" \
  --data '{
    "request_id":"req-xxxxxxxx",
    "stream":true
  }'
```

## CORS preflight

The server accepts `OPTIONS` on API routes for browser clients. Depending on the HTTP framework path, a successful preflight may return `200` or `204`.

```bash
curl -sS "${AUTH_HEADER[@]}" -i -X OPTIONS "http://127.0.0.1:8000/v1/chat/completions"
```

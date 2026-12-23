# RWKV Lightning CUDA HTTP API

[简体中文](rwkv_lightning_api_doc.md) · [Runnable HTTP examples](docs/http-api.md) · [Run the server](docs/run.md)

This reference describes the native `rwkv_lighting_cuda` inference service. The Launcher and online RL servers expose their own APIs.

## Start the server

```bash
./rwkv_lighting_cuda --model-path /path/to/model.pth \
  --vocab-path ./rwkv_vocab_v20230424.txt --host 127.0.0.1 --port 8000
```

| Argument | Default | Behavior |
|---|---|---|
| `--model-path` | Required | Path to a supported `.pth` or `.rwkvq`; use a directory with `--enable-dynamic-loading`. |
| `--vocab-path` | Required | RWKV tokenizer vocabulary file. |
| `--host`, `--port` | `127.0.0.1`, `8000` | Listen address and TCP port. |
| `--chunk-size`, `--decode-batch-size` | `128`, `64` | Prefill block length and maximum active decode rows. |
| `--state-db-path` | `rwkv_sessions.db` | SQLite database for generated session state. |
| `--password` | Unset | Enable Bearer or JSON password authentication on protected routes. |
| `--wkv32` | Off | Use FP32 WKV state. |
| `--cmix-sparse` | `no-fc` | `on` aliases `no-fc`. Use `off` for dense FFN. |
| `--chunk-load` | Off | Stream PTH weight loading through bounded pinned buffers. |
| `--enable-dynamic-loading` | Off | Expose top-level `.pth` and `.rwkvq` files for explicit loading. |

On [CUDA](docs/run.md#mtp) and [HIP](docs/run.md#mtp-hip), only the startup flag `--mtp-path` enables MTP. Pure base-model decode uses regular execution above `--mtp-max-batch-size` (inclusive limit 1–128, default 32). Draft depth `--mtp-k` defaults to 3. Use `--mtp-stats` for segment statistics. HTTP formats stay unchanged and requests cannot override these settings.

Send JSON with `Content-Type: application/json`. With a server password, use `Authorization: Bearer <password>` or, for JSON requests, a `password` field. Protected routes return HTTP 401 on failure. Status and batch translation are public routes. Uploads use multipart and send the password in the header. Browser preflight uses `OPTIONS`. SSE uses `text/event-stream; charset=utf-8`.

## Routes

| Method | Path | Purpose |
|---|---|---|
| GET | `/v1/models` | List models. Dynamic mode also reports `loaded` and `available`. |
| POST | `/v1/model/load` | Load or switch to a model ID in dynamic mode. |
| POST | `/v1/tokens/count` | Count tokens from `text`, `messages` or `contents`. |
| POST | `/v1/state/upload` | Upload a PTH initial state. |
| GET / POST | `/v1/state/list` | List uploaded initial states. |
| DELETE / POST | `/v1/state/delete` | Delete an uploaded initial state. |
| GET / POST / DELETE | `/v1/adapters` | List, register or remove MiSS and NoRA packages and versions. |
| POST | `/v1/chat/completions` | Single chat completion with optional SSE. |
| POST | `/v1/completions` | Raw text completion for a string or string array, with optional SSE. |
| POST | `/v1/responses` | Stateless text generation with optional named SSE events. |
| POST | `/v1/batch/completions` | Batch of prompts with optional SSE. |
| POST | `/v1/score` | Score a continuation given a prompt. |
| POST | `/translate/v1/batch-translate` | Translate a list of strings. |
| POST | `/state/chat/completions` | Generate and update a saved session, with optional SSE. |
| POST | `/state/status` | List generated session states in the cache. |
| POST | `/state/delete` | Delete generated state for a session. |
| GET | `/v1/server/status` | Service health, model state and request telemetry. |
| POST | `/v1/server/stop` | Signal one or all active requests to stop. |
| POST | `/v1/server/pause` | Signal a request to pause. |
| POST | `/v1/server/resume` | Resume a saved chat stream via SSE. |

## Generation parameters

These defaults apply to chat, batch and stateful generation unless noted.

| Field | Default | Behavior |
|---|---|---|
| `model` | Loaded model name | Chat Completions, Completions and Responses return HTTP 404 (`model_not_found`) before streaming if an explicit ID differs from the loaded model. Use the load endpoint to switch models. |
| `max_tokens` | `8192` | Maximum number of generated tokens. |
| `temperature` | `1.0` | Nonpositive values select greedy decoding. Positive values have a floor of `0.2`. |
| `top_k`, `top_p` | `500`, `0.5` | Apply softmax over the top K tokens and keep the shortest prefix reaching P. Nonpositive K uses the full vocabulary. Nonpositive P selects greedy decoding. |
| `alpha_presence` | `1.0` | Fixed penalty for any token generated during this decode. It never decays. |
| `alpha_frequency` | `0.1` | Multiplier for the decayed count, effective from the first occurrence even with zero presence penalty. |
| `alpha_decay` | `0.99` | After each draw, multiply all counts by this factor, then increment the sampled token's count. |
| `stop_tokens` | `[0,261,24281]` | Stop token IDs. Matched token IDs are excluded from output. |
| `stop` | Unset | Array of nonempty text suffixes. The matched suffix is retained and reported in `matched_stop`. |
| `stream` | `false` | Return SSE when enabled. |
| `chunk_size` | Route-specific | Output flush size in tokens; values below 1 are treated as 1. |
| `force_reasoning` | `false` | Enable the internal reasoning token mask. Chat thinking settings may override it. |
| `state_id` | Unset | Uploaded initial state ID. Also accepted as the `X-RWKV-State-Id` header. |
| `adapter_id`, `adapter_version` | Unset, latest version if selected | Select a registered adapter and optionally pin its content version. |
| `adapter_scale` | Package scale | Override the absolute effective scale. |
| `password` | Unset | Optional JSON credential. |

CUDA and HIP follow the [Albatross sampling order](docs/sampling.md). HTTP field names and types are unchanged. Requests that omit sampling fields now use the defaults above. Send all six sampling fields to pin your settings.

Prompt tokens do not contribute to repetition penalties. With presence `0.5`, frequency `0.8` and decay `0.9`, a token incurs a penalty of about `1.3` after the first draw and `2.02` after two consecutive draws. Set `alpha_presence` to zero and `alpha_frequency` to a positive value for frequency-only sampling.

Send at most one stop field. Sending both gives HTTP 400 even when either is empty or null. A string stop must be an array, and `stop: []` disables the configured stop conditions. Suffix matching is case-sensitive, examines newly generated text per token, and can span token boundaries. If several strings match the same token, the first configured match is reported. Resume inherits the saved stop setting unless the request supplies an override.

### Chat and thinking

```json
{"messages":[{"role":"user","content":"Explain RWKV in one sentence."}],"stream":false,"max_tokens":128,"think_type":"fast"}
```

`messages[].content` accepts a string or a list of text parts. The request can include top-level `system` and the first entry in `contents` as an extra user message. The endpoint processes text and returns one choice. Non-streaming chat includes token usage.

| `think_type` | Prompt behavior |
|---|---|
| `fast` | Append `Assistant: <think></think`. |
| `free` | Open reasoning with `Assistant: <think`. |
| `preferChinese` / `prefer_chinese` | Open reasoning with `Assistant: <think>嗯`. |
| `en`, `enShort` / `en_short`, `enLong` / `en_long` | Add `(think)`, `(think a bit)` or `(think a lot)` to the last user message. |
| `none` | Omit the thinking prefix. |

A valid `think_type` takes precedence over `think` or `enable_think`. The booleans map true to `free` and false to `fast`. Requests with an uploaded initial state default to the classic User/Assistant prompt without a thinking prefix unless overridden.

### Text completions and Responses

`POST /v1/completions` accepts `prompt` as a nonempty string or an array of nonempty strings. Each prompt gets one raw continuation without a chat template. Read `choices[].text` by `index` for both JSON and SSE. Usage covers the entire batch. Token ID arrays, multiple candidates, echo, suffixes and logprobs are unsupported.

`POST /v1/responses` accepts `instructions`, `input` and `max_output_tokens`. Send a string or an array of user, assistant, system or developer messages with string content or arrays of `input_text` or `output_text` parts. The thinking prefix defaults to off. This endpoint supports stateless text only. Tools, storage, background mode and `previous_response_id` are unsupported.

Read `output[0].content[0].text` or the Python SDK's `output_text`. For SSE, accumulate `response.output_text.delta` events and check `response.completed` or `response.incomplete` for the final `response.usage` with `input_tokens`, `output_tokens` and `total_tokens`. Named events replace the completions stream's `[DONE]` marker.

### Constrained decoding

```json
{"messages":[{"role":"user","content":"Only output London."}],"temperature":0,"max_tokens":32,"response_format":{"type":"json_schema","json_schema":{"name":"place","strict":true,"schema":{"type":"object","properties":{"city":{"type":"string","enum":["Paris"]}},"required":["city"],"additionalProperties":false}}}}
```

The result on normal completion is `{"city":"Paris"}`. For Responses, put the inner `json_schema` fields and `"type":"json_schema"` together in `text.format`. Both routes compile a byte automaton and mask invalid tokens before sampling. The schema disables the thinking prefix and excludes custom stops. Zero temperature selects the highest permitted score after penalties, breaking ties by smaller token ID.

The root must be an object with `properties`. All declared fields are emitted in key order, including optional fields, without extra keys. The supported subset includes nested objects, arrays with `items`, strings, integers, numbers, booleans, null, and scalar `enum` and `const`. The limits are 32 levels below the root and 4096 states. Unsupported constraints such as `$ref`, `anyOf`, `pattern` and numeric bounds return HTTP 400 before streaming. Check for interruption and token limits (`length` or `incomplete`) before parsing partial JSON.

### Batch, translation and sessions

Batch completion takes a nonempty `contents` array. Streaming choices carry the original row index and may interleave. Stream chunk size defaults to 8. The request can ask the service to record performance metrics with `metrics`, `report_metrics` or `include_metrics`. Read the metrics through the status endpoint.

Translation requires `target_lang` and a nonempty `text_list`. `source_lang` defaults to `auto`. The response contains `translations` with `text` and `detected_source_lang`. The latter echoes the source setting. Defaults are 2048 tokens, temperature 1, top-k 1, top-p 0, no repetition penalty and token ID 0 as the stop. Each result carries its finish reason and matched string when applicable.

Stateful chat takes one prompt in `contents` and a `session_id` in JSON or the `X-RWKV-Session-Id` header. Conflicting value sources return HTTP 400. An explicit `state_id` overrides cached initial state for that request. Generated state is saved under the session identity. `/state/status` reports session IDs and cache levels; `/state/delete` accepts the session ID. See [upload and model compatibility](docs/state-upload-compatibility.md) and [stateful examples](docs/http-api.md#stateful-completions).

### Token log probabilities

Send a nonempty `prompt` and exactly one of `completion` or `token_ids` to
`POST /v1/score`. The server scores 1–65,536 target tokens in order, including
stop tokens. It tokenizes prompt and completion separately. Use token IDs
for exact replay. The response is non-streaming.

```json
{"prompt":"English: Hello\nChinese:","completion":"你好"}
```

```json
{"prompt":"Hello","token_ids":[1,2,3]}
```

To capture scores while generating, send `logprobs: true` to
`POST /v1/batch/completions` with a single prompt and neutral sampling.

```json
{"contents":["Hello"],"logprobs":true,"temperature":1,"top_p":1,"top_k":65536,"alpha_presence":0,"alpha_frequency":0,"max_tokens":8}
```

Both routes require a stateless prompt, temperature and top-p of 1, full
vocabulary, zero presence and frequency penalties, and no forced reasoning.
These settings are the defaults on `/v1/score`. The batch route requires
explicit neutral settings. Incompatible options return HTTP 400.

Read `choices[0].logprobs` in the JSON response or the final SSE choice
before `[DONE]`. It contains `prompt_token_ids`, `token_ids` and
`token_logprobs`. Each natural log probability corresponds to one continuation
ID given the prompt and all previous IDs. The arrays include sampled stop
tokens even if they are hidden from the visible text.

### Model control

In dynamic mode `POST /v1/model/load` takes `{"model":"model-id"}`. IDs are the top-level filenames with the extension removed. Loads are serialized, and switching drains requests holding the old model before freeing it. While there is no available model, routes that require one can return HTTP 503. `GET /v1/server/status` remains available to show load progress.

## Admission and request control

Requests wait for prefill capacity. The server estimates free memory and reports the hard and dynamic batch limits, reservations and queued count in `prefill_queue`. Requests admitted to inference share the [continuous-batching scheduler](docs/continuous-batching.md). Status also reports `model`, `active_requests`, the most recent `active_request` and `last_request`, `paused_requests`, prefix cache, throughput and GPU telemetry when available.

- Stop takes an optional `request_id`. Omit it to stop all active requests.
- Pause takes an optional `request_id`. Omit it to select the newest active request. Only streaming chat saves enough state to resume.
- Resume accepts `request_id` (or `session_id` as an alias) and optional `max_tokens` and `chunk_size`. Without a new limit it uses the remaining budget. A resume consumes the saved request. A missing paused request yields HTTP 404.

## SSE and errors

A text event carries a `choices[].delta`. A terminal choice carries an empty delta and a `finish_reason`. Configured stops and management stops report `stop`; reaching the budget reports `length`. A match at the last allowed token still reports `stop`. String matches also include `matched_stop`. The stream ends with `data: [DONE]`. On chat, text completions, batch, stateful and resume routes, set `"stream_options":{"include_usage":true}` to receive an extra chunk with `choices: []` and token usage before `[DONE]`. Earlier chunks carry `usage: null`. Counts use actual generated tokens independently of chunk boundaries. Resume counts only the new segment with zero prompt tokens.

Errors generally return `{"error":"message"}`. Common status codes are 400 for invalid input or batch size, 401 for invalid credentials, 404 for a missing resource, 409 for cancellation, 500 for an internal failure, and 503 for a missing or unavailable model. An error after SSE has started is delivered in a data event.

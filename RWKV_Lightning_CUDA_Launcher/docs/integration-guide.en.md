# Launcher integration for frontends and API clients

[简体中文](integration-guide.md) · [Control-plane API](control-plane-api.en.md) · [Frontend development](frontend-development.en.md)

## Choose a connection

| Client | Base URL | Authentication |
|---|---|---|
| Browser Web UI | Same-origin `/api/v1/backends/{id}` | The Client adds the Agent token. |
| Script connecting to an Agent | `http://server:18766` | `Authorization: Bearer <agent-token>`. |
| Script using the local Client | `http://127.0.0.1:10721/api/v1/backends/{id}` | The local Client token if configured. |
| Script connecting to the C++ server | `http://127.0.0.1:8000` | The native server password, if configured. |

Store a backend root URL in the registry. Append `/v1` when setting an OpenAI SDK base URL. Launcher forwarding accepts `/api/v1/*` and `/v1/*`. Call native `/state/*` and `/translate/v1/*` directly or through the [router](../../RWKV_Lightning_CUDA_router/README.md).

## Register a backend

Run the Agent with the native runtime and tools on the GPU host. Run the Client on your workstation.

```bash
# GPU host
./rwkv_launcher --listen 0.0.0.0:18766 --token example-agent-token

# Workstation
./rwkv_launcher --client
```

```bash
CLIENT_URL=http://127.0.0.1:10721
curl -fsS "$CLIENT_URL/api/v1/backends" \
  -H 'Content-Type: application/json' \
  --data '{"name":"GPU server","base_url":"http://server:18766","token":"example-agent-token"}'
```

Use the returned `id`. A successful registration can still report `reachable:false` and a `probe_error`. Probe again after updating the URL or token. Use PATCH to edit the record and preserve the ID.

```bash
BACKEND="$CLIENT_URL/api/v1/backends/<returned-id>"
curl -fsS -X POST "$BACKEND/probe"
curl -fsS "$BACKEND/api/v1/node"
curl -fsS "$BACKEND/api/v1/node/metrics"
curl -fsS "$BACKEND/api/v1/jobs"
```

Backend capability flags are an open set. An `inference_only` backend can answer native inference routes without the process-management, file-browser and metrics routes.

## Run inference through the Client

Paths in control requests refer to files on the Agent. Start the server and then poll `/api/v1/runtime` for `status:"ready"`.

```bash
curl -fsS "$BACKEND/api/v1/runtime/start" \
  -H 'Content-Type: application/json' \
  --data '{"model_path":"/data/model.pth","vocab_path":"/data/rwkv_vocab_v20230424.txt","port":"8000"}'
curl -fsS "$BACKEND/api/v1/runtime"
curl -fsS "$BACKEND/v1/server/status"
```

In dynamic mode call `GET /v1/models` and `POST /v1/model/load` with `{"model":"model-id"}` before generating. The inference request's `model` field does not cause a switch.

```bash
curl -fsSN "$BACKEND/v1/chat/completions" \
  -H 'Content-Type: application/json' \
  --data '{"messages":[{"role":"user","content":"Hello"}],"max_tokens":64,"stream":true}'

curl -fsS "$BACKEND/v1/batch/completions" \
  -H 'Content-Type: application/json' \
  --data '{"contents":["English: Hello\n\nFrench:","English: Thank you\n\nFrench:"],"max_tokens":32}'
```

For the OpenAI Python client, use `base_url=f"{backend}/v1"` and pass the local Client token as `api_key` if enabled. A client with no Launcher token can use an SDK placeholder. A direct native connection uses the native password. To debug HTTP fields, see the [native examples](../../docs/http-api.md).

Use `POST /api/v1/runtime/stop` to stop the runtime, or `POST /api/v1/runtime/restart` to restart with the running configuration. Startup and inference calls can have side effects. Check status before retrying a request after disconnect.

## Browser behavior and response handling

- Keep runtime, jobs, files, models, states, adapters and open streams scoped to the backend ID. On a node change, cancel stale requests or discard their responses.
- Browse files with `POST /api/v1/node/fs`. Send an empty object for the permitted roots, or a `path` for a directory listing. Preserve paths exactly as the Agent returns them. Invoke a native dialog only for a local Agent advertising `host_dialog`.
- Keep Agent tokens out of browser storage. The registry returns `has_token`, and runtime status redacts the password. Omit a device selection for Agent resolution, use `""` for explicit no injection and use a string such as `"0,1"` for an explicit selection.
- Runtime and task log SSE emits plain-text lines and may replay buffered lines after reconnect. Chat and batch SSE emit JSON and terminate at `[DONE]`. If a stream ends before `[DONE]`, retain received text and mark the request interrupted. For direct Agent SSE with authentication, use a streaming fetch so it can set the Bearer header.
- Test the HTTP status before decoding. Success can include an empty body. Control errors generally contain `error` and sometimes `reason`; an upstream proxy failure may use plain text. Common status codes are 400 for invalid parameters or process conflicts, 401 for credentials, 403 for origin or filesystem checks, 404 for an unknown route or backend, and 502 for an unavailable upstream connection.

Test registration and re-probing, ready and loaded status, switching backends during a stream, state upload and adapter registration, and filesystem and device-selection behavior on the deployment hardware.

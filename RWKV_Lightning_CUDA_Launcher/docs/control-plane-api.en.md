# Launcher control-plane API

[简体中文](control-plane-api.md) · [Integration](integration-guide.en.md) · [Native inference API](../../rwkv_lightning_api_doc.en.md)

The same executable runs a combined local Client and Agent, a remote Agent, or a Client-only console. Use the same release on Client and Agent. Each Agent manages one runtime process. The Client manages the registry and forwards requests.

| Flag | Default | Behavior |
|---|---|---|
| `--listen` | `127.0.0.1:10721` | Launcher address. A non-loopback Agent requires a token. |
| `--token` | Empty | Bearer token for control and proxied inference endpoints. |
| `--client` | Off | Run the console without a local Agent. Client-only mode uses loopback. |
| `--config` | `~/.rwkv_launcher/launcher.json` | Client registry file. |
| `--card` | Empty | Pin the Agent to the given logical device string. |

The browser connects to the Client on the same origin. The Client adds the registered Agent token on remote calls. The Agent uses the runtime's separate password when forwarding inference requests locally. The token must be in the Authorization header. Startup and control requests enforce the applicable host and origin checks. JSON control bodies are limited to 1 MiB and reject unknown fields and trailing data.

## Agent routes

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/v1/node` | Role, version, capabilities and runtime snapshot. |
| GET | `/api/v1/node/metrics` | GPU telemetry and availability. |
| POST | `/api/v1/node/fs` | List permitted roots or browse a path. |
| POST | `/api/v1/node/dialog/file`, `/directory`, `/reveal` | Local host dialogs and reveal the most recent checkpoint. |
| GET | `/api/v1/runtime` | Runtime status and redacted configuration. |
| POST | `/api/v1/runtime/start`, `/stop`, `/restart` | Start, stop or restart the native runtime. |
| POST | `/api/v1/runtime/load` | Start or reload runtime and select the model in dynamic mode. |
| POST | `/api/v1/runtime/state/import` | Upload a PTH stored on the Agent to the native runtime. |
| GET | `/api/v1/runtime/logs` | Runtime log SSE. |
| GET | `/api/v1/jobs`, `/api/v1/jobs/{id}` | List or read task state. |
| POST | `/api/v1/jobs/tuning`, `/api/v1/jobs/tuning/validate` | Launch training or validate its dataset. |
| POST | `/api/v1/jobs/quantization` | Launch CPU quantization. |
| POST | `/api/v1/jobs/{id}/stop` | Stop a task. |
| GET | `/api/v1/jobs/{id}/logs` | Task log SSE. |

Job IDs are `tuning` and `quantization`. Runtime and task snapshots include process status, elapsed time, logs and actual output or checkpoint paths when available. Training status may include `progress` and a loss series. Runtime includes `base_url`, `visible_devices`, configuration with an empty password, and optional native status in `backend`. Local dialog routes require an Agent and a loopback caller.

With an empty body object, filesystem browsing returns `roots` and `default`. A `path` returns `path`, `parent` and `entries`. A permitted file maps to its containing directory. The allowlist includes the executable directory, user home and directories recorded from accepted configs. The service rejects paths outside these roots. State import checks the same roots, requires a regular nonempty `.pth` no larger than 512 MiB, and streams it to the native upload route.

Metrics include availability, vendor, sample time and per-GPU memory and utilization when available. Temperature, power and process-attributed memory depend on the platform and sampler. Linux cgo builds can use NVML. AMD uses `rocm-smi --json`. Use the reported device indices and preserve the original visibility string on runtime status.

## RuntimeConfig

| Field | Type and behavior |
|---|---|
| `model_path` | Existing model file, or model directory in dynamic mode. |
| `vocab_path` | Vocabulary path. Empty selects `./rwkv_vocab_v20230424.txt`. |
| `port` | String with a port from 1 to 65535, distinct from the Launcher port. |
| `password` | Runtime password. Status redacts it. |
| `use_wkv32`, `chunk_load`, `enable_dynamic_loading` | Boolean native flags. |
| `chunk_size` | Nonnegative prefill size. Zero selects 128. |
| `state_db_path`, `tune_cache` | Optional paths. |
| `visible_devices` | Optional string. See device selection below. |

Start uses the supplied runtime settings and may fill omitted fields from saved configuration. Restart uses the running configuration. Load validates device placement before stopping an existing runtime, applies the new settings, waits for readiness and performs an explicit model load in dynamic mode. An HTTP-ready runtime can still have no model loaded.

## TuningConfig and QuantizationConfig

| Tuning field | Type and behavior |
|---|---|
| `method`, `optimizer` | `state` or `miss`. State allows Adam and Muon. MiSS uses Adam. |
| `model`, `data`, `output`, `vocab` | Base PTH, JSONL, output directory and optional vocabulary. |
| `ctx`, `chunk`, `epochs`, `batch_size` | Positive integers with `chunk <= ctx` and batch size at most 128. |
| `max_steps`, `warmup_steps`, `save_every`, `seed` | Nonnegative integers. Zero max steps leaves the epoch limit in effect. |
| `lr`, `lr_final` | Positive learning rates. |
| `wkv_tape` | Boolean forwarded for CLI compatibility. |
| `rank`, `alpha`, `targets`, `state`, `resume` | MiSS rank from 1 to 1024, scale numerator, target selection, optional initial state and resume directory. |
| `visible_devices` | Optional device selection string. |

Quantization requires an existing BF16 PTH in `input_path` and a new `.rwkvq` path in `output_path` with an existing parent directory. `format` accepts `w8a16` (default), `w4a16_asym` or `w6a16_asym`. SB6 formats require `calibrated_manifest`. The CPU quantizer ignores `visible_devices`.

### Device selection

An explicit visibility string is applied first. An empty string explicitly suppresses injection. With no explicit selection the Agent uses its pin, inherited visibility or automatic placement based on free memory when it can identify the devices. Requests that conflict with an Agent's `--card` pin are rejected before stopping a runtime. Child processes receive CUDA or HIP/ROCR visibility variables as appropriate. Runtime and training can run concurrently on disjoint known device sets. Ambiguous sets are treated as overlapping. A device-specific default W8A16 tune cache can be derived next to the state database.

## Client registry and forwarding

| Method | Path | Purpose |
|---|---|---|
| GET / POST | `/api/v1/backends` | List backends or register `{name, base_url, token}`. |
| PATCH / DELETE | `/api/v1/backends/{id}` | Update supplied fields or remove a backend. |
| POST | `/api/v1/backends/{id}/probe` | Refresh reachability and capabilities. |
| Varies | `/api/v1/backends/{id}/api/v1/…` | Forward control traffic to an Agent. |
| Varies | `/api/v1/backends/{id}/v1/…` | Forward native inference traffic. |

Use the host root as `base_url`. Registry responses include `id`, `name`, `base_url`, `has_token`, `kind`, `capabilities`, `reachable`, `last_probe` and `probe_error`. An empty PATCH token preserves the saved value. The built-in `local` entry cannot be edited or deleted. Registration success means the record was saved. Check `reachable` for the network result. Successful probes identify either an `agent` via `/api/v1/node` or `inference_only` via `/v1/server/status`. Unknown capability values may be ignored.

Agent logs send one plain-text line per SSE data event and replay buffered lines on reconnect. Stop of a process does not end the log stream. Inference SSE sends JSON events and ends with `[DONE]`. See [integration](integration-guide.en.md) for executable examples.

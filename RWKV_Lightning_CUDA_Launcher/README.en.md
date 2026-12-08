# RWKV Lightning Launcher

[简体中文](README.md) · [Project README](../README.md)

The Launcher is a Go application with an embedded React and TypeScript Web UI. It runs the native inference service, manages local or remote backends, and provides chat, batch translation, State and MiSS training, and quantization.

- [Frontend and third-party integration](docs/integration-guide.en.md)
- [Control-plane API reference](docs/control-plane-api.en.md)
- [Frontend development](docs/frontend-development.en.md)
- [Native inference API](../rwkv_lightning_api_doc.en.md)

## Build and run

In this directory, install dependencies, build the Web UI, then build the Go package.

```bash
bun install --frozen-lockfile
bun run build
CGO_ENABLED=0 go build -trimpath -ldflags="-s -w" -o rwkv_launcher .
```

On Windows use PowerShell and `-o rwkv_launcher.exe`. Set `$env:CGO_ENABLED="0"` before building. On Linux, use `CGO_ENABLED=1` with a C compiler and libdl to enable NVML GPU metrics. The release binaries already contain built frontend assets.

Place the Launcher with the runtime binaries, vocabulary and runtime libraries. Keep the release's directory layout when extracting it. Build the native runtime separately using the [build guide](../docs/build.md). The native build selects CUDA or HIP.

Run `./rwkv_launcher` and open `http://127.0.0.1:10721`. The process normally opens a browser. Use `RWKV_LAUNCHER_NO_BROWSER=1` to suppress it.

## Deployment modes

```bash
./rwkv_launcher
./rwkv_launcher --listen 0.0.0.0:18766 --token your-agent-token
./rwkv_launcher --client
```

The first command runs a local Client and Agent if the native runtime is available. The second runs a remotely reachable Agent and requires a token. The third runs the loopback-only Client and needs no GPU. Client and Agent should use the same release. Set `--config` to override the backend registry path. Set `--card` to pin an Agent to a device selection.

## Web UI

- **Nodes** lists native runtimes and managed Agents. Probe, edit and select backends there. Metrics depend on node capabilities.
- **Runtime** starts, stops and restarts the server. With dynamic loading enabled, give it a model directory and explicitly load a model before generating. Restart uses the running configuration.
- **Chat** streams SSE and keeps conversations per backend. Select an uploaded initial state or a registered adapter in the generation panel. Thinking options select the native prompt format. Partial text is preserved after a stop or disconnect.
- **Translate** sends raw prompts to `/v1/batch/completions`, in batches of at most 128 rows, and matches results by choice index. Failed rows can be retried and completed rows exported.
- **Training** launches State or MiSS through the native CLI. The Launcher dataset validator accepts `text` rows or `segments` containing `text` and `train`. See the [native training guide](../src/training/README.md#jsonl-datasets-and-training-objectives) for the standalone CLI's extended segment fields. The task page displays progress, losses, logs and checkpoint paths.
- **Quantization** exports W8A16 or calibrated SB6 W4/W6 on CPU. Prepare the SB6 manifest using the [calibration guide](../tools/calibration/README.md).
- **Settings** controls language, appearance, connection settings and translation defaults.

The browser sends node requests through the same-origin Client at `/api/v1/backends/{id}`. It stores form and UI state locally. Agent credentials stay with the Client and runtime passwords are redacted from status payloads. See [integration](docs/integration-guide.en.md) for forwarding, credentials and SSE.

## Development checks

```bash
bun run test
bun run lint
bun run typecheck
bun run build
go test -race .
go vet .
```

Build `dist/` before invoking Go. Vite development requests proxy to the local Launcher. See the [frontend guide](docs/frontend-development.en.md) for setup and source ownership.

# Launcher frontend development

[简体中文](frontend-development.md) · [Launcher](../README.en.md) · [Integration](integration-guide.en.md)

The Web UI uses React 19, TypeScript, Zustand 5, Vite 6 and Tailwind CSS 4. Local components combine shadcn-style conventions with Radix primitives for keyboard and focus behavior. Bun installs dependencies using `bun.lock`, runs scripts and provides the test runner. The Go Launcher embeds the production `dist/` assets.

## Install, run and check

From `RWKV_Lightning_CUDA_Launcher/`:

```bash
bun install --frozen-lockfile
bun run test
bun run lint
bun run typecheck
bun run build
```

Build and launch the Client in the first terminal. Start Vite in a second terminal.

```bash
go build -o rwkv_launcher .
./rwkv_launcher --client
```

```bash
bun run dev
```

The dev server listens on port 5173 and proxies `/api` and `/v1` to `127.0.0.1:10721`. The proxy rewrites both Host and Origin so Launcher same-origin checks pass. To test local runtime management, place the Launcher executable with the native runtime and start the combined Client and Agent. `go run .` uses a temporary executable directory. Use `bun test --watch tests` for repeated checks, `bun run test:go` for Go race tests, or `bun run preview` to serve static assets only.

## Source ownership

| Location | Responsibility |
|---|---|
| `src/app/`, `src/pages/` | App shell, node context, polling and feature pages. |
| `src/components/` | UI primitives, chat, training, device picker, logs and shared controls. |
| `src/lib/api/` | Same-origin transport, API types, request defaults and SSE parsing. |
| `src/lib/translate/`, `src/lib/chat/html.ts` | Translation scheduling and sandboxed HTML preview. |
| `src/lib/i18n.ts`, `src/lib/router.ts` | English and Chinese strings and hash routing. |
| `src/stores/` | Backend-scoped state, per-node forms and local persistence. |
| `src/styles/globals.css` | Theme tokens, Tailwind entry and Markdown typography. |
| `tests/`, `dist/` | Bun tests and generated production assets. |
| `main.go`, `api.go`, `request_types.go` | Process management, routing, authentication and JSON contracts. |
| `backends.go`, `fsbrowse.go`, `devices.go`, `metrics*.go` | Registry, forwarding, file roots, device selection and metrics. |

Theme tokens map `:root` and `[data-theme="dark"]` values into Tailwind with `@theme inline`. The inline script in `index.html` sets the theme before React mounts using `rwkv-settings-v2` and the system preference. The mounted app listens for system theme changes.

## Multiple backends

Browser requests use `src/lib/api/http.ts` and the local Client's `/api/v1/backends/{id}` prefix. Keep node snapshots, forms, chat, translation and logs keyed by backend ID. Cancel stale SSE connections on a node switch and keep late responses from changing the newly selected node. The app polls the registry, runtime/jobs and metrics at separate intervals. Capability checks determine available controls for inference-only nodes.

The device picker serializes an omitted `visible_devices` for inherited or automatic selection, `""` for explicit no injection and a string such as `"0,1"` for a selected set. Quantization runs on CPU. Translation calls batch completion directly and uses `choices[].index` to place results.

## Build output

Commit dependency changes with `bun.lock`. CI installs from the frozen lockfile and rebuilds before compiling Go. Rebuild `dist/` after frontend changes because Go embeds it. Keep generated assets, local binaries and dependency caches out of the repository. The Markdown dependencies are grouped into a reusable Vite chunk and loaded with the app.

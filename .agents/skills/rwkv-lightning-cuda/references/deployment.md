# Launcher 与 Router

## 先确定调用端口和协议

| 需求 | 入口 |
| --- | --- |
| 直接生成、计 token、管理 state 或 adapter | 原生 `rwkv_lighting_cuda` 的 [HTTP API](../../../../rwkv_lightning_api_doc.md)。 |
| 本地桌面操作、远程 GPU 节点、启动/停止训练或推理任务 | [Launcher README](../../../../RWKV_Lightning_CUDA_Launcher/README.md) 和 [控制平面 API](../../../../RWKV_Lightning_CUDA_Launcher/docs/control-plane-api.md)。按 standalone、远程 Agent 或 Client 角色核对进程、监听地址、控制面鉴权和上游推理鉴权。 |
| SDK、浏览器或第三方应用接入 | [Launcher 接入指南](../../../../RWKV_Lightning_CUDA_Launcher/docs/integration-guide.md)，包含直连与转发的选择、OpenAI SDK、浏览器、SSE 和错误处理。 |
| 多实例调度、资源广播、会话与模型路由 | [Router README](../../../../RWKV_Lightning_CUDA_router/README.zh-CN.md)。从 [配置示例](../../../../RWKV_Lightning_CUDA_router/config.example.toml) 核对 worker、认证、模型和资源配置。 |

## Launcher 开发

- Go API 看 [api.go](../../../../RWKV_Lightning_CUDA_Launcher/api.go) 与 [request_types.go](../../../../RWKV_Lightning_CUDA_Launcher/request_types.go)。后端注册见 [backends.go](../../../../RWKV_Lightning_CUDA_Launcher/backends.go)，设备映射见 [devices.go](../../../../RWKV_Lightning_CUDA_Launcher/devices.go)，state 导入见 [state_import.go](../../../../RWKV_Lightning_CUDA_Launcher/state_import.go)。
- 前端页面、状态和 API 封装在 [Launcher/src/](../../../../RWKV_Lightning_CUDA_Launcher/src/)。按 [前端开发指南](../../../../RWKV_Lightning_CUDA_Launcher/docs/frontend-development.md) 在 Launcher 模块内运行 `bun run test`、`bun run lint`、`bun run typecheck`、`bun run build` 和所需 Go 测试。Go 构建依赖嵌入的 `dist`，前端改动后用当前源码重新生成。涉及界面交互时验证页面中的完整操作。
- 联调从同一配置下的节点探测、进程状态和最小推理请求开始，再验证导入、启动、转发或远程任务。设备问题同时核对物理卡标识、`visible_devices` 与子进程看到的 CUDA/HIP 设备顺序。

## Router 开发

- [Go 入口](../../../../RWKV_Lightning_CUDA_router/main.go)、[internal/router/](../../../../RWKV_Lightning_CUDA_router/internal/router/) 分别负责启动和路由实现。调度看 `scheduler.go`，健康与指标看 `health.go` 和 `metrics.go`，转发与流式看 `proxy.go` 和 `stream.go`，模型切换看 `model_switch.go`。
- state/adapter 的内容身份、目标放置和重同步在同目录的对应文件，共用广播和重试在 [internal/broadcast/](../../../../RWKV_Lightning_CUDA_router/internal/broadcast/)。测试部分成功、节点不可用、恢复或重新列出时，按 Router 文档核对已同步实例与请求落点。
- 在 Router 模块内运行 `go test -race ./...` 和 `go vet ./...`。跨组件验收用 [router_launcher_e2e_test.py](../../../../test/e2e/router_launcher_e2e_test.py)。负载测试入口是 [rwkv-batch-loadtest](../../../../RWKV_Lightning_CUDA_router/cmd/rwkv-batch-loadtest/)，先用 [Router 文档](../../../../RWKV_Lightning_CUDA_router/README.zh-CN.md) 核对拓扑、启动参数和指标。

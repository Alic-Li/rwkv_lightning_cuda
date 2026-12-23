# 推理服务与后端

## 启动和接入

G1l、G1m、G1n 7.2B 的基模与草稿权重匹配、批量推测解码、活动行数阈值及回退条件见 [OpenMOSE MTP](mtp.md)。

先查 [运行指南](../../../../docs/run.zh-CN.md)、[HTTP 示例](../../../../docs/http-api.zh-CN.md) 和 [接口参考](../../../../rwkv_lightning_api_doc.md)。英文见 [Run](../../../../docs/run.md)、[HTTP examples](../../../../docs/http-api.md)、[API reference](../../../../rwkv_lightning_api_doc.en.md)。

本地单模型联调示例。将 `MODEL` 指向已存在的权重，使用空闲端口和独立工作目录。

```bash
BUILD_DIR=build
MODEL=/path/to/model.pth
RUN_DIR=$(mktemp -d)
SERVER_BIN=$(realpath "$BUILD_DIR/rwkv_lighting_cuda")
VOCAB=$(realpath assets/rwkv_vocab_v20230424.txt)
MODEL=$(realpath "$MODEL")
(
  cd "$RUN_DIR" || exit
  "$SERVER_BIN" --model-path "$MODEL" --vocab-path "$VOCAB" \
    --host 127.0.0.1 --port 18000 --state-db-path "$RUN_DIR/rwkv_sessions.db"
)
```

在另一个终端先查 `GET /v1/server/status` 中的已加载模型，再发最小生成请求：

```bash
curl -fsS http://127.0.0.1:18000/v1/server/status
curl -fsS http://127.0.0.1:18000/v1/batch/completions \
  -H 'Content-Type: application/json' \
  -d '{"contents":["English: Hello\n\nChinese:"],"max_tokens":24,"top_k":1,"stream":false}'
```

| 需求 | 契约和源码 |
| --- | --- |
| OpenAI 兼容对话、文本续写、Responses 与结构化输出 | 对话走 `/v1/chat/completions`（`messages`），文本续写走 `/v1/completions`（`prompt`），无状态文本 Responses 走 `/v1/responses`（`input` / `text.format`），原生批量续写走 `/v1/batch/completions`（`contents`）。`response_format` / `text.format` 支持 JSON Schema 约束解码（独立字节状态机在 [json_schema_constraint.cpp](../../../../src/inference/json_schema_constraint.cpp)）。流式统计通过 `stream_options.include_usage` 启用。查 [chat 路由](../../../../src/server/router/chat_routes.cpp)、[responses 协议](../../../../src/server/router/responses.cpp) 与 [batch 路由](../../../../src/server/router/batch_routes.cpp)。 |
| SSE、停止、暂停与恢复 | 流式传输与连接关闭由 `run_sse_stream` / `register_sse_close_advice` 管理，Chat/Completions 按 choice `index` 累积增量并以 `[DONE]` 结束，Responses 发送带 `sequence_number` 的具名事件。字符串 `stop` 与 `stop_tokens` 互斥（仅 `/v1/completions` 兼容单个字符串和 `null`）。字符串命中保留停止串并报告 `matched_stop`。按路由确认控制、usage 和错误响应。查 [生成帮助实现](../../../../src/server/router/generation_helpers.cpp) 与 [服务控制](../../../../src/server/router/server_routes.cpp)。 |
| 动态模型 | `--enable-dynamic-loading` 使 `--model-path` 指向模型目录。用 `GET /v1/models` 取 ID，`POST /v1/model/load` 切换，验证服务实际加载的模型。OpenAI 端点（`/v1/chat/completions`、`/v1/completions`、`/v1/responses`）在传入 `model` 时校验是否与当前已加载模型 ID 一致，不匹配返回 HTTP 404（`code: "model_not_found"`）；原生端点保留兼容性。查 [ModelRouter](../../../../src/server/rwkv_model_router.cpp) 和 [模型路由](../../../../src/server/router/model_routes.cpp)。 |
| 上传 state、会话和缓存 | 上传的初始 state 用 `state_id`，有状态续写用 `session_id`，prefix cache 用于复用已见前缀。查 [兼容性与 state 形状](../../../../docs/state-upload-compatibility.zh-CN.md)、[上传路由](../../../../src/server/router/uploaded_state_routes.cpp)、[会话路由](../../../../src/server/router/session_routes.cpp) 和 [StateCacheManager](../../../../src/server/rwkv_state_cache.cpp)。 |
| 运行时 adapter | 查 [HTTP 注册与调用样例](../../../../docs/http-api.zh-CN.md)、[MiSS](../../../../src/miss/README.zh-CN.md)、[NoRA](../../../../src/nora/README.md) 和 [adapter 路由](../../../../src/server/router/adapter_routes.cpp)。检查基模身份、adapter 版本、scale，以及同一请求的 adapter 绑定。 |

<a id="sampling"></a>
## 生成采样参数

- 对照 [GenerateOptions](../../../../include/rwkv/runtime/rwkv_server_backend.hpp)、[请求解析](../../../../src/server/router/generation_helpers.cpp) 和[通用生成参数](../../../../rwkv_lightning_api_doc.md)。复现客户端行为时区分省略字段与显式值。默认 Top-K 为 500，`top_k=0` 表示全词表，`temperature<=0`、`top_p<=0` 或 `top_k=1` 走贪心。正温度下限为 0.2。
- 提示词不累计惩罚。首次生成后即计入存在和频率两项，只有频次计数衰减。验证频率单开时显式设 `alpha_presence=0`。生成参数只适用于推理服务，另查[打分路由](../../../../src/server/router/batch_routes.cpp)的中性采样限制和[在线 RL 服务](training.md)自己的采样规则。
- 排查长解码分叉按[采样回归](validation.md#albatross)固定各步输入与抽样值。

## 调度、显存和数值定位

- 生成入口在 [generation.cpp](../../../../src/inference/engine_modules/generation.cpp)，模板和分词在 [prompt.cpp](../../../../src/inference/engine_modules/prompt.cpp)。前缀命中与状态拷贝查 [prompt_cache.cpp](../../../../src/inference/engine_modules/prompt_cache.cpp)。
- SSE、取消与背压查 [request.cpp](../../../../src/inference/engine_modules/request.cpp)。回调在请求线程执行。GPU 工作线程的接纳和主循环查 [scheduler.cpp](../../../../src/inference/engine_modules/scheduler.cpp)，分块与工作区回收查 [prefill.cpp](../../../../src/inference/engine_modules/prefill.cpp)。
- 行状态错位先查 [slots.cpp](../../../../src/inference/engine_modules/slots.cpp) 的物理槽位与状态迁移。混合调度查 [hybrid.cpp](../../../../src/inference/engine_modules/hybrid.cpp)，采样、停止和传统解码查 [decode.cpp](../../../../src/inference/engine_modules/decode.cpp)。

- `--decode-batch-size` 是服务活动解码槽位，`--chunk-size` 是服务 prefill 分块，HTTP `chunk_size` 是 SSE 刷新粒度。查 [连续批处理](../../../../docs/continuous-batching.zh-CN.md) 和 [InferenceEngine](../../../../src/inference/rwkv_inference_engine.cpp)。
- 排队或显存错误先读 status 的 `prefill_queue`、`active_requests` 和服务日志。启动 `hard_max_bsz` 是默认分块下的参考值。当前 [准入实现](../../../../src/server/rwkv_prefill_admission.cpp) 按请求长度、实时空闲显存、保留字节和可复用 workspace 估算。用同一请求形状复现，记录活跃时与回到空闲后的指标。
- 字符串差异先确认 prompt 模板或原始字符串、精确 token 化、停止设置、采样与状态来源。再分别检查单条、混合 batch、长 prefill、SSE、缓存冷/热和跨会话隔离。查 [tokenizer](../../../../src/inference/rwkv_tokenizer.cpp)、[sampler](../../../../src/inference/rwkv_sampler.cpp) 和 [验证手册](validation.md)。
- 定位 CUDA/HIP 数值或性能问题时，从 [源码分层](../../../../src/README.md) 进入 [CUDA 模型模块](../../../../cuda/modeling_rwkv7/) 或 [HIP 模型模块](../../../../hip/modeling_rwkv7/)。按权重加载、forward、linear、state 或 kernels 缩小范围。检查 [共享后端接口](../../../../include/rwkv/runtime/rwkv_server_backend.hpp) 和解析到的实际 precision、矩阵形状、adapter、稀疏模式与设备架构。
- 改图捕获或 runtime adapter 时，检查 shape、adapter 身份、workspace 生命周期和回退路径，按 [HIP 后端说明](../../../../hip/doc/backend/README.zh-CN.md) 核对设备专属开关。改 embedding 输入前向时，从共享后端的 `forward_embeds` 和 [embedding 前向测试](../../../../test/inference/embed_forward_test.cpp) 进入，并确认调用方所在后端的实现。

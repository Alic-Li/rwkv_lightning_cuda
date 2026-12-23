<a name="2-rwkv_lightning_cuda"></a>

# RWKV Lightning CUDA HTTP API

[English](rwkv_lightning_api_doc.en.md)

[中文 README](README_zh.md) · [中文 curl 示例](docs/http-api.zh-CN.md) · [English examples](docs/http-api.md)

本文描述 `rwkv_lighting_cuda` 推理服务的 HTTP 接口。聊天补全支持 OpenAI 风格的请求与响应，批量补全、会话状态和服务管理使用下文列出的项目接口。

### 1. 服务启动与基础约定

```bash
./rwkv_lighting_cuda \
  --model-path /path/to/model.pth \
  --vocab-path /path/to/rwkv_vocab_v20230424.txt \
  --host 127.0.0.1 \
  --port 8000 \
  --chunk-size 128 \
  --chunk-load \
  --state-db-path rwkv_sessions.db \
  --password your-password
```

动态模型加载使用同一启动程序，但 `--model-path` 改为包含模型文件的目录：

```bash
./rwkv_lighting_cuda \
  --model-path /path/to/models \
  --enable-dynamic-loading \
  --chunk-load \
  --vocab-path /path/to/rwkv_vocab_v20230424.txt
```

| 启动参数 | 必需 | 默认值 | 说明 |
|---|---:|---|---|
| `--model-path` | 是 | 无 | RWKV `.pth` 或 `.rwkvq` 模型文件路径。 |
| `--vocab-path` | 是 | 无 | RWKV tokenizer 词表路径。 |
| `--host` | 否 | `127.0.0.1` | 监听地址；需要远程访问时可显式设置为 `0.0.0.0`。 |
| `--port` | 否 | `8000` | HTTP 端口。 |
| `--chunk-size` | 否 | `128` | prompt prefill 的 token 分块大小，必须为正整数。该参数不等于请求 JSON 中的 `chunk_size`。 |
| `--decode-batch-size` | 否 | `64` | 连续批处理的活动解码行数上限，必须为正整数。 |
| `--state-db-path` | 否 | `rwkv_sessions.db` | 会话状态 SQLite 数据库。 |
| `--password` | 否 | 禁用鉴权 | 启用 Bearer token 或 JSON `password` 鉴权。 |
| `--wkv32` | 否 | 关闭 | 使用 FP32 WKV state 和 FP16 IO。 |
| `--cmix-sparse` | 否 | `no-fc` | `on` 等同于 `no-fc`，`off` 使用稠密 FFN。 |
| `--chunk-load` | 否 | 关闭 | 使用持久文件流和两个可复用的 32 MiB pinned 缓冲分块读取、上传和预处理权重；每批完整载入并完成 4 层后再同步，不会将整个 `.pth` 或整个大张量载入内存。Linux 下每次读取后还会提示内核回收对应文件缓存。动态加载模式同样生效。 |
| `--enable-dynamic-loading` | 否 | 关闭 | 启用按需模型加载。启用后 `--model-path` 必须是目录；扫描目录顶层的 `.pth` 和 `.rwkvq` 文件。 |

[CUDA](docs/run.zh-CN.md#mtp) 和 [HIP](docs/run.zh-CN.md#mtp-hip) 后端仅在启动传入 `--mtp-path` 时启用 MTP。基模纯解码的活动行数上限由 `--mtp-max-batch-size` 指定（1–128，默认 32，含上限）。超出时走普通解码。`--mtp-k` 默认 3，`--mtp-stats` 打开统计。HTTP 请求和响应格式不变，请求无法覆盖这些参数。

所有 JSON 请求都必须带：

```http
Content-Type: application/json
```

否则 Drogon 不会把请求体识别为 JSON，并返回：

```json
{"error":"Invalid JSON"}
```

服务支持 CORS，所有已注册路由均支持 `OPTIONS` 预检。流式响应使用
`text/event-stream; charset=utf-8`，建议客户端使用 `curl -N` 或关闭代理缓冲。

### 2. 鉴权

如果服务以 `--password` 启动，可使用以下任一方式：

```http
Authorization: Bearer your-password
```

或：

```json
{"password":"your-password"}
```

鉴权失败返回 HTTP `401`：

```json
{"error":"Unauthorized: invalid or missing password"}
```

当前 `/v1/server/status` 和 `/translate/v1/batch-translate` 不执行密码校验；前者还会返回
模型文件路径。若服务暴露到非可信网络，应由反向代理、Cloudflare Access 或防火墙保护这些路由。

### 3. 接口总览

| Method | Path | 用途 | 支持流式 |
|---|---|---|---:|
| `GET` | `/v1/models` | 查询已加载和可加载模型 | 否 |
| `POST` | `/v1/model/load` | 显式加载或切换模型（仅动态模式） | 否 |
| `POST` | `/v1/tokens/count` | 计算 token 数 | 否 |
| `POST` | `/v1/state/upload` | 上传初始 state 文件 | 否 |
| `GET` / `POST` | `/v1/state/list` | 列出已上传 state | 否 |
| `DELETE` / `POST` | `/v1/state/delete` | 删除已上传 state | 否 |
| `POST` | `/v1/adapters` | 注册 MiSS 或 NoRA 推理 adapter 到 CPU RAM | 否 |
| `GET` | `/v1/adapters` | 列出 adapter、版本与缓存指标 | 否 |
| `DELETE` | `/v1/adapters` | 删除 adapter 注册 | 否 |
| `POST` | `/v1/chat/completions` | OpenAI 风格单请求聊天补全 | 是 |
| `POST` | `/v1/completions` | OpenAI 风格原始文本续写，支持多个 prompt | 是 |
| `POST` | `/v1/responses` | 无状态文本输入与 Responses 事件流 | 是 |
| `POST` | `/v1/batch/completions` | 多 prompt 批量补全 | 是 |
| `POST` | `/v1/score` | 给指定续写逐词元打分 | 否 |
| `POST` | `/translate/v1/batch-translate` | 批量翻译 | 否 |
| `POST` | `/state/chat/completions` | 带 RWKV state cache 的单会话补全 | 是 |
| `POST` | `/state/status` | 查询会话缓存 | 否 |
| `POST` | `/state/delete` | 删除会话状态 | 否 |
| `GET` | `/v1/server/status` | 服务、推理请求和性能状态 | 否 |
| `POST` | `/v1/server/stop` | 停止一个或全部活动生成 | 否 |
| `POST` | `/v1/server/pause` | 暂停一个活动生成 | 否 |
| `POST` | `/v1/server/resume` | 恢复可续推的聊天流 | 固定为 SSE |

动态模式通过 `POST /v1/model/load` 加载模型。依赖模型的请求在尚未加载模型或切换过程中可能返回 HTTP `503`。上传初始 state 和管理适配器注册可以在加载模型前使用。

### 4. 通用生成参数

以下参数适用于 `/v1/chat/completions`、`/v1/batch/completions` 和
`/state/chat/completions`：

| 字段 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `model` | string | 已加载模型名 | Chat Completions、Completions 和 Responses 要求显式传入的 ID 与当前加载的模型一致，否则在开始流式传输前返回 HTTP 404 和 `model_not_found`。省略时使用已加载模型。切换模型请调用 `/v1/model/load`。 |
| `max_tokens` | integer | `8192` | 最多生成的 token 数。 |
| `temperature` | number | `1.0` | 非正值时贪心解码，正值最低按 `0.2` 计算。 |
| `top_k` | integer | `500` | 先选得分最高的 K 个 token，再在其中计算 softmax。非正值使用全词表。 |
| `top_p` | number | `0.5` | 保留累计概率首次达到阈值的 token 及之前的所有候选。非正值时贪心解码。 |
| `alpha_presence` | number | `1.0` | 对本次解码已生成过的 token 施加固定惩罚，不随时间衰减。 |
| `alpha_frequency` | number | `0.1` | 乘以衰减后的出现次数，从首次生成起生效，可单独使用。 |
| `alpha_decay` | number | `0.99` | 每步采样后仅将频次计数乘以此值，再给选中的 token 加一次计数。 |
| `stop_tokens` | integer[] | `[0,261,24281]` | 停止 token ID；命中的 token 不出现在输出中。与 `stop` 互斥，一次请求只能传其中一个字段。 |
| `stop` | string[] | 不启用字符串停止 | 非空字符串组成的停止序列数组，例如 `["</tool_call>", "\nUser:"]`；命中的字符串保留在输出中。与 `stop_tokens` 互斥。 |
| `stream` | boolean | `false` | 是否使用 SSE。 |
| `chunk_size` | integer | 因路由而异 | 流式输出累计多少 token 后发送一次；小于 `1` 时按 `1` 处理。 |
| `force_reasoning` | boolean | `false` | 启用内部 reasoning token mask。聊天接口使用 think 字段时会覆盖此值。 |
| `adapter_id` | string | 无 | 绑定已注册的 MiSS 或 NoRA adapter；一个请求或 batch 只能绑定一个 adapter。 |
| `adapter_version` | string | 最新注册版本 | 可选的内容版本；请求准入时固定，不会在生成中途切换。 |
| `adapter_scale` | number | manifest scale | 可选的绝对有效 scale 覆盖值。 |
| `password` | string | 无 | 可选的 JSON 鉴权凭据。 |

**采样兼容性**  CUDA 和 HIP 使用 [Albatross 的采样顺序](docs/sampling.zh-CN.md)。HTTP 字段名和类型保持不变。升级后，省略字段的请求会采用表中的新默认值。需要固定配置的客户端应显式传入全部六个采样字段。

**零温度**　设 $s_i$ 为应用惩罚和约束后的 token 得分。在 Top-K 候选集合 $K$ 内，正温度的概率为
$p_i=\exp((s_i-\max_K s)/T)/\sum_{j\in K}\exp((s_j-\max_K s)/T)$，随后应用 Top-P。这里 $T$ 为有效温度，正值下限为 0.2。理论上，最高分唯一时，$T\to0^+$ 会使该 token 的概率趋于 1。传 `temperature: 0` 时直接走 `top_k: 1`，取最高分，平分时选 ID 较小者，跳过 softmax 和随机抽样。

提示词不计入重复惩罚。设 `alpha_presence=0.5`、`alpha_frequency=0.8`、`alpha_decay=0.9`，首次生成某个 token 后，下一步对它的惩罚约为 `1.3`。连续两次生成后约为 `2.02`。若要只按频次惩罚，显式传入 `"alpha_presence": 0` 并设置正的 `alpha_frequency`。

`chunk_size` 是输出刷新粒度，不是 prefill 分块。prefill 分块由进程启动参数
`--chunk-size` 全局控制，默认 `128`。

初始 state 文件的上传、列表和删除，以及 MiSS / NoRA 适配器的注册、版本选择、列表、删除、
鉴权和生成示例，统一维护在 [HTTP API 中文文档](docs/http-api.zh-CN.md#状态与适配器端点速查)。
推理包及缓存见 [MiSS](src/miss/README.zh-CN.md) 与 [NoRA](src/nora/README.md)。

#### 请求字符串停止（`stop`）

CUDA 后端的 `/v1/chat/completions`、`/v1/batch/completions`、
`/state/chat/completions`、`/translate/v1/batch-translate` 和 `/v1/server/resume`
支持以下两种停止方式，**一次请求只能传其中一个字段**：

| 停止方式 | 请求字段示例 | 命中后的输出 |
|---|---|---|
| token ID 停止 | `"stop_tokens": [0, 261, 24281]` | 不包含命中的停止 token。 |
| 字符串停止 | `"stop": ["</tool_call>", "\nUser:"]` | 包含命中的停止字符串，并返回 `matched_stop`。 |

两个字段同时出现时返回 HTTP `400`，即使其中一个或两个值为 `[]` 或 `null`。
例如 `{"stop_tokens": [], "stop": ["</tool_call>"]}` 也是无效请求。
`stop` 必须是数组，元素必须是非空字符串；`"stop": "END"`、`"stop": [""]`
和 `"stop": null` 均无效。`stop: []` 表示禁用配置的停止条件，也不会沿用默认停止 token。
普通生成请求两者都不传时使用该接口默认的停止 token；恢复请求的继承规则见下文。

字符串停止请求示例（使用时不要再传 `stop_tokens`）：

```json
{
  "messages": [{"role": "user", "content": "请回答问题，最后输出 </tool_call>。"}],
  "max_tokens": 256,
  "stream": false,
  "stop": ["</tool_call>", "\nUser:"]
}
```

检测仅针对本次新生成文本，在每个 token 解码后精确匹配文本后缀，区分大小写，
支持跨 token 和 UTF-8 字节边界，与流式 `chunk_size` 无关。prompt 中的停止串不会触发停止。
多个停止串同时命中时，`matched_stop` 返回请求数组中最靠前的一个。
命中的停止串保留在输出中，相关 token 计入生成数量；最后一个允许生成的 token
命中时仍返回 `finish_reason: "stop"`。

命中后的 choice 示例：

```json
{
  "index": 0,
  "message": {"role": "assistant", "content": "回答内容</tool_call>"},
  "finish_reason": "stop",
  "matched_stop": "</tool_call>"
}
```

SSE 会立即刷新该行待输出文本，再发送带空 `delta`、`finish_reason: "stop"`
和 `matched_stop` 的结束事件。批量请求逐行独立检测和结束；翻译接口在
`translations[]` 中返回结束原因和命中的字符串。token ID 停止、长度限制和管理性中止
不返回 `matched_stop`。动态模型模式的聊天和批量接口同样支持上述参数。

`/v1/server/resume` 未传两个停止字段时，沿用暂停时的停止配置及文本尾部，
支持跨暂停点匹配；显式传入其中一个字段时替换原配置，并清空原文本尾部。

### 5. Thinking 模式

`/v1/chat/completions` 支持：

| `think_type` | Prompt 尾部行为 | 强制 reasoning mask |
|---|---|---:|
| `fast` | `Assistant: <think></think` | 否 |
| `free` | `Assistant: <think` | 是 |
| `preferChinese` / `prefer_chinese` | `Assistant: <think>嗯` | 是 |
| `en` | 在最后用户消息添加 `(think)` | 是 |
| `enShort` / `en_short` | 添加 `(think a bit)` | 是 |
| `enLong` / `en_long` | 添加 `(think a lot)` | 是 |

兼容布尔字段 `think` 和 `enable_think`：`true` 等价于 `free`，`false` 等价于
`fast`。当有效的 `think_type` 与布尔字段同时出现时，以 `think_type` 为准。

### 6. `POST /v1/chat/completions`

接受 OpenAI 风格的 `messages`。`content` 可以是字符串，也可以是文本 part 数组：

```json
{
  "messages": [
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user", "content": "你好，请简单介绍 RWKV。"}
  ],
  "stream": false,
  "think_type": "fast",
  "max_tokens": 512,
  "temperature": 1.0,
  "top_k": 5,
  "top_p": 0.3,
  "alpha_presence": 2.0,
  "alpha_frequency": 0.2,
  "alpha_decay": 0.99,
  "chunk_size": 1
}
```

也可传顶层 `system` 字段。为了兼容旧客户端，接口还接受 `contents` 数组，但在聊天接口中
只使用第一项，并把它作为额外的 User 消息。当前仅处理文本，不支持图片、音频、tool call 或 `n > 1`。可用 `max_completion_tokens` 指定输出上限。

非流式响应：

```json
{
  "id": "req-1785945600-1",
  "object": "chat.completion",
  "created": 1785945600,
  "model": "api-test",
  "choices": [
    {
      "index": 0,
      "message": {"role": "assistant", "content": "..."},
      "finish_reason": "stop"
    }
  ],
  "usage": {
    "prompt_tokens": 42,
    "completion_tokens": 20,
    "total_tokens": 62
  }
}
```

流式请求示例：

```bash
curl -N 'http://127.0.0.1:8000/v1/chat/completions' \
  -H 'Content-Type: application/json' \
  -H 'Authorization: Bearer your-password' \
  --data '{
    "messages":[{"role":"user","content":"你好"}],
    "stream":true,
    "max_tokens":128,
    "chunk_size":1
  }'
```

数据事件形如：

```text
data: {"id":"req-...","object":"chat.completion.chunk","created":1785945600,"model":"api-test","choices":[{"index":0,"delta":{"content":"你"}}]}

data: {"id":"req-...","object":"chat.completion.chunk","created":1785945600,"model":"api-test","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}

data: [DONE]
```

#### JSON Schema 约束解码

```json
{
  "messages": [{"role": "user", "content": "Only output London."}],
  "temperature": 0, "max_tokens": 32,
  "response_format": {
    "type": "json_schema",
    "json_schema": {
      "name": "place", "strict": true,
      "schema": {
        "type": "object",
        "properties": {"city": {"type": "string", "enum": ["Paris"]}},
        "required": ["city"], "additionalProperties": false
      }
    }
  }
}
```

正常完成时 `choices[0].message.content` 是 `{"city":"Paris"}`。服务把 Schema 编译成字节状态机，每次采样前只允许能延续合法前缀的 token。闭合根对象后立即停止。此模式自动关闭 thinking 前缀，不能同时指定 `stop` 或 `stop_tokens`。

- 根节点须是带 `properties` 的对象。所有声明的字段均按键名顺序生成，包含可选字段，不添加其他字段。支持嵌套对象、带 `items` 的数组、`string`、`integer`、`number`、`boolean`、`null`、标量 `enum` 和 `const`。`title`、`description` 只作为注解。
- 使用 `json_schema` 即启用约束。深度上限为 32，状态数上限为 4096。超限或使用 `$ref`、`anyOf`、`pattern`、数值范围等未支持的约束时，在开始 SSE 前返回 HTTP 400。
- 生成预算不足时，Chat 返回 `finish_reason: "length"`，Responses 返回 `status: "incomplete"`。中断或截断的部分文本可能不是完整 JSON，调用方应检查结束状态再解析。

#### `POST /v1/completions`

```json
{"prompt":["English: Hello\n\nChinese:","1 + 1 ="],"temperature":0,"max_tokens":16}
```

`prompt` 可以是非空字符串或非空字符串数组。每个输入直接续写一次，不套用聊天模板。普通响应和 SSE 均使用 `object: "text_completion"` 和 `choices[].text`，按 `index` 对应输入。`usage` 汇总整批。暂不支持 token ID 输入、`echo`、`suffix`、多候选和 `logprobs`。

#### `POST /v1/responses`

```json
{"instructions":"用中文回答。","input":"介绍一下 RWKV。","max_output_tokens":64,"stream":true}
```

`input` 接受字符串或消息数组，支持 `user`、`assistant`、`system`、`developer` 角色。内容可以是字符串或 `input_text`、`output_text` 文本段数组。默认关闭 thinking 前缀。将上例的 `json_schema` 对象加上 `"type":"json_schema"` 放在 `text.format` 即可使用相同约束。该接口只处理无状态文本，不支持工具、存储、后台运行或 `previous_response_id`。

普通响应读取 `output[0].content[0].text`，Python SDK 可读 `response.output_text`。SSE 从 `response.created` 开始，拼接 `response.output_text.delta` 的 `delta`。检查 `response.completed` 或 `response.incomplete` 事件的 `response.usage`，字段为 `input_tokens`、`output_tokens` 和 `total_tokens`。该流以具名终止事件结束。

### 7. `POST /v1/batch/completions`

同一次请求并行处理多个 prompt：

```json
{
  "model": "api-test",
  "contents": [
    "English: Hello\n\nChinese:",
    "English: Good morning\n\nChinese:"
  ],
  "stream": true,
  "max_tokens": 256,
  "chunk_size": 8,
  "metrics": true
}
```

`contents` 必须是非空数组。SSE 中每个 choice 使用原始输入位置作为 `index`；不同 index
的事件可能交错到达。流式 `chunk_size` 默认 `8`。非流式响应为：

```json
{
  "id": "rwkv7-fast-batch",
  "object": "chat.completion",
  "model": "api-test",
  "choices": [
    {
      "index": 0,
      "message": {"role": "assistant", "content": "你好"},
      "finish_reason": "stop"
    }
  ]
}
```

`metrics`、`report_metrics` 或 `include_metrics` 任一为 `true` 时，服务会记录该请求的
prefill/decode 指标，供 `/v1/server/status` 查询；这些字段不会把 metrics 或 usage 直接
加入补全响应。

#### 逐词元打分

向 `POST /v1/score` 提交非空 `prompt`，并在 `completion` 和 `token_ids` 中二选一。
服务器依次计算 1 至 65,536 个续写词元的概率，遇到停止词元也会继续打分。
前缀与续写文本分别分词。精确重放请传词元 ID。此接口仅返回非流式 JSON。

```json
{"prompt":"English: Hello\nChinese:","completion":"你好"}
```

```json
{"prompt":"Hello","token_ids":[1,2,3]}
```

生成时如需同时取得打分，向 `POST /v1/batch/completions` 提交单条提示，
设置 `logprobs: true` 并显式指定以下采样参数。

```json
{"contents":["Hello"],"logprobs":true,"temperature":1,"top_p":1,"top_k":65536,"alpha_presence":0,"alpha_frequency":0,"max_tokens":8}
```

两种打分方式均要求无外部状态，温度和 top-p 均为 1，保留完整词表，
存在惩罚和频率惩罚为 0，关闭强制推理。`/v1/score` 默认使用这些设置。
不兼容的参数返回 HTTP 400。

在 JSON 响应或 `[DONE]` 前最后一个 SSE 事件中读取 `choices[0].logprobs`。
其中 `prompt_token_ids` 为前缀 ID，`token_ids` 为续写 ID，
`token_logprobs` 为给定前缀和前面全部词元时对应续写词元概率的自然对数。
采样到的停止词元即使在可见文本中被隐藏，也会保留在打分结果中。

### 8. `POST /translate/v1/batch-translate`

```json
{
  "source_lang": "English",
  "target_lang": "Chinese",
  "text_list": ["Hello", "Good morning"]
}
```

`target_lang` 和非空 `text_list` 为必需字段，`source_lang` 默认 `auto`。该路由的默认生成参数为：
`max_tokens=2048`、`temperature=1.0`、`top_k=1`、`top_p=0.0`、无 repetition penalty，
停止 token 为 `0`。可通过请求中的 `stop_tokens` 或 `stop` 覆盖停止配置，二者互斥。

```json
{
  "translations": [
    {"detected_source_lang":"English","text":"你好"},
    {"detected_source_lang":"English","text":"早上好"}
  ]
}
```

当 `source_lang` 为 `auto` 时，当前 `detected_source_lang` 仍返回字符串 `auto`，服务不会
额外运行语言检测器。

### 9. Stateful API

#### `POST /state/chat/completions`

```json
{
  "session_id": "user-42",
  "contents": ["User: 请记住数字 17。\n\nAssistant:"],
  "stream": true,
  "max_tokens": 128,
  "chunk_size": 8
}
```

约束：

- `session_id` 必须非空。
- `contents` 必须恰好包含一个 prompt；stateful 推理只支持 batch size `1`。
- 首次访问创建空 state；之后从 L1 VRAM、L2 RAM 或 SQLite 中恢复，并在生成结束后写回。
- 不要并发写入同一个 `session_id`。服务允许并发请求，但同一会话的并发写回存在后完成者覆盖先完成者状态的风险。

非流式响应对象与 batch completion 类似，`id` 为 `rwkv7-fast-state`。流式格式与普通聊天
SSE 相同，流式 `chunk_size` 默认 `8`。

#### `POST /state/status`

请求体可为空对象：

```json
{}
```

响应包含三级缓存数量及会话列表：

```json
{
  "status": "success",
  "l1_cache_count": 1,
  "l2_cache_count": 0,
  "database_count": 3,
  "total_sessions": 4,
  "sessions": [
    {"session_id":"user-42","cache_level":"L1 (VRAM)"}
  ]
}
```

SQLite 中的条目还会包含 `timestamp`。

#### `POST /state/delete`

```json
{"session_id":"user-42"}
```

成功返回 HTTP `200` 和 `status: "success"`；不存在时返回 HTTP `404` 和
`status: "not_found"`。

### 10. Token 与模型接口

#### `POST /v1/tokens/count`

支持三种输入，按 `text`、`messages`、`contents` 的优先级选择：

```json
{"text":"hello RWKV"}
```

```json
{"messages":[{"role":"user","content":"hello RWKV"}]}
```

```json
{"contents":["prompt one", "prompt two"]}
```

`messages` 会先套用聊天 prompt 模板再计数；`contents` 会连接为一个字符串后计数。响应：

```json
{"tokens":5}
```

#### `GET /v1/models`

普通单模型模式下，`data` 只包含启动时加载的模型。使用
`--enable-dynamic-loading` 时，响应还包含：

- `loaded`：当前驻留在显存中的模型 ID；服务启动后尚未调用加载接口时为 `null`；
- `available`：`--model-path` 目录中可加载的全部模型 ID；
- `data[].status`：当前模型为 `loaded`，其余模型为 `available`。

```json
{
  "object": "list",
  "loaded": "rwkv7-g1i-7.2b-20260805-ctx16384",
  "available": [
    "rwkv7-g1d-0.4b-20260210-ctx8192",
    "rwkv7-g1i-7.2b-20260805-ctx16384"
  ],
  "data": [
    {
      "id": "rwkv7-g1i-7.2b-20260805-ctx16384",
      "object": "model",
      "created": 1785945600,
      "owned_by": "rwkv_lighting_cuda",
      "status": "loaded"
    }
  ]
}
```

#### `POST /v1/model/load`

仅在使用 `--enable-dynamic-loading` 启动时可用。请求体中的 `model` 必须是
`GET /v1/models` 返回的 `available` ID：

```bash
curl -sS -X POST 'http://127.0.0.1:8000/v1/model/load' \
  -H 'Content-Type: application/json' \
  -H 'Authorization: Bearer your-password' \
  --data '{"model":"rwkv7-g1i-7.2b-20260805-ctx16384"}'
```

成功响应：

```json
{
  "object": "model",
  "id": "rwkv7-g1i-7.2b-20260805-ctx16384",
  "loaded": true
}
```

模型切换按请求到达顺序（FIFO）排队。切换任务会等待当前模型的所有推理请求结束，释放旧
模型显存后加载新模型。多个推理请求可并发共享同一个已加载模型；推理请求中的 `model`
字段不会自动触发加载或模型切换。动态模式中尚未加载模型时，推理请求返回 HTTP `503`。

### 11. 服务控制与并发请求

服务允许多个 generation 同时运行，不再因已有请求而返回
`{"error":"Another generation is active"}`。所有生成请求会先进入 FIFO admission queue：

- 模型加载完成后根据当时空闲显存记录 `hard_max_bsz`，单个请求永远不能超过该上限；
- FIFO 队首在等待期间每 100ms 重新读取空闲 VRAM，动态计算 `dynamic_max_bsz`；
- permit 释放时立即刷新容量并唤醒等待请求；
- 动态估算包含 recurrent state、按 `--chunk-size` 计算的 prefill 激活、logits、128 MiB
  cuBLASLt workspace，并保留 `max(512 MiB, free VRAM 的 10%)` 安全空间；
- 流式请求在队列中被 stop/pause 后会取消等待，不再占用 permit。

通过准入的请求共享当前模型的连续批处理调度器。`--decode-batch-size` 限制活动解码行数，`--chunk-size` 决定每次预填充的块长。调度细节见[连续批处理](docs/continuous-batching.zh-CN.md)。

单个 batch 超过硬上限时，非流式接口返回 HTTP `400`；已建立的 SSE 返回一个 error event：

```json
{
  "error":"bsz overflow, Max bsz=16",
  "request_bsz":32,
  "max_bsz":16
}
```

#### `GET /v1/server/status`

关键响应字段：

| 字段 | 说明 |
|---|---|
| `status` | `running` 或 `loading`。动态模式尚未加载模型时，检查 `model.loaded`。 |
| `api_version` / `engine_version` | API 与引擎版本。 |
| `model` | 已加载模型 ID、名称和文件路径。 |
| `capabilities` | stream、session cache、pause/resume、chunk prefill、concurrent generation 等能力。 |
| `prefill_chunk_size` | 启动时设置的 prefill 分块大小。 |
| `prefill_queue` | 当前硬/动态 bsz 上限、已预留 bsz、排队请求数及显存估算数据。 |
| `active_request` | 最近启动且仍活动的请求，保留用于兼容旧客户端；无请求时为 `null`。 |
| `active_requests` | 所有活动请求数组。 |
| `last_request` | 最近完成的请求快照。 |
| `paused_requests` | 可恢复的暂停请求数组。 |

活动请求包含 `id`、`endpoint`、`model`、`created`、`prompt_tokens`、
`prefilled_tokens`、`generated_tokens`、`max_tokens`、停止/暂停标记、prefill/decode
速度和进度；stateful 请求还包含 `state_key`。

`prefill_queue` 包含 `hard_max_bsz`、`dynamic_max_bsz`、`reserved_bsz`、`available_bsz`、
`queued_requests`、`free_vram_bytes`、`total_vram_bytes`、`reserve_vram_bytes` 和
`bytes_per_bsz`。动态上限随其他进程、state cache 和活动推理占用的显存变化，因此客户端
不应缓存该值作为长期常量。

#### `POST /v1/server/stop`

```json
{"request_id":"req-1785945600-1"}
```

指定 `request_id` 时只停止该请求；省略时向所有活动请求发出停止信号。停止是协作式的，
推理线程会在下一个生成迭代检查信号。

#### `POST /v1/server/pause`

```json
{"request_id":"req-1785945600-1"}
```

指定 ID 时暂停对应请求；省略时选择最近启动的活动请求。当前只有流式
`/v1/chat/completions` 会保存完整的 state 和 logits 供恢复。对 batch/stateful 流发出
pause 只会令当前生成提前结束，不会产生可供 `/v1/server/resume` 使用的记录。

#### `POST /v1/server/resume`

```json
{
  "request_id": "req-1785945600-1",
  "max_tokens": 256,
  "chunk_size": 1
}
```

也接受 `session_id` 作为 `request_id` 的兼容别名。该接口始终返回 SSE。省略
`max_tokens` 时继续生成原请求剩余的 token 数；显式传入时使用新的上限。暂停记录被取出后
即从 paused registry 删除。找不到记录返回 HTTP `404`。

### 12. SSE 结束语义、`finish_reason` 与 usage

#### 当前实现

生成接口按实际结束原因返回 `choices[].finish_reason`：命中 `stop_tokens` 或 `stop`
时为 `stop`，耗尽 `max_tokens` 时为 `length`；最后一个允许的 token 恰好命中停止条件
时仍为 `stop`。批量请求逐行记录结束原因，显式调用服务端 stop/pause 也使用 `stop`。
字符串停止额外返回 `matched_stop`，其余结束方式不返回该字段。

Chat SSE 内容事件的 `finish_reason` 为 `null`，每行结束时发送空 `delta` 和实际结束原因，
字符串命中时还包含 `matched_stop`，最后发送 `data: [DONE]`。例如：

```json
{
  "choices": [
    {"index":0,"delta":{},"finish_reason":"stop","matched_stop":"</tool_call>"}
  ]
}
```

在 Chat、Completions、原生 batch、stateful 或 resume 请求中启用流式统计。

```json
{"stream":true,"stream_options":{"include_usage":true}}
```

其他块的 `usage` 为 `null`。所有行结束后、`data: [DONE]` 前会追加一个统计块，下例省略了公共字段。

```text
data: {"choices":[],"usage":{"prompt_tokens":11,"completion_tokens":7,"total_tokens":18}}
```

统计使用实际生成的 token 数，与 `chunk_size` 无关。恢复请求只统计本段，`prompt_tokens` 为 0。默认不额外发送统计块。Chat 和 Completions 的非流式响应始终带 `usage`。

### 13. 错误与状态码

| HTTP 状态 | 常见原因 |
|---:|---|
| `200` | 请求成功；SSE 推理中的运行时异常也可能作为 `data: {"error":"..."}` 事件返回，并保持 HTTP 200。 |
| `204` | `OPTIONS` 预检。 |
| `400` | JSON 无效、缺少字段、prompt 列表为空、同时传入 `stop_tokens` 和 `stop`，或 `stop` 格式无效。 |
| `401` | 密码无效或缺失。 |
| `404` | state、session 或 paused request 不存在。 |
| `409` | 请求在生成完成前被取消。 |
| `500` | 暂停请求状态不完整等服务端错误。 |
| `503` | 请求需要已加载模型，但当前没有可用模型。 |

标准 JSON 错误体为：

```json
{"error":"error message"}
```

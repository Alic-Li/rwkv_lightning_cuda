# 源码结构

[English](README.en.md)

源码按职责组织。BF16 是训练实现的数值类型，不再作为容纳所有训练代码的顶层目录。

| 目录 | 职责 |
| --- | --- |
| `app/` | 训练 CLI 与推理服务的可执行程序入口，训练逻辑在 `tune_modules/` |
| `training/` | 训练执行调度、chunk/tape 生命周期、适配器参数管理和优化器调用；`adapter_checkpoint.cpp` 管理训练恢复和导出流程 |
| `model_train/bf16/` | RWKV block/model 的 BF16 前向、反向组合、CUDA 训练算子与工作区布局 |
| `../hip/model_train/bf16/` | HIP 模型和 block 前后向执行、WKV 工作区大小计算 |
| `../hip/bf16/` | HIP BF16 基础 GPU 算子、反向算子、损失与优化器内核；不负责文件或 CLI |
| `../cuda/modeling_rwkv7/`、`../hip/modeling_rwkv7/` | 模型权重加载、前向计算、状态管理和推理算子 |
| `io/` | PTH 档案、张量、指纹；`bf16_model_loader.cpp` 流式加载冻结基模，`bf16_state.cpp` 读写 state，`bf16_adapter_writer.cpp` 编码适配器格式 |
| `miss/`、`nora/` | 各适配器算法；`kernels.cu` 用于推理，`training_kernels.cu` 用于 BF16 训练 |
| `state_tuning/` | 训练数据集加载与使用文档 |
| `inference/` | 推理引擎、tokenizer 和 sampler 接口实现 |
| `server/` | 推理 HTTP API、路由、缓存与资源管理 |
| `online_rl/` | 复用训练库和推理后端的在线训练服务 |
| `*_tune_server/` | 各训练 HTTP 服务的启动入口 |
| `utils/` | tokenizer、采样等现有基础实现 |

## 推理引擎

[rwkv_inference_engine.cpp](inference/rwkv_inference_engine.cpp) 初始化引擎，按需创建调度器并提供工作区统计。[调度器内部类型](inference/engine_modules/scheduler.hpp) 由引擎私有，调用方使用 [InferenceEngine 公共接口](../include/rwkv/inference/rwkv_inference_engine.hpp)。

| 代码 | 职责 |
| --- | --- |
| [generation](inference/engine_modules/generation.cpp) · [prompt](inference/engine_modules/prompt.cpp) | 单条、批量与流式生成入口，提示词模板和分词 |
| [prompt_cache](inference/engine_modules/prompt_cache.cpp) | 前缀命中、状态和 logits 在内存与显存之间的传输 |
| [request](inference/engine_modules/request.cpp) · [scheduler](inference/engine_modules/scheduler.cpp) | 请求线程投递和回调，GPU 工作线程接纳请求并调度各组 |
| [prefill](inference/engine_modules/prefill.cpp) · [slots](inference/engine_modules/slots.cpp) | 分块与合批、工作区回收、槽位扩容和状态迁移 |
| [hybrid](inference/engine_modules/hybrid.cpp) · [decode](inference/engine_modules/decode.cpp) | 变长混批、MTP 验证、采样、停止条件与传统解码路径 |
| [采样入口](inference/rwkv_sampler.cpp) · [CUDA](utils/sampling.cu) · [HIP](../hip/sampling.hip) | 逐行采样、FP16 出现记录与频次计数、随机数状态管理。[长解码对照](../docs/sampling.zh-CN.md) |
| [json_schema_constraint](inference/json_schema_constraint.cpp) | JSON Schema 约束解码 / 字节状态机（实现 `TokenConstraint`，独立于 HTTP 路由） |

## 训练 CLI

[rwkv_tune.cpp](app/rwkv_tune.cpp) 调用参数解析，按需启动各个 rank，再进入训练会话。[app/CMakeLists.txt](app/CMakeLists.txt) 让 State、MiSS、NoRA 及其 `_dp` 版本共用 `rwkv_tune_data`。各目标独立编译依赖训练模式的代码。底层执行逻辑见 [Executor 模块表](training/README.md#executor-layout)。

| 代码 | 职责 |
| --- | --- |
| [options](app/tune_modules/options.cpp) · [session](app/tune_modules/session.cpp) | 参数校验、初始化、epoch 循环与异步预取 |
| [batch](app/tune_modules/batch.cpp) · [micro_batches](app/tune_modules/micro_batches.cpp) | 将 JSONL 分段映射到 token、权重与标签，按顺序或长度分组 |
| [step](app/tune_modules/step.cpp) · [distributed](app/tune_modules/distributed.cpp) | 反向传播与优化器更新。只有 `_dp` 目标编译分片和梯度归约代码 |
| [checkpoint](app/tune_modules/checkpoint.cpp) · [metrics](app/tune_modules/metrics.cpp) | 续训、定期保存、最终导出、进度与 JSONL 指标 |

## 构建与依赖

`src/CMakeLists.txt` 组装推理核心和服务；开启 `RWKV7_STATE_TUNING` 后，
`training/CMakeLists.txt` 组装训练库，`app/CMakeLists.txt` 构建三个训练 CLI，并在启用数据并行时构建对应的 `_dp` 版本。
CLI 和训练服务调用训练执行层；执行层组织模型前后向；模型层调用基础算子和
MiSS/NoRA 算子。文件转换集中在 `io/`，checkpoint 的训练配置与恢复流程归训练层。

训练库仍为独立的 `rwkv_bf16_training` 静态库，并提供 `rwkv::training` 别名。
它不链接 FP16/量化推理核心。两个核心继续各自编译所需的公共 I/O 和 tokenizer
源码；本次没有引入新的跨后端链接依赖。WKV 仍复用仓库根目录 `cuda/`、`hip/`
中的 state-passing 实现。HIP 构建将训练 `.cu` 源文件标记为 HIP 语言。

公开 API 继续使用 `include/rwkv/bf16_training/` 和原有命名空间，避免迫使 CLI、
服务、测试及外部调用方同时迁移。公开头文件按接口保持兼容，源文件按实现职责归属。
可执行文件名、CLI 参数、checkpoint/PTH 格式和数值计算顺序保持不变。

训练精度、加载策略和验证说明见 [训练文档](training/README.md)。

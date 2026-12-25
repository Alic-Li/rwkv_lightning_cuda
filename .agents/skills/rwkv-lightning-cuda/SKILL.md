---
name: rwkv-lightning-cuda
description: Develop, review, build and test RWKV Lightning CUDA on CUDA and ROCm/HIP. Use for inference and serving, OpenMOSE MTP, SB6 W4/W6 and W8A16, State/MiSS/NoRA training, online RL, GPU debugging, numerical parity, benchmarks, Launcher, Router and releases.
---

# RWKV Lightning CUDA

从当前 checkout 的仓库根目录运行命令。先选一个相关参考页，再沿链接阅读当前版本的文档、源码或测试。项目概况见 [中文 README](../../../README_zh.md) 或 [English README](../../../README.md)。

| Agent 收到的任务 | 阅读 |
| --- | --- |
| 安装、源码编译、CUDA/HIP、Windows、缺失 target、CPU 工具、打包和 CI | [构建与发布](references/build-and-release.md) |
| 启动服务、API 接入、原始续写、JSON Schema 结构化输出、`/v1/completions`、`/v1/responses`、SSE、停止和恢复、动态模型、state/adapter、调度和显存 | [推理服务与后端](references/inference.md) |
| Albatross 采样、重复惩罚、Top-K/Top-P、长解码逐步对齐 | [采样回归](references/validation.md#albatross) · [推理参数](references/inference.md#sampling) |
| G1l/G1m/G1n 7.2B 的 OpenMOSE MTP、草稿模型架构、原生滑窗注意力、前缀验证、批量阈值、K 调参与加速比 | [MTP 推测解码](references/mtp.md) |
| JSONL、State/MiSS/NoRA、BF16 前后向、续训、分布式训练、在线 RL | [训练与在线 RL](references/training.md) |
| CUDA/HIP W8A16、SB6 W4/W6、量化输出头、校准、合模、量化格式或算子 | [量化与合模](references/quantization.md) |
| Launcher、远程 Agent/Client、Web UI、Router、模型与资源分发 | [Launcher 与 Router](references/deployment.md) |
| CUDA/HIP PR 审查、冲突合并、远程 A/B、Graph 重放、GEMM 缓存和精度排查 | [后端开发与回归排查](references/backend-review.md) |
| 修改后选测试、查失败、7.2B 字符串对齐、吞吐和显存压测 | [验证、回归与基准](references/validation.md) |

## 源码导航

- 从[推理引擎模块表](../../../src/README.md#推理引擎)定位调度、缓存和解码。对外接口在 `include/rwkv/inference/`，调度器私有实现放在 `src/inference/engine_modules/`。
- 离线训练从[训练 CLI 模块表](../../../src/README.md#训练-cli)定位数据、训练步和续训。离线与在线共用的 BF16 执行逻辑查 [Executor 模块表](../../../src/training/README.md#executor-layout)。
- 量化投影按后端定位到 [CUDA](../../../quant/gemmv/) 或 [HIP](../../../hip/quant/)。修改 MTP 草稿头取行时，同时检查[权重匹配](references/mtp.md)和[量化回归](references/quantization.md)。
- 新增实现文件时更新对应的 [推理](../../../src/CMakeLists.txt)、[训练 CLI](../../../src/app/CMakeLists.txt) 或 [训练库](../../../src/training/CMakeLists.txt) 构建清单。按[验证参考](references/validation.md)覆盖受影响的入口。

## 先确认这些设置

- 确认实际二进制、源码版本、平台、CUDA/HIP 后端、权重与词表。CLI 参数查该构建的 `--help`，API 参数查对应服务的文档和实际路由。原生推理 API、在线 RL API 和 Launcher 控制面各有自己的请求契约。
- CUDA/HIP 仅传 `--mtp-path` 启用 MTP，默认 `--mtp-max-batch-size 32 --mtp-k 6 --mtp-min-confidence 0.4 --mtp-copy-match 4`（多并发自动收紧到 `min(k, 3)` 且按有效深度分配缓冲）。超过阈值走普通解码。CUDA SM≥80 与 HIP `gfx90a` 默认启用 W8A16 草稿量化、单路稀疏 FFN 及草稿/变长验证 Graph（可用 `RWKV_MTP_W8=0` / `RWKV_MTP_SPARSE=0` / `RWKV_MTP_DRAFT_GRAPHS=0` 关闭）。精度验证两组都关稀疏 FFN，按 [MTP 回归](references/mtp.md)检查边界与全词表 logits。
- 做数值或性能 A/B 时，只改变被测变量。保留源码与二进制版本、模型及词表摘要、采样、缓存、精度、FFN、prefill 和 decode 设置。**复现 bsz=1 稠密 FFN 吞吐或 7.2B 字符串基线时省略 `--mtp-path` 并显式使用 `--cmix-sparse off`**，启动日志应显示 `cmix_sparse=off`。稀疏 FFN 可产生不同的续写，单独记录其输出和吞吐。
- 优先用独立测试实例、端口、状态库和输出目录复现问题。涉及远程实例、模型切换或压测时按当前任务的授权使用相应服务。
- 把验证跑到改动触及的正常入口。报告具体命令、后端和通过/失败/跳过情况。对无法实测的设备和平台说明验证停在哪一层。

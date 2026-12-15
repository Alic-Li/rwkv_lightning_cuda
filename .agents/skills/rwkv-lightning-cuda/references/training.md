# 训练与在线 RL

## 离线训练

先读 [BF16 精度、JSONL、加载和产物](../../../../src/training/README.md)，再按方法查 [State](../../../../src/state_tuning/README.zh-CN.md)、[MiSS](../../../../src/miss/README.zh-CN.md) 或 [NoRA](../../../../src/nora/README.md)。使用匹配词表和浮点基模 PTH。从当前二进制的 `--help` 核对方法参数。

| 要确认的语义 | 实现约束 |
| --- | --- |
| 数据与监督 | JSONL 支持 `text` 和 `segments`。masked segment 仍留在上下文。分段单独 token 化，`weight` / `advantage`、`teacher_logp` 和 `end_target` 按数据格式约束解释。超长行按词表和预测位置核对 `--ctx`。 |
| Batch、chunk 和显存 | `--batch-size` 是每次更新的样本数，`--micro-bsz` 是同时执行的 packed lane 数，`--chunk` 限制每 lane 的 tape 长度。遇到 OOM 先记录最长样本、有效监督 token、实际 pack 和设备显存，再调整影响内存的参数。改变 chunk 后检查状态与梯度的跨块传播。 |
| 多卡训练 | 查 [NCCL/RCCL 指南](../../../../src/training/NCCL_DP.md)。`--batch-size` 仍为全局样本数，`--micro-bsz` 为每卡配置。排查时核对设备映射、rank 分配、全局归一化和恢复配置。 |
| 部署与精确恢复 | State-only PTH 用于初始 state，MiSS/NoRA 的 `adapter-final.pth` 用于推理注册或合模。精确恢复使用该模式的 checkpoint 目录和兼容训练配置。确认训练 dtype、目标层、rank、优化器及 checkpoint 记录的配置。 |

从仓库根目录进行一次 State 更新的命令模板。将路径和 `--ctx` 换成实际数据所需值，学习率使用当前实验设置。

```bash
BUILD_DIR=build
MODEL=/path/to/model.pth
DATA=/path/to/train.jsonl
OUT_DIR=$(mktemp -d)
"$BUILD_DIR/rwkv_state_tune" --model "$MODEL" --data "$DATA" \
  --vocab assets/rwkv_vocab_v20230424.txt --output "$OUT_DIR" \
  --ctx 512 --chunk 64 --batch-size 2 --micro-bsz 2 --max-steps 1 \
  --lr 0.0005 --lr-final 0.0005 --warmup-steps 0
```

### 代码定位

- [共享入口](../../../../src/app/rwkv_tune.cpp) 在创建 GPU 资源前启动 DP rank。参数和默认值查 [options.cpp](../../../../src/app/tune_modules/options.cpp) 与 [options.hpp](../../../../src/app/tune_modules/options.hpp)，训练生命周期查 [session.cpp](../../../../src/app/tune_modules/session.cpp)。
- JSONL 字段解析查 [dataset.cpp](../../../../src/state_tuning/dataset.cpp)，分段、mask、EOS、RKL 和恢复行号查 [batch.cpp](../../../../src/app/tune_modules/batch.cpp)。预取会提前推进 reader，保存进度使用已消费批次的 `end_row`。分组查 [micro_batches.cpp](../../../../src/app/tune_modules/micro_batches.cpp)。
- 学习率、反向和更新查 [step.cpp](../../../../src/app/tune_modules/step.cpp)，分片和归约查 [distributed.cpp](../../../../src/app/tune_modules/distributed.cpp)。保持全局监督 token 归一化，空 rank 也要参加归约。续训与导出查 [checkpoint.cpp](../../../../src/app/tune_modules/checkpoint.cpp)，日志字段查 [metrics.cpp](../../../../src/app/tune_modules/metrics.cpp)。

[Executor](../../../../src/training/executor.cpp) 调用[执行模块](../../../../src/training/README.md#executor-layout)。适配器训练和恢复在 [src/training/](../../../../src/training/)，模型前后向在 [CUDA BF16](../../../../src/model_train/bf16/)、[HIP BF16](../../../../hip/model_train/bf16/) 及 [HIP 基础算子](../../../../hip/bf16/)。训练 WKV 接口见 [rwkv_training_wkv.hpp](../../../../include/rwkv/runtime/rwkv_training_wkv.hpp)，训练公开接口见 [include/rwkv/bf16_training/](../../../../include/rwkv/bf16_training/)。模型加载、state 导出和 adapter 编码在 [src/io/](../../../../src/io/)。

## 在线 RL

- 使用 `rwkv_state_tune_server`、`rwkv_miss_tune_server` 或 `rwkv_nora_tune_server`。从 [在线 RL 文档](../../../../docs/online-rl.zh-CN.md) 选择同进程、独立 actor/learner、外部 rollout 或固定 reference 场景，按该拓扑配置。
- 从 `GET /health` 取当前 `policy_version`、learner step 和 published step。调用 `/v1/completions`、`/v1/logprobs`、`/v1/train` 和 `/v1/publish` 时按接口传递版本。优先保留原始 token IDs、loss mask 与 rollout logprobs，核对 reference 策略和训练请求的 `learning_rate`。用 `/v1/tokenize` 和 `/v1/detokenize` 处理显示和分词。
- 策略问题要区分 learner 更新、策略发布和 actor 同步。确认哪个版本实际参与 rollout、打分和更新，并覆盖旧版本读取、冻结 reference、重新加载或断线恢复。实现见 [常驻服务](../../../../src/online_rl/server.cpp)，Python 客户端及示例见 [tools/online_rl.py](../../../../tools/online_rl.py)。

## 选择回归

先按改动范围选 [训练单测](../../../../test/training/)，再按需选 PyTorch 对照 [check_miss.py](../../../../tools/check_miss.py)、[check_nora.py](../../../../tools/check_nora.py)、[多卡 check_nccl_dp.py](../../../../tools/check_nccl_dp.py) 或 [在线 RL HTTP 验收](../../../../test/training/online_rl_http_test.py)。用 [7.2B 端到端验收](../../../../test/e2e_final_exam/README.md) 核对真实数据和导出 state 到推理服务的闭环。遇到梯度或 loss 差异，复现相同数据、初始化、GEMM 模式与 pack/chunk 形状，通过逐样本对照定位首处偏差。参见 [验证手册](validation.md)。

# 验证、回归与基准

## 按改动选择验证

先用 [CTest 注册](../../../../test/CMakeLists.txt) 和 `ctest --test-dir "$BUILD_DIR" -C Release -N` 找测试名。测试是否生成、是否需要设备、模型或 fixture，由当前构建和测试源码决定。构建受影响 target，再运行指定测试。

```bash
BUILD_DIR=build
cmake --build "$BUILD_DIR" --config Release --target rwkv_prefill_admission_test
ctest --test-dir "$BUILD_DIR" -C Release -R '^rwkv_prefill_admission_test$' --output-on-failure
```

| 改动 | 先跑 | 按需补真实路径 |
| --- | --- | --- |
| [OpenMOSE MTP](mtp.md) | `rwkv_mtp_attention_test`、`rwkv_mtp_test`、`rwkv_mtp_batch_test` | `test/e2e/mtp_cli_test.py` 验启停和默认/自定义阈值，关闭稀疏 FFN 比较 K=3 全词表 logits，另测长解码加速比 |
| [量化投影和草稿头](quantization.md) | `rwkv_sb6_kernels_test`、`rwkv_quantized_model_test`，W8 选 `rwkv_w8a16_kernels_test`（CUDA）或 `rwkv_w8a16_hip_test`（HIP） | 按 [HIP 量化回归](../../../../hip/doc/quantization/w8a16.zh-CN.md#mtp-quant)逐个加载 W4、W6、W8，核对 `head=` 与单行、批量 logits。 |
| Tokenizer、采样、模板、停止、约束 | [tokenizer、sampler、json_schema 和引擎测试](../../../../test/inference/)（含 `rwkv_json_schema_test`） | [HTTP SSE 与字符串停止](../../../../test/e2e/string_stop_http_test.py)、[有状态非流式停止](../../../../test/e2e/state_nonstream_stop_test.py)。 |
| Prefill、decode 调度、缓存和显存 | [prefill admission、continuous batching、varlen parity、缓存测试](../../../../test/inference/) | [HTTP 并发压力](../../../../test/e2e/continuous_http_stress_test.py)、真实长 prompt 和连续多轮的空闲显存观测。 |
| HTTP、OpenAI 兼容、动态模型、state、adapter | [OpenAI 兼容与结构化输出验收](../../../../test/e2e/openai_compat_test.py)、[通用 HTTP 验收](../../../../test/e2e/http_e2e_test.py)、[动态模型验收](../../../../test/e2e/dynamic_http_e2e_test.py) | 用真实权重和对应 state/adapter 覆盖注册、版本切换、并发生成与资源删除后的引用行为。跨组件改动用 [Router/Launcher 联调](../../../../test/e2e/router_launcher_e2e_test.py)。 |
| 训练 CLI、预取和分组 | [rwkv_tune_batch_test](../../../../test/training/tune_batch_test.cpp)、`rwkv_token_partition_test`、`rwkv_checkpoint_config_test` | 用同一小模型跑 State、MiSS、NoRA，对照导出权重及指标。MiSS、NoRA 从 epoch 中途恢复，与连续运行比较。启用 DP 时区分单 rank 和真实多卡覆盖。 |
| BF16 训练、dataset、恢复、在线 RL | [训练测试目录](../../../../test/training/)，优先选 `rwkv_executor_chunk_plan_test`、dataset、packed batch、BF16 backward 或 checkpoint 对应用例 | [训练参考页](training.md) 指向 PyTorch 对照、多卡和 HTTP RL 闭环。验证导出件能走对应部署入口。 |
| 算子、权重 IO、量化、合模 | [kernel/档案测试](../../../../test/kernels/) 与该后端目标 | 用 [量化验证](quantization.md) 或前向对照确认真实模型路径，覆盖与改动相关的矩阵形状、短尾、dtype、设备架构和 adapter 组合。 |
| Launcher、Router、发布 | [各模块开发验证](deployment.md) 与 [CI 脚本测试](../../../../tools/ci/) | 对打包运行实际包里二进制的 `--help` 和目标功能。状态、鉴权与转发改动用完整调用链。 |

脚本启动方式、参数和前置资源以脚本的 `--help` 与对应文档为准。有些 HTTP 验收需要已启动的测试实例，有些自行启动。先跑最小可独立复现的失败，必要时在相同环境复跑未修改的基线，比较改动前后的结果并报告现有故障。遇到数值断言时保留原阈值和实际误差，先定位首个偏差。

后端 PR 涉及混批槽位、Graph、GEMM 或训练归约时，按[后端开发与回归排查](backend-review.md)选择对照组，核实实际执行路径。

<a id="albatross"></a>
## Albatross 长解码采样回归

1. 先编译并运行 `rwkv_sampler_test`、`rwkv_inference_engine_test`，CUDA 再跑 `rwkv_kernel_safety_test`。从构建依赖确认 CUDA 使用 [src/utils/sampling.h](../../../../src/utils/sampling.h)，HIP 使用 [hip/sampling.h](../../../../hip/sampling.h)。两份接口应兼容。改其中一个采样内核时同时核对另一个后端。
2. 按[长解码对照](../../../../docs/sampling.zh-CN.md)分别跑 `default` 和 `strong`。每次从待测构建重新生成 [trace](../../../../test/inference/sampler_trace.cu)，用同一后端的 PyTorch [回放](../../../../test/inference/check_albatross.py)。服务和记录程序保持原生实现，PyTorch 只用于离线对照。记录上游提交、权重、词表、提示词、设备和精度。
3. 用同一组 logits 和逐步随机数判断采样是否对齐。分叉时先报告首个失败步，检查 FP16 舍入、Top-K 同分排序及 Top-P 边界。检查完整历史、选词、候选集、截断位置和概率误差。区分采样误差、不同模型前向和独立 RNG 流的差异。

## 7.2B 端到端验收

详见 [验收 README](../../../../test/e2e_final_exam/README.md) 和 [续写基线](../../../../test/e2e_final_exam/continuations.json)。该验收绑定模型 `rwkv7-g1m-7.2b-20261130-ctx65536.pth` 和词表 SHA-256。通过 `--build` 指向候选二进制，从仓库根目录运行，并使用新的 `--output` 目录。

```bash
BUILD_DIR=build
MODEL=/path/to/rwkv7-g1m-7.2b-20261130-ctx65536.pth
RUN_DIR=$(mktemp -d)
python3 test/e2e_final_exam/run.py --build "$BUILD_DIR" --model "$MODEL" \
  --mode inference --output "$RUN_DIR/alignment"
```

- `--mode train` 可验训练，`--mode inference` 比较固定续写和 HTTP 形态，`--mode bench` 压测，默认 `all` 串起训练、导出 state、上传、推理和压测。`--full-training` 验完整 128 行。不同权重的基线按文档录制与审阅。
- 精确字符串对齐保留空格、换行和标点。分别核对单条与混合 batch、SSE 重组、行索引和结束原因。压测记录超过固定基线前缀后的分叉。发现分叉时保留第一个差异位置、两侧字符串和运行设置。
- bsz=1 稠密 FFN 基线使用 `--cmix-sparse off`。README 中的 105.0 tok/s 对应特定 7.2B 权重、GPU 和单请求单行的端到端测量。稀疏模式和其他后端、权重或测试形状分别留证据。`--mode capture` 输出新基线供审阅。

## 性能和显存

- HTTP 服务吞吐用 [bench_continuous_http.py](../../../../tools/bench_continuous_http.py) 或版本对应的 E2E。CUDA 同步模型前向用 [bench_model.cpp](../../../../tools/bench_model.cpp)，内核比较选 [CUDA/HIP 工具目标](../../../../tools/CMakeLists.txt)。查 [公开评测](../../../../docs/benchmark.zh-CN.md) 获取设置和口径。
- 同一轮记录设备与驱动、二进制/权重/词表身份、FFN 与 WKV 精度、采样、缓存、实际 prompt 和生成 token 数、并发和请求行数、预热与重复次数。HTTP 总吞吐包含排队、prefill、解码和网络，首段延迟与完成延迟单列。GPU forward 或 kernel 基准单列。
- 显存问题用相同 workload 连续跑多轮，比较冷启动、压力峰值与每轮空闲后的空闲显存、保留字节、resident workspace、active 和 queued 指标。全卡读数受其他进程影响。区分 workspace 首轮增长后稳定、资源未归还和请求尚未结束，结合状态和日志判断。

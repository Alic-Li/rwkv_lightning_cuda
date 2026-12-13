# CUDA/HIP 后端开发与回归排查

按改动选用下面的检查。构建选项见[构建与发布](build-and-release.md)，HTTP 验收和吞吐测量见[验证与基准](validation.md)。

## 合并冲突与远程 A/B

- 核对 PR 的目标分支、来源仓库、head SHA 和本地改动。可在独立 worktree 上从 PR head 合入目标分支，保留作者提交。用 `git diff "$BASE_SHA" HEAD` 复查合并后的实际增量，未提交的修复另看 `git diff HEAD` 和未跟踪文件。
- 自动合并后沿权重加载、前向 dispatch、kernel、采样和释放逐层检查。两侧各自新增的 embedding 上传、缓冲区或 kernel 可能重复。保留已有量化分派、profiling、adapter 和回退路径。比较 CUDA/HIP 时分开核对实现、默认开关、实际命中和性能。
- 远程测试先核实基线二进制来源。保留基线，用独立源码与构建目录编译候选，查看 CMakeCache 中的源码目录、架构和后端。若只传差异，核对基线 SHA，包含新增和删除文件，核验远端源码与本地候选一致。用空闲设备运行，吞吐 A/B 在同一设备上交替复测。
- 示例和共享报告用 `$SSH_TARGET`、`$BASE_BUILD`、`$CANDIDATE_BUILD`、`$MODEL` 代替真实连接信息和绝对路径。外发前检查日志、命令回显、请求正文和堆栈，去掉主机、账号、凭据及私有数据。保留架构、版本、公开模型标识、相对路径和误差。
- 用户要求追加到原 PR 时，推送前复核远端 head，使用普通快进推送到来源分支。若上游有新提交，先整合并重测受影响部分。核对 PR head、冲突状态和 CI，分别报告。代拟回复只交付草稿。

## 先证明测到了目标路径

从仓库根目录运行。变量由本次环境提供。先查[测试注册](../../../../test/CMakeLists.txt)，构建相应 target，再看 CTest 清单。某些版本只为 CUDA 注册变长测试，某些测试以返回码 77 表示跳过。

```bash
ctest --test-dir "${CANDIDATE_BUILD:?}" -C Release -N -R 'sampler|varlen|continuous_batching|hip_fp16|bf16_training|nora_training'
```

[变长对照测试](../../../../test/inference/varlen_parity_test.cpp)未设置模型路径时只跑合成用例。已注册且已构建该测试时运行以下实模对照，检查日志含模型级比较和结束标记。HIP 支持图日志的版本可加 `RWKV_HIP_GRAPH_LOG=1`。

```bash
RWKV_TEST_MODEL_PATH="${MODEL:?}" ctest --test-dir "${CANDIDATE_BUILD:?}" \
  -C Release -R '^rwkv_varlen_parity_test$' --no-tests=error -V
```

用独立进程一次只切换一个因素，防止静态变量或缓存沿用旧设置。先检查当前分支是否读取开关。

| 要隔离的因素 | 对照方法 | 判断依据 |
| --- | --- | --- |
| 调度 | 默认与 `RWKV_HYBRID_VARLEN=0` 比较 | 通过推理引擎发请求，直接调用后端不会验证调度开关 |
| 图重放 | HIP 用 `RWKV_HIP_DECODE_GRAPH=0`，CUDA 用 `RWKV_CUDA_GRAPH=0` 对照 | 记录实际捕获的桶和槽池容量，检查回退，使用新输入再次命中同一图 |
| Embedding | HIP 用 `RWKV_HIP_GPU_EMB=0`，CUDA 用 `RWKV_GPU_EMBEDDING=0` 对照 | 看加载日志的 `gpu_emb_mib`，检查架构识别时机、可用显存和上传次数 |
| WKV 状态精度 | 若测试以 `getenv("RWKV_TEST_WKV32") != nullptr` 判断，FP32 设为 1，FP16 用 `unset RWKV_TEST_WKV32` | 设为 0 仍会选 FP32。区分状态精度和权重 dtype |

## 单请求正确、混批错误

1. 用逐条 prefill 和逐步 decode 建立参考。在 8 个物理槽中选乱序的 5 个槽，混合长短 prompt 和单 token decode。对比混合步的两类输出、最终 logits、elapsed 和未参与槽。补测中间 chunk 无输出、末尾紧凑输出及按槽写回。
2. 选可分桶的配置，例如 5 行进 6 行桶。依次跑 eager、捕获、缩小活跃集合、换 token 并倒序回到原桶。检查填充行不写状态，已退出的槽位不被更新。捕获成功只能证明创建了图，验证重放还需确认再次命中，检查缓冲区扩容后旧指针是否失效。
3. logits 正确但生成重复或串请求时，沿[采样入口](../../../../src/inference/rwkv_sampler.cpp)对照 [CUDA](../../../../src/utils/sampling.cu) 和 [HIP](../../../../hip/sampling.hip)。logits、惩罚和 RNG 按物理 slot，选项、输出 token 和临时概率按紧凑行号。让各槽最大值落在不同 token，先做乱序 top-1，再用相同 RNG 历史的独立采样器验证多步随机采样与惩罚更新。
4. 保留原容差，查两侧非有限值，记录最大绝对误差、最低余弦相似度、Top-1 一致数和首次分叉。若严格 HTTP 验收中断，分别比较基线与候选的单行、混批、SSE、停止原因和命中字符串。两版同样失败时仍列出原失败，单独报告补充对照，不改 golden 掩盖差异。

## GEMM、图捕获与训练精度

- [FP16 调优测试](../../../../test/kernels/hip_fp16_autotune_test.cpp)覆盖开关两态。检查冷捕获、eager 预热、捕获后更换输入重放，以及规则和不规则行数。捕获期间避免初始化计划、计时和同步，冷未命中走可捕获的回退。缓存复用要匹配设备、矩阵布局、dtype 和 workspace 预算，排除失败计时。
- 区分进程内命中和磁盘恢复。构建 `rwkv_bf16_training_test` 与 `rwkv_nora_training_gemm_test` 后，以下脚本使用临时缓存验证冷写入、跨进程复用、截断恢复和数值结果。截断实验只针对隔离副本。

```bash
python3 test/training/hip_gemm_cache_test.py --build "${CANDIDATE_BUILD:?}"
```

- WKV backward 改 LDS 分块或 wave 归约时，检查 FP32 求和顺序。用正负大数抵消、文档边界重置和无重置输入定位首个梯度偏差。GEMM 补测非对齐尾部、梯度累加及临时空间不足的回退。参考 [BF16 测试](../../../../test/training/bf16_training_test.cpp)和[训练验证](training.md)。

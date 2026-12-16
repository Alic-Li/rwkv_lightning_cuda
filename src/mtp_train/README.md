# RWKV7 7.2B 的 MTP 续训与微调

**`rwkv_mtp_train` 只支持从已有 MTP 权重继续训练。** `--mtp-init` 加载 [OpenMOSE v1 草稿权重](../../docs/mtp.zh-CN.md) 或本程序导出的 `mtp.safetensors`。`--model` 指定部署时使用的浮点 PTH，作为冻结的 BF16 教师。只更新草稿模型，训练深度固定为 3，滑窗为 512。支持单卡 CUDA 和 Linux CUDA 上的 [NCCL 多卡数据并行](#多卡数据并行)，训练无需 Python、LibTorch 或推理服务。

例如，加载 G1l 的 MTP 权重，用 G1n 7.2B 作为教师，属于**跨基模迁移微调**。先确认模型结构和词表兼容，再用目标基模比较微调前后的草稿接受率与实际吞吐。

## 如何选择学习率

| 场景 | 峰值学习率 | 最终学习率 | 预热步数 | 适用范围 |
|---|---:|---:|---:|---|
| 已有 MTP 权重续训或迁移微调 | `2e-5` | `2e-6` | `10` | 本页示例，参考 [NoRA 微调示例](../nora/README.md#build-and-training) 的起止学习率和预热步数 |
| 从随机初始化开始训练 MTP | `1e-3` | — | `200` | 参考 [OpenMOSE 训练配方](https://github.com/OpenMOSE/RWKV-Infer-Next/blob/b22a905/docs/mtp.md#7-training-a-sidecar-summary)，当前程序不提供随机初始化入口 |

微调示例使用 `--lr 2e-5 --lr-final 2e-6 --warmup-steps 10`。第 1 步使用 `2e-6`，第 10 步线性预热至 `2e-5`，随后按余弦曲线衰减，最后一步达到 `2e-6`。NoRA 使用指数衰减。建议用独立验证集选择检查点。

- `--lr` 指定峰值。设置 `--warmup-steps N` 时，前 N 步的学习率为 `lr × step / N`。关闭预热时，第 1 步直接使用峰值。
- `--lr-final` 指定最终学习率，要求 `0 < lr_final ≤ lr`。省略时预热结束后保持峰值。默认参数为 `--lr 1e-5 --warmup-steps 0`，学习率全程恒定。
- 整次训练共用一条曲线，跨 epoch 不重启。总步数为每轮有效更新数乘以 `--epochs`，若指定正数 `--max-steps`，则取两者中较小值。若计划在达到峰值时或之前结束，训练器会保留预热计划并提示没有剩余步数用于退火。

重新加载导出权重时，AdamW 动量、更新步数、学习率调度进度和数据游标都会重置。程序不会从上次中断的位置自动恢复。

## 构建和运行

使用 Linux 或 Windows CUDA 发布包时可跳过编译。解压后直接运行包内的 `rwkv_mtp_train`（Windows 为 `rwkv_mtp_train.exe`），默认加载程序同目录下的 `rwkv_vocab_v20230424.txt`。指定 `--vocab` 可覆盖默认路径。

从仓库根目录执行。按[构建指南](../../docs/build.zh-CN.md)选择本机 CUDA 架构。

```bash
cmake -S . -B build -DRWKV_GPU_BACKEND=CUDA -DRWKV7_STATE_TUNING=ON
cmake --build build --target rwkv_mtp_train -j4

MODEL=/path/to/rwkv7-g1l-7.2b-20261031-ctx34304.pth
MTP=/path/to/7.2B_mtp.safetensors
DATA=/path/to/baton_g1m_r1_clean.jsonl
OUT=out/mtp-finetune-k3
./build/rwkv_mtp_train --check-data --data "$DATA" --ctx 34304 --batch-size 8 --micro-bsz 2
./build/rwkv_mtp_train --model "$MODEL" --mtp-init "$MTP" \
  --data "$DATA" \
  --ctx 34304 --chunk 512 --batch-size 8 --micro-bsz 2 --depth 3 \
  --epochs 1 --lr 2e-5 --lr-final 2e-6 --warmup-steps 10 --max-grad-norm 1 \
  --save-every 50 --output "$OUT"
```

- 使用 AdamW，β=(0.9,0.99)，权重衰减为 0，默认全局梯度裁剪阈值为 1。
- `--check-data` 输出的 `updates_per_epoch` 按指定 batch size 统计每轮有效更新数。数据按文件顺序加载。没有有效目标的 batch 不计步。加 `--max-steps 2` 可做两次更新的小规模验证。
- 训练结束写入 `$OUT/mtp.safetensors` 和 `$OUT/mtp.json`。中间导出位于 `$OUT/step-N/`。请使用新目录。
- 部署给原基模传 `--mtp-path "$OUT/mtp.safetensors" --mtp-k 3`。导出保留 31 个 BF16 张量及 I64 全词表排列，`dep` 形状仍为 [8,4096]，只训练前 3 行。头部的 `mtp_meta` 包含深度、层号和基模 SHA-256。模型尺寸一致仍需核对实际版本。

## 单卡微批与梯度累积

- `--batch-size` 是每次 AdamW 更新的总样本数，默认 1。它决定每轮更新次数和学习率曲线的长度。
- `--micro-bsz`（别名 `--micro-batch-size`）沿用 NoRA 的微批分组逻辑，指定单卡一次合批的样本数上限，默认 1，超过总 batch 时按总 batch 处理。有效微批大小乘以 `min(chunk, ctx)` 不能超过 65535。
- 例如 `--batch-size 8 --micro-bsz 2` 每次合批 2 条，完整批次累积 4 次。若总 batch 为 5，则按 2、2、1 分组。每轮末尾不足总 batch 的样本也会更新一次，只要有有效目标。
- 各深度按整个总 batch 的有效目标数归一化。所有微批累加 FP32 梯度后统一裁剪、更新 AdamW、推进学习率和记录日志。`--save-every` 也按 AdamW 更新次数计算。

冻结的 BF16 教师将不同长度的样本按块紧凑排列，分别维护 WKV 和 shift 状态。草稿模型合并各样本的窗口做前后向，按窗口隔离注意力、位置编码和 FFN 历史。显存主要随微批大小和样本长度增长。显存不足时先减小微批，保持总 batch 不变。与 NoRA 一样，训练器固定 BF16 前向矩阵乘法的算法。浮点梯度累加顺序仍可能带来细微差异。

## 多卡数据并行

Linux CUDA 发布包提供 `rwkv_mtp_train_dp`。源码构建时使用与 State、MiSS、NoRA 一致的 [NCCL 配置](../training/NCCL_DP.md)。下面的架构号 89 用于 RTX 4090，模型、MTP 权重和数据路径沿用上面的变量。

```bash
cmake -S . -B build -DRWKV_GPU_BACKEND=CUDA -DRWKV7_STATE_TUNING=ON \
  -DCMAKE_CUDA_ARCHITECTURES=89 -DRWKV_NCCL_DP=ON
cmake --build build --target rwkv_mtp_train_dp -j4
./build/rwkv_mtp_train_dp --devices 0,1,2,3 \
  --model "$MODEL" --mtp-init "$MTP" --data "$DATA" \
  --ctx 34304 --chunk 512 --batch-size 8 --micro-bsz 1 \
  --lr 2e-5 --lr-final 2e-6 --warmup-steps 10 \
  --save-every 50 --dp-profile --output out/mtp-dp
```

- `--devices` 填写可见 GPU 编号，默认 `0`。每个进程持有一份完整教师、草稿模型和 AdamW 状态。只需启动一次程序。`--check-data` 仍在单个 CPU 进程中执行。
- `--batch-size` 是全局样本数，`--micro-bsz` 是每卡每个微批的样本上限。上例每次更新共处理 8 条样本。默认 `--dp-partition packed_cost_v1` 根据各卡负载和耗时分配样本，也可选 `balanced_tokens_v1` 或 `balanced_count_v1`。
- 每个深度用全局 batch 的有效目标数归一化。各卡累积本地梯度，再对梯度和三个深度的 KL 分别求和。默认使用 FP32 归约，随后各卡独立执行相同的裁剪和 AdamW 更新。尾批不补样本，没有样本的卡贡献零梯度。整批没有有效目标时跳过更新。
- 只有 rank 0 记录全局 `train.log`、显示进度和导出权重。每次导出后所有进程同步。`--dp-profile` 会在输出目录的 `rank_metrics/rank_<r>.jsonl` 逐步记录样本数、输入位置数、计算时间、归约及等待时间和显存占用。可用 `RWKV_RANK_METRICS_DIR` 单独指定目录。

## 训练进度与日志

加载权重时，训练器并行扫描训练集以统计有效更新步数。交互终端每次更新后原地刷新两行。第一行显示进度条、步数、轮次、平均处理速度和预计剩余时间。第二行显示 loss、三个深度的 KL、裁剪前的梯度范数和当前学习率。宽度足够时也显示各深度目标数与本轮数据行号。速度按含掩码上下文的输入位置计算。重定向或管道输出保留逐步纯文本格式。

每次更新后，训练器立即向 `$OUT/train.log` 追加并刷新一条完整记录。可在另一终端执行 `tail -f "$OUT/train.log"`。按 Ctrl+C 中断时，已写入的日志会保留。保存权重的频率仍由 `--save-every` 控制。

## 数据和目标对齐

使用现有 [BatchReader](../app/tune_modules/batch.cpp)。每行只能包含 `text` 或 `segments`。有额外顶层 `meta` 的文件可以这样清洗，保留所有分段及其顺序。

```bash
python3 - "$RAW" "$DATA" <<'PY'
import json, sys
with open(sys.argv[1], encoding="utf-8") as src, open(sys.argv[2], "x", encoding="utf-8") as dst:
    for line in src:
        row = json.loads(line)
        row.pop("meta", None)
        print(json.dumps(row, ensure_ascii=False, separators=(",", ":"), allow_nan=False), file=dst)
PY
```

`--ctx` 对整行做长度检查，之后才去掉尾部没有监督的 token。`--chunk` 控制主模型分块，块间保留 WKV 和 shift，每条样本重置。分段独立分词。掩码区间继续参与主模型前向。连续正权重区间对应一次草稿冷启动，区间内相邻的原始分段共享草稿历史。负权重与额外 EOS 标签覆盖不受支持。`teacher_logp` 仅兼容读取，蒸馏目标来自当前主模型。

设区间中的锚点为 j。草稿第一步融合位置 j 的 ln_out 和第 9、19 层残差。深度 d 从 1 到 3，使用真实 token x[j+d] 的归一化 embedding，后两步使用前一步草稿输出。每步对齐主模型在 j+d 的全词表分布，即预测 x[j+d+1]。每个深度按有效目标数归一化，位置权重作用于 KL，再将三个深度等权平均。长度为 N 的区间贡献 max(0,N−d−1) 个目标。

[注意力](attention.cu)仅允许读取已提交前缀和当前锚点自己的推测分支。长区间按 512 个锚点分块，重算最多 512 个历史位置以保留窗口和 FFN shift 的梯度，历史位置不重复计损失。主模型不存反向轨迹，冻结输出头只对草稿隐藏向量求梯度。训练日志中 `targets` 和 `kl` 均按三个深度依次输出，`grad_norm` 为裁剪前的全局范数。

## 验证

```bash
cmake --build build -j4 --target rwkv_mtp_train_test rwkv_mtp_attention_test rwkv_mtp_test rwkv_mtp_batch_test
export RWKV_TEST_MODEL_PATH="$MODEL" RWKV_TEST_MTP_PATH="$MTP" RWKV_GPU_EMBEDDING=1
ctest --test-dir build -R '^rwkv_mtp_(windows|train)_test$' --output-on-failure
# 可选，使用安装了 PyTorch 和 safetensors 的 Python，临时目录需要约 1 GiB
python3 tools/check_mtp.py --model "$MODEL" --mtp "$MTP"
# 可选，已构建单卡与多卡程序时对照两次更新，使用 Python 标准库，临时目录需约 3 GiB
python3 tools/check_mtp_dp.py --build build --model "$MODEL" --mtp "$MTP" --devices 0,1,2,3
RWKV_TEST_MTP_PATH="$OUT/mtp.safetensors" ctest --test-dir build \
  -R '^rwkv_mtp(_attention|_batch)?_test$' --output-on-failure
```

数值对照从同一份冻结特征开始，逐锚点构建 PyTorch 参考并比较每个深度的 KL 和所有参数梯度。推理回归检查提交状态与全词表 logits。实际加速请另外在独立验证集上比较原版和续训版的命中率、每次主模型前向提交的 token 数以及真实吞吐。

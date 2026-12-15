# RWKV7-G1l 7.2B 的 MTP 续训

`rwkv_mtp_train` 是单卡 CUDA 训练程序，链接现有的 `rwkv_tune_data` 和 `rwkv::training`。输入为匹配的浮点 PTH 和 [OpenMOSE v1 草稿权重](../../docs/mtp.zh-CN.md)。主模型全程冻结，训练深度固定为 3，滑窗为 512。训练和部署使用相同的词表排列、embedding 和输出头。运行二进制无需 Python、LibTorch 或推理服务。

## 构建和运行

使用 Linux 或 Windows CUDA 发布包时可跳过编译。解压后直接运行包内的 `rwkv_mtp_train`（Windows 为 `rwkv_mtp_train.exe`），默认加载程序同目录下的 `rwkv_vocab_v20230424.txt`。指定 `--vocab` 可覆盖默认路径。

从仓库根目录执行。按[构建指南](../../docs/build.zh-CN.md)选择本机 CUDA 架构。

```bash
cmake -S . -B build -DRWKV_GPU_BACKEND=CUDA -DRWKV7_STATE_TUNING=ON
cmake --build build --target rwkv_mtp_train -j4

MODEL=/path/to/rwkv7-g1l-7.2b-20261031-ctx34304.pth
MTP=/path/to/7.2B_mtp.safetensors
DATA=/path/to/baton_g1m_r1_clean.jsonl
OUT=out/mtp-k3
./build/rwkv_mtp_train --check-data --data "$DATA" --ctx 32768
./build/rwkv_mtp_train --model "$MODEL" --mtp-init "$MTP" \
  --data "$DATA" \
  --ctx 32768 --chunk 512 --batch-size 2 --depth 3 \
  --epochs 1 --lr 1e-5 --max-grad-norm 1 --save-every 50 --output "$OUT"
```

- 加 `--max-steps 2` 可做两次更新的小规模验证。每个 batch 依次执行各样本，FP32 梯度累加后更新一次。数据按文件顺序加载。默认 AdamW β=(0.9,0.99)，无权重衰减，恒定学习率。
- 训练结束写入 `$OUT/mtp.safetensors` 和 `$OUT/mtp.json`。中间导出位于 `$OUT/step-N/`。请使用新目录。已有导出可作为下一次 `--mtp-init`，优化器和数据游标会重新初始化。
- 部署给原基模传 `--mtp-path "$OUT/mtp.safetensors" --mtp-k 3`。导出保留 31 个 BF16 张量及 I64 全词表排列，`dep` 形状仍为 [8,4096]，只训练前 3 行。头部的 `mtp_meta` 包含深度、层号和基模 SHA-256。模型尺寸一致仍需核对实际版本。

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
RWKV_TEST_MTP_PATH="$OUT/mtp.safetensors" ctest --test-dir build \
  -R '^rwkv_mtp(_attention|_batch)?_test$' --output-on-failure
```

数值对照从同一份冻结特征开始，逐锚点构建 PyTorch 参考并比较每个深度的 KL 和所有参数梯度。推理回归检查提交状态与全词表 logits。实际加速请另外在独立验证集上比较原版和续训版的命中率、每次主模型前向提交的 token 数以及真实吞吐。

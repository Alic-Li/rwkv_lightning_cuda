# G1l 7.2B 独立 MTP 训练评估

基于本仓库 `ec2495f` 和 [OpenMOSE b22a905 的架构与训练说明](https://github.com/OpenMOSE/RWKV-Infer-Next/blob/b22a905/docs/mtp.md#7-training-a-sidecar-summary)。以下目录、接口和参数为设计建议。实测使用已有二进制和临时检测程序，未进行参数更新。

> 后续已实现单卡 CUDA 续训。当前程序需要已有 MTP 权重，微调可从 `--lr 2e-5 --lr-final 2e-6 --warmup-steps 10` 开始。最新命令、数据清洗和导出规则见 [rwkv_mtp_train 使用说明](../src/mtp_train/README.md)。以下为实现前的评估记录。

## 建议范围

新增 `src/mtp_train/` 和可执行程序 `rwkv_mtp_train`，先做单卡 CUDA、BF16 冻结主模型、从已有 sidecar 继续训练。每个训练进程加载一份主模型，共用归一化 embedding 和输出头。独立启动的推理服务仍有自己的显存分配。首版不涉及跨进程 GPU 权重共享、HTTP、Launcher、多卡或 HIP 训练。

先做只评估和特征缓存，再打通单深度梯度，最后做三个深度共享参数的训练。若目标是给合模后的 PTH 加速，用最终部署的 PTH 重新提取教师特征。只训练 MTP 能改变候选与主模型匹配的程度，不能让主模型学会数据里的行为。

## 核验结果

| 项目 | 实测 |
| --- | --- |
| 主模型 | 1,062 个 BF16 张量，7,199,932,416 参数，32 层，C=4096，V=65536。BF16 训练加载器和分块前向可用 |
| MTP | 31 个 BF16 张量，247,574,784 参数，外加 I64 的全词表排列。dep 的前 3 行非零，其余 5 行全零 |
| 文件匹配 | 本地 sidecar SHA-256 为 `7a6297a7e942dddead4cfcb1b399527fe5f1d83a6547710fa05f07ac21fac69a`，与 [OpenMOSE 发布文件](https://huggingface.co/OpenMOSE/RWKV7-MTP-Exp/tree/main/RWKV7-G1l-7.2B-20261031) 的 LFS SHA-256 一致。文件头没有内嵌元数据，配置来自[配套 mtp.json](https://huggingface.co/OpenMOSE/RWKV7-MTP-Exp/blob/main/RWKV7-G1l-7.2B-20261031/mtp.json) |
| 本地主模型 SHA-256 | `ce81c2d568bc9fc8c9f7b8ddb47da070d88bf179827b311f221e1e6c5148af91`。此次未与外部 PTH 做逐字节比对 |
| 现有推理回归 | RTX PRO 6000 Blackwell，GPU embedding，稠密 FFN，K=3。运行 build/test 下 rwkv_mtp_attention_test、rwkv_mtp_test、rwkv_mtp_batch_test 均返回 0。注意力最大绝对误差 0.000453，单路和批量全词表最大相对 L2 分别为 0.001419、0.002396 |

### 原始 JSONL 有一个必改项

[现有 reader](../src/state_tuning/dataset.cpp) 在第 1 行报 `JSONL row must contain exactly one field`。381 行均为顶层 `segments + meta`。仅在临时副本剥离 meta 后，使用仓库的 JsonlTextReader、TrieTokenizer、`assets/rwkv_vocab_v20230424.txt` 逐 segment 独立编码，未插入 BOS/EOS，得到下表。

| meta.mode | 行数 | 全部 token | train=true token | 原草稿表覆盖标注 token |
| --- | ---: | ---: | ---: | ---: |
| byte_span_rkl | 218 | 2,653,268 | 269,443 | 92.23% |
| spot_takeover_mode_c | 146 | 718,592 | 28,738 | 87.31% |
| self_sft_full | 17 | 93,062 | 23,753 | 89.23% |
| 合计 | 381 | 3,464,922 | 321,934 | 91.57% |

- 每行 1,688 至 29,265 token，中位 7,175。53 行超过 16,384。建议主模型 `--ctx 32768`、`--chunk 512` 起步，草稿窗口另设为 512。每行重置 WKV 和两路 shift，行内跨块延续。超限显式报错，不能只取前 512。
- 保留 meta.id 和 mode 用于分组验证。381 行只有 364 个不同 id。保持分段分词后，再按 train 标记合并为 2,842 个连续监督区间，其中 156 个超过 512。不可按每个原始 segment 重置草稿。
- 232,002 个 segment 带 teacher_logp。该标量描述特定文本片段的对数概率，无法还原本地教师的全词表分布。MTP 模式解析并统计此字段，明确告知用户不参与 KL。train=false 仍进入主模型。首版支持非负损失权重，遇到负 advantage 等未支持语义显式报错。

## 代码改动地图

| 落点 | 具体改动 |
| --- | --- |
| [src/CMakeLists.txt](../src/CMakeLists.txt) 和新增 src/mtp_train/CMakeLists.txt | 放在 RWKV7_STATE_TUNING 下、add_subdirectory(training) 之后，CUDA 条件下添加目标。链接 rwkv::training、rwkv::version，按 [app](../src/app/CMakeLists.txt) 加入 dataset.cpp 和词表资源。无需链接推理服务 |
| src/mtp_train/main.cpp、dataset.cpp | 独立 CLI、按 id 划分、数据统计、连续区间和跨块索引。给共享 reader 增加可选 meta 模式，允许任意字段顺序并保留原默认严格行为。计数和迭代必须走同一个解析入口。可用已有 JsonCpp 解析外层，复用 segment 校验 |
| [training.hpp](../include/rwkv/bf16_training/training.hpp)、[model_forward.cu](../src/model_train/bf16/model_forward.cu) | 增加可选特征输出视图。每层计算后在 ping/pong 被覆盖前拷贝从 0 开始编号的 9、19 层输出。单独支持 ln_out 后全部行，解耦 compute_logits。若更改共享函数签名，同步 [HIP 对应定义](../hip/model_train/bf16/model_forward.hip) |
| [executor.hpp](../include/rwkv/bf16_training/executor.hpp)、[executor.cpp](../src/training/executor.cpp) | 增加 prefill_features，沿用 prefill 的 record_tape=false 和 carried states。输出到调用者的 device buffer，约定流和有效期。当前 None 模式会跳过 ln_out，All 会做整块 head。单 lane 先行，避免调用 backward_packed 或 reserve_sequence 建立反向检查点 |
| src/mtp_train/weights.cpp、checkpoint.cpp | 参考 [weights.cu](../cuda/modeling_rwkv7/mtp/weights.cu) 抽取或复用主机端格式校验，绕开其 FP16 转换。保存 BF16 原始键名和形状、完整 I64 排列，输出 mtp.safetensors 与 mtp.json，单文件也写 mtp_meta。精确恢复另存 FP32 主权重、优化器、步数、抽样状态、配置和指纹 |
| src/mtp_train/drafter.cu、attention.cu、backward.cu | 按 [本地推理公式](mtp.zh-CN.md) 实现 BF16 训练前后向。推理只对最后有效行做完整 FFN，训练需覆盖各有效锚点。新增线性层 dW、LN/RMSNorm 参数梯度、RoPE 反旋、分组滑窗 softmax 反传、门控、x_k、dep 梯度和跨深度累加 |
| src/mtp_train/loss.cu、trainer.cpp | 教师和草稿按有效行分块投影，FP32 softmax 和 KL 归约。复用 linear_orig_backward_input_bf16 穿过冻结输出头，调用 adam_update_state_f32 更新 MTP 的 FP32 主权重，刷新 BF16 副本。全局裁剪、有限值检查、日志和评估 |

[BF16 Model](../src/io/bf16_model_loader.cpp) 已提供 cpu_emb_ln0_bf16 和 GPU head_weight_orig。embedding 取现成的行，避免再做一次主模型 ln0。冻结头仍需向草稿 hidden 传 dX。现有 State、MiSS、NoRA 的训练循环及标量 RKL 损失无法直接承担这部分工作。

## 对齐规则与训练目标

[上游规范](https://github.com/OpenMOSE/RWKV-Infer-Next/blob/b22a905/docs/mtp.md#12-fixed-and-per-model-choices)明确主模型冻结、教师为主模型分布、KL、三个深度等权。上游把训练脚本指向另一个仓库。下述 teacher forcing、KL 方向和训练词表选取为本项目建议，不能从推理代码断言原训练完全一致。

设主模型读完 x[j] 后得到 F[j] = (ln_out 后的 H[j], block9 输出, block19 输出)，P[j] = softmax(head·H[j])，即对 x[j+1] 的分布。E 是主模型已归一化的 embedding。

| 深度 | 草稿输入 | 监督分布 | 对应目标 |
| --- | --- | --- | --- |
| 1 | F[j] 与 E[x[j+1]] | P[j+1] | x[j+2] |
| 2 | lhd(o1) 与 E[x[j+2]] | P[j+2] | x[j+3] |
| 3 | lhd(o2) 与 E[x[j+3]] | P[j+3] | x[j+4] |

1. 训练先喂真实后续 token，保留前一深度输出 o 的梯度链。评估另用草稿自己的 argmax 展开。[上游实现](https://github.com/OpenMOSE/RWKV-Infer-Next/blob/b22a905/rwkv_next/mtp.py)中只有深度 1 的历史被提交。深度 2 和 3 只看本锚点可见的已提交历史与本分支的临时 KV、FFN shift。严禁读到后一个锚点的已提交 KV。每个查询含自己最多 512 个位置。共享块在三个深度的梯度求和，未用的 dep 行保持原值。
2. 本地 [verify_batch](../cuda/modeling_rwkv7/mtp/speculative_decode.cu) 首轮只跑主模型，下一轮才提案。若把每个 train=true 连续区间模拟为一次冷启动生成，首 token 为锚点，第三个 token 才是深度 1 的首个目标。按此策略，三层分别有 316,250、313,408、310,566 个有效位置。上游可以预填草稿 KV，本仓库当前纯解码路径不这样做。真实会话边界若与 train 标记不同，应允许显式指定。切 chunk 时保留最多 K 个待补目标，确保长段中间不丢标签、不重复算 loss。跨块保留 KV 和 shift，首版可在边界截断历史梯度，并用整段参考测差异。
3. 建议先用全 65,536 词表做正向 KL(P_teacher ∥ Q_draft)，每个深度按有效位置归一化后等权。温度 1 时 d_logits 为 Q−P，再乘掩码与归一化系数。冻结主模型的输入特征和目标分布。教师同一位置可跨深度复用，按 128 或 256 行投影，避免持有长序列全词表 logits。部署评估再按 draft_vocab 前 16,384 行计算候选。若训练时也只算候选行，需双侧同表重归一化并报告遗漏概率质量，所得目标与全词表 KL 有差异。
4. 单卡预算按 BF16 主模型全权重约 13.41 GiB，当前加载器把归一化 embedding 的 512 MiB 放在主存。草稿 BF16 副本及 FP32 主权重、梯度、Adam 一二阶矩共约 4.15 GiB。以上不含激活、工作区、CUDA 上下文和缓存，不能当作峰值。主模型无需保存整网反向激活。以每行 3×4096×2 字节计，全量特征约 79.31 GiB，仅保存上述连续监督区间的三路特征约 7.37 GiB。后者适用于冷启动方案，另存 token、边界及指纹。反复试验时可省去大部分主模型重算。
5. 从头训练可参考[上游训练摘要](https://github.com/OpenMOSE/RWKV-Infer-Next/blob/b22a905/docs/mtp.md#7-training-a-sidecar-summary)的约十亿 token 配方，使用 AdamW、β=(0.9,0.99)、无权重衰减、裁剪 1、学习率 `1e-3` 和 200 步预热。加载已有权重时，参考 [NoRA 微调示例](../src/nora/README.md#build-and-training)，先试 10 步预热至 `2e-5`，再按余弦曲线衰减至 `2e-6`。保留微调前的基线和通用验证集。

## 训练前的候选表对照实验

每个 mode 按分词后行长排序，取 25%、50%、75% 位置的样本，原文件行号为 366、173、208、374、1、64、18、41、162。排除这 9 个 id 的全部数据后，余下 369 行用于计数。保留原表前 15,360 项，从原 16K 表外按 train=true 频率补入 1,024 项，再以原顺序追加剩余 ID，保证全排列。临时文件只改 draft_vocab，所有浮点参数保持不变。

| 9 行共 7,806 个监督位置 | 原表 | 替换末尾 1,024 项 |
| --- | ---: | ---: |
| 标注 token 覆盖率 | 88.42% | 95.20% |
| BF16 教师 top-1 覆盖率 | 88.50% | 95.30% |
| BF16 教师平均候选概率质量 | 88.14% | 94.99% |
| 本地推理回放命中数，按深度 | 2,159 / 1,038 / 555 | 2,166 / 1,118 / 638 |
| 总命中数 | 3,752 | 3,922 |
| 主模型解码前向次数 | 4,054 | 3,884 |
| 每次主模型解码前向提交 token 数 | 1.926 | 2.010 |

BF16 探针基于训练库 Executor::prefill，按 512 分块，读取每个标注目标之前的 logits。回放另用本地 FP16 推理后端，B=1、K=3、稠密 FFN，按行保持主模型状态，非监督区间做 prefill，66 个监督区间各自冷启动 drafter，逐个喂数据里的 token 调用 advance。两组均有 7,806 = 前向次数 + 总命中数。此处比较固定轨迹上的复用次数，不能推断自由生成吞吐。9 行也不足以判断通用能力，建议在更大独立验证集上分别测原表、只换表、只续训和两者组合。

## 交付与验收建议

- 阶段一先接入 reader、特征导出和只读评估。用短序列逐位置比对第 9、19 层、ln_out 和教师 logits，验证 chunk 切分及跨样本状态隔离。原始 JSONL 必须直接通过，无需用户手工清洗。
- 阶段二实现 K=1 的 BF16 前后向、优化器和权重往返。与小规模 FP32 自动微分参考核对每组梯度，确认小批可过拟合、基模参数不变、保存再加载输出一致。
- 阶段三展开 K=3，验证窗口 511/512/513、不同长度、跨块、同一锚点的分支可见性和后续损失回传。比较连续训练与中断恢复。原版、导出版权重均跑现有三项 MTP 测试。
- 阶段四在固定提示和相同采样条件下比较无 MTP、原版、换表和续训版本。分别报告每深度命中、tokens/sweep、真实 decode tok/s、首 token 延迟和峰值显存。先固定稠密 FFN，再测线上设置。

最初拟议的接口如下。

```bash
./build/rwkv_mtp_train --model "$MODEL" --mtp-init "$MTP" \
  --data "$DATA" --vocab assets/rwkv_vocab_v20230424.txt \
  --ctx 32768 --chunk 512 --window 512 --depth 3 \
  --loss teacher-kl --output "$OUT"
```

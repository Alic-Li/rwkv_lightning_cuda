# RWKV7 7.2B 的原生 CUDA / HIP MTP

[启动与测试](run.zh-CN.md#mtp) · [English](mtp.md) · [OpenMOSE 权重](https://huggingface.co/OpenMOSE/RWKV7-MTP-Exp/tree/main/RWKV7-G1l-7.2B-20261031) · [上游设计](https://github.com/OpenMOSE/RWKV-Infer-Next/blob/b22a905/docs/mtp.md)

MTP 用一个共享的草稿块连续预测 K 个候选。主模型一次处理当前 token 和这 K 个候选，保存每个位置的状态及全词表 logits。原采样器每次仍只选一个 token。只要采样结果与下一候选一致，就能直接取出已算好的结果，省去一次主模型前向。

**已有草稿权重的微调。** [CUDA 训练器](../src/mtp_train/README.md)要求通过 `--mtp-init` 加载已有权重，优化器重新初始化。可参考 [NoRA 示例](../src/nora/README.md#build-and-training)的起止学习率和预热步数，从 `--lr 2e-5 --lr-final 2e-6 --warmup-steps 10` 开始。MTP 预热后按余弦曲线衰减，省略 `--lr-final` 时保持峰值。[OpenMOSE 配方](https://github.com/OpenMOSE/RWKV-Infer-Next/blob/b22a905/docs/mtp.md#7-training-a-sidecar-summary)中的 `1e-3` 和 200 步预热供从头训练参考，当前程序没有随机初始化模式。

`--batch-size 8 --micro-bsz 2` 表示单卡每次合批最多 2 条样本，完整批次累积 4 次后更新一次 AdamW。`--micro-bsz` 也可以写成 `--micro-batch-size`。

## 1. 权重和张量布局

[配置](../cuda/modeling_rwkv7/include/mtp_config.hpp)适用于 G1l、G1m 和 G1n 7.2B 的共同架构。基模有 32 层，通道数 C=4096，WKV 头宽 64，词表 V=65536。草稿注意力有独立的头配置。运行时深度 `--mtp-k` 范围 1–8，默认 6（搭配 `--mtp-min-confidence 0.4` 和 `--mtp-copy-match 4`；多并发自动收紧到 `min(k, 3)` 且按 `effective_depth()` 分配缓冲）。8 行深度偏置共用同一套块参数，只有前三个深度经过训练。启动参数由 [MtpOptions](../include/rwkv/runtime/mtp_options.hpp) 保存，公共自适应/复制/统计/Lease 逻辑位于 [mtp_adaptive.hpp](../include/rwkv/runtime/mtp_adaptive.hpp)，只有传入 `--mtp-path` 才启用。

[加载器](../cuda/modeling_rwkv7/mtp/weights.cu)直接读取 safetensors，校验所需张量的类型、形状、偏移和字节数。除 I64 的 `draft_vocab` 外，下表权重均由 BF16 转为 GPU FP16。线性层形状按 `[输出, 输入]` 列出。单文件不一定带基模标识，形状检查无法区分相同架构的不同版本。

| 文件中的参数 | 形状 | 用途 |
| --- | --- | --- |
| `draft_vocab` | [65536] | 必须是全词表 ID 的排列，取前 16384 项作为候选表 |
| `lh`, `lf.0`, `lf.1`, `le`, `lhd`, `lo`, `blk.ln0/1/2` | 各有 [4096] 的 weight 和 bias | 特征、嵌入、递归输入、输出及块内 LayerNorm，ε=1e-5 |
| `fproj.weight`, `proj.weight`, `dep` | [4096,12288], [4096,8192], [8,4096] | 三路特征融合、嵌入融合、深度偏置 |
| `attn.{q,g,k,v,o}.weight` | Q/G [2048,4096], K/V [512,4096], O [4096,2048] | 分组查询注意力与逐元素门控 |
| `attn.{q_norm,k_norm}.weight` | 各 [128] | 逐头 RMSNorm 的缩放参数 |
| `blk.ffn.x_k`, `blk.ffn.{key,value}.weight` | [1,1,4096], [16384,4096], [4096,16384] | ChannelMix 的时间混合、升维与降维 |

草稿复用基模经过 ln0 的 GPU embedding。加载时从基模输出头抽取候选表对应的行，生成 [16384,4096] 的 FP16 草稿头（128 MiB）。FP16 直接取行。W8A16 需要非转置、按行缩放的输出头，加载器按需还原打包布局并反量化选中行。CUDA 和 HIP 对 SB6 W4/W6 输出头使用分组缩放、带符号偏移和 FP16 舍入，仅在加载时反量化选中行。该表只限制草稿，主模型仍可采样任意词表 ID。

## 2. 从主模型特征到 K 个候选

[草稿前向](../cuda/modeling_rwkv7/mtp/drafter.cu)用上轮的主模型特征和本轮已知的 token 配对。设上轮验证宽度为 T，连续命中 a 个候选，本轮输入为这 a 个 token 再加当前采样 token，共 n=a+1 行。每行特征来自预测该 token 的前一位置。批量 B 的特征缓存布局为 `[3,B,T,C]`，每个平面步长为 B×T×C。各序列独立维护命中数、位置、滑窗和 shift。多路时深度 0 在右侧补齐到 T，按每行实际命中数选择最后有效的 shift 和隐藏向量，后续深度每条序列只计算一个位置。

```text
d = 0     u = fproj(concat(lh(final_ln_out), lf.0(layer[9]), lf.1(layer[19])))
d > 0     u = lhd(previous_draft_hidden)
          x = ln0(proj(concat(u, le(embedding[token]))) + dep[d])
          z = ln1(x)
          r = x + O(attention(Q(z), K(z), V(z)) * sigmoid(G(z)))
          b = ln2(r)
          m = b + (previous_b - b) * x_k
          h = lo(r + value(relu(key(m))²))
          next = draft_vocab[argmax(draft_head(h))]
```

- 深度从 0 开始。首层取基模最终归一化输出和从 0 编号的第 9、19 层残差输出。全部 n 行更新 KV 和 [ChannelMix](../cuda/modeling_rwkv7/kernels/mixing/time_channel_mix.cu) 的 shift。只有最后一行执行两次大 FFN 投影和草稿头。服务的稀疏开关作用于基模，草稿 FFN 使用 FP16 线性层。
- 后续深度每次只处理一行，输入上次的 h 和刚预测的 token。先复制一份已提交的 shift 供推测使用，避免污染真实历史。CUB 归约选最大 logit，同分取较小的候选表下标。K 个 ID 生成完后一次性传回主机。

## 3. 原生滑窗注意力

[注意力实现](../cuda/modeling_rwkv7/mtp/attention.cu)使用 CUDA、CUB 和[两次步幅批量 cuBLAS GEMM](../cuda/modeling_rwkv7/kernels/linear/projection.cu)，无需 LibTorch 或 PyTorch SDPA。

1. 每头 128 维，16 个 Q 头按每 4 个一组共享 4 个 KV 头。Q、K 逐头做 RMSNorm（ε=1e-6），前 32 维按 i 与 i+16 成对旋转，RoPE 基数为 10⁶。Q 重排为 [4,n,4,128]，K、V 直接写入各自的 [4,520,128] 环形缓存。
2. 分组计算 QKᵀ，分数乘 1/√128。位置 p 对槽 i 的年龄为 `(p % 520 + 520 - i) % 520`。只允许年龄小于 512 且不超过 p 的位置参与 softmax。这样既能屏蔽未来行，也能排除冷启动时的空槽。
3. 每行用 256 个线程在 FP32 中减最大值、求指数并归一化，再乘 V，恢复头顺序并乘 sigmoid 门。两次 GEMM 均使用 FP16 输入输出和 FP32 累加。
4. [环长](../cuda/modeling_rwkv7/include/mtp_attention.cuh)为 512+8，供最多 9 行同时写入，保护第一行仍需读取的最老位置。只有首个深度把持久位置推进 n 格。更深的推测从该位置临时写入，下轮沿真实前缀重写，过期后缀被掩码隔离。512 仅限制草稿历史，基模继续使用完整的递归状态。

## 4. 验证、拒绝与状态提交

[调度器](../src/inference/engine_modules/hybrid.cpp)在 `step_hybrid` 的纯解码分支为无 adapter 的 CUDA 或 HIP 组（活动行数 ≤ `--mtp-max-batch-size`，默认 32，可设 1–128）创建批量解码器。命中的行提交状态并继续采样，未命中的行保留已采样的 token，下一轮一起验证。组成员变化或混合 prefill 会丢弃草稿上下文，prompt 和恢复的会话状态不会预填草稿 KV。

[解码器](../cuda/modeling_rwkv7/mtp/speculative_decode.cu)首次只处理采样 token，取得三路特征。之后每轮把活动槽复制到私有工作状态，并行验证 B 条长度 T=K+1 的序列。CUDA 保留本轮起始 WKV 矩阵和各位置的更新向量、两路 shift 与 logits。提交位置 t 时，从起始矩阵依次重放第 0 到 t 步的更新，将结果、对应的 shift、`elapsed[t]=原值+t+1` 和下一步 logits 写入活动槽。

以 K=3 为例，当前采样 token 为 A，草稿为 B、C、D。

| 事件 | 主模型操作 | 对外可见状态 |
| --- | --- | --- |
| 输入 A | 验证 [A,B,C,D] | 前缀 A，使用第 0 行 logits |
| 下一次采样得到 B | 命中，复用第 1 行 | 前缀 AB |
| 下一次采样得到 X，X ≠ C | 放弃 C、D，从 AB 验证 [X,新候选…] | 前缀 ABX |

拒绝时无需反向撤销基模状态，未命中的后缀从未写入活动槽。若全部命中，则用最后一行 logits 采样后开启下一轮。采样惩罚和停止条件仍逐 token 生效。批量验证与单步解码的舍入差异可能改变接近并列的结果。

[FP16 WKV 序列内核](../cuda/modeling_rwkv7/kernels/wkv/rwkv7_wkv_fp16_v2.cu)在多位置验证时记录已舍入的 `w、k、v、b、Sa`。验证和重放共用同一组 FP16 融合乘加，保持每步的舍入顺序。[CUDA Graph 缓存键](../cuda/modeling_rwkv7/forward/forward.cu)包含特征、shift 和增量的目标地址。每个位置的 WKV 增量占 32×4096×5×2 字节，即 1.25 MiB。K=3 时每条序列占 5 MiB，B=128 时共 640 MiB。起始矩阵复用私有工作状态。活动槽、工作状态、shift、logits、草稿权重和临时空间另计。

批量和深度确定后，[CUDA 草稿块](../cuda/modeling_rwkv7/mtp/drafter.cu)为 KV 缓存、草稿 shift、隐藏状态、token ID、三路特征和验证前缀一次分配一块显存。命中几个候选只影响游标。前缀重放结束后，下一轮草稿在同一条流上把前缀区用作临时空间。三路特征仍要供草稿读取，因此单独留在固定区域。首次验证只计算 B 行，同时按 B×(K+1) 行预留前向临时空间和 logits。批次成员变动时，这些缓冲随解码器一起释放。

<a id="hip"></a>

## ROCm 实现与 CUDA 的区别

[HIP 构建](../hip/modeling_rwkv7/CMakeLists.txt)直接编译 [HIP 权重加载器](../hip/modeling_rwkv7/mtp/weights.hip)、[草稿块](../hip/modeling_rwkv7/mtp/drafter.hip)、[独立 HIP 内核](../hip/modeling_rwkv7/mtp/kernels.hip)、[滑窗注意力](../hip/modeling_rwkv7/mtp/attention.hip)和[验证器](../hip/modeling_rwkv7/mtp/speculative_decode.hip)。CUDA 对应的内核拆分为 [mtp/kernels.cu](../cuda/modeling_rwkv7/mtp/kernels.cu)。源码和头文件独立存放在 `hip/modeling_rwkv7/`，构建无需 `cuda/` 目录。参阅 [MI250 构建与验证](run.zh-CN.md#mtp-hip)。

- **默认优化**：CUDA SM≥80 与 HIP `gfx90a` 默认启用 W8A16 草稿权重量化（`RWKV_MTP_W8=0` 关闭；HIP 走 `W8BLayout::NK`，CUDA 走 `PackedNK` + `KN` value）、单路草稿 FFN 稀疏 down-projection（`RWKV_MTP_SPARSE=0` 关闭）及单路草稿 CUDA/HIP Graph（`RWKV_MTP_DRAFT_GRAPHS=0` 关闭）；单路 `Decoder` 通过 `Lease` 跨请求复用。HIP `gfx90a` 预分配到 `row_capacity` 并通过 `seen_verify` 为全部 `verify_rows=1..9` 捕获 HIP Graph（`copy_prefix` 使用 `verified.rows` 作为层间步长覆盖）。实测数据见[自适应 + W8/稀疏 MTP 基准](benchmark.zh-CN.md#mtp-adaptive)。

- [模型加载](../hip/modeling_rwkv7/backend/lifecycle.hip)要求 FP16 WKV 和 GPU embedding。使用 `RWKV_HIP_GPU_EMB=1`，检查实际的 `gpu_emb_mib`。显存不足时 embedding 可能无法驻留。
- HIP 的 W8A16 输出头按 [N,K] 存储有符号 INT8 数据，提取候选行时乘对应的 FP16 缩放因子。SB6 W4/W6 的主模型投影与草稿头取行共用 [HIP 解包逻辑](../hip/quant/rwkv_asym_a16.hip)。验证器的 `copy_prefix` 内核在同一条 HIP 流上按 16 字节复制每层的两路 shift 与 WKV，单独更新当前槽的 elapsed。
- MI250 使用 wave64。RoPE 用宽度 32 的 shuffle 在低半波内交换相距 16 的通道。hipCUB 负责 softmax 最大值与候选 argmax。[hipBLAS](../hip/modeling_rwkv7/kernels/linear/projection.hip) 用两次 `hipblasGemmStridedBatchedEx` 分别计算 QKᵀ 和 PV，沿四个 KV 组批处理。
- [HIP 前向](../hip/modeling_rwkv7/forward/forward.hip)使用独立工作区。多行验证将两次 LayerNorm 的输出直接写入每层对应的 shift 前缀，[FP16 WKV](../hip/modeling_rwkv7/kernels/wkv/rwkv7_wkv_fp16_v2.hip) 用 `SavePrefixes` 保存每个时间步。验证结束后只提交选定的前缀。
- 在 gfx90a 上，单行草稿投影复用 wave64 内核。草稿 FFN 下投影每个输出通道由两个 wave 分摊 16384 项点积，FP32 累加后转回 FP16。
- K=3 每条序列验证四个位置，即当前输入和三个草稿。以下特化仅用于 B=1。gfx90a、C=4096、FFN=16384、FP16 输出头时，低秩投影按四行并行，复用共享内存里的激活。hipBLAS 将 FP16 FFN 上投影和输出头分别分成 8 和 16 组，共用输入并写入互不重叠的输出列。
- FP16 基模的[多行 FFN 下投影](../hip/modeling_rwkv7/kernels/mixing/sparse_ffn.hip)使用[共享行数阈值](../include/rwkv/runtime/rwkv7_fast_v4_common.hpp)。G1l 在 1–12 个实际计算行时走稀疏，覆盖普通 BSZ 1–8 和单序列 MTP K=1–8（验证宽度 K+1）。普通前向按 B×T 判断，索引解码按图分桶后的行数判断，变长输入按填充后的行数判断。多行 adapter 和量化下投影保留原有路径。`--cmix-sparse off` 强制稠密。K=3 时，冷启动后的批量验证按 4B 个实际计算行判断。
- gfx90a 上 C=4096、FFN=16384 的多行内核沿网格 z 轴区分行，每个线程读取 8 个连续 FP16 权重，跳过非正激活。每行 64 份 FP16 分块结果用固定的 FP32 归约树求和，临时空间为每行 512 KiB。其他兼容形状复用通用内核，8 行起优先使用 512 元素分块。上投影始终为稠密计算。
- 符合条件的 K=3 验证在所有支持的批量上默认尝试捕获 HIP Graph。缓存键包含验证宽度、特征、shift、WKV 前缀和稀疏临时缓冲区的地址。用 `RWKV_HIP_GRAPH_LOG=1` 检查 `verify_rows=4`，设置 `RWKV_HIP_DECODE_GRAPH=0` 可禁用图。

## 5. 验证与调优

按[运行指南](run.zh-CN.md#mtp)运行 CUDA 测试。[注意力测试](../test/kernels/mtp_attention_test.cpp)与 CPU 参考比较，覆盖重复写入、环绕、9 行及位置 32768，要求绝对误差小于 0.002。[解码测试](../test/inference/mtp_test.cpp)在稠密模式下执行 96 步，周期性改变输入来触发拒绝，检查每步全词表 logits 相对 L2 误差小于 0.01、槽 1 的 elapsed 逐步递增、槽 0 不变且至少有一次命中。[批量测试](../test/inference/mtp_batch_test.cpp)逐步对照三条独立参考序列，检查非连续槽位、拒绝及未使用的槽位。显存充足时可运行 `rwkv_mtp_batch_test --large`，对照 B=128 的首、中、尾三行。CTest 另用 K=6 运行同一测试。HIP 另对 K=1–8 逐一比较稀疏单步与稀疏验证的 logits。 用 `--default-limit` 检查默认 32 行的首、中、尾。精度对照统一关闭稀疏 FFN，服务端传 `--cmix-sparse off`。

评估吞吐时固定基模、稀疏模式、提示、采样、缓存和输出长度。同一二进制分别测试关闭和启用 K=3，两个批量上限都要覆盖待测范围。预热后重复长解码（如每行 1024 token）。两组均设 `RWKV_DECODE_STATS=1`，分别用 `[decode-request]` 的总提交 token 数除以总解码秒数，计算开启与关闭的吞吐比，在 1× 附近加密测点。另报 `[decode-window]` 的稳态满批吞吐。每段应满足 `tokens = batch × sweeps + accepted` 和 `accepted = sum(hits_by_depth)`。定长测试若反复生成结束符，应另测正常停止的真实请求。

# 常驻 BF16 在线 RL Server

[English](online-rl.md) | 简体中文

在线 RL 支持三种模式，各对应一个 Server，共用同一套 HTTP API：

| 模式 | Server | 训练参数 | 冻结 | 默认端口 |
|---|---|---|---|---|
| MiSS | `rwkv_miss_tune_server` | MiSS `D` | 初始 State | 8848 |
| State | `rwkv_state_tune_server` | 初始 `time_state` | Adapter（MiSS 或 NoRA） | 8849 |
| NoRA | `rwkv_nora_tune_server` | NoRA 的 A/B 两组参数 | 初始 State | 8850 |

三个 Server 均支持 `--adapter`、`--state` 同时冷启动。`/health` 的 `mode` 分别为 `miss`、`state`、`nora`。
NoRA 冷启动默认使用 Ortho-LoRA 初始化（`--lora-init ortho`，行正交 `A`、零 `B`，默认 `--lr-a-mult 2.0 --adam-eps 1e-10`），
消除了旧 `paper` 列单位归一化初始化带来的 `sqrt(d_in/r)`（1B~7.2B 下约 `11x~30x`）谱范数膨胀；要求 `alpha/rank = 1`，详见 [NoRA-init](../src/nora/README.md)。
`--resume` 加载旧 `paper` 检查点且未显式传这三项时，自动从 `checkpoint.json` 推断并回退至 `paper / 1.0 / 1e-8`。
原来的 `rwkv_miss_tune`、`rwkv_state_tune` 和 `rwkv_lighting_cuda` 入口保留。

## 构建与启动

依赖沿用项目的 CUDA、Drogon、JsonCpp 等；C++ 服务不依赖 Python/PyTorch。

```bash
cmake -S . -B build -G Ninja -DRWKV7_STATE_TUNING=ON
cmake --build build -j8 --target rwkv_miss_tune_server rwkv_state_tune_server rwkv_nora_tune_server
```

启动 MiSS 服务：

```bash
./build/rwkv_miss_tune_server \
  --model /mnt/nvme0n1/no22/rwkv7-g1k-7.2b-20260930-ctx25600.pth \
  --adapter /mnt/nvme0n1/no22/rwkv_lighting_cuda/train-2-2-g1k/g1k-r16-lr2e-5-e2/adapter-final.pth \
  --state /home/alic-li/rwkv_lightning_cuda/rwkv-state-agentic.pth \
  --vocab ./assets/rwkv_vocab_v20230424.txt \
  --host 127.0.0.1 --port 8848 --chunk 64 --ctx 4096 \
  --max-batch 8 --prefix-cache-capacity "vram:0G,ram:2G" --keep-versions 2 \
  --output ./online-rl-output/miss
```

训练 State 时使用相同模型、Adapter、State 路径，替换二进制及学习率：

```bash
./build/rwkv_state_tune_server \
  --model /mnt/nvme0n1/no22/rwkv7-g1k-7.2b-20260930-ctx25600.pth \
  --adapter /mnt/nvme0n1/no22/rwkv_lighting_cuda/train-2-2-g1k/g1k-r16-lr2e-5-e2/adapter-final.pth \
  --state /home/alic-li/rwkv_lightning_cuda/rwkv-state-agentic.pth \
  --vocab ./assets/rwkv_vocab_v20230424.txt \
  --host 127.0.0.1 --port 8849 --chunk 64 --ctx 4096 \
  --max-batch 8 --prefix-cache-capacity "vram:0G,ram:2G" --keep-versions 2 \
  --output ./online-rl-output/state
```

训练 NoRA 时，不指定 `--adapter` 就按 NoRA-init 冷启动（rank 与 alpha 须相等）；也可用 `--adapter` 加载已有 NoRA Adapter：

```bash
./build/rwkv_nora_tune_server \
  --model /path/to/model.pth \
  --state /path/to/state.pth \
  --vocab ./assets/rwkv_vocab_v20230424.txt \
  --rank 16 --alpha 16 --targets all \
  --host 127.0.0.1 --port 8850 --chunk 64 --ctx 4096 \
  --max-batch 8 --prefix-cache-capacity "vram:0G,ram:2G" --keep-versions 2 \
  --output ./online-rl-output/nora
```

以上命令在源码仓库根目录执行。GitHub Actions 的 Linux/Windows CUDA 12.9、13.2
安装包均包含三个 Server、运行库、词表、`tools/online_rl.py` 和在线 RL 文档。
解压后进入 `rwkv_lighting_cuda/` 目录，将命令中的 `./build/二进制` 改为 `./二进制`，
并将词表改为 `--vocab ./rwkv_vocab_v20230424.txt`；默认词表路径指向构建机器，不能用于发布包。
模型、冷启动 Adapter/State 和数据集需要自行提供，示例中的绝对路径应替换为本机路径。

Windows PowerShell 在解压目录执行下面对应模式的一条命令：

```powershell
.\rwkv_miss_tune_server.exe --model C:\models\model.pth --adapter C:\models\adapter.pth --state C:\models\state.pth --vocab .\rwkv_vocab_v20230424.txt --host 127.0.0.1 --port 8848 --chunk 64 --ctx 4096 --max-batch 8 --output .\online-rl-output\miss
.\rwkv_state_tune_server.exe --model C:\models\model.pth --adapter C:\models\adapter.pth --state C:\models\state.pth --vocab .\rwkv_vocab_v20230424.txt --host 127.0.0.1 --port 8849 --chunk 64 --ctx 4096 --max-batch 8 --output .\online-rl-output\state
.\rwkv_nora_tune_server.exe --model C:\models\model.pth --state C:\models\state.pth --vocab .\rwkv_vocab_v20230424.txt --rank 16 --alpha 16 --targets all --host 127.0.0.1 --port 8850 --chunk 64 --ctx 4096 --max-batch 8 --output .\online-rl-output\nora
```

选择一种模式启动即可；`--help` 无需加载模型，可检查可执行文件及依赖是否可用。
等待日志出现 `ready`，在另一个终端运行 Python 闭环，关闭客户端不会关闭后端。

不指定 Adapter 时 MiSS 从零 `D` 开始，NoRA 按 NoRA-init 初始化；不指定 State 时使用零初始 State。
冷 Adapter 自动提供 rank、alpha、targets，并校验基模 fingerprint 和维度。
三个 Server 均不再接受启动参数 `--lr`，每次 `POST /v1/train` 必须显式传入 `learning_rate`。
学习率由客户端逐步控制，服务端不提供默认值，也不沿用上一次请求的学习率。
每个 Server 进程仅加载一份 Backbone；同时启动多个进程会各自加载一份。

| 参数 | 默认值与含义 |
|---|---|
| `--host` | `127.0.0.1` |
| `--port` | MiSS `8848`，State `8849`，NoRA `8850` |
| `--chunk` | `64`；计算与反向重算块长，不截断梯度 |
| `--ctx` | `4096`；完整历史 Token 上限，超长请求直接拒绝；对显存的影响见下文 |
| `--max-tokens` | `1024`；每轮生成的防复读硬上限，命中停止串会提前结束；请求可以覆盖 |
| `--stop` | JSON 字符串数组；默认 `["</tool_call>", "</answer>", "\n\nUser:"]`；请求可以覆盖 |
| `--max-batch` | `32`；一次生成或训练的最大样本数；同时决定合批解码的最大行数 |
| `--micro-bsz` | `1`；训练时同时计算的样本数，各样本的 Token 首尾相接、不加 padding。结果与逐条相同（State 逐位一致；Adapter 梯度只差 FP32 求和顺序）。Learner 激活显存随 `micro-bsz × chunk` 增长 |
| `--prefix-cache-capacity` | 默认 `vram:0G,ram:2G`，各策略版本共享预分配的两层快照池 |
| `--keep-versions` | `2`；当前及旧 Actor 快照总数 |
| `--rank / --alpha / --targets` | 无冷 Adapter 时 `16 / rank / all`；冷启动时推断，显式冲突报错 |
| `--lora-init / --lr-a-mult / --adam-eps` | 仅 `rwkv_nora_tune_server`：默认 `ortho / 2.0 / 1e-10`（`paper` 默认 `1.0 / 1e-8`）；`--resume` 未显式指定时从 `checkpoint.json` 自动推断（缺失字段回退 `paper / 1.0 / 1e-8`） |
| `--gemm-mode` | 默认 `bf16`（CUDA 固定 512 行 cuBLASLt 算法、HIP 固定 32 行 tile，推训逐行一致）；`strict`（pedantic FP32 累加）；`auto`（高速动态选择，随行数 `M` 变化存在数值漂移，不推荐用于严格 on-policy RLVR） |
| `--ppo-dual-clip` | 默认 `3.0`（`0` 关闭）；负优势且 `ratio > ppo_dual_clip` 时启用 Dual-Clip PPO 上界保护，防止无 `tis_cap` 时出现极大负优势梯度尖峰 |
| `--vocab` | 项目的 `assets/rwkv_vocab_v20230424.txt` |
| `--output` | `online-rl-output`；显式发布保存的目录 |
| `--resume` | 无；指向 `checkpoint:true` 发布的目录，恢复优化器状态和 step（见下文） |

### 前缀缓存与系统内存

前缀缓存保存处理完一段 Token 后的完整 WKV State、shift 和下一 Token 的 logits。
后续请求命中同一策略版本的最长前缀时，从该状态继续，只计算新增的 Token。
它不是训练参数或梯度；淘汰后会重新 prefill，不会丢弃训练样本或缩短上下文。

模型加载后，每个后端进程一次性分配指定的 VRAM 和 RAM。配置示例为
`--prefix-cache-capacity "vram:6G,ram:1G"`，单位 G、M、K 分别按 1024 进位，B 表示字节。
某一层设为零可关闭该层，两层均为零可关闭缓存。每个非零层至少要能容纳一个完整快照。
写入优先使用 VRAM。VRAM 满时最久未用条目降到 RAM，RAM 满时淘汰最久未用条目。
RAM 命中会提升到 VRAM。退休版本释放槽位供其他版本使用。固定长度的摘要索引也在加载时分配。

每个 RL 槽位占用 `L × H × 64 × 64 × 4 + L × 2 × C × 2 + vocab × 4` 字节。
两个层分别按完整槽位向下取整，配置中的尾部余量也在启动时保留。
模型权重、训练工作区、推理请求和运行库有各自的内存开销。

`GET /health` 的 `cache` 对象报告 `scope: "global"`、`eviction_policy: "lru"`、
`capacity`、`effective_capacity`、`memory_limit_bytes`、`entry_bytes`、`cached_prefixes`、
`used_bytes`、`allocated_slots`、`allocated_bytes`、`free_slots`、`hits`、`misses`、
`evictions`、`retired_prefixes` 和 `skipped_inserts`。
其中 `used_bytes` 是已索引快照的张量字节数，`allocated_bytes` 包含池内待复用的空闲槽位，
所以清空某个版本后后者不一定下降，但不会超过预算。
`policies[]` 各自提供 `cached_prefixes`、`cache_bytes`、`cache_enabled`；顶层
`reference_cached_prefixes`、`reference_cache_bytes`、`reference_cache_enabled` 单独报告 reference。
reference 仍在普通版本列表时，这些是同一份缓存的统计，不能再次相加。
退出列表后 reference 缓存恒为零，KL 打分仍然可用。

### 显存估算

下表按分配代码估算，**未实测**，只用于选参数；实际值请以 `nvidia-smi` 为准，并预留约 1 GiB 给 CUDA 上下文和 cuBLAS。
2.9B 按 32 层、C=2560（40 头）计算，7.2B 按 32 层、C=4096（64 头）计算。

| 组成 | 公式 | 2.9B | 7.2B |
|---|---|---|---|
| BF16 Backbone | 约 2 字节/参数 | ≈5.8 GB | ≈14.4 GB |
| 训练 Chunk 边界检查点 | `ceil((最长样本-1)/chunk) × (L·H·16 KiB + L·2·C·2 B)` | 每块 ≈20.3 MiB | 每块 ≈32.5 MiB |
| 　ctx 4096、chunk 64（64 块） | | ≈1.3 GiB | ≈2.0 GiB |
| 　ctx 8192、chunk 64（128 块） | | ≈2.5 GiB | ≈4.1 GiB |
| 　ctx 8192、chunk 128（64 块） | | ≈1.3 GiB | ≈2.0 GiB |
| Learner + Actor 两个执行器的激活 | `2 × chunk × L × ≈42·C 字节` | chunk 64 ≈0.45 GB | chunk 64 ≈0.7 GB |
| 合批解码（每请求 B 条 prompt） | `B × L·H·16 KiB` 状态 + `B × L × ≈42·C 字节` 激活 | B=32 ≈0.8 GB | B=32 ≈1.2 GB |
| MiSS rank 16 全部 targets | FP32 master/梯度/m/v + BF16，约 18 字节/参数 | ≈0.2 GB | ≈0.35 GB |

检查点数量取决于**已训练过的最长样本**，不是 `--ctx` 本身；缓冲区按出现过的最大长度分配后保留。
长上下文时增大 `--chunk` 可减少检查点（与 chunk 成反比），代价是执行器激活（与 chunk 成正比）；ctx 8192 时 `--chunk 128` 比 64 更省显存，反向重算也更快。
例：7.2B、ctx 8192、chunk 128、MiSS r16、`--max-batch 32` 约 14.4 + 2.0 + 1.4 + 1.2 + 0.35 ≈ 19.4 GB，另加 CUDA 上下文。
合批解码缓冲区按请求的 prompt 数分配并保留到下一次 prompt 数变化；State 模式的 Adam 状态约为 3 个 State 大小。
Prefix Cache 在 CPU 上，每条包含完整 State、BF16 shifts 和末尾 logits。

## HTTP API

所有 POST 请求使用 `Content-Type: application/json`。`GET /health` 返回当前
`policy_version`、Learner `step`、`published_step`、模型 dtype、保留版本、缓存条数及输入限制。
版本是进程内唯一的 opaque string，应原样传回，不依赖其格式。

`POST /v1/tokenize {"text":"..."}` 返回 `tokens`；
`POST /v1/detokenize {"tokens":[98,99]}` 返回 `text`。
文本显示复用原推理服务的 UTF-8 边界处理；多轮上下文始终使用原始 Token IDs，避免重新编码改变 Token 边界。

### Batch completions

```json
{
  "policy_version": "从 health 获得",
  "prompts": [[98,99], [98,99,100,101]],
  "max_tokens": 1024,
  "temperature": 1.0,
  "seed": 1234,
  "stop": ["</tool_call>", "</answer>", "\n\nUser:"],
  "use_cache": true
}
```

返回 `policy_version`、`step`、`temperature`、`seconds`、统计信息，以及按输入顺序排列的 `completions`：

```json
{
  "tokens": [100,101],
  "logprobs": [-3.25,-2.125],
  "text": "cd",
  "finish_reason": "stop",
  "truncated": false,
  "matched_stop": "</answer>",
  "cached_prompt_tokens": 2,
  "prefill_tokens": 0
}
```

`tokens` 仅包含生成的 Token；`logprobs` 与其一一对应，是在原始 logits 上按全词表计算的
**tempered `log_softmax(logits / temperature)`**（FP32，无 top-k / top-p / min-p / repetition_penalty / presence_penalty 截断或重归一化）。
与 `/v1/logprobs` 对齐时，提示词长度为 `P = len(prompt_tokens)`，第 `0` 个生成 Token 对应重打分结果的下标 **`P - 1`**
（即 `ref_gen = ref[len(prompt_tokens) - 1 : len(prompt_tokens) - 1 + len(completion_tokens)]`）。
`max_tokens: 0` 只做 Prefill/缓存。`temperature` 必须为 `[0.01,100]`。
`max_tokens` 是防止复读的硬上限，默认继承 Server 的 `--max-tokens 1024`，不是目标生成长度。
每条轨迹在命中字符串后立即结束；没有命中时，最多生成 `min(max_tokens, ctx - prompt长度)` 个 Token。
达到上限返回 `finish_reason: "length"`、`truncated: true`，`truncation_reason` 为 `max_tokens`
或 `context_length`。同批各行独立计算剩余容量，不截断已有 Prompt。命中停止串与上限同一步发生时优先返回 `stop`。
`max_tokens: 0` 的纯 Prefill 返回 `truncated: false`。

**合批解码**：同一请求的所有 prompt 先逐条 Prefill（复用前缀缓存），再放进同一个批次按行并行解码，
每步一次前向，所有 prompt 共用策略版本和 temperature。Rollout 与训练默认统一使用 BF16 Tensor Core
矩阵乘法和 FP32 累加。保留固定 32 行分块以减少数值漂移，但不再使用慢速 pedantic 累加。
不同 batch/chunk 形状仍允许 BF16 舍入差异，
`rwkv_online_rl_forward_test ... bf16` 检查 logits、分布 KL 和教师强制 logprob 偏差。
同一 HTTP 请求在所有行结束后返回。独立 Actor 可用单行请求跨请求补位，见下文。
`seed` 决定每条 prompt 的随机流：第 `i` 条使用 `(seed, i)`；不提供 `seed` 时随机选择。
BF16 模式下改变 batch/chunk 形状可能因舍入差异改变采样结果；固定 seed 不代表跨形状逐位一致。

**停止条件**（只匹配生成部分，不匹配 prompt）：

| 字段 | 含义 |
|---|---|
| `stop_token_ids` | 显式指定停止 ID，传入空数组也会关闭隐式 EOS |
| `stop_token_sequences` | 最多 64 条序列，每条 1–64 个 Token |
| `stop` | 最多 64 条字符串，每条 1–256 字节，空数组关闭字符串匹配 |
| `ignore_eos` | 设为 true 关闭隐式 EOS，显式指定的 ID 0 仍有效 |

三种规则可组合。不提供任何规则时使用服务默认停止串。仅指定数值规则时不继承默认字符串。
有生效的停止串且未指定 `stop_token_ids` 时，默认同时匹配 EOS Token 0。

命中后在**完成匹配的那个 Token** 处停止：该 Token 计入 `tokens`、`logprobs` 和缓存，之后不再采样，
因此返回的 Token 与训练时提交的 Token 完全一致。多轮拼接请以 `tokens` 为准。
在线 RL 直接复用推理引擎的 `TextStopMatcher`：每个 Token 后只检查生成字节串的**末尾**，
只保留最长停止串长度的字节尾部，支持跨 Token 和跨 UTF-8 字节；区分大小写，不匹配 Prompt，
不因 Token 中间包含子串就停止。多个后缀同时命中时按配置顺序选择。
`finish_reason: "stop"` 时 `matched_stop` 给出命中的字符串、Token ID 或 Token 序列。
同时命中多种规则时依次检查单个 ID、Token 序列和字符串。

首个 Token 使用 CPU 采样，后续解码支持 GPU 融合采样。两者均使用完整词表的温度分布。
不提供 greedy、Top-K、Top-P 或 Penalty：截断采样会改变行为策略，而 `/v1/train` 的 CE 按完整的 tempered softmax 计算，
两者不一致时梯度不再对应采样分布。若以后加入截断采样，需要训练端同时按相同截断计算 CE 和 logprob。

默认 `--gemm-mode bf16` 使用 BF16 Tensor Core，并禁止低精度中间归约。CUDA 上每种 GEMM 形状固定一个
cuBLASLt 算法（按 **512 行** 选出、不用 split-K），每一行的结果与本次 GEMM 有多少行无关，并关闭 `atomicAdd` 稀疏 CMix FFN 与 NoRA 动态 Tensor Core 路径，
所以 rollout 解码、prefill、`/v1/logprobs` 和训练之间逐行数值一致（仅首个 CPU FP64 采样位置与 GPU FP32 logprob 有 `~1e-6` 舍入差，后续 GPU 采样位置严格为 `0.0`）；HIP 仍按 32 行 tile 固定分块。
显式 `--gemm-mode auto` 会动态切换 cuBLAS/hipBLASLt 内核（并开启稀疏 FFN），吞吐更高，但不同 `M`（如 prefill `M=47`、`head M=1`、`logprobs M=49`）间会出现约 `0.04~0.23` nats 的 BF16 漂移。CUDA `gemm_raw` 在 `auto` 模式下也已禁用低精度中间归约。
输入、权重、激活和 WKV 的序列梯度都是 BF16，WKV State/状态梯度和 Adam 参数仍为 FP32。
前向、重算和反向直接复用 `cuda/modeling_rwkv7/training/wkv/rwkv7_statepassing_clampw.cu`，没有另建 RL WKV Kernel。
`--gemm-mode strict` 使用同样的固定算法与 pedantic FP32 累加，速度较慢。
`/health` 返回 `gemm_mode`、`gemm_pinned_rows`（`auto` 模式下为 `0`，HIP 返回 `gemm_tile_rows`：`bf16/strict` 为 `32`，`auto` 为 `0`）、`ppo_dual_clip`、`wkv_kernel`、`wkv_io_dtype` 和 `wkv_state_dtype`；NoRA 模式另返回 `lora_init`、`lr_a_mult`、`adam_eps`；导出的 `policy.json` 记录 GEMM 模式。
离线 CLI（`rwkv_*_tune`）现在同样默认 `--gemm-mode bf16`（按 256 行选算法），`--gemm-mode auto` 恢复旧的逐次自选行为。CUDA 路径已验证，HIP 不保证相同的精度及性能。

Prefill 只在最后一个 Token 计算输出层；训练保存边界的前向扫描不计算输出层。
没有非零 Advantage 的 Chunk 跳过 CE 和输出层反传，仍完整反传 WKV 和 shift 的跨块梯度。
最后一个非零监督目标之后的无损失后缀不参与计算，零 Advantage 样本直接返回零梯度。
State 模式在 GPU 累加各样本梯度，再统一检查并更新。客户端指标增加 `rollout_seconds`、
`train_seconds`、`publish_seconds` 和 `train_tokens_per_second`，便于区分生成、训练和保存耗时。
`rollout_loss` 根据实际采样 logprob 与本批 Advantage 独立计算，`loss_abs_error` 是它与训练 Loss 的
绝对差，可持续观察 BF16 推训数值漂移；这些指标不增加 GPU 前向次数。

缓存复用最长的已保存 Token 前缀，同时恢复 WKV、attention/FFN shifts 和 next-token logits。
缓存保存完整 Prompt 和完整输出历史（包含最后一个生成 Token）：
`AB → ABCD → ABCDEF → ABCDEFGH` 仅执行每步的新增后缀。
每个 Policy 快照持有自己的 Trie，训练不会访问 Prefix Cache。

### 教师强制 logprob 与参考策略

```json
POST /v1/logprobs
{"policy_version": "可省略，默认当前版本", "temperature": 1.0, "sequences": [[98,99,100,101]]}
```

返回 `logprobs`：每条序列一个数组，长度为 `len(tokens)-1`，第 `i` 项是 `log softmax(logits/temperature)[tokens[i+1]]`。
它与训练使用同一前向和同一 CE 归约，不使用、也不写入前缀缓存。

服务启动时的策略（冷启动 Adapter/State，或 `--resume` 恢复的策略）作为**参考策略**永久保留，不受 `--keep-versions` 淘汰；
`/health` 的 `reference_version` 给出其版本，可用于 `/v1/logprobs` 或 `/v1/completions`。
服务端没有内置 KL 项；需要对 SFT 起点加 KL 约束时，可在客户端把它折进逐 Token Advantage，例如：

```python
full = prompt + out["tokens"]                     # out 来自 /v1/completions
ref = call("/v1/logprobs", {"policy_version": health["reference_version"],
                            "temperature": T, "sequences": [full]})["logprobs"][0]
ref_gen = ref[len(prompt) - 1:]                   # 与 out["tokens"] 逐个对齐
advantages = [A - beta * (lp - rp) for lp, rp in zip(out["logprobs"], ref_gen)]
turn = {"tokens": out["tokens"], "loss_mask": [1] * len(out["tokens"]),
        "advantages": advantages}
```

这是常见的“KL 进奖励”写法（k1 估计）；`beta` 及估计方式由客户端决定。
多轮样本对每个生成 turn 分别这样计算，观察 turn 的 `loss_mask` 为 0，不需要参考 logprob。

### 用外部推理服务采样

`/v1/train` 只校验 `policy_version` 是否为当前版本，不校验 Token 是否由本服务生成，所以技术上可以用
`rwkv_lighting_cuda` 采样，再把 Token 交回训练。需要清楚的是：

- 训练是纯 on-policy REINFORCE，没有重要性采样修正。推理服务使用不同的前向 Kernel（以及可能的量化、稀疏 cmix），
  logprob 与本服务不逐位一致，采样分布有小偏差，相当于轻微 off-policy。偏差是否可接受取决于任务，服务端无法保证；
  可以用 `/v1/logprobs` 对外部轨迹打分，与推理服务返回的 logprob 比较来监控。
- 每步需要 `publish` 时 `save:true`（或 `checkpoint:true`），再把导出的 `adapter.pth` 注册到推理服务：
  `POST /v1/adapters`，同机可传 `{"adapter_id":"rl","path":".../adapter.pth"}`，跨机可用 multipart 上传文件。
  同一 `adapter_id` 每次注册得到新的内容版本，无需重启推理服务；生成时用 `adapter_version` 固定版本，旧版本可 `DELETE`。
  目前没有不经磁盘直接推送权重的接口。State 模式训练的 State 不走这条路径。
- 采样请求本身已经合批，通常应优先用本服务采样，省掉导出、注册和数值偏差。

### RL train step

每个请求的 `learning_rate` **必填**，须为有限数值，范围 `1e-12..10`。
缺失、非数值或越界返回 HTTP 400，不执行优化器更新。每次请求独立生效，
可以由客户端按当前 `step` 计算 warmup、衰减等调度；Adam m/v 和更新步数仍跨请求保留。
启动和 `--resume` 都不设置学习率，恢复后的第一步也必须传入该字段。

```json
{
  "policy_version": "rollout 返回的版本",
  "temperature": 1.0,
  "learning_rate": 0.00002,
  "samples": [
    {
      "tokens": [98,99,100,101,102,103],
      "loss_mask": [0,0,1,1,0,1],
      "advantages": 1.25
    },
    {
      "turns": [
        {"tokens": [98,99], "loss_mask": [0,0]},
        {"tokens": [100,101], "loss_mask": [1,1]},
        {"tokens": [102], "loss_mask": [0]},
        {"tokens": [103,104], "loss_mask": [1,1]}
      ],
      "advantages": -0.75
    }
  ]
}
```

`tokens` 和 `turns` 二选一；每段必须有等长 `loss_mask`（布尔或 0/1）。
`advantages` 可以是样本级 signed scalar，也可以是与该段 Tokens 等长的数组；多轮样本可在各 turn 内覆盖。
样本级 `temperature` 可覆盖请求值，应与 Rollout 一致。第一颗 Token 没有前驱，始终不计算 Loss；后续轮次的首 Token 正常由上一轮末尾预测。
完整 Tokens 先拼接，再按 Chunk 前向与反向；Masked Prompt/工具观察仍参与梯度传播。

### 原生 RWKV-AnchorOPD（结果锚定 + 轨内零均值保号特权 PMI）

在线 RL Server（`rwkv_*_tune_server`）与离线训练器（`rwkv_*_tune`）均原生内置 **RWKV-AnchorOPD**：在真实沙箱外层结果优势 `advantages` 之上，按轨迹内部对强教师特权 PMI（$\log P_Q(x_t \mid h_t, z) - \log P_Q(x_t \mid h_t)$）执行 FP64 精确零均值标准化（可选按语义类别 `token_classes` 分桶）与保号限幅调制：

$$
A_{i,t} = \text{clip}\!\left(A^{\text{out}}_{i,t} + \lambda_{\text{opd}}\cdot |A^{\text{out}}_{i,t}|\cdot \tilde{\delta}_{i,t},\; \text{lo},\; \text{hi}\right)
$$

其中正优势截断在 $[\alpha_{\min}, \alpha_{\max}]\cdot|A^{\text{out}}|$，负优势截断在 $[-\alpha_{\max}, -\alpha_{\min}]\cdot|A^{\text{out}}|$，保证通过轨迹永不出现负更新、失败轨迹永不出现正强化，且 `null` / `token_class=0`（桥接符、XML 工具壳、未对齐位置）保持原始外层结果锚点不变；`lambda = 0` 时逐位退化为纯 Dr.GRPO。

- **CLI 默认参数**：`--opd-lambda 0.35`（默认 `0` 关闭）、`--opd-z-clip 2.0`、`--opd-min-std 0.15`、`--opd-min-factor 0.15`、`--opd-max-factor 1.85`、`--opd-pmi-clip 6.0`、`--opd-min-class-tokens 16`、`--opd-no-class-wise`。
- **`POST /v1/train` 扩展字段**：
  - 顶层可选 `"anchor_opd": {"lambda": 0.35, "z_clip": 2.0, "min_std": 0.15, "min_factor": 0.15, "max_factor": 1.85, "pmi_clip": 6.0, "min_class_tokens": 16, "class_wise": true}`（单步覆盖 CLI 默认值）；
  - 样本级可选 `"episode_id"`（字符串或整数）：将 `auto-fold` 折叠拆出的多段样本按同一轨迹合并执行轨内零均值标准化；
  - 样本或 turn 级可选等长数组 `"teacher_pmi"`（`float | null`）或成对传入 `"teacher_priv_logprobs"` + `"teacher_blind_logprobs"`（`float <= 0 | null`），以及可选 `"token_classes"`（`0/null` 表示中性桥接/工具壳，正整数表示语义类）；
  - 响应自动附带 `"anchor_opd"` 诊断字段：`enabled`、`active_tokens`、`neutral_tokens`、`max_zero_mean_residual`（$< 10^{-12}$）、`sign_violations`（恒为 `0`）、`mean_pmi_pos`、`mean_pmi_neg`、`pass_minus_fail_pmi`、`mean_factor`、`clamp_low_fraction`、`clamp_high_fraction`。
- **离线 `rwkv_*_tune` JSONL 扩展**：每个 segment 支持可选 `"teacher_pmi"` 或成对 `"teacher_priv_logp"` + `"teacher_blind_logp"` 及 `"token_class"`（允许与负 `"advantage"` 组合）。
- **作用域与灰度/回滚检查**：`episode_id` 分组仅限单次 `/v1/train` 请求与单个 DP rank 内（请将同一轨迹的所有切片发往同一 rank 的同一次请求；拆分后的切片会独立标准化，多片 DP 累积仅返回本 rank/末片统计）。灰度发布或回滚时，请先确认 `GET /health` 返回 `anchor_opd.supported == true` 再发送 AnchorOPD 字段，避免旧服务忽略未知字段而执行未调制更新。

### 优势平衡塑形（`advantage_equilibrium`）

在长程多轮在线 RLVR 中，失败轨迹通常比通过轨迹长 `2x~4x`，导致原始 token 级负优势质量远大于正优势质量（`|NegMass| / PosMass = L_neg / L_pos`）并压塌思考深度；而若对负优势做无下限硬压制，又会削弱对长循环失败的制动。**Advantage Equilibrium** 在 Learner 侧提供四阶段均衡塑形：

1. **按轨迹长度均衡归一化**：`--adv-length-norm none|seq|sqrt`（默认 `none`），以全 batch 平均活跃轨迹长度为基准缩放，并限幅在 `[--adv-length-min-scale 0.1, --adv-length-max-scale 1.5]`；共享同一 `episode_id` 的折叠切片合并计为同一轨迹长度。
2. **正交负优势系数**：`--adv-neg-scale FLOAT`（默认 `1.0`；设为 `0.0` 即 Online RFT）。
3. **带制动下限的全局负/正质量比上限**：`--adv-max-neg-pos-ratio FLOAT`（默认 `0.0` 关闭，推荐 `1.35`）与 `--adv-neg-damp-floor FLOAT`（默认 `0.35`），仅在全局负优势质量超出上限时温和衰减，绝不反向放大正常 batch 的负优势，同时确保衰减系数不低于下限，保留对死循环的负梯度制动。
4. **保尺度 L1 质量上限**（默认开启，可用 `--adv-no-l1-cap` 关闭）：限制塑形后的全局 L1 优势质量不超过原始 Dr.GRPO / GRPO 量级，防止优势质量相对 KL 惩罚（`--kl-beta`）被放大（不会反向放大已衰减的 batch，也不修改 `--kl-beta`）。

- **`GET /health` 与 `POST /v1/train`**：`/health` 暴露 `"advantage_equilibrium": {"supported": true, ...}`；训练请求可通过 `"advantage_equilibrium": {"length_norm": "seq", "max_neg_pos_ratio": 1.35, "neg_damp_floor": 0.35, ...}` 单步覆盖，并在响应中返回全局诊断指标（`active_episodes`、`mean_episode_tokens`、`orig_abs_mass`、`pos_adv_mass`、`neg_adv_mass`、`eff_neg_pos_ratio`、`neg_damp_applied`、`l1_rescale_applied`）。`tools/online_rl.py` 提供对应的 `--adv-*` 参数，并在启用时先校验 `/health` 支持状态。
- **组合与 DP 说明**：与 `anchor_opd` 同用时，先执行轨内 AnchorOPD 调制，再执行全局 Advantage Equilibrium 塑形（DP 下采用 FP64 `ncclAllReduce` 精确规约），完整保留正负号与轨内相对归因比例；与 `anchor_opd` 一致，`episode_id` 长度合并仅在单次 `/v1/train` 请求的单个 DP rank 内生效，同一轨迹的所有折叠切片须发往同一 DP rank（跨 rank 拆分会被各自计为独立轨迹并按片段长度归一化）；启用时若请求带多片 DP 梯度累积（`accumulation`）会直接返回 HTTP 400，避免跨片全局质量统计失真。

目标为（**全 batch 有效生成 Token 均值归约，非 sum**）：

```text
N = 全 batch 中 loss_mask=1 且非首个 Token 的可预测 Token 总数 (global_kept)
loss = - sum(mask[t] * advantage[t] * log softmax(logits[t-1]/temperature)[token[t]]) / N
```

正 Advantage 增大动作概率，负 Advantage 减小动作概率。分母不使用有符号权重之和，也不随 batch size 线性放大。
默认使用 signed CE（复用原 CE Kernel，加入逐行 signed weight 和 temperature 的链式导数）。传入逐 token 的 `behavior_logprobs`（或 `old_logprobs`）可启用重要性比率，`ppo_clip_low`、`ppo_clip_high` 和 `tis_cap` 控制裁剪；开启 PPO clipping 时默认启用 Dual-Clip PPO（`ppo_dual_clip = 3.0`，`0` 关闭）限制负优势且 `ratio > ppo_dual_clip` 时的梯度爆炸。
传 `ref_logprobs` 且 `kl_beta > 0` 启用服务端 Schulman k3 KL 惩罚，`kl_exp_cap` 限制指数；logprob 必须对应实际采样温度。
GRPO / Dr.GRPO 的组内 Reward 归一化在 Python 中完成（见客户端 `--algorithm`）。普通训练请求执行一次 Adam 更新；分片请求在末片才更新，跨请求保持 FP32 master、累积梯度和 Adam m/v。

返回 `loss`、`grad_norm`（**裁剪前**、`1/N` 归一化后的全局 FP64 L2 范数 `sqrt(sum g^2)`）、`grad_norm_clipped`、`grad_clip_scale`、`grad_norm_post_clip`（裁剪后实际生效的 L2 范数），
NoRA 模式额外返回 `grad_norm_b` 与 `grad_norm_a`（满足 `hypot(grad_norm_b, grad_norm_a) == grad_norm`），
以及本次实际使用的 `learning_rate`、`step`、`trained_tokens`、`total_tokens`、`seconds`、`updated` 和 `publish_required`。
在短回答 RLVR（如 `prompt >> completion`、`targets=all`）中，仅少数生成 Token 的 `1/N` 梯度会经循环状态反传到整段 prompt，
因此即使切到默认 `--lora-init ortho`，1B~7.2B 模型未裁剪 `grad_norm` 处于约 `5~25` 量级仍属正常（触发 `--max-grad-norm 1.0` 裁剪并不代表梯度异常）。
相比旧 `--lora-init paper`（`||A||_2 ≈ sqrt(d_in/r) ≈ 11x~30x`，`grad_norm` 可达数百至上万且 `A` 近似冻结），
`ortho` 消除了谱膨胀，同等 `--lr` 下 `B` 的有效更新步长更小（通常可将 `--lr` 较 `paper` 上调 `2x~5x` 并在不爆炸的前提下真正训练 `A`）。
全零 Advantage 返回 `updated:false`，不推进 Adam。全零 Loss Mask 返回 400。

默认 `--max-policy-lag 0` 时，服务要求 `policy_version` 是当前发布版本且其 `published_step == learner.step`。
更新后 Actor 继续保持原策略，第二个 train 会返回 409，直到发布并重新采样。
将一轮的所有组、样本放进同一个 train 请求；这保证此实现的单步 REINFORCE 使用匹配策略，避免把旧轨迹当作 on-policy 数据。

### 发布 Adapter / State 版本

```json
POST /v1/publish
{"expected_step": 1, "save": true}
```

成功返回新的 `policy_version`、`step`，保存时还返回 `directory`。
先复制已更新的可训练参数为新 Actor 快照，完成 CUDA 同步和可选文件写入，再切换当前版本。
Backbone 指针始终共享。显式指定旧版本的请求仍使用其旧权重与旧缓存，超过 `--keep-versions` 后旧版本返回 409。
版本切换不会重建 Learner 或清空 Adam。

`save:true` 输出 `state.pth`、有 Adapter 时的 `adapter.pth`、`policy.json`。
State 和 Adapter 按现有格式导出 BF16，可由原推理服务或在线 RL Server 冷启动加载；用它们冷启动会从新 Adam 状态和 step=0 开始。

`checkpoint:true`（隐含 `save:true`）额外写入 `training/` 子目录，即完整训练检查点：

- MiSS / NoRA：沿用 `rwkv_miss_tune` / `rwkv_nora_tune` 的检查点格式（FP32 master、梯度、Adam m/v、初始 State 和 step）；
- State：FP32 可训练 State、Adam m/v 和 step。

返回值中的 `checkpoint` 是该子目录。重启时传 `--resume <目录>`：未显式指定时，`adapter.pth`/`state.pth` 也从该目录读取；
恢复后 `/health` 的 `step` 和 `published_step` 都等于检查点 step，Adam 的偏差校正从该 step 继续。
MiSS / NoRA 恢复时会校验 rank、alpha、targets 和 Backbone fingerprint 与检查点一致。
7.2B r16 的 MiSS 检查点约为 Adapter 参数量 × 16 字节（约 0.3 GB），State 检查点约为 3 个 State 大小（约 100 MB），建议隔几步再存一次。

输入错误返回 400；版本过期/发布 step 不符返回 409；工作队列满返回 503；执行错误返回 500。
每个进程由单 GPU worker 持有运行状态，控制队列上限 64，连续生成请求队列上限 256。
默认 colocated 模式共享采样与训练 worker；独立 Actor/Learner 可部署到不同 GPU。
训练支持 `--micro-bsz` 打包及下述跨请求分片，完成整个逻辑更新后才执行 Adam。

## 独立 Actor 与多卡适配器训练

独立 Actor 的健康接口报告 `pinned_continuous` 时，可同时传入 `policy_version` 和
`continuous: true`。建议一条请求只发一行，按轨迹和生成步确定随机种子。
解码线程接纳请求时核对版本，切换权重前排空在途请求。回执中的 `refilled` 表示加入了
已有活动行的批次，`peak_width` 记录该请求经历的最大解码批宽。

大批次分片训练要求各 Learner 报告 `gradient_accumulation`。先按完整更新计算优势和全局
有效预测位置数。所有 rank 顺序发送相同数量的请求，空闲 rank 也须发送 `samples: []`。
每片指定相同的 `policy_step`、`expected_step`、`global_trained_tokens`、优化器参数和
`enforce_rl_metrics: true`。每次更新新建一个 32 位小写十六进制 ID。
例如首片传 `"accumulation": {"id":"2e2727c1f0174ad28933845f9f071aca","index":0,"count":2}`，
第二片只将 index 改为 1，并替换样本。

中间片返回 `updated: false` 和累计有效位置数 `accumulated_tokens`。末片统一归并梯度、
检查全局指标、裁剪梯度和执行一次 Adam。首片会清除未完成的梯度。分片校验失败后需从头
提交整个更新。传输故障可能使其他 rank 阻塞在集合通信中，重试前核对所有进程和步数。
检查点只记录已完成的更新。`enforce_rl_metrics` 的 IS 覆盖与裁剪比例分母是被选中且
**优势非零**的位置数，裁剪比例上限为 30%。启用 KL 时，参考覆盖必须包含**全部选中位置**，
包括零优势位置，平均 k3 上限为 0.2。期望覆盖不依赖是否提供 logprob，缺失有效位置的
behavior/reference 数据仍会在 Adam 前被拒绝。最终回执同时返回 `expected_is_tokens`、
`expected_kl_tokens` 和实际计数。损失分母仍是全部选中且可预测的位置数，DP 使用
`global_trained_tokens`；诊断计数不会改变梯度缩放。

有选中位置的零优势分片可以正常累积，保留此前分片的梯度；新首片仍会清除放弃的更新。
整次更新优势全零且没有 KL 项时返回 `updated:false`，不推进 Adam 或 step。
若仅末片优势全零，仍会将此前非零分片的梯度更新一次。

独立 NoRA Actor 和冻结参考可用 `--cache-nora-b` 预展开 B，每个 B 元素增加 4 字节。
`--cache-aligned-prefixes` 保存完整分块的循环状态。参考打分传入 `score_from` 时，
`suffix_head: true` 只投影目标起点及之后的行。GEMM 形状变化需在目标设备上复核精度。

训练请求的 `prefix_tree: true` 可在 `--micro-bsz 1` 的适配器训练中共享对齐且不计分的前缀，
归并分叉梯度后再反传公共部分。缓存不跨更新保留，预计节省不足 20% 时回退普通反传。
评分请求的 `score_from` 为每条序列的首个目标下标，范围 `[1, len(sequence)-1]`；
返回值只包含该位置及之后的 logprob。评分前缀共享与训练前缀树独立启用。

### RL 多分块激活缓存

Learner 复用训练执行器的选择性缓存。可设置 `RWKV_SELECTIVE_CACHE_LAYERS=auto`，
用 `RWKV_SELECTIVE_CACHE_ROWS` 指定激活缓存行数，用 `RWKV_SELECTIVE_WKV_CACHE=0`
关闭 WKV 缓存。实际保留的行数和层数见执行器日志。

### CUDA / HIP NoRA 解码

独立 NoRA Actor 用 `--model` 指定训练底模 PTH。可加 `--decode-model PATH`，
传同一 PTH 启用 FP16 解码，或传带来源哈希文件的 W8A16 量化权重。两份底模需同时放入显存。CUDA/HIP 使用相同选项和健康字段；启用时 `backbone_loads=2`。
开启 `--cache-aligned-prefixes` 并只用显存缓存。BF16 负责预填、首个预测和全部缓存块。
解码器导入 FP32 WKV，并将每层两个 shift 向量转为 FP16。解码状态不会回写前缀缓存。

先同步 Learner 快照；Learner 和 Actor 须使用匹配版本并重新导出 `--weights-shm`
（`RWKVRLW2` 会强制校验布局，旧版 `RWKVRLW1` 快照会被拒绝）。逐个核对健康接口的 `decode_ready`、`decode_model` 和 `policy_version`。
所有 Actor 使用同一解码配置。该模式只支持连续组批生成，指定策略版本、`continuous: true`
及正数生成上限。保留实际采样的 token ID 和行为 logprob。BF16 评分对应另一分布，
需要在目标温度和并发下检查偏差。

切换策略时，Actor 等待活跃行完成，释放上一个适配器的 GPU 引用，再加载新快照。
显存预算需覆盖加载暂存区和其他仍在使用的适配器。每次同步后检查 `decode_ready`。
省略 `--decode-model` 即沿用 BF16 解码。

## Python 闭环示例

仅使用 Python 标准库（`tqdm` 可选，未安装时自动回退文本进度）。支持 `segments` 数据或标准可验证 RLVR 的 `prompt` + `answer` 数据：

```bash
python3 tools/online_rl.py \
  --url http://127.0.0.1:8848 \
  --data /mnt/nvme0n1/no22/segments-2-2.jsonl \
  --steps 10 --group-size 4 --max-turns 2 --max-tokens 1024 \
  --temperature 1.0 --lr 2e-5 --seed 1234 --timeout 3600 \
  --save --metrics ./miss-online-metrics.jsonl
```

运行客户端前可用 `curl http://127.0.0.1:8848/health` 检查状态。
数据集每行是一个 JSON 对象，支持以下两种格式：

```json
{"prompt":"User: 21 + 21 等于多少？\n\nAssistant: <think","answer":"42"}
{"segments":[{"text":"User: 问题\nAssistant:","train":false},{"text":"<answer>42</answer>","train":true}]}
```

`--steps` 是本次处理的批数，不是 Adam 更新次数；`--group-size` 不能超过服务的 `--max-batch`。
客户端默认继承 Server 的字符串停止配置和生成上限；`--max-tokens`（兼容旧名称 `--max-new-tokens`）
只设置每轮硬上限。可用 `--stop '["</tool_call>", "</answer>", "\n\nUser:"]'` 覆盖停止串，或用 `--stop '[]'` 显式关闭。
不再按“每轮一定生成上限数量”预先跳过多轮数据，而是按各轨迹的实际历史长度判断剩余容量。
截断（`finish_reason="length"`）、空输出或未闭合 `<think>` 的轨迹直接记为 `0.0` 分并终止本条轨迹，不再继续回放离线观察；
多轮离线回放默认启用严格整条轨迹校验（某一轮验证失败则立即停止回放并记整条轨迹 `0.0` 分，避免错误动作凭借后续离线观察拿到部分奖励）。
指标记录 `verifier`、`pass_rate`、`rewards`、`skipped_reason`、`kl_mean`、`finish_reasons`、`matched_stops`、`truncated_samples`、`truncation_reasons` 和 `completed_turns`。
进度条显示通过率 `pass_rate` 与截断样本数 `trunc`。首个 Prompt 已占满 `ctx` 的数据行会跳过。
换成 `:8849`、设置客户端 `--lr 0.01` 并使用独立指标文件可测 State；换成 `:8850` 可测 NoRA。
示例客户端的 `--lr` 必填，它在每个训练请求中发送 `learning_rate`；自定义循环可逐步改变此值。
默认 Judge（`--judge auto`）使用严格的二值（`0.0`/`1.0`）可验证奖励（RLVR），已彻底移除无意义的词袋 `token_f1`：
先剥离 `<think>...</think>` 思考区（兼容 RWKV `<think` 续写格式），再按参考格式严格校验：
- `tool_call`：严格解析 `</think>` 之后的 `<tool_call>{JSON}</tool_call>` 并校验工具名、参数结构与类型（区分 `bool` 与 `int`）；
- `math`：提取 `\boxed{...}` / `<answer>...</answer>` / `#### ...` 并做精确有理数/规范表达式等价校验；
- `answer`：提取标签答案或精确可见文本校验（拒绝在长文本中子串碰瓷及重复 `<answer>` 填充）；
- `json` / `exact`：严格 JSON 结构等价或精确可见文本匹配。

实际任务可通过 `--judge math`、`--judge tool_call` 等显式指定内置校验器，或通过 `--judge your_module:reward`
挂载自定义函数（推荐单参数 `reward(ctx)` 接收 `generated_text`、`visible_text`、`reference_text`、`finish_reason`、`truncated`、`matched_stop`、`row`、`turns` 等完整上下文；同时兼容旧的双参数 `(generated_token_ids, reference_token_ids)`）。
支持 `--kl-beta`（直接调用服务端精确 Schulman k3 KL + `/v1/logprobs`）、`--ppo-clip-low` / `--ppo-clip-high` / `--ppo-dual-clip` / `--tis-cap` 以及可选 `--adv-clip`（默认 `0.0` 关闭）。
指标 JSONL 同时记录 `grad_norm`、`grad_norm_clipped`、`grad_norm_post_clip`、`grad_clip_scale` 以及 NoRA 模式下服务端返回的 `grad_norm_b`、`grad_norm_a`。
组内 Reward 无方差（全错或全相等，含浮点误差）时直接跳过 `/v1/train`，不推进 Adam。

`--algorithm` 选择组内 Reward 转 Advantage 的方式，默认 `grpo`：

| 取值 | Advantage | 等效 Loss 分母 |
|---|---|---|
| `grpo` | `(r - mean) / std` | 本批可训练 Token 数 `N` |
| `dr_grpo` | `(r - mean) · N / (G · max_tokens · turns)` | 常数 `G · max_tokens · turns` |

`dr_grpo` 按 [Dr. GRPO](https://arxiv.org/abs/2503.20783) 去掉 std 归一化和与长度相关的归一化。
服务端始终除以本批可训练 Token 数 `N`，因此客户端把每个 Advantage 乘以 `N / budget`，
净分母变为常数 `budget = group-size × max-tokens × 该行轮数`。只改客户端，`/v1/train` 接口不变。
由于没有 1/std 且分母不小于 `N`，梯度通常明显小于 `grpo`，需要相应调大 `--lr`。指标中记录 `algorithm`。

数据集中的工具结果作为离线观察回放；示例不执行模型生成的工具调用。真实 Agent RL 应由 Python 环境执行动作并提供新的观察和 Judge。

### 真实工具环境的多轮示例

下面是一组 GRPO 轨迹的骨架（`call` 为 POST JSON 的辅助函数，`run_tool`、`judge` 由你的环境提供）。要点：

- 上下文始终是 **Token ID 列表**。工具观察单独用 `/v1/tokenize` 编码后拼到历史末尾，不要把整段文本重新编码，否则 Token 边界会变化，训练的 Token 就和采样时不一致。
- 生成的 Token（包括命中 stop 的最后一个 Token）原样进入历史和训练样本；`text` 用于解析动作。
- `turns` 按时间顺序排列：首个 prompt 和每段观察 `loss_mask` 全 0；每段生成 `loss_mask` 全 1。首 Token 没有前驱，不计入 Loss。
- 同一组的所有活跃轨迹放进同一次 `/v1/completions`，享受合批解码；结束的轨迹从下一轮请求中去掉。历史前缀会命中前缀缓存，每轮只 Prefill 新增的观察。
- Prompt 不能超过 `--ctx`；生成按每行剩余容量和 `max_tokens` 中的较小值封顶，并明确标记截断原因。

```python
health = call("/health")
version = health["policy_version"]
prompt = call("/v1/tokenize", {"text": f"User: {question}\n\nAssistant:"})["tokens"]
episodes = [{"history": list(prompt), "done": False,
             "turns": [{"tokens": list(prompt), "loss_mask": [0] * len(prompt)}]}
            for _ in range(group_size)]
for turn in range(max_turns):
    active = [e for e in episodes if not e["done"]]
    if not active:
        break
    outs = call("/v1/completions", {
        "policy_version": version, "prompts": [e["history"] for e in active],
        "max_tokens": 1024, "temperature": 1.0, "seed": seed * 100 + turn,
        "stop": ["</tool_call>", "</answer>", "\n\nUser:"],
    })["completions"]
    for e, out in zip(active, outs):
        e["turns"].append({"tokens": out["tokens"], "loss_mask": [1] * len(out["tokens"])})
        e["history"] += out["tokens"]
        if out.get("matched_stop") != "</tool_call>":
            e["done"] = True          # 回答结束、截断或其它 stop
            continue
        observation = run_tool(out["text"])
        obs = call("/v1/tokenize", {"text": f"\n<tool_response>{observation}</tool_response>\n"})["tokens"]
        e["turns"].append({"tokens": obs, "loss_mask": [0] * len(obs)})
        e["history"] += obs
rewards = [judge(e) for e in episodes]
mean = sum(rewards) / len(rewards)
std = (sum((r - mean) ** 2 for r in rewards) / len(rewards)) ** 0.5
if std <= 1e-8:
    continue  # 组内无方差（全错或全对），跳过本次更新
samples = [{"turns": e["turns"], "advantages": (r - mean) / std} for e, r in zip(episodes, rewards)]
# Dr.GRPO：不除 std，并把服务端的 1/N 换成常数 1/budget
# n = sum(sum(t["loss_mask"]) for e in episodes for t in e["turns"])
# budget = group_size * 1024 * max_turns
# samples = [{"turns": e["turns"], "advantages": (r - mean) * n / budget} for e, r in zip(episodes, rewards)]
lr = learning_rate_for_step(health["step"] + 1)  # 由客户端的调度函数决定本次 Adam 更新的 LR
train = call("/v1/train", {"policy_version": version, "temperature": 1.0,
                         "learning_rate": lr, "samples": samples})
if train["updated"]:
    call("/v1/publish", {"expected_step": train["step"]})
```

多组时把各组的样本放进同一个 `/v1/train`（总数不超过 `--max-batch`），每步只训练、发布一次。

快速检查管线时显式使用：

```bash
uv run --with tqdm python tools/online_rl.py \
  --url http://127.0.0.1:8848 \
  --data /mnt/nvme0n1/no22/segments-2-2.jsonl \
  --steps 2 --group-size 2 --max-turns 1 --max-new-tokens 4 \
  --lr 2e-5 --smoke --save --metrics /tmp/miss-smoke.jsonl
```

`--smoke` 只保留初始上下文末尾 64 Tokens，Reward 相同时使用人工正负 Advantage，并在指标中标记 `synthetic_advantages`。
它验证闭环连通性，不用于衡量训练效果。正常模式保留完整历史，超过服务 `ctx` 的数据行会明确跳过。

## 长请求、保存与断线恢复

Server 禁用了 Drogon 默认的 60 秒连接空闲超时，因为训练期间
HTTP 连接没有数据传输。客户端 `--timeout` 默认 3600 秒，可按训练长度调大。
升级 Server 二进制后需要重启进程才会生效。

遇到断线时不要直接重发 `/v1/train`：GPU 更新可能已经完成。先请求 `/health`；
若 `step > published_step`，用该 `step` 调用 `/v1/publish`，并设置 `save: true`。
客户端启动时会检查这个状态，避免用旧策略继续训练。
重启后可用导出的 `adapter.pth` 和 `state.pth` 冷启动，但 Adam 状态不在这两个文件中，会重新初始化；
若发布时使用了 `checkpoint:true`，改用 `--resume <目录>` 即可连同 Adam 状态和 step 一起恢复。
`--start-row 4` 从数据集第 4 行继续，`--steps` 指本次处理的批数。
指标文件现在追加写入，不会覆盖已有记录；断线丢失的训练指标不作推测或补造。

例如 `/health` 显示 `step=3`、`published_step=2`，可执行：

```bash
curl -X POST http://127.0.0.1:8848/v1/publish \
  -H 'Content-Type: application/json' \
  -d '{"expected_step":3,"checkpoint":true}'
```

务必将 `3` 换成实际查询到的步数。保存返回 `directory` 后，如需重启，启动命令加 `--resume <directory>`
（或只用 `save:true` 时，把 `--adapter`、`--state` 指向该目录下的对应文件，Adam 会重置）。
确认已完成的数据行后，在原 Python 命令中加 `--start-row 4 --steps 7` 可从第 4 行再处理 7 批。
这需要手动确认数据位置，不是自动恢复训练检查点。

## 实现与测试

Actions 会编译三个 Server、打包依赖并在打包目录执行 `--help`；也运行纯 CPU 前缀索引测试。
托管 Runner 没有 GPU，不运行真实 Rollout/训练；GPU 闭环需另行验证。

HTTP 验收脚本可加 `--check-idle-timeout`，对每种 Server 检查同一条连接静默 75 秒后
仍能得到响应，然后执行 rollout/train/publish/冷启动闭环。

- `src/miss_tune_server/`、`src/state_tune_server/` 和 `src/nora_tune_server/` 提供各训练服务的入口与构建目标。
- `src/online_rl/`：公共 Drogon 路由、常驻 Learner、版本快照及调度。
- `bf16_training::Executor`：从原 CLI 提取的共享 Chunk 执行器；CLI 和 Server 都调用它，保留 WKV 与 attention/FFN shift 的跨 Chunk 反向 adjoint。
- `inference/prefix_cache_pool.hpp`：预分配双层快照池与按前缀长度查询的 SHA-256 索引。

```bash
cmake --build build -j8 --target rwkv_bf16_training_test rwkv_prefix_cache_index_test \
  rwkv_prompt_cache_test rwkv_online_rl_training_test rwkv_online_rl_forward_test
ctest --test-dir build -R 'rwkv_(bf16_training|prefix_cache_index|prompt_cache|state_tuning_api)_test' --output-on-failure

# 用已有 check_miss.py 生成 tiny fixture 并回归原 CLI（需要 PyTorch）
uv run --with torch --with numpy python tools/check_miss.py \
  --build build --work /tmp/miss-acceptance
build/test/rwkv_online_rl_training_test /tmp/miss-acceptance/tiny.pth
build/test/rwkv_online_rl_forward_test /tmp/miss-acceptance/tiny.pth \
  /tmp/miss-acceptance/learn/adapter-final.pth /tmp/miss-acceptance/initial.pth
python3 test/training/online_rl_http_test.py --build build \
  --model /tmp/miss-acceptance/tiny.pth --vocab /tmp/miss-acceptance/vocab.txt \
  --adapter /tmp/miss-acceptance/learn/adapter-final.pth \
  --state /tmp/miss-acceptance/initial.pth --work /tmp/online-http
```

测试覆盖 Signed CE/temperature 与 FP64 softmax 对照、全长与跨 Chunk 梯度、早期 Masked 上下文梯度、正负梯度反转、最长前缀/分层 LRU 随机对照、原 Batch Cache、合批解码与 batch=1 逐位一致、教师强制 logprob，以及 HTTP 多轮、并发、合批采样、字符串/Token 序列 stop、冻结 Actor、旧版本隔离、参考策略、连续更新、导出重载和 `--resume` 恢复。

## 服务端源码布局

`src/online_rl/server.cpp` 保留公开 `run()` 入口。`server_modules/` 中各 `.cpp`
独立编译，普通版和 NCCL 版共用同一组源码。

| 模块 | 职责 |
| --- | --- |
| `options.cpp` | CLI 默认值、解析与校验 |
| `runtime.cpp` | GPU/模型生命周期、初始化、健康接口和分词 |
| `actor.cpp` | 预填、生成、停止条件与策略评分 |
| `learner.cpp` | 样本校验、梯度累积、RL 指标门槛和优化器更新 |
| `policy.cpp` | 快照、发布与训练检查点 |
| `weight_sync.cpp` | 布局身份、权重传输与 NoRA 因子展开 |
| `prefix_cache.cpp` | 循环状态检查点查询、恢复与存储 |
| `continuous_batching.cpp` | 请求接纳、压缩、补位与单步解码 |
| `worker.cpp` | 有界队列与 GPU 独占执行 |
| `http.cpp` | Drogon/POSIX 传输及路由 |

`runtime.hpp` 声明统一状态所有者，可变 GPU 操作仍由 worker 执行。
HTTP 库头文件只进入 `http.cpp`。`actor_decode.hpp` 提供 CUDA/HIP 推理骨干桥接，
`hip_actor_decode.hpp` 保留原内部类型别名。拆分不改变策略发布或集合通信顺序。

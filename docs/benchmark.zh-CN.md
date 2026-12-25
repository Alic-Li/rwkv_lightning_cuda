# 性能评测 (Benchmark)

[English](benchmark.md)

下表说明 HTTP 对比的指标。该测试使用[基准脚本](../test/benchmark/src)，固定提示为 `"User: Please describe the history and development of artificial intelligence in brief.\nAssistant:"`，每行生成 64 个 token，每个批量选最快一轮。[原始结果](../test/benchmark/result)和 [MTP 长序列测试](#mtp-decode)分别记录两种口径。

| 列 | 含义 |
| --- | --- |
| 端到端延迟 | 非流式 CUDA 批量请求或一组 irwkv 并发请求的总耗时 |
| TTFT | 流式 CUDA 批量请求收到首个 SSE 分块的时间，irwkv 取各并发请求的均值 |
| 吞吐 | 生成 token 数 / 端到端耗时 |
| Decode | `/v1/server/status` 报告的纯 decode 速度 |

## RTX PRO 6000 Blackwell 对比 irwkv

在 NVIDIA RTX PRO 6000 Blackwell 96 GB 上使用 `benchmark_8060.py` 复测 CUDA，[irwkv](https://github.com/rwkv-org/irwkv/commit/1f0bd68709f11219669550903a6bcb63dd6be256) 沿用 `benchmark_8059.py` 的历史结果。两组分别使用批量和并发 HTTP 接口。原始数据见 CUDA [`results_8060.json`](../test/benchmark/result/results_8060.json) 和 irwkv [`results_8059.json`](../test/benchmark/result/results_8059.json)。

- 2026-12-15 从 [`90e85e1`](https://github.com/Alic-Li/rwkv_lightning_cuda/commit/90e85e159bc81f004d7d43418fe1f32cc03d5031) 编译 Release 后端，使用 CUDA 13.5、SM 120 和驱动 620.73.04。RWKV-7 G1l 7.2B 20261031 使用 BF16 源权重、FP16 推理和 FP16 WKV，关闭 MTP，启用 GPU embedding。监控中另一个服务占用显存，逐秒采样未见其使用 GPU 算力。
- 启动参数为 `--chunk-load --chunk-size 2048 --decode-batch-size 256 --cmix-sparse no-fc --prefix-cache-capacity vram:0G,ram:0G`。BS=4 预热一次。非流式请求在 BS≤32 时测三轮，更大批量测两轮。流式各测两轮。两种模式分别选吞吐最高的一轮，TTFT 取自入选的流式请求。
- 吞吐图按批量分组，每组横轴均从零开始，使用组内上方标注的 TPS 线性刻度。端到端延迟以秒为单位，首 token 延迟以毫秒为单位。

![HTTP 端到端吞吐与 CUDA 长序列解码吞吐](../assets/throughput.svg)
![端到端延迟和首 token 延迟](../assets/latency.svg)

| Batch / Concurrency | E2E latency (s) ↓ CUDA / irwkv | TTFT (ms) ↓ CUDA / irwkv | Throughput (tok/s) ↑ CUDA / irwkv | Throughput gain ↑ |
| ---: | ---: | ---: | ---: | ---: |
| 1 | **0.466** / 0.672 | **13.4** / 16.2 | **137.5** / 95.2 | **+44.4%** |
| 8 | **0.545** / 0.698 | **20.9** / 35.7 | **939.7** / 733.5 | **+28.1%** |
| 16 | **0.683** / 0.737 | **21.2** / 44.4 | **1,499.0** / 1,389.6 | **+7.9%** |
| 32 | **0.718** / 0.756 | **34.1** / 62.1 | **2,851.2** / 2,707.4 | **+5.3%** |
| 64 | **0.795** / 0.869 | **55.0** / 99.6 | **5,150.5** / 4,714.6 | **+9.2%** |
| 128 | **0.978** / 1.111 | **109.3** / 173.1 | **8,380.2** / 7,375.4 | **+13.6%** |
| 256 | **1.426** / 1.936 | **208.7** / 294.8 | **11,492.1** / 8,461.7 | **+35.8%** |

BS=256 时，入选的非流式 CUDA 请求端到端吞吐为 **11,492.1 tok/s**，服务端报告的解码吞吐为 **13,376.1 tok/s**。

<a id="mtp-decode"></a>

## CUDA 长序列解码与 MTP

[FP16 逐次测量](../test/benchmark/result/mtp_cuda.jsonl) · [W8A16 逐次测量](../test/benchmark/result/mtp_cuda_w8a16.jsonl) · [README 表格](../README_zh.md#mtp-benchmark) · [复测脚本和提示](../test/benchmark/src/benchmark_mtp.py)

2026-12-25 在 NVIDIA RTX PRO 6000 Blackwell 96 GB（空闲 GPU、`nvidia-smi pmon` 确认 `infernix-serve` SM/MEM=0%）上测量。两组均使用 G1n 7.2B 20261212、FP16 WKV、GPU embedding 和 `--cmix-sparse no-fc`，关闭前缀缓存。

- 两个本地进程分别运行普通解码和 MTP，串行发送非流式批量请求。MTP 使用 `RWKV7-G1n-7.2B-MTP-Agent/mtp.safetensors` 与默认自适应 W8/稀疏参数（`--mtp-k 6 --mtp-min-confidence 0.4 --mtp-copy-match 4`，多并发自动收紧至 `min(k, 3)`），并设置 `--mtp-max-batch-size 128 --mtp-stats`。表中所有批量均在 MTP 的默认上限 32 以内。
- 每个批量先分别预热 48 个 token，再测两轮，每行生成 1,024 个 token。`top_k=1`，不设停止 token，重复惩罚为零。每轮两组使用相同提示，依次轮换 8 条中英文写作、编程和技术解释提示，第二轮起点后移一条，并反转两组执行顺序。小批量只覆盖部分提示。
- 每组吞吐为两轮生成 token 总数除以 `[decode-request]` 累计秒数，包含调度、缩批和最终状态导出，排除预填充、HTTP 传输和预热。加速比为 MTP 吞吐除以普通解码吞吐。快速路径的生成文本可能不同，提示和命中率会影响结果。
- 每条记录中的 `batch` 是初始行数，`offset` 是提示起点，`mtp` 为 0 或 1，`tokens` 是总生成数，`seconds` 是解码时间，`wall` 是请求总秒数，`accepted` 是所有解码阶段接受的草稿 token 数。
- `full_tokens` 和 `full_seconds` 仅累计与初始批量相同的稳态 `[decode-window]` 窗口，可用于单独计算满批速度。README 与主图使用整个请求的解码统计。例如 FP16 BS=32 时，MTP 在满批窗口达到 **4,456.9 tok/s**，整轮平均为 **3,948.3 tok/s**。

### G1n 7.2B W8A16 + Agent-MTP（Batch 1–32 对比）

同卡同脚本、空闲 GPU 下测得的 W8A16 基模对比（[原始数据](../test/benchmark/result/mtp_cuda_w8a16.jsonl)）：

| 初始批量 | 普通解码 (tok/s) | MTP (tok/s) | 加速比 | 吞吐变化 | MTP 满批稳态 (tok/s) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 235.3 | **424.1** | 1.802× | +80.22% | 425.5 |
| 2 | 441.5 | **749.9** | 1.698× | +69.84% | 788.3 |
| 4 | 834.2 | **1,332.2** | 1.597× | +59.71% | 1,472.2 |
| 8 | 1,552.4 | **2,157.4** | 1.390× | +38.97% | 2,471.8 |
| 16 | 2,920.0 | **3,466.7** | 1.187× | +18.72% | 3,979.3 |
| 24 | **4,111.4** | 3,876.0 | 0.943× | -5.73% | 4,275.6 |
| 32 | **5,226.2** | 4,544.4 | 0.870× | -13.05% | 5,078.5 |

`BS≤16` 时 W8A16 + Agent-MTP 是绝对吞吐最高组合（BS=1 **424.1 tok/s**、BS=16 **3,466.7 tok/s**）。`BS≥24` 时，多并发固定 `K=3` 需一次验证 `4×B` 行（96 / 128 行，超过 `sparse_max_rows=32`），因此关闭 MTP 的 W8A16 普通解码反而更快（BS=32 **5,226.2 tok/s**）。

从仓库根目录运行，指定新输出目录。两个服务同时驻留 GPU，需要足够显存。默认测试批量为 1、2、4、8、16、24 和 32（不传 `--mtp-k` 即采用引擎默认自适应参数）。

```bash
python3 test/benchmark/src/benchmark_mtp.py \
  --server build/rwkv_lighting_cuda --vocab assets/rwkv_vocab_v20230424.txt \
  --model /path/to/rwkv7-g1n-7.2b-20261212-ctx65536.pth \
  --mtp /path/to/RWKV7-G1n-7.2B-MTP-Agent/mtp.safetensors --out /tmp/rwkv-mtp-run
```

<a id="mtp-g1n"></a>

## G1n 7.2B 量化基模的单路 MTP 吞吐（CUDA）

2026-12-16 在 RTX PRO 6000 Blackwell、CUDA 13.5 上测量。三个归档和草稿权重均对应 G1n 7.2B 20261212。单位为 tok/s，粗体表示该行最快配置。加速比以同一归档关闭 MTP 为基线。

| 输出头 | 关闭 MTP | K=1 | K=2 | K=3 | 最快配置加速比 |
| --- | ---: | ---: | ---: | ---: | ---: |
| SB6 W4 | 255.0 | **320.2** | 296.2 | 286.9 | 1.256× |
| SB6 W6 | 195.1 | 250.7 | **266.4** | 243.7 | 1.365× |
| W8A16 | 182.4 | 254.8 | **276.8** | 268.6 | 1.518× |

每个配置单独启动，预热 128 token，再依次对中文科普、英文指南和 Python 编程三条提示各生成 1024 token。吞吐为 3072 除以三次 `[decode-request]` 的总秒数，排除预热和预填充。固定 batch=1、chunk=128、GPU embedding、FP16 WKV、`--cmix-sparse off`，关闭前缀缓存。使用 `top_k=1`、`alpha_presence=alpha_frequency=0.2` 和空停止列表。W8 复用调优缓存。

这组提示下 W4 在 K=1 最快，W6 和 W8 在 K=2 最快。不同硬件、批量或提示会影响命中率和吞吐。复测时按[运行指南](run.zh-CN.md#mtp)逐个切换归档和 K，ROCm 可先做[量化 MTP 回归](../hip/doc/quantization/w8a16.zh-CN.md#mtp-quant)。

<a id="mtp-adaptive"></a>

## 自适应推测与 W8/稀疏草稿单路实测（CUDA & ROCm/HIP）

2026-12-25 测量。整合置信度早停（`--mtp-min-confidence 0.4`）、4-gram 上文复制（`--mtp-copy-match 4`）、单路 `Lease` 跨请求复用、草稿与变长验证 CUDA/HIP Graph、W8A16 草稿权重（`RWKV_MTP_W8` 默认开）以及草稿 FFN 稀疏 down-projection（`RWKV_MTP_SPARSE` 默认开）。

![自适应与 W8/稀疏 MTP 在 CUDA 和 ROCm/HIP 上的加速效果](../assets/mtp_speedup.svg)

### CUDA：NVIDIA RTX PRO 6000 Blackwell（`speed160.jsonl`，G1n 7.2B W8A16 + Agent-MTP）

单路贪婪解码（`RWKV_GPU_EMBEDDING=1`、`--cmix-sparse no-fc`、FP16 WKV、排除 prefill），使用 `RWKV-Agent-Lab/rwkv7-g1n-mtp-speed-eval` 的 `speed160.jsonl`（120 道编程 Agent 题 + 40 道中文多轮对话）与 `RWKV7-G1n-7.2B-MTP-Agent/mtp.safetensors`：

| 测试集 | Arm | 吞吐 (tok/s) | 相对 `off` | 相对原版 K=3 | tokens/pass | 文本一致率 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `agent` (120 题) | `off` | 235.3 | 1.00× | — | 1.00 | 120/120 |
| `agent` (120 题) | `ours`（原版 K=3 FP16） | 432.5 | 1.84× | 1.00× | 2.62 | 106/120 |
| `agent` (120 题) | `ours_adaptive`（仅补丁） | 482.4 | 2.05× | +11.5% | 3.16 | 101/120 |
| `agent` (120 题) | `ours_k3_opt`（K=3 + W8 + 稀疏 + Graph） | 476.4 | 2.02× | +10.2% | 2.62 | 101/120 |
| `agent` (120 题) | **`ours_opt`（adaptive + W8 + 稀疏 + Graph）** | **569.1** | **2.42×** | **+31.6%** | **3.16** | **102/120** |
| `zh` (40 题) | `off` | 235.9 | 1.00× | — | 1.00 | 40/40 |
| `zh` (40 题) | `ours`（原版 K=3 FP16） | 420.2 | 1.78× | 1.00× | 2.54 | 13/40 |
| `zh` (40 题) | `ours_adaptive`（仅补丁） | 427.5 | 1.81× | +1.7% | 2.59 | 14/40 |
| `zh` (40 题) | **`ours_opt`（adaptive + W8 + 稀疏 + Graph）** | **476.3** | **2.02×** | **+13.4%** | **2.56** | **19/40** |

> 注：`ours_k3_opt` 最后 6 条 `zh` 受短暂 GPU 降频/争用影响（150/160 累计 470.7 tok/s），未纳入 `zh` 对比。原版 `ours` 在同卡公开基线 `public.jsonl` 上另测得 Spec-Bench **1.50×**（去抖动 471 题，原始 1.54×）、SPEED-Bench **1.59×**（去抖动 240 题，原始 1.63×）。贪婪长文一致率分歧来自 `T=1` GEMV 与 `T>1` MMA 的 FP16 累加顺序及稀疏 FFN `atomicAdd` 抖动，与上游 4090 参考报告一致（`110/120`、`14/40`）。

**`[mtp-trace]` 单次草稿延迟（RTX PRO 6000，总草稿耗时 `17,155.5 ms (16.6%) -> 8,239.0 ms (8.8%)`，快 2.08×）**：

| 深度 | `ours_adaptive` (FP16 稠密) | `ours_opt` (W8 + 稀疏) | `ours_opt_dense20` (W8 稠密) |
| --- | ---: | ---: | ---: |
| `d=1` | 0.518 ms | **0.265 ms** | 0.307 ms |
| `d=2` | 0.951 ms | **0.448 ms** | 0.498 ms |
| `d=3` | 1.340 ms | **0.634 ms** | 0.714 ms |
| `d=4` | 1.838 ms | **0.872 ms** | 1.426 ms |
| `d=5` | 2.197 ms | **1.017 ms** | 1.139 ms |
| `d=6` | 2.554 ms | **1.212 ms** | 1.328 ms |

RTX PRO 6000 上 verify 延迟平滑上升（`v1=4.12 / v2=4.49 / v3=4.65 / v4=4.76 / v5=4.91 / v6=5.03 / v7=5.17 / v9=5.30 ms`），无 5 行阶跃。

### ROCm/HIP：AMD Instinct MI250X `gfx90a`（`agent` 前 40 题，G1l 7.2B FP16 + OpenMOSE MTP）

ROCm/HIP 7.16、`HIP_VISIBLE_DEVICES=0`、`RWKV_HIP_GPU_EMB=1`、`RWKV_HIP_GRAPH_LOG=1`：

| Arm | 吞吐 (tok/s) | 相对 `off` | tokens/pass | 草稿总耗时占比 | `d=1` / `d=2` / `d=3` | same text |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `off` | 96.8 | 1.00× | 1.00 | — | — | 40/40 |
| `k3_opt`（K=3 + 稀疏 + Graph） | 136.2 | 1.41× | 1.91 | 13.2% | — / — / 1.846 ms | 36/40 |
| `adaptive_opt`（FP16 草稿, K=6） | 177.6 | 1.83× | 2.71 | 7.8% (`3,382.5 ms`) | 0.904 / 1.424 / 1.947 ms | 34/40 |
| **`adaptive_w8`（W8 草稿 + 稀疏）\*** | **188.2** | **1.94×** | **2.63** | **4.3% (`1,577.6 ms`)** | **0.462 / 0.824 / 1.171 ms** | **34/40** |

> \*`adaptive_w8` 使用 `bench.py` 默认 `--k 3`（配合 `min_confidence=0.4`、`copy_match=4`），恰好避开了 MI250X 上 `verify_rows=5..7` 的跳变（`v4=11.97 ms -> v5=15.97 ms`）；所有验证宽度 `verify_rows=1..9` 均成功捕获 HIP Graph（`disabled=0`）。W8 草稿将草稿耗时压缩了 **2.14×**。

### 回归测试（默认 `K=6 min_confidence=0.4 copy_match=4 w8=on sparse=on`）

| 后端与基模 | `rwkv_mtp_attention_test` | `rwkv_mtp_test` | `rwkv_mtp_batch_test` |
| --- | --- | --- | --- |
| CUDA · G1n W8A16 | `4.53e-4` PASS | `55 accepted, 2.36e-3` PASS | `172 accepted, 1.79e-3` PASS |
| CUDA · G1n FP16 | `4.53e-4` PASS | `61 accepted, 1.96e-3` PASS | `160 accepted, 2.21e-3` PASS |
| ROCm/HIP · G1l FP16 | `4.53e-4` PASS | `31 accepted, 3.58e-3` PASS | `119 accepted, 4.58e-3` PASS |

## RTX 4060 Ti 16 GB（甜品卡参考）

同一模型、同一套脚本在消费级显卡上的参考成绩。

- **测试硬件**：NVIDIA GeForce RTX 4060 Ti 16 GB（128-bit，288 GB/s），默认
  165 W 功耗墙，驱动 615.78.08。跑分时 SM 约 2.8 GHz，显存 8751 MHz。
- **⚠️ 算力已解锁**：这张卡加载了
  [gpu-unlock-ada](https://github.com/JustAResearcher/gpu-unlock-ada) 内核模块
  （`gpu_unlock`）。未解锁的 4060 Ti 可能更慢，和原版卡对比时请注明。
- **软件**：Release `v1.8.12`（`linux-x64-cuda13.2`），服务以
  `--decode-batch-size 256` 启动，其余参数默认。
- **模型**：RWKV-7 7.2B（`rwkv7-g1l-7.2b-20261031`）

### BF16（与 PRO 6000 相同配置）

BF16 权重占 14.2 GB，留给 prefill 缓冲的只有约 1.5 GB，单个 batch 请求上限
**bsz 16**。

| Batch | 端到端延迟 (s) | 吞吐 (tok/s) | Decode (tok/s) | 相当于 PRO 6000 |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 2.440 | 26.2 | 26.3 | 18.9% |
| 8 | 2.806 | 182.5 | 183.7 | 19.1% |
| 16 | 3.637 | 281.5 | 284.3 | 18.8% |

未测 TTFT：v1.8.12 上 bsz 17–22 的请求会永久挂起（见同一变更中的 prefill
准入修复），脚本在流式测试之前就中断了。

### W8A16（16 GB 卡推荐配置）

本节保留 RTX 4060 Ti 的历史服务测试；当前三个格式的统一对比维护在[量化验证报告](../quant/VALIDATION.zh-CN.md)。

`rwkv_quantize --format w8a16` 把权重压到 7.7 GB（常驻 7.8 GB），单个 batch
请求上限提高到 **bsz 138**；这张卡的 decode 受显存带宽限制，单路速度也接近翻倍。

| Batch | 端到端延迟 (s) | TTFT (ms) | 吞吐 (tok/s) | Decode (tok/s) | 相当于 PRO 6000 BF16 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1.330 | 4.3 | 48.1 | 48.3 | 34.7% |
| 8 | 1.597 | 17.6 | 320.6 | 324.6 | 33.6% |
| 16 | 1.858 | 32.8 | 551.2 | 561.9 | 36.9% |
| 32 | 2.267 | 62.6 | 903.5 | 929.6 | 32.3% |
| 64 | 2.734 | 121.3 | 1,498.1 | 1,564.9 | 29.6% |
| 128 | 4.038 | 240.3 | 2,028.6 | 2,147.7 | 25.6% |

bsz 256 超过单请求上限，会被拒绝。

并发单条请求（`benchmark_8060_concurrent.py`）：

| 并发数 | `/v1/batch/completions` (tok/s) | P50 / P90 延迟 (s) | `/v1/chat/completions` (tok/s) | P90 延迟 (s) |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 47.7 | 1.34 / 1.34 | 47.1 | 1.36 |
| 8 | 306.5 | 1.67 / 1.67 | 295.6 | 1.73 |
| 16 | 529.5 | 1.93 / 1.93 | 504.8 | 2.03 |
| 32 | 871.7 | 2.33 / 2.35 | 808.1 | 2.53 |
| 64 | 1,459.4 | 2.77 / 2.79 | 1,283.2 | 3.19 |
| 128 | 1,414.5 | 3.94 / 4.07 | 1,213.5 | 6.71 |
| 256 | 1,605.2 | 7.66 / 10.17 | 1,396.4 | 11.66 |

256 并发全部成功，但并发超过 64 后吞吐不再增长：prefill 准入同时只能给约
95 行预留显存，其余请求排队。这张卡的瓶颈是显存，不是算力。

原始数据：[`test/benchmark/result/rtx4060ti`](../test/benchmark/result/rtx4060ti)。

## RTX 5070 Ti Laptop 12 GB（移动端 Blackwell 参考）

同一模型、同一套脚本在移动端 12 GB 显卡（`v1.8.17` / 合入 CUDA 推理优化后）上的参考成绩。

- **测试硬件**：NVIDIA GeForce RTX 5070 Ti Laptop GPU 12 GB（192-bit GDDR7，672 GB/s），
  140 W 功耗墙，Windows 11，驱动 581.80。跑分时 SM 约 2.86 GHz，显存 9001 MHz（功耗约 124–138 W）。
- **软件**：`v1.8.17`（`windows-x64-cuda13.0`，`sm_120`），开启 `RWKV_CUDA_GRAPH=1`，
  服务以 `--decode-batch-size 256` 启动，其余参数默认（默认前缀缓存 `vram:0G,ram:2G`）。
- **模型**：RWKV-7 7.2B（`rwkv7-g1l-7.2b-20261031`）

### W8A16（12 GB 卡推荐配置）

BF16 权重占 13.4 GB，超过 12 GB 显存无法全量加载。`rwkv_quantize --format w8a16` 把权重压到
7.16 GB（服务加载后整机显存占用约 9.5 GB），单个 batch 请求上限为 **bsz 63**。

| Batch | 端到端延迟 (s) | TTFT (ms) | 吞吐 (tok/s) | Decode (tok/s) | 相当于 PRO 6000 BF16 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.655 | 5.1 | 97.7 | 98.5 | 70.4% |
| 8 | 0.997 | 21.9 | 513.8 | 532.1 | 53.9% |
| 16 | 1.188 | 35.4 | 862.0 | 888.2 | 57.7% |
| 32 | 1.550 | 70.4 | 1,321.5 | 1,380.4 | 47.3% |
| 48 | 1.856 | 116.1 | 1,655.5 | 1,741.6 | — |

bsz 64 超过单请求上限（`Max bsz=63`），会被准入保护拒绝。

并发单条请求（`benchmark_8060_concurrent.py`）：

| 并发数 | `/v1/batch/completions` (tok/s) | P50 / P90 延迟 (s) | `/v1/chat/completions` (tok/s) | P90 延迟 (s) |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 90.1 | 0.71 / 0.71 | 96.4 | 0.66 |
| 8 | 552.8 | 0.92 / 0.92 | 479.4 | 1.07 |
| 16 | 905.3 | 1.13 / 1.13 | 751.8 | 1.36 |
| 32 | 1,303.0 | 1.54 / 1.57 | 1,034.4 | 1.98 |
| 64 | 1,245.6 | 1.95 / 3.27 | 1,089.2 | 3.75 |
| 128 | 1,233.4 | 3.85 / 5.63 | 1,081.7 | 7.53 |
| 256 | 1,353.7 | 7.08 / 10.64 | 846.3 | 18.31 |

256 并发全部成功，但并发超过 32 后吞吐进入平台期：12 GB 显存下 prefill 准入同时只能给约
48–63 行预留显存，其余请求排队。与 4060 Ti 类似，高并发段瓶颈仍是显存容量；单路速度达已解锁
4060 Ti 的 **2.03×**，bsz 32 吞吐达 **1.46×**。

原始数据：[`test/benchmark/result/rtx5070ti_laptop`](../test/benchmark/result/rtx5070ti_laptop)。

## 连续批处理服务吞吐

2026-10-16，RTX PRO 6000 Blackwell，`rwkv7-g1k-7.2b-20260930-ctx25600.pth`，FP16 state，`--cmix-sparse off --chunk-size 128`，新版本使用默认 64 槽位。基线为提交 `d09ea70`；每行 256 token，三轮端到端吞吐中位数：

| 请求方式 | 改动前 tok/s | 连续批处理 tok/s | 倍率 |
| --- | ---: | ---: | ---: |
| 1 个单行请求 | 106.3 | 106.2 | 1.00× |
| 8 个单行请求并发 | 120.2 | 783.5 | 6.52× |
| 32 个单行请求并发 | 122.5 | 2883.4 | 23.53× |
| 1 个 64 行请求 | 5435.3 | 5370.6 | 0.99× |

# 性能评测 (Benchmark)

[English](benchmark.md)

所有数据都来自 [`test/benchmark/src`](../test/benchmark/src) 下的脚本：同一个
prompt（`"User: Please describe the history and development of artificial
intelligence in brief.\nAssistant:"`），`max_tokens=64`，每个批大小取最好的一轮。
原始结果见 [`test/benchmark/result`](../test/benchmark/result)。

| 列 | 含义 |
| --- | --- |
| 端到端延迟 | 一次非流式 `/v1/batch/completions` 请求的总耗时 |
| TTFT | 同一请求以流式发送时，收到第一个 SSE 分块的时间 |
| 吞吐 | 生成 token 数 / 端到端耗时 |
| Decode | `/v1/server/status` 报告的纯 decode 速度 |

## RTX PRO 6000 Blackwell 对比 irwkv

**RWKV_Lightning_CUDA** 与
[irwkv](https://github.com/rwkv-org/irwkv/commit/1f0bd68709f11219669550903a6bcb63dd6be256)
在不同并发/批大小下的推理性能对比：

- **测试硬件**：NVIDIA RTX PRO 6000 Blackwell（96 GB VRAM）
- **模型规格**：RWKV-7 7.2B，BF16 权重
- **脚本**：`benchmark_8060.py`（CUDA）、`benchmark_8059.py`（irwkv）

![Throughput comparison](../assets/throughput.png)
![E2E latency comparison](../assets/latency.png)
![Time to first token comparison](../assets/ttft.png)

| Batch / Concurrency | E2E latency (s) ↓ CUDA / irwkv | TTFT (ms) ↓ CUDA / irwkv | Throughput (tok/s) ↑ CUDA / irwkv | Throughput gain ↑ |
| ---: | ---: | ---: | ---: | ---: |
| 1 | **0.461** / 0.672 | **3.8** / 16.2 | **138.7** / 95.2 | **+45.7%** |
| 8 | **0.537** / 0.698 | **10.6** / 35.7 | **953.5** / 733.5 | **+30.0%** |
| 16 | **0.685** / 0.737 | **17.7** / 44.4 | **1,494.1** / 1,389.6 | **+7.5%** |
| 32 | **0.732** / 0.756 | **35.7** / 62.1 | **2,796.2** / 2,707.4 | **+3.3%** |
| 64 | **0.810** / 0.869 | **60.1** / 99.6 | **5,055.6** / 4,714.6 | **+7.2%** |
| 128 | **1.033** / 1.111 | **119.9** / 173.1 | **7,930.6** / 7,375.4 | **+7.5%** |
| 256 | **1.504** / 1.936 | **258.7** / 294.8 | **10,890.3** / 8,461.7 | **+28.7%** |

*注：在 bsz=256 时，RWKV_Lightning_CUDA 的纯 Decode 速度高达 **12,896 tokens/s**，
常驻显存仅约 14.2 GB（对比 irwkv 需预分配约 66.2 GB 显存）。*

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

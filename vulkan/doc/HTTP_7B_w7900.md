# Radeon Pro W7900 上的 RWKV7 HTTP 实测

2026-12-29 · [7.2B 逐轮结果](HTTP_7B_w7900.csv) · [2.9B W8A16 逐轮结果](HTTP_W8_w7900.csv) · [测试条件](#测试条件) · [复现](#复现)

7.2B 使用同一张 W7900 分别运行 Vulkan 和 ROCm/HIP 服务，默认 `no-fc` 和关闭稀疏的 `off` 各自成组。图中 V/H 为同组 Vulkan 吞吐除以 HIP 吞吐。这里没有 CUDA 数据，也没有开启 Vulkan 额外权重缓存。2.9B W8A16 只比较 Vulkan 自身的两种设置。

- **默认单路与大批量的差距不同。** 7.2B 单请求贪心 B1 的 Vulkan 为 64.1 tok/s，HIP 为 52.3 tok/s。到 B128，两端分别为 1,834.6 和 1,836.6 tok/s。
- **同一后端的稀疏开关对照。** Vulkan B1 从 `off` 的 49.1 升至 `no-fc` 的 64.1 tok/s。B16 起已超出该模型 12 行的稀疏上限，固定批量结果接近。
- **独立并发单独计时。** 默认 32 路独立流式请求的 Vulkan 吞吐为 851.2 tok/s，HIP 为 729.6 tok/s。Vulkan 三轮范围为 849.6–851.6 tok/s。请求同时到达、长度相同，未覆盖持续随机到达的生产负载。
- **2.9B W8A16 的逐层稀疏已生效。** Vulkan B1 从 194.6 升至 211.9 tok/s，B12 从 1,028.7 升至 1,152.1 tok/s。六个批量的提升为 2.6%–12.0%。两种模式的生成文本存在差异，详见[输出检查](#输出检查)。

共 264 轮计时、720 个请求、10,302 行、1,318,656 个输出 token，不含预热。所有请求通过客户端完整性检查。服务端 Trantor 日志中出现 `no writing but write callback called`，HIP 记录 5 次，Vulkan 记录 2 次。该错误原因尚未确认。

## 7.2B FP16

![同卡 HIP 与 Vulkan 在两种 CMix 配置下的 19 组 HTTP 吞吐](HTTP_7B_w7900.svg)

### 流式首段延迟

单位为 ms，越低越好。

| 场景 | HIP 默认 | Vulkan 默认 | HIP off | Vulkan off |
| --- | ---: | ---: | ---: | ---: |
| 流式 · 32 token 输入 | 42.48 | 32.42 | 38.77 | 32.95 |
| 流式 · 128 token 输入 | 55.62 | 56.07 | 56.26 | 57.72 |
| 流式 · 1024 token 输入 | 434.68 | 425.63 | 436.22 | 428.25 |
| 流式 · 4096 token 输入 | 1,734.07 | 1,673.56 | 1,738.92 | 1,691.61 |
| 流式并发 · 8 请求 | 145.14 | 138.21 | 153.08 | 141.37 |
| 流式并发 · 32 请求 | 379.13 | 318.08 | 382.38 | 328.05 |

### 独立请求与采样

并发吞吐为三轮中位数，括号内为三轮范围，单位为输出 tok/s。采样一列为同一行数下 Albatross 相对贪心的吞吐变化。

| 后端和模式 | 并发 8 | 并发 32 | 采样 B1 | 采样 B32 | 采样 B128 |
| --- | ---: | ---: | ---: | ---: | ---: |
| HIP no-fc | 234.9（234.2–235.1） | 729.6（728.9–730.3） | -1.2% | -1.3% | -0.9% |
| Vulkan no-fc | 290.4（287.5–290.6） | 851.2（849.6–851.6） | -3.7% | -3.1% | -2.0% |
| HIP off | 214.1（214.0–216.4） | 730.9（730.2–731.4） | -0.8% | -0.8% | -0.8% |
| Vulkan off | 261.7（259.8–261.8） | 846.0（845.8–847.0） | -2.9% | -4.2% | -1.9% |

## 2.9B W8A16

同一 Vulkan 服务分别以两种设置重启，测单请求贪心批量。表中列出输出 tok/s 中位数和范围。最后一列按共享表计算，仅统计固定行数的解码，预填充另计。

| 行数 | no-fc | off | no-fc 相对 off | no-fc 跳零层数 |
| --- | ---: | ---: | ---: | ---: |
| 1 | 211.9（208.9–215.7） | 194.6（192.2–196.1） | +8.9% | 32/32 |
| 4 | 705.1（702.0–706.3） | 644.4（644.0–645.1） | +9.4% | 32/32 |
| 12 | 1,152.1（1,149.6–1,152.2） | 1,028.7（1,027.7–1,029.1） | +12.0% | 32/32 |
| 16 | 1,854.0（1,850.2–1,857.1） | 1,806.8（1,803.0–1,807.6） | +2.6% | 26/32 |
| 32 | 2,726.1（2,720.7–2,726.2） | 2,580.6（2,579.1–2,580.8） | +5.6% | 14/32 |
| 64 | 3,917.6（3,917.6–3,922.9） | 3,598.3（3,594.1–3,600.0） | +8.9% | 6/32 |

## 输出检查

按场景、轮次和行号对齐贪心结果，比较完整输出的文本 SHA-256。表中为相同文本行数与总行数。采样因随机性单独统计吞吐。

| 对照 | 单路流式 | 单请求批量 | 独立并发 |
| --- | ---: | ---: | ---: |
| 7.2B Vulkan 的 no-fc 与 off | 9/12 | 1,764/1,767 | 106/120 |
| 7.2B 默认 Vulkan 与默认 HIP | 6/12 | 1,103/1,767 | 79/120 |
| 2.9B W8A16 Vulkan 的 no-fc 与 off | 未测 | 336/387 | 未测 |

7.2B Vulkan 固定批量只有 B4 出现跨模式差异。2.9B W8A16 每种模式在相同批量的三轮中各自一致，但 B1 的两种模式生成了不同文本。50 个 Vulkan 场景均核对了第一行预热文本，开头都与太阳能电站问题相关。抽查只用于发现明显异常，不能代替模型质量评测。

## 测试条件

- 2026-12-29，Arch Linux，内核 `6.19.6-zen1-1-zen`，单张 AMD Radeon Pro W7900 48 GB。HIP 目标为 `gfx1100`，Vulkan 使用 Mesa RADV NAVI31 26.3.1，设备报告 `coop_f16=1`、`coop_mat2=0`、`sg=64`。这台机器无法测 CUDA 或 NVIDIA CM2 路径。
- 从 `4e0c1fb` 加本次修改构建 Release。7.2B 使用 `rwkv7-g1l-7.2b-20261031-ctx34304.pth`，2.9B 由 `rwkv7-g1k-2.9b-20260930-ctx25600.pth` 量化为 W8A16。词表为 `assets/rwkv_vocab_v20230424.txt`，WKV 状态为 FP16。和旧版 RTX PRO 6000 报告的模型或硬件不同。
- 每组独立启动服务，同一时刻只跑一个服务。整文件加载，解码上限 128，预填充块长 128，关闭前缀缓存和 MTP。保留默认图重放。未启用额外 GEMV、GEMM 或 FFN 转置缓存、预测轮询、命令缓冲同时使用提示或 GPU 性能分析。7.2B Vulkan 日志中的模型分配为 14,146 MiB，含 GPU embedding，不含所有运行时工作区和请求状态。
- [客户端](../test/bench_http.py)通过本机 `/v1/completions` 发送请求。每个场景预热一次，再计时三次，每行固定生成 128 个 token。流式单请求分别输入 32、128、1,024、4,096 个 token，其他场景每行输入 32 个 token。批量为单请求多行，并发为屏障同步发出的独立单行流式请求。流式每个 token 发送一次。
- 吞吐为总输出 token 数除以最早请求开始到最晚请求结束的墙钟时间，包含预填充、解码、采样和 HTTP 开销。首段延迟从请求开始计到收到非空文本，先按轮取请求中位数，再取三轮中位数。表中吞吐均为三轮中位数，区间是最小值到最大值。三轮不足以估计长期尾延迟。
- 贪心使用 `top_k=1`、温度和惩罚项为零。Albatross 采样使用 `top_k=500`、`top_p=0.5`、温度 1、存在惩罚 1、频率惩罚 0.1、衰减 0.99，未固定随机种子。
- 客户端逐行核对结束原因为 `length`，逐请求核对输入和输出 token 数以及流式结束标记。CSV 中的 `ordered_text_hashes_sha256` 是按请求和行顺序拼接各输出文本的 SHA-256 十六进制串后再次计算的 SHA-256。文本摘要用来检查重复性，不能证明 logits 或模型质量相同。

## 路由与回归

[共享策略](../../include/rwkv/runtime/cmix_policy.hpp)按每次实际投影的行数判断，包括变长预填充的补齐行。7.2B FP16 的 `no-fc` 在 1–12 行启用跳零，13 行起使用稠密投影。2.9B W8A16 的 32 层中，6 层上限为 12 行、12 层为 16 行、8 层为 32 行、6 层为 64 行。Vulkan 采用共享的逐层表，CUDA 仍可读取本机调优缓存。W8A16 在 `no-fc` 下把 FFN value 单份存为 KN，超过阈值的层也读取该布局。`off` 保留原始 NK 布局。两种设置的差异还包括权重布局和归约次序。

单独打开 `RWKV_VULKAN_PROFILE=1` 检查模型前向，性能分析数据不计入 HTTP 结果。FP16 测 B1、4、8、12、13、32，W8A16 测 B1、4、12、13、16、17、32、33、64、65。每个批量包含 3 次预热和 10 次计时解码。两组 `off` 均未见稀疏内核。`no-fc` 下 FP16 的稀疏下投影共 1,664 次，W8A16 共 2,458 次，均与阈值推算一致。W8A16 的计数包括解码 2,444 次，以及 B1 的 32 token 预填充命中 14 层。

### W7900 输出检查

原版和第一次稀疏修复版本在小批量贪心生成中都出现了无意义重复，客户端的 token 数检查仍然通过。定位到 [低秩输入投影](../modeling_rwkv7/kernels/linear/shaders/linear_wagv_rank_in_f16.comp)后发现，原先每个工作组只有 32 个线程，却按设备的 64 路子组宽度跨步，导致部分输入没有参与点积。现在工作组至少容纳一个完整子组。表内所有 Vulkan 结果均在修复后重测，已排除有问题的运行。HIP 服务没有调用该着色器。

- 两个真实模型均通过 `rwkv_varlen_parity_test`，各 17 组比较的最高分 token 均相同。7.2B FP16 的最大绝对误差为 0.11803，最低余弦相似度为 0.9999998。2.9B W8A16 分别为 0.140625 和 0.9999994。两者均满足原有的 0.25 和 0.9999 标准。
- `rwkv_vulkan_fp16_projection_test --rank-in-only` 在 12 个形状上精确匹配 CPU。`rwkv_vulkan_cmix_decode_test` 通过开关与阈值测试、4 组 W8 跳零和缓冲区检查、230 组逐位比较。TimeMix 的 92 组、WKV 的 136 组逐位比较，以及采样、推理引擎、连续合批和预填充准入测试均通过。
- 7.2B `off` 在复用与新建工作区之间的 21 组 logits 和状态逐位一致，跨同步方式的 36 组解码输出和 3 组最终状态一致。额外设置 `RWKV_VULKAN_DISABLE_COOP=1` 后，完整 FP16 投影测试通过。Vulkan HTTP 均使用默认协作矩阵设置。
- **两个严格投影测试仍有差异。** 原版和本版在 RADV 默认协作矩阵路径都可复现。FP16 KN 在 M64、K640、N128 得到 `2.38419e-7`，参考值为零。W8 在 M8、K160、N64、两段 Split-K 下得到 `6`，参考值为 `6.00391`。未放宽测试条件。吞吐不能证明跨路径逐位等价。
- Windows 和 12 GB 显卡的换页表现、Intel 与 NVIDIA 路径均未实测。B128、C4096、词表 65536 时，连续前向的 FP16 临时缓冲按分配公式减少 27 MiB，其中 11 MiB 来自复用中间张量，16 MiB 来自省去 FP32 输出头不使用的半精度 logits。实际峰值还取决于工作区容量和并发状态。

## 复现

在仓库根目录构建。将模型路径和构建目录替换为本机路径。

```sh
cmake -S . -B build-hip -G Ninja -DCMAKE_BUILD_TYPE=Release -DRWKV_GPU_BACKEND=HIP \
  -DCMAKE_HIP_ARCHITECTURES=gfx1100 -DRWKV7_STATE_TUNING=OFF -DRWKV7_FAST_BUILD_TESTS=OFF
cmake -S . -B build-vulkan -G Ninja -DCMAKE_BUILD_TYPE=Release -DRWKV_GPU_BACKEND=VULKAN \
  -DRWKV7_STATE_TUNING=OFF -DRWKV7_FAST_BUILD_TESTS=ON
cmake --build build-hip --target rwkv_lighting_cuda
cmake --build build-vulkan --target rwkv_lighting_cuda rwkv_quantize rwkv_vulkan_cmix_decode_test
build-vulkan/rwkv_quantize --format w8a16 --threads 3 "$PTH_2_9B" /tmp/g1k-2.9b.w8a16.rwkvq
```

分别设置 `BACKEND=hip` 或 `BACKEND=vulkan`、`MODE=no-fc` 或 `MODE=off`。每次切换设置前退出上一组服务。2.9B 仅测 Vulkan，将 `MODEL` 指向量化文件。

```sh
unset RWKV_VULKAN_GEMV_CACHE RWKV_VULKAN_GEMM_CACHE RWKV_VULKAN_FFN_TRANSPOSE
unset RWKV_VULKAN_SPARSE_MAX_ROWS RWKV_VULKAN_SPARSE_PARTIALS RWKV_CMIX_SPARSE_2560
unset RWKV_VULKAN_PROFILE RWKV_VULKAN_DECODE_POLL RWKV_VULKAN_SIMULTANEOUS_USE
"build-$BACKEND/rwkv_lighting_cuda" --model-path "$MODEL" \
  --vocab-path assets/rwkv_vocab_v20230424.txt --host 127.0.0.1 --port 18473 \
  --state-db-path "/tmp/$BACKEND-$MODE-$(basename "$MODEL").db" \
  --decode-batch-size 128 --chunk-size 128 --prefix-cache-capacity vram:0G,ram:0G \
  --cmix-sparse "$MODE"
```

服务就绪后在另一终端按模型选择一条命令。客户端按轮输出 JSON。`--preview` 在标准错误中显示每个场景第一行预热文本的开头，便于核对内容。此次 Vulkan 重测已使用该选项。

```sh
# 7.2B FP16
python3 vulkan/test/bench_http.py --port 18473 --tokens 128 --repeats 3 --preview
# 2.9B W8A16
python3 vulkan/test/bench_http.py --port 18473 --tokens 128 --repeats 3 --preview --batches-only 1 4 12 16 32 64
```

<details>
<summary>文件 SHA-256</summary>

```text
ce81c2d568bc9fc8c9f7b8ddb47da070d88bf179827b311f221e1e6c5148af91  rwkv7-g1l-7.2b-20261031-ctx34304.pth
d8f8ecd4af8d706f867ac8a74284f35c0e3b9f863e7b09bb4d4031480c8b28b2  rwkv7-g1k-2.9b-20260930-ctx25600.pth
4483d6f3aab72533ee81a38228bf2ec9a0f0569f4d22765ddeb119cf61b5802c  g1k-2.9b.w8a16.rwkvq
e6dee3d4e31b4d5c40ac99508ac6c701ceef4bed681bf2167ce9a908552bca89  assets/rwkv_vocab_v20230424.txt
cbe274e2aba7d3def5d51484541d8302188a2c83b0ec5a450f727ce82f6843dd  hip/rwkv_lighting_cuda
694e5fca4c5c10116d24716bc7087da316c1b2328601d87a439f786c49ba4d43  vk/rwkv_lighting_cuda
```

</details>

# RTX PRO 6000 上的 RWKV7 g1n 7.2B FP16 复测

2026-12-29 · [主测逐轮数据](HTTP_7B_pro6000.csv) · [并发与大批量复测](HTTP_7B_pro6000_repeat.csv) · [模型前向](HTTP_7B_pro6000_forward.csv) · [测试条件](#测试条件) · [复现](#复现)

同一张 NVIDIA RTX PRO 6000 Blackwell 上，CUDA 在两种 CMix 设置下的 19 个 HTTP 主测场景中均取得更高的中位吞吐。图中 V/C 为 Vulkan 吞吐除以同组 CUDA 吞吐。两端都使用默认权重存储，没有开启 Vulkan 的额外权重缓存。

- **单请求贪心 B1** 在默认 `no-fc` 下，CUDA 为 144.1 tok/s，Vulkan 为 141.1 tok/s，V/C 为 98.0%。两端均设为 `off` 时，分别为 108.8 和 106.2 tok/s，V/C 为 97.6%。[旧版报告](HTTP_7B.md)同一场景中的 129.2% 来自 Vulkan 仍可跳零的实现，本次没有复现。
- **首段延迟** 随输入长度增长。默认单路流式输入 32 个 token 时，CUDA 和 Vulkan 分别为 11.16 和 14.85 ms。输入 4,096 个 token 时分别为 394.92 和 521.00 ms。
- **并发和采样** 采用独立计时。默认 32 路流式主测的 V/C 为 93.0%，单请求 B128 贪心为 87.6%。在 B1，Albatross 相对贪心使 CUDA 吞吐下降 2.1%，Vulkan 下降 9.4%。

主测和复测共 304 轮计时、2,000 个 HTTP 请求、1,901,056 个输出 token，未计入预热和下文的提交选项诊断。**大批量吞吐有明显波动**，尤其是 Vulkan 关闭稀疏后。主测图需结合复测范围解读。

## HTTP 端到端吞吐

![同一块 RTX PRO 6000 的 19 个 HTTP 场景，分别比较默认与关闭稀疏](HTTP_7B_pro6000.svg)

### 流式首段延迟

单位为 ms。每轮先取所有请求的中位数，再取三轮中位数。

| 输入或并发数 | CUDA no-fc | Vulkan no-fc | CUDA off | Vulkan off |
| --- | ---: | ---: | ---: | ---: |
| 流式 · 32 token 输入 | 11.16 | 14.85 | 11.34 | 15.01 |
| 流式 · 128 token 输入 | 13.51 | 17.64 | 13.62 | 18.36 |
| 流式 · 1024 token 输入 | 99.48 | 130.59 | 99.82 | 136.61 |
| 流式 · 4096 token 输入 | 394.92 | 521.00 | 396.00 | 548.07 |
| 流式并发 · 8 请求 | 33.59 | 47.17 | 36.38 | 48.75 |
| 流式并发 · 32 请求 | 71.33 | 115.80 | 76.36 | 116.71 |

### 采样吞吐变化

同一后端、同一模式、同一批量下，Albatross 相对贪心的输出吞吐变化。

| 配置 | B1 | B32 | B128 |
| --- | ---: | ---: | ---: |
| CUDA no-fc | -2.1% | -2.0% | -1.6% |
| Vulkan no-fc | -9.4% | -7.8% | -4.4% |
| CUDA off | -1.8% | -2.1% | -1.5% |
| Vulkan off | -6.3% | -7.0% | -4.5% |

### 独立并发与大批量复测

下表单位为输出 tok/s，括号内为最小值和最大值。主测每项三轮。两端、两种模式均重启服务复测，32 路独立流式请求测十轮，单请求 B97、B112、B128 分别测三轮。[复测逐轮数据](HTTP_7B_pro6000_repeat.csv)独立列出，未替换主测数据。

| 配置 | 32 路独立请求 | 单请求 B97 | 单请求 B112 | 单请求 B128 |
| --- | ---: | ---: | ---: | ---: |
| CUDA no-fc 主测 | 2,947.0（2,945.9–2,950.7） | 6,926.8（6,924.1–6,927.4） | 7,778.1（7,777.8–7,782.3） | 8,557.4（8,554.9–8,561.4） |
| CUDA no-fc 复测 | 2,943.2（2,704.6–2,948.5） | 6,902.4（6,900.4–6,903.8） | 7,758.5（7,756.3–7,758.7） | 8,544.1（8,541.1–8,546.0） |
| Vulkan no-fc 主测 | 2,740.3（2,490.3–2,750.8） | 6,203.7（6,191.5–6,206.4） | 6,894.2（6,882.8–6,895.6） | 7,496.1（7,496.0–7,512.0） |
| Vulkan no-fc 复测 | 2,725.4（2,160.8–2,734.7） | 6,291.5（5,897.5–6,297.2） | 5,945.8（5,940.2–5,986.9） | 6,529.6（6,515.2–6,534.6） |
| CUDA off 主测 | 2,938.3（2,734.7–2,938.8） | 6,891.0（6,890.2–6,893.6） | 7,742.6（7,740.3–7,745.7） | 8,524.1（8,524.0–8,526.2） |
| CUDA off 复测 | 2,939.1（2,696.9–2,946.3） | 6,889.3（6,887.3–6,891.8） | 7,745.1（7,735.4–7,745.5） | 8,527.3（8,525.8–8,528.1） |
| Vulkan off 主测 | 2,731.9（2,466.0–2,736.6） | 3,581.0（3,170.6–4,467.0） | 6,601.1（2,646.7–6,905.1） | 7,489.4（7,483.7–7,489.6） |
| Vulkan off 复测 | 2,784.9（2,334.6–2,789.9） | 3,174.1（3,168.1–3,459.7） | 3,553.4（2,510.1–3,872.0） | 2,925.5（2,925.0–4,270.2） |

同一配置重启服务并更换请求顺序后，Vulkan `off` 的 B128 中位数从 7,489.4 降到 2,925.5 tok/s，CUDA 则为 8,524.1 和 8,527.3。B97 也在两次 Vulkan `off` 测试中出现低吞吐。B97 以上已超过本模型的稀疏阈值，不能将差异直接解释为跳零的收益。默认模式下，Vulkan 的 32 路独立请求复测最低为 2,160.8 tok/s，比同组中位数低 20.7%。

### NVIDIA 命令缓冲提交选项

另做三组 Vulkan `off` 诊断，每组重启服务并按复测顺序请求。只调整 `RWKV_VULKAN_SIMULTANEOUS_USE`，依次设为 1、0、1。值为 1 时在这张卡上启用 `VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT`。下表为输出 tok/s 中位数和范围，[逐轮数据](HTTP_7B_pro6000_hint.csv)独立保存。

| 顺序 | 开关 | 32 路独立请求 | B97 | B112 | B128 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 1 | 2,775.5（2,239.5–2,782.4） | 6,226.3（6,219.0–6,234.7） | 6,900.4（6,899.6–6,911.6） | 7,480.8（7,477.8–7,497.5） |
| 2 | 0 | 2,785.5（2,625.6–2,795.5） | 3,822.2（3,195.2–3,867.5） | 3,915.7（3,617.4–3,922.2） | 4,314.5（3,997.6–4,728.5） |
| 3 | 1 | 2,757.9（2,481.2–2,776.2） | 6,244.7（6,242.2–6,247.5） | 6,884.2（6,849.4–6,885.8） | 7,440.9（7,425.2–7,448.5） |

三组附加诊断日志共记录了 12 条 Trantor 写回调异常。

在这台机器上，启用提示的两组 B97、B112、B128 吞吐都高于中间关闭提示的一组。32 路独立请求没有同样的提升。样本来自单一设备和驱动，关闭提示的主测也曾达到 7,489.4 tok/s，尚无法确认降速的根因。默认设置保持关闭。复现这三组时，在下方服务命令前用 `export RWKV_VULKAN_SIMULTANEOUS_USE=1` 设置开关，第二组将值改为 0，第三组改回 1，再按复测步骤执行。

## 模型前向

[逐批量延迟和吞吐](HTTP_7B_pro6000_forward.csv)来自 `rwkv_model_bench`。每行先预填充 32 个 token，再预热 3 步、测量 10 步，按中位解码延迟计算总 tok/s。包含同步等待，不含采样、网络和动态合批。

| B | CUDA no-fc | Vulkan no-fc | CUDA off | Vulkan off |
| --- | ---: | ---: | ---: | ---: |
| 1 | 148.4 | 146.8 | 111.2 | 110.2 |
| 4 | 548.2 | 531.0 | 427.4 | 425.3 |
| 7 | 918.7 | 868.5 | 748.7 | 670.6 |
| 8 | 1,044.8 | 953.8 | 855.4 | 834.1 |
| 12 | 1,485.7 | 1,358.4 | 1,266.5 | 1,228.2 |
| 13 | 1,357.2 | 1,301.1 | 1,358.2 | 1,316.8 |
| 16 | 1,674.8 | 1,605.9 | 1,675.3 | 1,617.2 |
| 32 | 3,138.3 | 3,049.5 | 3,141.3 | 3,060.8 |
| 64 | 5,532.0 | 5,468.3 | 5,540.6 | 5,468.1 |
| 128 | 9,520.4 | 9,016.4 | 9,625.2 | 9,005.7 |
| 256 | 13,611.1 | 11,406.1 | 13,819.4 | 11,370.9 |

## 输出检查

下表按轮次和请求行号对齐，统计 128 个输出 token 对应的完整文本 SHA-256 相同行数。未固定随机种子的采样结果不参与。

| 主测对照 | 单路流式 | 单请求贪心批量 | 独立并发 |
| --- | ---: | ---: | ---: |
| 默认 CUDA 与 Vulkan | 10/12 | 1446/1767 | 91/120 |
| off CUDA 与 Vulkan | 12/12 | 1449/1767 | 92/120 |
| CUDA 默认与 off | 10/12 | 1756/1767 | 104/120 |
| Vulkan 默认与 off | 12/12 | 1767/1767 | 97/120 |

客户端通过了主测和复测的全部协议及长度检查。92 次预热预览都包含与太阳能电站问题相关的文字。长文本哈希的差异说明两个后端可能生成不同的续写。表中没有测量语义正确率。

服务日志记录了 21 条 Trantor `FATAL no writing but write callback called`，其中 Vulkan 主测 5 条、复测 15 条，CUDA 复测 1 条。服务仍完成了所有计时请求。链接阶段还出现了 `libcrypto.so.3` 与 `libcrypto.so.4` 可能冲突的警告。两者与吞吐波动之间的关系尚未确定。

### 数值与调度检查

- Vulkan 的 FP16 投影、W8A16 投影、ChannelMix、TimeMix 和 WKV 独立测试，以及采样和连续合批 CTest 均通过。W8A16 只跑了投影测试，本报告中的模型吞吐均来自 FP16。
- 两端在 `no-fc` 下分别运行 `rwkv_varlen_parity_test`，各 17 项模型输出对比均在测试容差内。CUDA 的最大绝对误差为 0.1953125，最低余弦相似度为 0.99999955，16 项 argmax 一致，`model_indexed_after_churn_seq3` 为 76 对 75。Vulkan 的最大绝对误差为 0.11417675，最低余弦相似度为 0.99999961，17 项 argmax 一致。这是各自后端内的对照。
- 对于本次 4096 通道的 FP16 模型，[两端共用的策略](../../include/rwkv/runtime/cmix_policy.hpp)在 `no-fc` 时只允许当前投影的行数 B ≤ 12 走稀疏路径。B ≥ 13 或 `off` 时均走稠密路径。动态合批时 B 包含填充行，可能与客户端并发数不同。
- 另开 Vulkan GPU 计时，采集 B1、7、8、12、13、16、32 的汇总。默认模式下 `gemv_f16_kn_compact` 和 `gemm_f16_coop_nn_offsets` 各出现 832 次，分别符合 B1、7 和 B8、12 各 2 个批量 × 13 步 × 32 层的预期。`off` 的统计列表中两者均未出现，总调度数从 34,115 降到 33,283，少了 832 次。性能表使用关闭分析的独立运行。

## 测试条件

- 同一张 NVIDIA RTX PRO 6000 Blackwell Workstation Edition 96 GB，PCI `0000:01:00.0`，驱动 620.73.04。Arch Linux，内核 7.3.6-zen1-1-zen，CUDA 13.5.37，架构 sm_120，GCC 15.3，glslc 2026.4。Vulkan 日志确认 `coop_mat2=1`、`sg=32`。沿用主机的功率和时钟设置。
- 两端均使用 Release，源码为合并 PR #106 后的 `630517c` 加本次工作区修改。合并提交与本地基线 `4e0c1fb` 的 Git 文件树相同。构建前校验了传输文件的 SHA-256。两端加载同一份 `rwkv7-g1n-7.2b-20261212-ctx65536.pth` 和 `rwkv_vocab_v20230424.txt`，主模型和 WKV 状态均为 FP16。
- 单次只运行一个服务。主测顺序为 CUDA 默认、Vulkan 默认、Vulkan off、CUDA off，复测顺序为 Vulkan 默认、CUDA 默认、CUDA off、Vulkan off。每次切换均重启进程并使用独立状态库。整文件加载，解码上限 128，预填充块长 128。关闭 MTP 和前缀缓存，保留默认图重放。未开启额外 GEMV、GEMM、FFN 转置缓存、预测轮询或 NVIDIA 同时提交提示。
- [HTTP 客户端](../test/bench_http.py)从本机回环地址请求 `/v1/completions`。每行输入 32 个 token，单路流式另测 128、1,024、4,096 个输入 token。每行生成 128 个 token。单请求批量用一个请求传多行。独立并发用多个同步起跑的单行流式请求，不模拟随机到达。流式请求的 `chunk_size` 为 1。
- 主测每个场景预热 1 次，再测 3 次。吞吐为总输出 token 数除以最早请求开始到最后请求结束的时长，包含预填充、采样、调度与 HTTP 开销。表中取三轮中位数。客户端检查 HTTP 状态、输入与输出 token 数、逐行结束原因和 SSE 结束标记。CSV 的 `ordered_text_hashes_sha256` 为按请求行顺序拼接各文本 SHA-256 十六进制串后再计算的 SHA-256。
- 贪心使用 `top_k=1`，温度和惩罚项为零。Albatross 使用 `top_k=500`、`top_p=0.5`、温度 1、存在惩罚 1、频率惩罚 0.1、衰减 0.99，未固定随机种子。
- [旧版报告](HTTP_7B.md)中的 Vulkan 在 `off` 下仍能跳零。旧版本的缓存和调度选项也有差异，跨版本吞吐变化不能完全归因于某一个内核。图中所有比值只对比本次同一模式下的两端。

## 复现

在仓库根目录构建，设置 `MODEL` 为上面的 g1n 权重路径。

```bash
export PATH=/opt/cuda/bin:$PATH
common=(-G Ninja -DCMAKE_BUILD_TYPE=Release -DRWKV7_STATE_TUNING=OFF -DRWKV7_FAST_BUILD_TESTS=ON -DCMAKE_CXX_COMPILER=/usr/bin/g++-15)
cmake -S . -B build-pro-cuda "${common[@]}" -DRWKV_GPU_BACKEND=CUDA -DCMAKE_CUDA_ARCHITECTURES=120 -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-15
cmake -S . -B build-pro-vk "${common[@]}" -DRWKV_GPU_BACKEND=VULKAN
for b in cuda vk; do
  cmake --build "build-pro-$b" --target rwkv_lighting_cuda rwkv_model_bench
done
```

一次选一个 `BACKEND`（`cuda`、`vk`）和一个 `MODE`（`no-fc`、`off`）。以下命令适用于本次单卡环境。

```bash
export CUDA_VISIBLE_DEVICES="$(nvidia-smi -i 0 --query-gpu=uuid --format=csv,noheader)"
export VK_DRIVER_FILES=/usr/share/vulkan/icd.d/nvidia_icd.json
export VK_ICD_FILENAMES="$VK_DRIVER_FILES" RWKV_VULKAN_DEVICE=0 RWKV_VULKAN_ALLOW_INTEGRATED=0
unset RWKV_VULKAN_PROFILE RWKV_VULKAN_GEMV_CACHE RWKV_VULKAN_GEMM_CACHE RWKV_VULKAN_FFN_TRANSPOSE
unset RWKV_VULKAN_SPARSE_MAX_ROWS RWKV_VULKAN_SPARSE_PARTIALS RWKV_CMIX_SPARSE_2560
unset RWKV_VULKAN_DECODE_POLL RWKV_VULKAN_SIMULTANEOUS_USE RWKV_CUDA_GRAPH RWKV_VULKAN_GRAPHS
work=$(mktemp -d)
"build-pro-$BACKEND/rwkv_lighting_cuda" --model-path "$MODEL" --vocab-path assets/rwkv_vocab_v20230424.txt \
  --host 127.0.0.1 --port 28461 --state-db-path "$work/session.db" --decode-batch-size 128 \
  --chunk-size 128 --prefix-cache-capacity vram:0G,ram:0G --cmix-sparse "$MODE"
```

服务就绪后在另一终端执行主测。复测单独重启服务后只执行第二段。

```bash
python3 vulkan/test/bench_http.py --port 28461 --tokens 128 --repeats 3 --preview
```

```bash
PYTHONPATH=vulkan/test python3 - <<'PY'
from types import SimpleNamespace
from bench_http import measure
args = SimpleNamespace(port=28461, tokens=128, repeats=10, preview=True)
measure(args, "concurrent", 32, 32)
args.repeats = 3
for n in (97, 112, 128):
    measure(args, "batch", 32, n)
PY
```

关闭服务后执行模型前向。性能分析只在单独核对 Vulkan 调度时开启。

```bash
"build-pro-$BACKEND/rwkv_model_bench" "$MODEL" --cmix-sparse "$MODE" --batches 1,4,7,8,12,13,16,32,64,128,256
RWKV_VULKAN_PROFILE=1 build-pro-vk/rwkv_model_bench "$MODEL" --cmix-sparse "$MODE" --batches 1,7,8,12,13,16,32
```

<details>
<summary>输入与构建 SHA-256</summary>

```text
af28887bda33f82a7432e0fcdadd63a9c67ff2690936dc967696c9873cece974  rwkv7-g1n-7.2b-20261212-ctx65536.pth
e6dee3d4e31b4d5c40ac99508ac6c701ceef4bed681bf2167ce9a908552bca89  assets/rwkv_vocab_v20230424.txt
694e5fca4c5c10116d24716bc7087da316c1b2328601d87a439f786c49ba4d43  vk/rwkv_lighting_cuda
426b089e73e44b1812151c2750d3988750f5ae8733637f9a91af6f01affa2d72  vk/rwkv_model_bench
4f70da27128dfb8627289bb6f217f771e08f1efa0cf2d1271f14141f3ab68e25  cuda/rwkv_lighting_cuda
1cf3975162c161784c5b538f6575e54263057be481b933c68a5aa7676743d192  cuda/rwkv_model_bench
```

</details>

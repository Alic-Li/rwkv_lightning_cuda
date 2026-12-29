<div align="center">
  <img src="assets/banner.png" alt="RWKV Lightning CUDA — 推理、状态微调、量化和 Web UI" width="820">

  [![CI and Release](https://github.com/Alic-Li/rwkv_lightning_cuda/actions/workflows/ci.yml/badge.svg)](https://github.com/Alic-Li/rwkv_lightning_cuda/actions/workflows/ci.yml)
  ![C++17](https://img.shields.io/badge/C%2B%2B-17-00599C?logo=cplusplus&logoColor=white)
  ![CUDA](https://img.shields.io/badge/CUDA-12.9%20%C2%B7%2013.2-76B900?logo=nvidia&logoColor=white)
  ![ROCm](https://img.shields.io/badge/ROCm-7.2.5-ed1c24?logo=amd&logoColor=white&style=flat&height=20)
</div>

# RWKV Lightning CUDA

[English](README.md)

原生 C++17 GPU 后端，提供 RWKV-7 推理和参数高效微调。推理服务可直接读取受支持的 BlinkDL `.pth` 权重，提供 OpenAI 兼容聊天接口、原生批量接口及 SSE 流式输出。发布包附带 Go 路由器和带 Web UI 的启动器。

- **推理服务**支持 CUDA 和 HIP 上的 FP16、W8A16 和 SB6 W4/W6。调度器合并并发请求，交错执行分块 prefill 和 decode，并按可用显存控制 prefill 准入。基模与挂载 MiSS/NoRA 的请求可共用一个 decode batch。[调度说明](docs/continuous-batching.zh-CN.md)
- **CUDA Graph** 在当前 CUDA 后端默认对符合条件的单 token CUDA 前向启用。设置 `RWKV_CUDA_GRAPH=0` 可关闭捕获与重放。捕获要求形状及缓冲区可复用，启用 profiler 或执行已挂载的适配器时会跳过。[CUDA 后端](cuda/modeling_rwkv7/forward/forward.cu)
- **OpenMOSE MTP** 在 CUDA 和 [ROCm/HIP](docs/run.zh-CN.md#mtp-hip) 上支持 G1l、G1m、G1n 7.2B 架构的批量推测解码（1–128 行）。PTH、W4、W6 和 W8 均需搭配对应基模训练的草稿权重。启动传 `--mtp-path` 启用，默认 `--mtp-max-batch-size 32 --mtp-k 6 --mtp-min-confidence 0.4 --mtp-copy-match 4`（多并发自动收紧到 `min(k, 3)`），并在 CUDA SM≥80 与 HIP `gfx90a` 上默认启用 W8A16 草稿量化、稀疏 FFN 与变长 CUDA/HIP Graph。[启动与测速](docs/run.zh-CN.md#mtp) · [模型架构与实现](docs/mtp.zh-CN.md)
- **[CUDA 独立 MTP 续训](src/mtp_train/README.md)** 通过 `--mtp-init` 加载已有草稿权重，冻结主模型。微调可从 `--lr 2e-5 --lr-final 2e-6 --warmup-steps 10` 开始。
- **AMD ROCm/HIP** 通过 `-DRWKV_GPU_BACKEND=HIP` 在构建时选择。仓库提供 MI250（`gfx90a`）推理配置，以及 NoRA、MiSS 和状态微调的 HIP BF16 训练内核。Linux 和 Windows 预编译发布包覆盖 CUDA 和 Vulkan。[HIP 构建与验证](hip/doc/README.zh-CN.md)
- **Vulkan 推理**通过 `-DRWKV_GPU_BACKEND=VULKAN` 构建，详见[构建和 CMix 设置](vulkan/README.md)。[RTX PRO 6000 上的 CUDA 对照](vulkan/doc/HTTP_7B_pro6000.md)和 [Radeon Pro W7900 上的 HIP 对照](vulkan/doc/HTTP_7B_w7900.md)均分别报告默认稀疏和关闭稀疏的 HTTP 结果。

## 推理、参数高效微调与在线 RL

**独立推理服务**使用 FP16 或量化后端。上传 MiSS 或 NoRA 推理适配器后，用 `adapter_id` 按请求挂载，也可指定 `adapter_version` 和 `adapter_scale`。共享基模权重保持冻结。[MiSS 适配器](src/miss/README.zh-CN.md) · [NoRA 适配器](src/nora/README.md)

**PEFT 与在线 RL 服务**（`rwkv_miss_tune_server`、`rwkv_state_tune_server`、`rwkv_nora_tune_server`）让 rollout 和梯度更新共用一套独立的 BF16 模型后端。每个进程在自己的 GPU worker 内完成这两步，并发布版本化 actor 快照，各版本共享前缀缓存池。进程内发布省去跨进程 NCCL 或 CUDA IPC 权重传输。BF16 模型执行在需要的位置保留 FP32 累加、WKV 循环状态和优化器状态。可选的 Python 客户端计算 GRPO 或 Dr.GRPO advantage，再把带符号的 advantage 提交给服务。[训练后端](src/training/README.md) · [在线 RL 指南](docs/online-rl.zh-CN.md)

MiSS 和 NoRA 的训练 CLI 与在线 RL 服务均提供 `--rank` 和 `--alpha`。新训练默认 rank 为 16，alpha 默认等于 rank。MiSS 的 alpha 可独立设置。NoRA-init 要求 alpha 等于 rank，推理加载器也会校验 NoRA 包的这一约束。在线 RL 服务从已有适配器初始化时，可以从包元数据推断未显式传入的设置。[训练 CLI](src/app/tune_modules/options.cpp) · [在线 RL 服务](src/online_rl/server_modules/options.cpp) · [适配器加载](src/miss/adapter.cpp)

## 前缀缓存与会话状态

- **自动分层前缀缓存**由 `--prefix-cache-capacity` 配置，推理和在线 RL 服务默认预分配 `vram:0G,ram:2G`。命中相同 token 前缀即可复用，无需指定 `session_id`。任一层设为零即可关闭该层。两层都启用时，从显存淘汰的快照转入 RAM，RAM 命中可提升到显存。在线 RL 各策略版本共享池容量，缓存条目按版本隔离。[推理调度](docs/continuous-batching.zh-CN.md) · [在线 RL 缓存](docs/online-rl.zh-CN.md)
- **显式会话状态持久化**按 `session_id` 保存和恢复多轮生成的循环状态，分为 L1 显存、L2 RAM 和 L3 SQLite。上传兼容的 `.pth` 状态后，可用 `state_id` 初始化会话，或从同一初始状态建立多条分支。[HTTP API](docs/http-api.zh-CN.md)

## 性能评测 (Benchmark)

在 RTX PRO 6000 Blackwell 上，RWKV-7 G1l 7.2B 的 CUDA 后端在 BS=1 时比 [irwkv](https://github.com/rwkv-org/irwkv/commit/1f0bd68709f11219669550903a6bcb63dd6be256) 已发布的 HTTP 基线快 **44.4%**，BS=256 时端到端吞吐达到 **11,492 tok/s**。另附 RTX 4060 Ti 16 GB 的测试结果。

横轴为每秒生成的 token 数（TPS）。每组批量使用独立的线性刻度，均从零开始，具体刻度见各组上方。

![HTTP 端到端吞吐与 CUDA 长序列解码吞吐](assets/throughput.svg)

完整表格、TTFT/延迟图、测试条件和原始数据见 [性能评测](docs/benchmark.zh-CN.md)。

<a id="mtp-benchmark"></a>

### CUDA 长序列解码的 MTP 加速效果

在 RTX PRO 6000 Blackwell 上，RWKV-7 G1n 7.2B 使用 FP16 计算和 FP16 WKV，搭配 `RWKV7-G1n-7.2B-MTP-Agent/mtp.safetensors` 与默认自适应 W8/稀疏 MTP 参数（`--mtp-k 6 --mtp-min-confidence 0.4 --mtp-copy-match 4`，多并发自动收紧至 `min(k, 3)`）。每组测两轮，每行每轮生成 1,024 个 token。吞吐按总生成量除以两轮解码总时间计算，包含缩批尾段，排除预热和预填充。

| 初始批量 | 普通解码 (tok/s) | MTP (tok/s) | 加速比 | 吞吐变化 |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 145.3 | 248.5 | 1.710× | +71.04% |
| 2 | 274.6 | 453.1 | 1.650× | +65.01% |
| 4 | 520.7 | 758.6 | 1.457× | +45.69% |
| 8 | 981.2 | 1,358.8 | 1.385× | +38.48% |
| 16 | 1,639.0 | 2,304.4 | 1.406× | +40.60% |
| 24 | 2,349.1 | 3,167.5 | 1.348× | +34.84% |
| 32 | 3,082.0 | 3,948.3 | 1.281× | +28.11% |

这组提示下，MTP 在所有实测批量都提高了吞吐。BS=1 提升 **71.04%**，BS=32 仍提升 **28.11%**（满批稳态窗口达 **4,456.9 tok/s**）。若基模换用 **W8A16**，BS=1 可达 **424.1 tok/s (+80.2%)**、BS=16 达 **3,466.7 tok/s (+18.7%)**；BS≥24 时关闭 MTP 的 W8A16 普通解码更快（4,111–5,226 tok/s），详见[原始数据](test/benchmark/result/mtp_cuda_w8a16.jsonl)。

[测试条件和复测命令](docs/benchmark.zh-CN.md#mtp-decode) · [FP16 逐次测量](test/benchmark/result/mtp_cuda.jsonl) · [W8A16 逐次测量](test/benchmark/result/mtp_cuda_w8a16.jsonl)

#### 自适应推测与 W8/稀疏草稿优化（CUDA & ROCm/HIP）

启用自适应置信度早停、4-gram 上文复制、W8A16 草稿权重、草稿稀疏 FFN 与单路/变长 verify Graph 后，单路草稿延迟在两端均压缩了 **2× 以上**（RTX PRO 6000 **2.08×**，MI250X **2.14×**）。

![自适应与 W8/稀疏 MTP 在 CUDA 和 ROCm/HIP 上的加速效果](assets/mtp_speedup.svg)

| 后端与设备 | 基模与测试集 | 关闭 MTP | 原版 K=3 FP16 | 优化后 | 相对关闭 | 相对 K=3 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| CUDA (RTX PRO 6000) | G1n 7.2B W8A16 · `agent` (120 题) | 235.3 tok/s | 432.5 tok/s | **569.1 tok/s** | **2.42×** | **+31.6%** |
| CUDA (RTX PRO 6000) | G1n 7.2B W8A16 · `zh` (40 题) | 235.9 tok/s | 420.2 tok/s | **476.3 tok/s** | **2.02×** | **+13.4%** |
| ROCm/HIP (MI250X) | G1l 7.2B FP16 · `agent40` (40 题) | 96.8 tok/s | 136.2 tok/s | **188.2 tok/s** | **1.94×** | **+38.2%** |

[完整数据、trace 拆解与复测命令](docs/benchmark.zh-CN.md#mtp-adaptive)

### 生态对比

吞吐数据对比了 RTX PRO 6000 Blackwell 上 2026-12-15 的 CUDA 复测结果和已发布的 irwkv 基线。Albatross 发布了独立的 CUDA 算子和模型跑分。[评测方法与原始结果](docs/benchmark.zh-CN.md)

| 维度 | rwkv_lightning_cuda | irwkv（基于 vLLM） | Albatross | transformers-rwkv |
| --- | --- | --- | --- | --- |
| 运行时与部署 | C++17 GPU 服务，提供可直接运行的预编译独立二进制包，随包附带所需运行库和 Web UI 启动器。开发流程按需使用 Python 或 PyTorch。**基于 Albatross 核心推理实现开发**。 | Python、vLLM、锁定版本的 PyTorch 和 FlashRWKV2。源码安装，可选 Rust 前端。 | PyTorch/CUDA 实现及独立 C++/CUDA 版本。 | 基于 Transformers 和 PyTorch 的训推模型库。 |
| 实测吞吐 | bsz=1 的 HTTP 吞吐最高提升 **44.4%**。bsz=256 达到 **11,492 tok/s 端到端**和 **13,376 tok/s 纯 Decode**。 | 已发布的基线，bsz=256 时端到端 **8,462 tok/s**。 | 项目提供固定 batch 与序列长度的独立跑分。 | 模型参考执行。 |
| 量化与显存 | CUDA/HIP 原生 W8A16 和 SB6 W4/W6。 | 文档中的 RWKV 路径使用 BF16 权重，循环状态精度可配置。 | 浮点 CUDA 优化示例。 | 精度与设备由 PyTorch 配置。 |
| 权重格式 | 直读 BlinkDL `.pth` 和原生 `.rwkvq`。 | 规范的 Transformers safetensors、词表和配置。 | 官方 `.pth`。 | Transformers 检查点和 safetensors。 |
| 硬件与系统 | Linux/Windows CUDA 发布目标为 `sm_75`、`80`、`86`、`87`、`89`、`90`、`100`、`120`。Linux/Windows 可通过对应的 AMD ROCm/HIP 工具链从源码构建。当前文档实测覆盖 Linux。ROCm 运行库体积较大，HIP 采用源码构建的交付方式。 | 文档提供 NVIDIA CUDA 部署方式，仅覆盖 Linux。 | NVIDIA CUDA 实现。 | 采用 PyTorch 设备接口，加速算子取决于所选后端。 |
| 调度与执行 | 连续批处理、交错分块 prefill、显存自适应准入、符合条件的 Decode CUDA Graph，以及 NoRA/Miss 推理请求级缓存动态热加载 | vLLM 连续批处理、分块 prefill、CUDA Graph，以及 xgrammar、llguidance 等语法约束后端。 | 显式批处理、融合算子和 CUDA Graph 实现。 | Transformers 生成接口，由调用方管理批处理。 |
| 前缀缓存与状态 | 自动 VRAM/RAM 前缀复用，另有 VRAM/RAM/SQLite 会话状态持久化和 `.pth` 初始化。 | 可选的状态边界前缀共享、写时复制和循环状态续推。 | 推理示例提供循环状态接口。 | 通过模型 API 传递循环缓存并续推。 |
| PEFT 与在线 RL | 独立的在线 RL 服务支持 MiSS、NoRA-init 和状态微调。Rollout 和梯度更新在同一进程内共用 BF16 后端，服务发布版本化 actor 快照并共享前缀缓存池。客户端可提交 GRPO 或 Dr.GRPO 的带符号 advantage。 | PEFT LoRA/NoRA 推理，外部训练器通过 NCCL 或 IPC 同步检查点。 | 推理示例和 CUDA 内核。 | Transformers 训练与 PEFT 工作流。 |
| 多 GPU 与 API | Go 路由器支持加权副本路由、会话亲和和状态广播。提供 OpenAI 兼容聊天及原生批量/会话 API。 | 双阶段流水线并行和 vLLM 数据并行副本。提供 OpenAI 兼容 Chat/Responses、推理内容解析与 RWKV 工具调用解析。 | 进程内示例和调用接口。 | Python 模型和生成 API。 |

- *好的 Infra 不靠行政强推，用户自然会用脚投票。对比必须客观全面，不能以偏概全、故意抹黑，需要尊重他人的工作。*

## 快速开始

### 预编译二进制

从 [GitHub Releases](https://github.com/Alic-Li/rwkv_lightning_cuda/releases) 下载并解压对应的 Linux 或 Windows CUDA 发布包。将包内运行库和词表与可执行文件一并保留。运行服务只需兼容的 NVIDIA 驱动和模型权重，无需安装 Python 或 PyTorch。

在 Linux 的解压目录中运行：

```bash
./rwkv_lighting_cuda --model-path /path/to/model.pth \
  --vocab-path ./rwkv_vocab_v20230424.txt --host 127.0.0.1 --port 8000
curl -sS http://127.0.0.1:8000/v1/server/status
```

Windows 下用 `.\rwkv_lighting_cuda.exe`，参数相同，文件路径换成 Windows 路径。也可运行包内的 `rwkv_launcher` 或 `rwkv_launcher.exe`，用 Web UI 配置和启动服务。[启动器文档](RWKV_Lightning_CUDA_Launcher/README.md)

### 从源码构建

Ubuntu 24.04 下先安装源码构建使用的宿主开发依赖：

```bash
sudo apt install -y build-essential cmake ninja-build pkg-config uuid-dev zlib1g-dev libssl-dev libsqlite3-dev libjsoncpp-dev
```

系统没有合适的 Drogon 开发包时，可从源码安装：

```bash
git clone --branch v1.9.14 --recurse-submodules https://github.com/drogonframework/drogon.git
cmake -S drogon -B drogon/build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build drogon/build -j
sudo cmake --install drogon/build
```

在 RWKV Lightning CUDA 仓库根目录配置并打包 CUDA 目标：

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES="75;80;86;87;89;90;100;120"
cmake --build build -j --config Release --target bundle_all
```

完整工具链、Windows 和 AMD ROCm 构建方式见[构建指南](docs/build.zh-CN.md)。启用可选的 NCCL 数据并行训练目标时，再安装 NCCL 开发库。

## 中文文档

从下载发布包、启动服务到微调的完整流程见 [RWKV 社区教程](https://www.rwkv.cn/tutorials/intermediate/rwkv_lightning)。下表按使用场景索引本仓库的实现文档。[English documentation](README.md#documentation)

| 场景 | 指南 |
|---|---|
| 安装并启动推理 | [源码构建](docs/build.zh-CN.md) · [Windows 构建与运行](docs/windows-build-run.zh-CN.md) · [AMD ROCm/HIP](hip/doc/README.zh-CN.md) · [运行服务端](docs/run.zh-CN.md) |
| 接入 API | [HTTP 示例](docs/http-api.zh-CN.md) · [接口参考](rwkv_lightning_api_doc.md) |
| 多后端部署 | [桌面启动器](RWKV_Lightning_CUDA_Launcher/README.md) · [多后端路由器](RWKV_Lightning_CUDA_router/README.zh-CN.md) · [连续批处理](docs/continuous-batching.zh-CN.md) |
| 量化与评测 | [W8A16 和 SB6 W4/W6](quant/README.zh-CN.md) · [G1n 量化 MTP 实测](docs/benchmark.zh-CN.md#mtp-g1n) · [性能评测](docs/benchmark.zh-CN.md) |
| 微调与部署 | [State](src/state_tuning/README.zh-CN.md) · [MiSS](src/miss/README.zh-CN.md) · [NoRA（英文）](src/nora/README.md) · [合并适配器](docs/peft-weight-merge.zh-CN.md) |
| 多卡训练与在线 RL | [NCCL/RCCL 单机多卡](src/training/NCCL_DP.md) · [在线 RL](docs/online-rl.zh-CN.md) |
| 开发与发布 | [源码目录（英文）](src/README.md) · [BF16 训练后端和数据格式（英文）](src/training/README.md) · [发布流程](docs/releasing.zh-CN.md) |

## 项目目录

- `include/rwkv/`：公共头文件。
- `cuda/rwkv7_fast_v4.cu` 和 `hip/rwkv7_fast_v4.hip` 是模型推理后端入口，各自调用同级 `modeling_rwkv7/` 下的模块。
- `src/inference/`：分词、采样和生成编排。
- `src/io/`：PTH 与张量读写。
- `src/server/`：HTTP API、模型路由、准入和 state 存储。
- `src/miss/`：MiSS 训练、推理包和动态 adapter 文档。
- [量化格式与导出](quant/modeling/)由两个后端共用。W4、W6、W8 投影分别在 [CUDA](quant/gemmv/) 和 [HIP](hip/quant/) 中实现。
- `RWKV_Lightning_CUDA_router/`：多后端负载均衡路由器。
- `RWKV_Lightning_CUDA_Launcher`： 带 Web UI 的桌面启动器。

## 连续批处理

推理服务默认按设备聚合并发请求，使用逐行采样，基模行与 MiSS/NoRA adapter 行共用同一个 batch 前向。`--decode-batch-size` 控制活动解码槽位数（默认 64），`--chunk-size` 控制交错预填充的块长。配置、状态语义及基准方法见[连续批处理说明](docs/continuous-batching.zh-CN.md)。

## 致谢

本项目基于以下开源项目开发，并引用了其中的实现。

- [Albatross](https://github.com/BlinkDL/Albatross)
- [RWKV-CUDA](https://github.com/BlinkDL/RWKV-CUDA)
- [Rapid-Sampling](https://github.com/Triang-jyed-driung/Rapid-Sampling)
- [Drogon](https://github.com/drogonframework/drogon)
- [RWKV7-MTP-Exp by OpenMOSE](https://huggingface.co/OpenMOSE/RWKV7-MTP-Exp)
- [RWKV-Infer-Next by OpenMOSE](https://github.com/OpenMOSE/RWKV-Infer-Next)

感谢 RWKV 社区同志们给予的帮助，也感谢 AMD 赞助的云算力和 GPU。

*如果我看得更远，那是因为我站在巨人的肩膀上。* —— 艾萨克·牛顿

<div align="center">
  <img src="assets/banner.png" alt="RWKV Lightning CUDA — 推理、状态微调、量化和 Web UI" width="820">

  [![CI and Release](https://github.com/Alic-Li/rwkv_lightning_cuda/actions/workflows/ci.yml/badge.svg)](https://github.com/Alic-Li/rwkv_lightning_cuda/actions/workflows/ci.yml)
  ![C++ 20](https://img.shields.io/badge/C%2B%2B-20-00599C?logo=cplusplus&logoColor=white)
  ![CUDA](https://img.shields.io/badge/CUDA-12.9%20%C2%B7%2013.2-76B900?logo=nvidia&logoColor=white)
  ![ROCm](https://img.shields.io/badge/ROCm-7.2.5-ed1c24?logo=amd&logoColor=white&style=flat&height=20)
</div>

# RWKV Lightning CUDA

[English](README.md)

RWKV-7 高性能 GPU 推理服务器，主要支持 NVIDIA CUDA，同时提供 AMD HIP
后端。项目包含兼容 OpenAI 的接口、原生批量与流式接口、L1/L2/SQLite
会话状态缓存、W8A16 / SB6 W4/W6 量化推理、state tuning、MiSS adapter、负载均衡
路由器以及带 Web UI 的桌面启动器。

两个训练二进制已切换到独立的 [BF16 训练 backbone](src/training/README.md)：基模逐层流式加载，直接复用原有 BF16 state-passing 算子，最终 state/adapter 导出为 BF16；推理仍使用原有 FP16/量化路线。

新增 [NoRA-init tuning](src/nora/README.md)：`rwkv_nora_tune`、`rwkv_nora_tune_server`。使用随机 A 沿 rank 维按列归一化初始化，A/B 均可训练，固定 `alpha/rank=1`，支持推理引擎动态加载。

新增三个常驻 [在线 RL Server](docs/online-rl.zh-CN.md)：`rwkv_miss_tune_server`、`rwkv_state_tune_server`、`rwkv_nora_tune_server`（MiSS / State / NoRA 三种模式，客户端支持 GRPO 与 Dr.GRPO），推训共享 BF16 Backbone，支持批量 Rollout、Signed Advantage 训练和策略版本发布。

## 主要功能

- 分块 prefill、逐 token decode、SSE 流式输出和显存自适应准入。
- 在显存、CPU RAM 和 SQLite 之间复用会话 state，并支持上传 `.pth` 初始 state。
- 使用 `.rwkvq` 格式进行 W8A16 / SB6 W4/W6 推理。
- 独立训练 `time_state`，不更新 Linear 权重。
- 冻结基模训练 MiSS adapter，并按请求动态绑定不同 adapter。
- 多后端路由和带 Web UI 的桌面启动器。

推理服务和 Online RL 服务在模型加载后按 `--prefix-cache-capacity "vram:0G,ram:2G"` 预分配前缀缓存，这是默认配置。RAM 设为零可只使用显存，两层都设为零可关闭缓存。启用两层时，热前缀保存在 VRAM，淘汰到 RAM 后再次命中会提升回 VRAM。

## 性能评测 (Benchmark)

RWKV-7 7.2B 在 RTX PRO 6000 Blackwell 上，吞吐比
[irwkv](https://github.com/rwkv-org/irwkv/commit/1f0bd68709f11219669550903a6bcb63dd6be256)
最高提升 **45.7%**，bsz=256 时端到端 **10,890 tok/s**（纯 Decode 峰值 12,896 tok/s），
常驻显存仅约 14.2 GB。另附 16 GB RTX 4060 Ti 的成绩作为甜品卡参考。

![Throughput comparison](assets/throughput.png)

完整表格、TTFT/延迟图、测试条件和原始数据见 [性能评测](docs/benchmark.zh-CN.md)。

## 快速开始
对于 Ubuntu 24.04 LTS，使用以下命令安装依赖：
```bash
sudo apt install -y libpq-dev libmariadb-dev libjsoncpp-dev uuid-dev zlib1g-dev libssl-dev libsqlite3-dev libbrotli-dev libhiredis-dev libyaml-cpp-dev libnccl2 libnccl-dev
```
然后安装Drogon
```bash
git clone --branch v1.9.14 --recurse-submodules \
  https://github.com/drogonframework/drogon.git \
  drogon-1.9.14-git
mkdir build
cd build
cmake ..
make -j && sudo make install
```

```bash
cmake -S . -B ./build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES="75;80;86;87;89;90;100;120"
cmake --build ./build -j --config Release --target bundle_all

./build/bundle/rwkv_lighting_cuda \
  --model-path /path/to/model.pth \
  --vocab-path ./assets/rwkv_vocab_v20230424.txt \
  --host 127.0.0.1 \
  --port 8000
```

检查服务状态：

```bash
curl -sS "http://127.0.0.1:8000/v1/server/status"
```

## 中文文档

| 文档 | 内容 |
|---|---|
| [构建](docs/build.zh-CN.md) | CUDA、ROCm、Windows、量化工具和打包方式 |
| [运行](docs/run.zh-CN.md) | 服务参数、动态模型加载、state tuning 和运行示例 |
| [HTTP API](docs/http-api.zh-CN.md) | 生成、流式、批量、state 和管理接口 |
| [Launcher 前端与第三方联调](RWKV_Lightning_CUDA_Launcher/docs/integration-guide.md) | Client / Agent、控制面、鉴权与多后端接入 |
| [MiSS 适配器与参数高效微调](src/miss/README.zh-CN.md) | 训练、续训、导出、动态加载、缓存和验收 |
| [状态微调](src/state_tuning/README.zh-CN.md) | `time_state` 训练与检查点说明 |
| [MiSS 验证记录](src/miss/VALIDATION.zh-CN.md) / [优化计划](src/miss/OPTIMIZATION_PLAN.zh-CN.md) | 数值验证、实测性能和后续优化目标 |
| [HIP 后端](hip/README.zh-CN.md) / [移植验证](hip/VALIDATION.zh-CN.md) | AMD 构建、状态微调与验证范围 |
| [W8A16 / SB6 W4/W6 量化](quant/README.zh-CN.md) / [HIP 量化支持](hip/QUANTIZATION.zh-CN.md) | 量化格式及[统一精度、吞吐报告](quant/VALIDATION.zh-CN.md) |
| [多后端路由器](RWKV_Lightning_CUDA_router/README.zh-CN.md) | 负载均衡、会话亲和和状态文件广播 |
| [Windows 构建与运行](docs/windows-build-run.zh-CN.md) | Windows 环境、编译、打包和启动 |
| [性能评测](docs/benchmark.zh-CN.md) | RTX PRO 6000 对比 irwkv、RTX 4060 Ti 16 GB 参考成绩、脚本与原始数据 |
| [CI 与版本发布](docs/releasing.zh-CN.md) | CI 检查、安装包和版本发布流程 |
| [桌面启动器](RWKV_Lightning_CUDA_Launcher/README.md) | Web 界面、模型管理、聊天和训练 |
| [SB6 CUDA 算子](quant/SB6.md) / [算子审计](docs/kernel-audit-2026-09-12.md) | 量化算子实现、优化与验证 |
| [W7900 风扇控制](docs/w7900-fan-control.zh-CN.md) | Linux 下的 AMD 风扇配置 |

完整接口字段还可参考 [API 参考](rwkv_lightning_api_doc.md)。英文主文档中的
[Documentation](README.md#documentation) 只列英文页面，中文入口统一放在本页，
避免两种语言混在同一个目录表中。

## 项目目录

- `include/rwkv/`：公共头文件。
- `src/backend/`：CUDA 推理后端。HIP 推理和训练算子位于 `hip/`。
- `src/inference/`：分词、采样和生成编排。
- `src/io/`：PTH 与张量读写。
- `src/server/`：HTTP API、模型路由、准入和 state 存储。
- `src/miss/`：MiSS 训练、推理包和动态 adapter 文档。
- `quant/`：W8A16 / SB6 W4/W6 量化工具。
- `RWKV_Lightning_CUDA_router/`：多后端负载均衡路由器。
- `RWKV_Lightning_CUDA_Launcher`: 带 Web UI 的桌面启动器。

## 连续批处理

推理服务默认按设备聚合并发请求，使用逐行采样，基模行与 MiSS/NoRA adapter 行共用同一个 batch 前向。`--decode-batch-size` 控制活动解码槽位数（默认 64），`--chunk-size` 控制交错预填充的块长。配置、状态语义及基准方法见[连续批处理说明](docs/continuous-batching.zh-CN.md)。

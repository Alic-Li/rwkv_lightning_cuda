# HIP 后端

[English](README.md) | 简体中文

本目录包含推理后端及 GPU 算子的 ROCm/HIP 移植实现。配置方式如下：

```sh
cmake -S . -B build-hip -G Ninja -DRWKV_GPU_BACKEND=HIP -DCMAKE_BUILD_TYPE=Release
cmake --build build-hip -j
ctest --test-dir build-hip --output-on-failure
```

默认后端仍为 CUDA。HIP 源码独立存放，便于针对后端调优算子，而无需修改 CUDA 实现。

移植中的 warp 算子目前已在 `gfx1100` 原生 32 通道 wavefront 模式下验证；
其他 AMD 架构仍需正确性测试。

## MI250 单实例推理

从仓库根目录构建服务并指定模型、逻辑设备和端口。启动脚本为每个实例传入
`--prefix-cache-capacity "vram:32G,ram:0G"`。自定义构建目录可通过 `RWKV_HIP_BUILD_DIR` 指定。

对浮点权重，默认的 `--cmix-sparse no-fc` 只在单行单 token（`B = T = 1`）时使用稀疏 FFN 下投影。
多行 decode 和多 token prefill 均使用稠密下投影。`--cmix-sparse off` 可在所有规模下启用稠密路径。

```sh
cmake -S . -B build-hip -G Ninja -DRWKV_GPU_BACKEND=HIP -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH=/opt/rocm -DCMAKE_HIP_COMPILER=/opt/rocm/llvm/bin/clang++ \
  -DCMAKE_HIP_COMPILER_ROCM_ROOT=/opt/rocm -DCMAKE_HIP_ARCHITECTURES=gfx90a \
  -DRWKV7_STATE_TUNING=OFF
cmake --build build-hip --target rwkv_lighting_cuda -j6
HIP_VISIBLE_DEVICES=0 ./hip/scripts/run_inference.sh --model-path /path/to/model.pth --port 8100
```

推理请求从 `src/app/rwkv_fast_server.cpp` 进入 `src/server` 的 HTTP 路由，
由 `src/inference` 管理批处理和采样，再调用 `hip/rwkv7_fast_v4.hip` 和各 HIP 算子。
MiSS 和 NoRA 的推理入口在本目录独立编译。共享部分包括模型读写、服务逻辑、
NoRA GEMM 模板及 `include/rwkv/runtime/rwkv_gpu_runtime.hpp` 中的运行时类型映射。

## 状态微调

`RWKV7_STATE_TUNING=ON`（默认）也会在 HIP 下构建 `rwkv_state_tune`。
[模型训练目录](../../model_train/bf16/) 负责 HIP 的模型和 block 前后向执行，以及 WKV 工作区大小计算。
[算子目录](../../bf16/) 包含 BF16 基础算子、WKV 状态传递和 MiSS、NoRA 训练内核。
新增归约算子显式使用 32 通道 shuffle 子组；现有推理算子在 gfx1100 之外仍需逐架构验证。

```sh
./build-hip/rwkv_state_tune \
  --model /path/to/model.pth \
  --data /path/to/train.jsonl \
  --output ./build-hip/state-smoke-7b \
  --chunk-load --ctx 64 --chunk 32 --max-steps 2 --save-every 1
```

State、MiSS 和 NoRA 训练 CLI 均使用独立的 [BF16 backbone](../../../src/training/README.md)。
权重加载始终通过有界暂存缓冲区流式进行；`--chunk` 控制激活重算并跨边界传递循环梯度。
状态导出为 BF16，主参数与优化器状态为 FP32。

`rwkv_bf16_training_test` 覆盖 WKV 有限差分、分块伴随梯度、归一化反向与交叉熵梯度。
HIP 构建会使用 HIP 算子；CUDA 验证结果不能代替 HIP 验证。
旧 FP16 训练 sidecar 和 `rwkv_state_tuning_cuda_test` 已移除。

HIP 推理目前支持 W8A16 `.rwkvq` 文件和 BF16 PTH 权重。
量化投影权重在设备上保持压缩；gfx1100 使用向量化 GEMV 和原生 RDNA3 WMMA，
以 FP32 累加。格式、测试、命令和实测限制见 [量化推理支持](../quantization/w8a16.zh-CN.md)。
状态微调使用冻结的浮点权重。

Radeon Pro W7900 的 Linux 风扇配置见[硬件运维指南](../hardware/w7900-fan-control.zh-CN.md)。

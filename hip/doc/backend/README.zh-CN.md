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

[OpenMOSE MTP 启动与测试](../../../docs/run.zh-CN.md#mtp-hip) · [HIP 架构与实现](../../../docs/mtp.zh-CN.md#hip)

## MI250 单实例推理

从仓库根目录构建服务并指定模型、逻辑设备和端口。启动脚本为每个实例传入
`--prefix-cache-capacity "vram:32G,ram:0G"`。自定义构建目录可通过 `RWKV_HIP_BUILD_DIR` 指定。

FP16 G1l 默认在 1–12 个实际计算行时使用稀疏 FFN 下投影，覆盖普通 BSZ 1–8 以及单序列 MTP K=1–8。
分桶和填充后的行数决定是否启用稀疏计算。多行 adapter 保留原路径。`--cmix-sparse off` 强制稠密。

在共享 MI250 上测量 G1l 7.2B 的 32 层，固定 32 token 输入，按行数截取每层的真实 FFN 激活。
每层每个形状交替计时 80 对，先取层内中位数，再对各层等权平均。12、13、14 行的稀疏下投影分别约为 214、226、236 µs，
稠密 ReLU² 加下投影分别约为 229、232、230 µs。交叉点随正激活比例、GEMM 算法和负载变化，16 行稠密使用独立的 hipBLASLt 路径。
这些数字仅覆盖下投影及激活，端到端吞吐需另测。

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

在 MI250 使用运行时 adapter 时，启动服务前设置 `RWKV_HIP_ADAPTER_OPT=1`，即可启用异步解码、支持 adapter 的 HIP 图和融合投影。
对于支持的 rank-64 NoRA 权重，额外预排布局会使该 adapter 的显存和上传暂存空间需求翻倍。设置 `RWKV_HIP_PACK64=0` 可保留单份布局。
`RWKV_ADAPTER_GPU_MIB` 和 `RWKV_ADAPTER_STAGING_MIB` 分别控制显存与上传暂存空间预算。

## MI250 / CDNA2 & CDNA3 BF16 NoRA SFT 训练配置

在 AMD CDNA2（`gfx90a`，MI250/MI250X）及 CDNA3（`gfx942`，MI300X）上，HIP BF16 训练后端会自动启用以下优化：
- **Wave64 零 LDS / 零 Barrier 归约**（`is_wave64_device()` 运行时分发，RDNA `gfx1100` 自动回落 wave32）；
- **WKV7 前/反向深度优化**（前向与双缓冲重算削减 barrier、单遍 `64×65` 无 bank-conflict LDS 转置 + 提前 `pref[t-1]` 预取与双累加器 FMA、`kWkvCheckpointInterval=4` 贴合 8 MB L2 缓存、4-wave 并行梯度规约）；
- **全链路 128-bit（`uint4` `Bf16x8` / `float4`）向量化算子**（elementwise、前/反向 LayerNorm、mix/mix6、2-pass Online-Softmax 交叉熵、NoRA、AdamW）；
- **hipBLASLt Top-8 自动调优**与 `(M % 8 == 0)` 对齐保护（`--gemm-mode auto`）；
- **`stride=1` LPT micro-batch 分组**、**单步异步 CPU 数据预取**、**多机可选 32 MiB 分块 BF16 梯度 AllReduce**、以及 **>4 GiB 流式 ZIP64 checkpoint**。

### 编译（ROCm + RCCL）

建议同时将 `CXX` 与 `HIP` 编译器指定为 ROCm Clang（避免系统新版 GCC 的 CMake 特性表兼容问题），并按目标卡设置 `CMAKE_HIP_ARCHITECTURES`（MI250 为 `gfx90a`，MI300X 为 `gfx942`）：

```sh
cmake -S . -B build-hip -G Ninja -DRWKV_GPU_BACKEND=HIP -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH=/opt/rocm \
  -DCMAKE_CXX_COMPILER=/opt/rocm/llvm/bin/clang++ \
  -DCMAKE_HIP_COMPILER=/opt/rocm/llvm/bin/clang++ \
  -DCMAKE_HIP_COMPILER_ROCM_ROOT=/opt/rocm \
  -DCMAKE_HIP_ARCHITECTURES=gfx90a \
  -DRWKV_NCCL_DP=ON
cmake --build build-hip --target \
  rwkv_nora_tune_dp rwkv_nora_tune rwkv_peft_weight_merge rwkv_bf16_training_test -j
```

### 推荐 ROCm 运行时环境变量

```sh
export LD_LIBRARY_PATH="/opt/rocm/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
unset ROCR_VISIBLE_DEVICES HIP_VISIBLE_DEVICES CUDA_VISIBLE_DEVICES GPU_DEVICE_ORDINAL
export HSA_XNACK=0
export HSA_NO_SCRATCH_RECLAIM=1
export HSA_FORCE_FINE_GRAIN_PCIE=1
export HIP_FORCE_DEV_KERNARG=1
export GPU_MAX_HW_QUEUES=2
```

### 单机 8-GCD MI250 NoRA SFT 启动示例

```sh
./build-hip/rwkv_nora_tune_dp \
  --model /path/to/rwkv7-13.3b.pth \
  --vocab ./assets/rwkv_vocab_v20230424.txt \
  --data /path/to/train_bucketed.jsonl \
  --output ./out/nora-13p3b-r64 \
  --devices 0,1,2,3,4,5,6,7 \
  --targets all --rank 64 --alpha 64 \
  --ctx 32768 --chunk 32768 \
  --batch-size 64 --micro-bsz 2 \
  --lr 0.00002 --lr-final 0.000002 --warmup-steps 20 \
  --save-every 100 --gemm-mode auto
```

### 多机 16-GCD MI250 DP 启动示例（TCP Rendezvous）

各节点运行相同训练命令，仅区分 `RWKV_DP_NODE_RANK=0`（主节点）与 `1..N-1`（工作节点）。默认走 FP32 梯度 AllReduce（`RWKV_DP_BF16_ALLREDUCE=0`）以避免 BF16 7-bit 尾数吞没小 rank 梯度；低带宽以太网跨机可显式设 `RWKV_DP_BF16_ALLREDUCE=1` 开启 32 MiB 分块 BF16 归约。

```sh
export RWKV_DP_NUM_NODES=2
export RWKV_DP_NODE_RANK=0                 # 主节点 0，工作节点 1
export RWKV_DP_MASTER_ADDR=192.168.40.248:29500
export RWKV_DP_BF16_ALLREDUCE=0            # 默认 0（FP32）；低带宽跨机可显式设为 1 开启分块 BF16 归约
export NCCL_SOCKET_IFNAME=eth0             # 替换为节点间高速网卡名
export NCCL_IB_DISABLE=1                   # 如已配置 IB/RoCE 可移除此行

./build-hip/rwkv_nora_tune_dp \
  --model /path/to/rwkv7-13.3b.pth \
  --vocab ./assets/rwkv_vocab_v20230424.txt \
  --data /path/to/train_bucketed.jsonl \
  --output ./out/nora-13p3b-r64-16gcd \
  --devices 0,1,2,3,4,5,6,7 \
  --targets all --rank 64 --alpha 64 \
  --ctx 32768 --chunk 32768 \
  --batch-size 128 --micro-bsz 2 \
  --lr 0.00002 --lr-final 0.000002 --warmup-steps 20 \
  --save-every 100 --gemm-mode auto
```

### SFT 极限吞吐调优建议

- **`--gemm-mode auto`**：开启 hipBLASLt BF16 MFMA + Top-8 自动调优及 NoRA Tensor Core 路径（`--gemm-mode bf16` 会强制 32 行固定分块以对齐逐 bit 一致性，速度会显著变慢）。
- **`--nora-fast-bf16`（或 `RWKV_NORA_FAST_BF16=1`，可选加速）**：采用单 BF16 latent + FP32 累加替代 `[hi|lo]` `2×rank` 双宽拆分，可将 4/6 个 NoRA GEMM 计算量直接减半、消去 `split_latent`/`accum_grad` 算子并省约 1.1 GiB 显存（13.3B `rank=64`）。默认关闭以保持与 FP32 `1e-5` 精度对齐；16× MI250 13.3B 实测 `|Δloss| <= 0.0001` 且稳态提速 `+4.9%–6.2%`。
- **反向逐层异步 AllReduce Overlap（`RWKV_DP_ASYNC_ALLREDUCE=1`，默认 `0` 可选开启）**：独立非阻塞 RCCL 通信流（配合 `GPU_MAX_HW_QUEUES=2`）每 4 层异步归约 NoRA 梯度。默认关闭以避免千兆以太网长上下文场景下 RCCL 与 MFMA GEMM 争抢 CU；在 IB/RoCE 或短序列通信受限场景下可设为 `1` 开启重叠。
- **选择性顶层激活缓存（`RWKV_SELECTIVE_CACHE_LAYERS=auto|N`）**：在单 chunk `stride=1` SFT 批次中自动利用多余显存（严格保留 `>= 6 GiB` 安全余量）缓存顶层 `K` 层前向激活，直接跳过这些层的反向重算 GEMM；可设 `0` 关闭。
- **`--chunk` 与 `--micro-bsz`**：MI250 单 GCD 64 GB HBM2e 下，显存允许时建议 `--chunk` 与 `--ctx` 对齐（最高 `32768`）；`--micro-bsz`（13.3B `32k` 推荐 `2`，7.2B `20k–32k` 推荐 `4`）应尽量保证每个 micro-batch 落在 `x_stride=1` 层输入缓存内，避免退化为 `x_stride=2` 重算。
- **按长度分桶的 JSONL 数据**：提前按精确 token 长度做 128 行粒度分桶并在桶级别打乱，可最大化多卡负载均衡、显著压低 `reduce_wait_s`。
- **显存预留**：超大规模多机拓扑若 RCCL 需要额外显存，可通过 `RWKV_VRAM_RESERVE_MIB`（默认约 3.5 GiB）微调窗口池预留空间。
- **新卡验证与权重合并**：在新架构 GPU 上编译后先运行 `./build-hip/rwkv_bf16_training_test` 验证算子数值精度；训练完成后使用 `./build-hip/rwkv_peft_weight_merge --method nora ...` 离线合并用于推理。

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

HIP 推理支持 W8A16、SB6 W4/W6 `.rwkvq` 文件和 BF16 PTH 权重。
量化投影权重在设备上保持压缩。gfx1100 的 W8A16 使用向量化 GEMV 和原生 RDNA3 WMMA，
以 FP32 累加。格式、测试、命令和实测限制见 [量化推理支持](../quantization/w8a16.zh-CN.md)。
状态微调使用冻结的浮点权重。

Radeon Pro W7900 的 Linux 风扇配置见[硬件运维指南](../hardware/w7900-fan-control.zh-CN.md)。

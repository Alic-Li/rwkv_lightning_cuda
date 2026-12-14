# 运行服务端

[English](run.md) | 简体中文 | [返回 README](../README_zh.md)

在线训练使用独立的 [MiSS、State 和 NoRA 在线 RL Server](online-rl.zh-CN.md)，其启动参数和 API 与下面的推理服务不同。

## 运行服务端

```bash
./build/rwkv_lighting_cuda \
  --model-path /path/to/model.pth \
  --vocab-path /path/to/rwkv_vocab_v20230424.txt \
  --host 127.0.0.1 \
  --port 8000 \
  --chunk-size 128 \
  --chunk-load
```

`--chunk-size` 控制 prompt prefill 的分块大小，缺省为 `128`。
`--decode-batch-size` 控制连续批处理的活动解码行数，默认 `64`。详见[连续批处理](continuous-batching.zh-CN.md)。
`--state-db-path` 缺省为当前工作目录下的 `rwkv_sessions.db`。
W8A16 调优缓存属于服务实例本地的状态：除非显式传入 `--tune-cache`，否则它默认与
state 数据库存放在同一目录（同样是当前工作目录）。部署时请把缓存和 state 数据库放在
一起，或显式指定缓存路径。
`--chunk-load` 避免在 CUDA 上传前把完整 `.pth` 文件或完整大张量一次性读进主机内存。
它使用常驻的模型文件流和两块可复用的 32 MiB pinned 缓冲，让磁盘读取、CUDA 拷贝和
预处理三者重叠；每四个完整 transformer 层作为一个批次上传并完成定稿，减少加载期的
同步等待。在 Linux 上，每次读取后已消费的文件缓存页会被标记为可回收。省略该 flag 则
保持原来整文件加载的行为。
生成请求进入 FIFO 准入队列。服务端会根据空闲显存动态刷新可用的 prefill 批大小上限，
并在有容量时放行请求。`/v1/server/status` 会报告 `prefill_queue` 和所有
`active_requests`，同时保留 `active_request` 字段以兼容旧客户端。

服务端默认绑定 `127.0.0.1`。仅在你明确希望监听所有 IPv4 接口时才使用
`--host 0.0.0.0`。

<a id="mtp"></a>

## OpenMOSE MTP 推测解码（可选，CUDA）

AMD GPU 请参阅 [ROCm / HIP 启动示例](#mtp-hip)。

使用 [OpenMOSE 7.2B 权重](https://huggingface.co/OpenMOSE/RWKV7-MTP-Exp/tree/main/RWKV7-G1l-7.2B-20261031)
和对应的 RWKV7-G1l-7.2B-20261031 基模（`.pth` 或 W8A16 `.rwkvq`）。
单文件缺少基模标识时，加载器只能校验张量和架构，需自行确认基模版本。

CUDA 服务已内置原生 MTP，无需 LibTorch 或单独的编译开关。详见[模型架构、CUDA 实现与状态提交](mtp.zh-CN.md)。

**编译与验证**　从仓库根目录执行，替换两个文件路径。测试覆盖原生注意力、K=3 单行及批量稠密解码。检查三项均通过，缺少测试权重时可能显示跳过。

```bash
MODEL=/path/to/rwkv7-g1l-7.2b-20261031-ctx34304.pth
MTP=/path/to/7.2B_mtp.safetensors
cmake -S . -B build-mtp -DCMAKE_BUILD_TYPE=Release -DRWKV7_FAST_BUILD_TESTS=ON
cmake --build build-mtp --target rwkv_lighting_cuda rwkv_mtp_test rwkv_mtp_batch_test rwkv_mtp_attention_test -j 8
RWKV_TEST_MODEL_PATH="$MODEL" RWKV_TEST_MTP_PATH="$MTP" RWKV_GPU_EMBEDDING=1 \
  ctest --test-dir build-mtp -R '^rwkv_mtp(_attention|_batch)?_test$' --no-tests=error --output-on-failure
```

**启动服务**　在同一终端运行。环境变量只作用于本次启动。

```bash
RWKV_GPU_EMBEDDING=1 \
  ./build-mtp/rwkv_lighting_cuda --model-path "$MODEL" \
  --mtp-path "$MTP" --mtp-max-batch-size 32 --mtp-k 3 --mtp-stats \
  --vocab-path assets/rwkv_vocab_v20230424.txt --cmix-sparse off \
  --host 127.0.0.1 --port 18000 --state-db-path build-mtp/mtp.db
```

**验证请求**　在另一终端发送单行原始续写。以下示例为定长测试禁用了停止 token，可能产生重复文本。

```bash
curl -fsS http://127.0.0.1:18000/v1/batch/completions \
  -H 'Content-Type: application/json' \
  -d '{"contents":["English: Hello\n\nChinese:"],"max_tokens":256,"top_k":1,"alpha_presence":0,"alpha_frequency":0,"stop_tokens":[],"stream":false}'
```

在服务端查看加载日志和请求结束时的统计。以下为示例，实际命中次数随输入变化。

```text
[mtp] /path/to/7.2B_mtp.safetensors K=3 taps=9,19 target=G1l-7.2B-20261031
[mtp] sweeps=93 accepted=163 tokens=256 hits_by_depth=77,50,36 batch=1
```

本例中主模型前向 93 次，三个深度分别命中 77、50、36 次，共提交 93 + 163 = 256 个 token。平均每轮提交 2.75 个 token。计算实际加速比时，用相同设置下开启与关闭 MTP 的实测 tokens/s 相除。

- 仅在启动时传入 `--mtp-path "$MTP"` 才会加载草稿模型。省略即关闭，空路径、文件不存在或同时指定 `--wkv32` 会报错。动态加载的所有模型共用该配置，HTTP 无法覆盖。旧环境变量 `RWKV_MTP_PATH`、`RWKV_MTP_K`、`RWKV_MTP_STATS` 均已停用。
- `--mtp-max-batch-size` 默认 32，范围 1–128，含上限。按纯解码组当前活动行数判定。默认 32 行可用，33 行走普通解码，回落到 32 行可重新启用。它独立于调度上限 `--decode-batch-size`。测试 128 行要同时指定 `--decode-batch-size 128 --mtp-max-batch-size 128`，K=3 时仅 WKV 前缀就需 8 GiB。
- `--mtp-k` 默认 3，范围 1–8，仅前三个深度经过训练。保留 GPU embedding、FP16 WKV 和混合调度。混合 prefill、adapter 或 `RWKV_HYBRID_VARLEN=0` 走常规路径。组成员变化或缓存恢复后草稿滑窗从空开始。
- `--cmix-sparse on` 是默认 `no-fc` 的别名，日志显示 `cmix_sparse=no-fc`。稀疏派发取决于行数和权重类型。测试稠密基线时显式传 `--cmix-sparse off`。
- `--mtp-stats` 按连续解码段输出统计。两端每段均满足 `tokens = batch × sweeps + accepted`。预热也可能产生短日志。原采样器使用主模型全词表 logits，批量验证的浮点舍入差异可能改变接近并列时的结果。
- 开关 MTP 两组均可设置 `RWKV_DECODE_STATS=1`。用 `[decode-request]` 的总 tokens 除以总秒数，包含调度、分批结束及状态导出，不含 prefill。评估满批吞吐时，取 `[decode-window]` 中与目标批量相同的记录。每次组成员变化会重新计时，跳过前 16 次调度，按同步采样边界计数。同一批量有多个窗口时分别加总 token 数和秒数再相除。

**稠密回归**　下列测试在服务启动前执行。HIP 使用下方的设备环境并将 BUILD 改成 build-hip。两个 RWKV_TEST 变量只为测试程序提供权重。HTTP 测试会自行启停服务，检查默认 32/33、动态加载 2/3 和旧变量失效。显存充足时可将 `--default-limit` 换为 `--large` 测 128 行。

```bash
BUILD=build-mtp
export RWKV_TEST_MODEL_PATH="$MODEL" RWKV_TEST_MTP_PATH="$MTP"
export RWKV_GPU_EMBEDDING=1
"$BUILD/test/rwkv_mtp_batch_test" --default-limit
python3 test/e2e/mtp_cli_test.py --server "$BUILD/rwkv_lighting_cuda" --model "$MODEL" --mtp-path "$MTP"
```

<a id="strict-batch-parity"></a>

### CUDA 与 HIP 严格批量对齐

启动时加 `--strict-batch-parity`，对同一设备、同一构建、同一 WKV 精度下的未量化基模固定计算顺序。该选项同时适用于直接加载和动态加载。默认关闭，单独使用 `--cmix-sparse off` 仍走原来的快速稠密路径。严格模式自动关闭稀疏 FFN，显式传 `--cmix-sparse on` 或 `no-fc` 会报错。启动日志应显示 `cmix_sparse=off strict_batch_parity=on`。

设置 `BUILD=build-mtp` 或 `BUILD=build-hip`，并按对应后端的说明设置 GPU 环境和模型路径。严格模式可能降低吞吐。测试默认速度时省略这个开关。

```bash
"$BUILD/rwkv_lighting_cuda" --model-path "$MODEL" --strict-batch-parity \
  --vocab-path assets/rwkv_vocab_v20230424.txt --host 127.0.0.1 --port 18000
```

普通解码可以另加 `--wkv32`。测试 K=3 MTP 时改用 `--mtp-path "$MTP" --mtp-k 3`，保留 FP16 WKV。对齐目标是同一输入历史的主模型 logits。跨设备、跨精度、适配器和随机采样结果不在对齐范围内。

CUDA 为常规线性层和 FFN 上下投影固定 K 维切分及 FP32 求和顺序。HIP 使用固定 32 行的 hipBLAS 计算块，末块补零，禁用原子归约，并统一预填充、解码和验证的 LayerNorm 归约。两个后端在严格模式下对单行和多行 FP32 WKV 使用相同的状态更新顺序。

停服后运行以下实模测试。批量测试用同一条 16-token 提示，将 BS=4、8、16、32 的每一行与 BS=1 逐步比较。512 步包含预填充后的首个预测。每一步检查整个词表。MTP 测试需要草稿权重，严格模式要求相对 L2 误差为 0，`--default-limit` 抽查 32 行中的首、中、尾行。

```bash
cmake --build "$BUILD" --target rwkv_dense_projection_test rwkv_dense_batch_parity_test \
  rwkv_mtp_test rwkv_mtp_batch_test -j 8
export RWKV_TEST_MODEL_PATH="$MODEL" RWKV_TEST_MTP_PATH="$MTP"
"$BUILD/test/rwkv_dense_projection_test"
"$BUILD/test/rwkv_dense_batch_parity_test" 512
"$BUILD/test/rwkv_dense_batch_parity_test" --wkv32 512
"$BUILD/test/rwkv_mtp_test" --strict-batch-parity
"$BUILD/test/rwkv_mtp_batch_test" --strict-batch-parity --default-limit
```

<a id="mtp-hip"></a>

## ROCm / HIP 上的 OpenMOSE MTP

以下配置面向 MI250（gfx90a）。按实际设备修改 GPU 编号、架构和 ROCm 路径。与 CUDA 共用同一份 G1l 权重和 HTTP 协议。HIP 需要 `RWKV_HIP_GPU_EMB=1`，并保持 `RWKV_HIP_VARLEN` 和 `RWKV_HYBRID_VARLEN` 开启。

```bash
MODEL=/path/to/rwkv7-g1l-7.2b-20261031-ctx34304.pth
MTP=/path/to/7.2-mtp.safetensors
export HIP_VISIBLE_DEVICES=0 RWKV_HIP_GPU_EMB=1
export LD_LIBRARY_PATH="/opt/rocm/lib:/usr/local/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
cmake -S . -B build-hip -G Ninja -DRWKV_GPU_BACKEND=HIP -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CXX_COMPILER=/opt/rocm/llvm/bin/clang++ -DCMAKE_HIP_COMPILER=/opt/rocm/llvm/bin/clang++ \
  -DCMAKE_HIP_COMPILER_ROCM_ROOT=/opt/rocm -DCMAKE_HIP_ARCHITECTURES=gfx90a \
  -DCMAKE_PREFIX_PATH=/opt/rocm -DRWKV7_FAST_BUILD_TESTS=ON
cmake --build build-hip --target rwkv_lighting_cuda rwkv_mtp_attention_test rwkv_mtp_test rwkv_mtp_batch_test -j 8
RWKV_TEST_MODEL_PATH="$MODEL" RWKV_TEST_MTP_PATH="$MTP" \
  ctest --test-dir build-hip -R '^rwkv_mtp(_attention|_batch)?_test$' --no-tests=error --output-on-failure
./build-hip/rwkv_lighting_cuda --model-path "$MODEL" --chunk-load --cmix-sparse off \
  --mtp-path "$MTP" --mtp-max-batch-size 32 --mtp-k 3 --mtp-stats \
  --vocab-path assets/rwkv_vocab_v20230424.txt --host 127.0.0.1 --port 18000 \
  --state-db-path build-hip/mtp.db
```

复用[上面的单行请求和统计方法](#mtp)。改 K 后重启即可。日志中 `gpu_emb_mib=512` 表示该基模的 embedding 已驻留 GPU。`--cmix-sparse on` 在 MI250 上为 FP16 G1l 的普通 BSZ 1–8 和单序列 MTP K=1–8 启用稀疏 FFN 下投影。K=3 时，设置 `RWKV_HIP_GRAPH_LOG=1` 检查 `verify_rows=4`，用 `RWKV_HIP_DECODE_GRAPH=0` 对照关闭图的结果。详见[HIP 实现](mtp.zh-CN.md#hip)。

## Windows 运行

```powershell
cd .\build\bundle
$env:PATH = "$PWD\lib;$env:PATH"
.\rwkv_lighting_cuda.exe `
  --model-path C:\models\model.pth `
  --vocab-path .\rwkv_vocab_v20230424.txt `
  --host 127.0.0.1 `
  --port 8000
```

## 动态模型加载

默认情况下 `--model-path` 仍指向单个 `.pth` 或 `.rwkvq` 文件，原有单模型启动行为
不变。若要按需加载模型，把它改为目录并加上 `--enable-dynamic-loading`：

```bash
./build/rwkv_lighting_cuda \
  --model-path /path/to/models \
  --enable-dynamic-loading \
  --chunk-load \
  --vocab-path /path/to/rwkv_vocab_v20230424.txt
```

目录顶层 `.pth` 与 `.rwkvq` 文件会通过 `GET /v1/models` 暴露，去掉扩展名的文件名就是
模型 ID。响应会标出当前 `loaded` 的模型与所有 `available` 模型。显式加载或切换模型：

```bash
curl -sS -X POST "http://127.0.0.1:8000/v1/model/load" \
  -H "Content-Type: application/json" \
  --data '{"model":"rwkv7-g1i-7.2b-20260805-ctx16384"}'
```

推理请求始终使用已加载的模型：请求中的 `model` 字段仅为兼容 OpenAI 而保留，不会触发
加载或切换。并发推理共享该已加载模型。不同加载请求按 FIFO 排队；切换会等待在途推理
结束，从显存释放旧模型，然后加载所选模型。

## 独立 state 调优（CUDA）

在 `RWKV7_STATE_TUNING=ON`（CUDA 构建默认开启）时，独立的 `rwkv_state_tune` 二进制
只训练 `blocks.N.att.time_state`，输入是形如 `{"text":"..."}` 的 JSONL 行；
也可写成 `{"segments":[{"text":"...","train":false}, ...]}`，只对选定片段（例如 AI
回复）计算 loss：

```bash
./build/rwkv_state_tune \
  --model /path/to/model.pth \
  --data /path/to/train.jsonl \
  --output ./state_output \
  --ctx 512 \
  --chunk 128 \
  --epochs 1 \
  --max-steps 10000 \
  --lr 0.0005 \
  --lr-final 0.0005 \
  --warmup-steps 10 \
  --save-every 100 \
  --batch-size 8
```

训练使用独立的原生 BF16 backbone，不支持量化基模。超过 `--ctx` 个预测位置的行会被拒绝。`--chunk` 控制 checkpoint/recompute 长度并做反向 state
梯度传播。`--batch-size N` 在每次优化器更新中累积 N 条变长样本。checkpoint 只包含
state 张量，可直接上传到现有推理后端使用。掩码 `segments`
格式和实现细节见 [状态微调文档](../src/state_tuning/README.zh-CN.md)。

## MiSS adapter 训练与推理

同一个构建还会生成 `rwkv_miss_tune`。它冻结基模，只训练所选 attention 和 FFN
Linear 对应的 MiSS `D[out,rank]`，支持分块 state passing、梯度累积、可续训的周期
checkpoint，以及与训练 checkpoint 分离的推理导出：

```bash
./build/rwkv_miss_tune \
  --model /path/to/model.pth \
  --data /path/to/train.jsonl \
  --output ./miss_output \
  --vocab ./assets/rwkv_vocab_v20230424.txt \
  --rank 16 --alpha 16 --targets all \
  --ctx 4096 --chunk 1024 --batch-size 8 --epochs 1 \
  --lr 0.0001 --lr-final 0.00001 --warmup-steps 10 \
  --save-every 100 --wkv_tape
```

通过 `POST /v1/adapters` 上传或注册 `miss_output/adapter-final.pth`
（也可使用 checkpoint 的 `training.pth`），然后在生成请求中传入
`adapter_id`，并按需指定 `adapter_version` 或 `adapter_scale`。注册阶段只在 CPU
RAM 中校验和缓存；第一次请求时才把整个 adapter 一次性上传到 GPU。checkpoint
续训、推理包身份、缓存预算、性能分析和验收说明见
[MiSS 文档](../src/miss/README.zh-CN.md)。

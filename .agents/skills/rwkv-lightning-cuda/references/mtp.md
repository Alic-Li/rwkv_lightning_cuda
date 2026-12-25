# OpenMOSE MTP 推测解码

从仓库根目录按[运行指南](../../../../docs/run.zh-CN.md#mtp)编译、跑测试和发送批量请求。[架构与实现](../../../../docs/mtp.zh-CN.md)列出权重形状、前向公式、显存计算和拒绝示例。

## ROCm / HIP

按 [MI250 示例](../../../../docs/run.zh-CN.md#mtp-hip)独立构建，检查 `RWKV_GPU_BACKEND=HIP`、目标架构和动态库路径。用 `HIP_VISIBLE_DEVICES` 选择设备，设置 `RWKV_HIP_GPU_EMB=1`，确认日志中 `gpu_emb_mib=512`。排查未命中时同时检查 `RWKV_HIP_VARLEN` 与 `RWKV_HYBRID_VARLEN`。复用同一组测试，核对权重版本。同形状跨版本组合仅用于兼容性实验。

[HIP 实现](../../../../docs/mtp.zh-CN.md#hip)使用独立的 [HIP 草稿块](../../../../hip/modeling_rwkv7/mtp/drafter.hip)、[HIP 内核](../../../../hip/modeling_rwkv7/mtp/kernels.hip)和[验证器](../../../../hip/modeling_rwkv7/mtp/speculative_decode.hip)，公共自适应/复制/统计/Lease 逻辑位于 [mtp_adaptive.hpp](../../../../include/rwkv/runtime/mtp_adaptive.hpp)。注意 wave64 的 RoPE、纯 wave64 `__shfl_down` 的 `pick_confident` / `quantize_f16_to_i8_nk`、hipCUB 归约和 hipBLAS 分组矩阵乘法。多行验证直接保存 shift 及 WKV 前缀；`copy_prefix` 读取 `prefixes` 必须传入实际验证行数 `verified.rows` 作为层间步长覆盖（避免 `T < depth + 1` 时错位）。gfx90a 上按 `row_capacity` 预分配缓冲并通过 `seen_verify` 为全部 `verify_rows=1..9` 捕获 HIP Graph（`verify4` 特化 kernel 仍仅用于 `B=1 && T=4 && FP16 head`）。普通 BSZ 1–8 与单序列 K=1–8 共享稀疏 FFN 下投影（G1l 上限为 12 个实际计算行）。核查分桶与填充，避免把 K+1 个位置当成多请求 MTP。用 `RWKV_HIP_GRAPH_LOG=1` 检查 `verify_rows=1..9`，再用 `RWKV_HIP_DECODE_GRAPH=0` 复查稀疏测试。检查 HIP 构建没有引入 `cuda/` 或 `quant/gemmv/` 的源码或头文件，参见[量化算子边界](quantization.md)。状态复制查验证器中的 `copy_prefix`，加载问题查 [HIP 权重加载器](../../../../hip/modeling_rwkv7/mtp/weights.hip)。

## 启动和定位

1. CUDA 和 HIP 均支持 G1l、G1m、G1n 7.2B 同架构基模的 PTH、SB6 W4/W6 和 W8A16。`--mtp-path` 指向匹配基模的 safetensors。公开 OpenMOSE 权重配 G1l-20261031，G1n 配对应 checkpoint 训练的权重。有来源记录时，核对 `mtp.json` 的 `base_sha256` 与 `.rwkvq.source.json` 的 `source_sha256` 或原始 PTH 的 SHA-256。动态加载共享同一份启动配置，给不同模型做测试时隔离进程。
2. 保留 GPU embedding（CUDA 用 `RWKV_GPU_EMBEDDING=1`，HIP 用 `RWKV_HIP_GPU_EMB=1`）、FP16 WKV 和默认混合调度。加载日志应含 `[mtp]`、目标名、`taps=9,19` 和期望的 K。检查[加载入口](../../../../cuda/modeling_rwkv7/backend/lifecycle.cu)和[张量校验](../../../../cuda/modeling_rwkv7/mtp/weights.cu)定位启动失败。
3. 省略 `--mtp-path` 关闭。仅传阈值、K 或日志开关不会启用。旧的三个 MTP 环境变量已停用。检查[启动配置](../../../../include/rwkv/runtime/mtp_options.hpp)，`--mtp-k` 取 1–8，默认 6；`--mtp-min-confidence` 默认 0.4，`--mtp-copy-match` 默认 4（两者仅单路生效，多并发自动收紧到 `min(k, 3)`）。HTTP 无覆盖参数。内部开关：`RWKV_MTP_W8`（CUDA SM≥80 与 HIP `gfx90a` 默认开，`=0` 关）、`RWKV_MTP_SPARSE`（单路草稿 FFN 稀疏 down-projection，默认开，`=0` 关）、`RWKV_MTP_DRAFT_GRAPHS`（单路草稿 Graph，默认开，`=0` 关）、`RWKV_MTP_TRACE=1`（分深度/分宽度耗时）、`RWKV_MTP_COPY_INGEST=1`。
4. `--mtp-max-batch-size` 取 1–128，默认 32，含上限。检查 [step_hybrid](../../../../src/inference/engine_modules/hybrid.cpp) 和后端 `speculative_decoder`，沿 [sample_decode_rows](../../../../src/inference/engine_modules/decode.cpp) 核对采样与提交。组成员变化查 [slots.cpp](../../../../src/inference/engine_modules/slots.cpp) 的 `discard_draft` 调用。按当前纯解码组行数判断，独立于 `--decode-batch-size`。超过阈值、混合 prefill 或 adapter 走普通路径。成员变化、恢复会话或回落到阈值后草稿重新开始。单路解码器通过 [mtp_adaptive.hpp](../../../../include/rwkv/runtime/mtp_adaptive.hpp) 中的 `Lease` + `idle_mu` 跨请求复用以保持 Graph 地址稳定。测 128 行要将两个上限都设为 128，K=3 时 CUDA 的 WKV 增量占 640 MiB，HIP 的 WKV 快照占 8 GiB（多路按 `effective_depth` 分配，不受单路 copy 上限影响）。
5. 用 `--mtp-stats` 查看每段 `batch`、`hits_by_depth` 以及自适应模式下的 `[mtp-adaptive]`（配合 `RWKV_MTP_TRACE=1` 输出 `[mtp-trace]`），排除预热短记录。加载日志仅证明权重已加载。核对启动日志中的 `mtp`、`mtp_max_batch_size`、`mtp_k`、`mtp_min_confidence`、`mtp_copy_match`、`mtp_stats` 以及 `[mtp]` 行中的 `w8=` / `sparse=`。

## 审查架构和实现

- 按实际输出头确认 `head=FP16`、`head=SB6-W4`、`head=SB6-W6` 或 `head=W8A16`。量化基模可以保留浮点头。加载时只把选中的 16384 行展开为 FP16 草稿头，主头保持原格式。对照 [CUDA](../../../../cuda/modeling_rwkv7/mtp/weights.cu) 和 [HIP](../../../../hip/modeling_rwkv7/mtp/weights.hip) 的行索引和舍入。
- [草稿块](../../../../cuda/modeling_rwkv7/mtp/drafter.cu)与[独立内核](../../../../cuda/modeling_rwkv7/mtp/kernels.cu)首个深度按 final、层 9、层 19 融合三路 4096 维特征。若上一轮验证宽度为 T、命中 a 个候选，实际更新 a+1 行，批量特征平面步长为 B×T×4096。后续深度共享权重，隔离推测 shift。检查 16384 行草稿头的索引映射，主采样仍用 65536 个 logits。W8 草稿默认在 SM≥80 开启（`value` 存为 `KN` 以复用单路稀疏 kernel）。
- [原生注意力](../../../../cuda/modeling_rwkv7/mtp/attention.cu)为 16Q/4KV、头宽 128，前 32 维 RoPE。检查 512 可见位置与 520 物理槽的区别、分组布局、未来行掩码及拒绝后的覆盖。复用 CUDA、CUB 和 cuBLAS。
- [验证与提交](../../../../cuda/modeling_rwkv7/mtp/speculative_decode.cu)首次每行只处理一个 token，之后每行验证 K+1 个位置。逐次核对 cursor、活动槽、两路 shift、WKV、elapsed 和对应行 logits。拒绝后从最后提交的状态继续。改[主模型前向](../../../../cuda/modeling_rwkv7/forward/forward.cu)时同步检查 CUDA Graph 键的验证输出地址和 FP16 WKV 增量重放的逐步舍入。

## 回归和吞吐

- 按运行指南用 `RWKV_TEST_MODEL_PATH`、`RWKV_TEST_MTP_PATH` 给测试程序传权重。两端跑 `ctest --test-dir "$BUILD" -R '^rwkv_mtp(_attention|_batch)?_test$' --no-tests=error -V`，确认三项通过，无返回 77 跳过。此筛选固定 K=3，排除额外的深度和稀疏测试。
- 对照[注意力 CPU 参考](../../../../test/kernels/mtp_attention_test.cpp)、[单行](../../../../test/inference/mtp_test.cpp)及[批量](../../../../test/inference/mtp_batch_test.cpp)测试。FP16 WKV，稠密 FFN，确认逐步全词表相对 L2 小于 0.01，命中、拒绝及各槽 elapsed 正确。批量默认 3 行，`--default-limit` 测 32 行，`--large` 测 128 行。后两种只对首、中、尾行比较 logits。
- [HTTP 回归](../../../../test/e2e/mtp_cli_test.py)检查旧变量失效、无路径关闭、32/33 分界和动态加载 2/3 分界。精度实验两端显式传 `--cmix-sparse off` 并核对启动日志。稀疏吞吐另测。
- 逐档测试 W4/W6/W8 时，分别对照同一个归档关闭 MTP 的结果。K=1、2、3 分开记录，报告设备、基模和草稿版本、批量与每档绝对吞吐。参考 [G1n 单路 CUDA 实测](../../../../docs/benchmark.zh-CN.md#mtp-g1n)与[自适应 + W8/稀疏 CUDA & HIP 实测](../../../../docs/benchmark.zh-CN.md#mtp-adaptive)，在目标设备上重新选 K。
- 同一二进制、基模、提示、缓存和采样，分别省略与传入 `--mtp-path`。每行长解码（例如 1024 token），预热后重复。两组都开 `RWKV_DECODE_STATS=1`，按 `[decode-request]` 的总 token 除以总秒数，计算开启与关闭的吞吐比。另按 `[decode-window]` 筛选满批稳态，避免缩批干扰。交点附近加密测试。分段核对 `tokens=batch×sweeps+accepted`、`accepted=sum(hits_by_depth)`，命中率不能代替实测速比。

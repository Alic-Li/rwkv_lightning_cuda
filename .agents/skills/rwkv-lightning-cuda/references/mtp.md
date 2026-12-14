# OpenMOSE MTP 推测解码

从仓库根目录按[运行指南](../../../../docs/run.zh-CN.md#mtp)编译、跑测试和发送单行请求。[架构与实现](../../../../docs/mtp.zh-CN.md)列出权重形状、前向公式、显存计算和拒绝示例。

## ROCm / HIP

按 [MI250 示例](../../../../docs/run.zh-CN.md#mtp-hip)独立构建，检查 `RWKV_GPU_BACKEND=HIP`、目标架构和动态库路径。用 `HIP_VISIBLE_DEVICES` 选择设备，设置 `RWKV_HIP_GPU_EMB=1`，确认日志中 `gpu_emb_mib=512`。排查未命中时同时检查 `RWKV_HIP_VARLEN` 与 `RWKV_HYBRID_VARLEN`。复用同一组测试，区分同版本 G1l 验证与其他同形状基模的兼容性实验。

[HIP 实现](../../../../docs/mtp.zh-CN.md#hip)使用独立的 [HIP 草稿块](../../../../hip/modeling_rwkv7/mtp/drafter.hip)和[验证器](../../../../hip/modeling_rwkv7/mtp/speculative_decode.hip)，注意 wave64 的 RoPE、hipCUB 归约和 hipBLAS 分组矩阵乘法。多行验证直接保存 shift 及 WKV 前缀。gfx90a 上 FP16 G1l 的四行验证默认尝试 HIP Graph，普通 BSZ 1–8 与单序列 K=1–8 共享稀疏 FFN 下投影（G1l 上限为 12 个实际计算行）。核查分桶与填充，避免把 K+1 个位置当成多请求 MTP。先运行 `ctest --test-dir build-hip -R "^rwkv_mtp.*_test$" --no-tests=error --output-on-failure`，确认模型测试未跳过。用 `RWKV_HIP_GRAPH_LOG=1` 检查 `verify_rows=4`，再用 `RWKV_HIP_DECODE_GRAPH=0` 复查稀疏测试。检查 HIP 构建没有引入 `cuda/` 的源码或头文件。状态复制查验证器中的 `copy_prefix`，加载问题查 [HIP 权重加载器](../../../../hip/modeling_rwkv7/mtp/weights.hip)。

## 启动和定位

1. 使用同版本 RWKV7-G1l-7.2B-20261031 基模和 OpenMOSE sidecar。基模为 PTH 或 W8A16，`RWKV_MTP_PATH` 指向单个 safetensors 文件。形状一致不能证明版本匹配。动态加载共享进程环境，给不同模型做测试时隔离进程。
2. 保留 GPU embedding（CUDA 用 `RWKV_GPU_EMBEDDING=1`，HIP 用 `RWKV_HIP_GPU_EMB=1`）、FP16 WKV 和默认混合调度。加载日志应含 `[mtp]`、目标名、`taps=9,19` 和期望的 K。检查[加载入口](../../../../cuda/modeling_rwkv7/backend/lifecycle.cu)和[张量校验](../../../../cuda/modeling_rwkv7/mtp/weights.cu)定位启动失败。
3. `RWKV_MTP_K` 为 1–8，默认 3。改值后重启同一二进制，HTTP 无覆盖参数。关闭时取消设置 `RWKV_MTP_PATH`，不要填 off 或 K=0。环境变量尽量只作用于当前命令。
4. 用 `RWKV_MTP_STATS=1` 查看真实请求结束时的 `hits_by_depth`，排除预热短记录。只有加载日志时查[调度器](../../../../src/inference/rwkv_inference_engine.cpp)的 `step_hybrid`、`picked.empty()`、`single_base`。确认未设 `RWKV_HYBRID_VARLEN=0`，没有并发多行、混合 prefill 或 adapter。恢复会话和重新进入单行路径时草稿历史从空开始。

## 审查架构和实现

- [草稿块](../../../../cuda/modeling_rwkv7/mtp/drafter.cu)首个深度按 final、层 9、层 19 融合三路 4096 维特征。若上一轮验证宽度为 T、命中 a 个候选，实际更新 a+1 行，特征平面步长仍为 T×4096。后续深度共享权重，隔离推测 shift。检查 16384 行草稿头的索引映射，主采样仍用 65536 个 logits。
- [原生注意力](../../../../cuda/modeling_rwkv7/mtp/attention.cu)为 16Q/4KV、头宽 128，前 32 维 RoPE。检查 512 可见位置与 520 物理槽的区别、分组布局、未来行掩码及拒绝后的覆盖。复用 CUDA、CUB 和 cuBLAS。
- [验证与提交](../../../../cuda/modeling_rwkv7/mtp/speculative_decode.cu)首次只处理一个 token，之后验证一条 K+1 长的序列。逐次核对 cursor、活动槽、两路 shift、WKV、elapsed 和对应行 logits。拒绝后从最后提交的状态继续。改[主模型前向](../../../../cuda/modeling_rwkv7/forward/forward.cu)时同步检查 CUDA Graph 键的验证输出地址和 FP16 WKV 前缀快照。

## 回归和吞吐

- 构建 `rwkv_mtp_attention_test` 与 `rwkv_mtp_test`。按运行指南传入两个权重路径和 K=3，确认三项 CTest 都通过。`rwkv_mtp_k6_test` 由 CTest 覆盖 K=6，复用同一可执行文件。返回 77 表示跳过。对照[注意力 CPU 参考](../../../../test/kernels/mtp_attention_test.cpp)与[逐步 logits 测试](../../../../test/inference/mtp_test.cpp)判断失败位于注意力还是状态提交。
- 单独跑 HTTP 稀疏测试。要求 `--cmix-sparse on` 时核对日志 `cmix_sparse=no-fc`，关闭 MTP、K=3、K=6 三组都用同一设置。复现稠密字符串或吞吐基线时取消设置 `RWKV_MTP_PATH` 并显式传 `--cmix-sparse off`。
- 固定提示、缓存、采样、请求并发和输出长度。预热后重复测量，注明计时范围和实际生成长度。报告各组 tokens/s 中位数及相对关闭组的比值。核对 `tokens=sweeps+accepted`、`accepted=sum(hits_by_depth)`。每轮 token 数衡量复用程度，不能代替实测加速比。检查深度 4–6 的边际命中，避免重复结束符夸大收益。

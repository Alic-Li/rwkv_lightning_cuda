# 量化与合模

| 目标 | 流程 |
| --- | --- |
| W8A16 | 按 [量化指南](../../../../quant/README.zh-CN.md) 运行 `rwkv_quantize input.pth output.w8a16.rwkvq`。适用于 CUDA 和 HIP 推理。复测时记录 W8 调优缓存、设备、是否 retune 和预热。 |
| SB6 W4/W6 | 按 [校准工具](../../../../tools/calibration/README.md) 收集 activation 统计、选策略并导出。编码和兼容性见 [SB6 格式](../../../../quant/SB6.md)。当前 CUDA 推理支持该格式，HIP 量化推理范围见 [HIP W8A16 文档](../../../../hip/doc/quantization/w8a16.zh-CN.md)。 |
| 合模 PTH | 使用 [rwkv_peft_weight_merge](../../../../docs/peft-weight-merge.zh-CN.md)。核对未量化基模 SHA-256、adapter 方法、版本与 scale。 |
| 一步合模并导出 W8 | 用 `rwkv_quantize --adapter` 走 [一步合模流程](../../../../quant/README.zh-CN.md)。校准导出场景先合模到 PTH，再基于合模权重完成校准和导出。 |

保留常规导出生成的 `.rwkvq.source.json` 与对应权重，运行时靠它校验来源 adapter。合模量化的产物按文档处理来源身份。遇到不兼容文件时，先查容器版本、tensor dtype、矩阵形状、源权重摘要和后端能力。退役格式从来源 PTH 重新导出，具体版本和 dtype 由格式文档确认。

## 开发位置

- [quant/modeling/](../../../../quant/modeling/) 负责格式、导出与读取，[quant/gemmv/](../../../../quant/gemmv/) 负责 CUDA 量化算子。
- [CUDA 权重布局与调优](../../../../cuda/modeling_rwkv7/quantization/)、[CUDA 权重加载](../../../../cuda/modeling_rwkv7/weights/) 和 [HIP 权重加载](../../../../hip/modeling_rwkv7/weights/) 负责 GPU 上的使用。上层 dispatch 查对应后端的 linear/forward 模块。
- [PEFT 合模](../../../../src/io/peft_merge.cpp) 与 [指纹工具](../../../../src/io/fingerprint.cpp) 覆盖基模身份与合模逻辑。[校准代码和配置](../../../../tools/calibration/) 与推理运行时有各自验证入口。

## 验证

- 导出或格式改动检查 archive、元数据、旧格式拒绝和导出后加载。合模改动验证分步与一步导出的预期等价及 base SHA 校验。算子改动选 W8、SB6 或 HIP 对应 CTest，名称见 [test/CMakeLists.txt](../../../../test/CMakeLists.txt)。
- 质量按 [量化验证报告](../../../../quant/VALIDATION.zh-CN.md) 复测。用同来源浮点基线、固定评测 token 与 teacher-forcing logits 比较 PPL、RMSE 和 top-1。测速分别记录 prefill、decode、权重体积与显存口径。自由续写字符串对齐用仓库 E2E 流程。
- [统一验证脚本](../../../../tools/validate_quantization.py) 以及 [C++ 模型验证](../../../../tools/validate_quantized.cpp) 提供复现入口。校准、质量评测和性能压测的配置与原始结果保留在各自输出目录。

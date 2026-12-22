# CUDA 与 HIP 采样对照

[English](sampling.md) · [HTTP 生成参数](../rwkv_lightning_api_doc.md#4-通用生成参数)

[CUDA](../src/utils/sampling.cu) 与 [HIP](../hip/sampling.hip) 各自使用同目录的 `sampling.h`，通过[逐行采样入口](../src/inference/rwkv_sampler.cpp)接入推理服务。两端都不依赖 libtorch。参考实现固定为 BlinkDL/Albatross 的 [采样函数](https://github.com/BlinkDL/Albatross/blob/545dd1870ea6cf424d7f7d4da16b7f87491405db/faster3a_2607/app4b.py#L327-L343) 和 [FP16 惩罚更新](https://github.com/BlinkDL/Albatross/blob/545dd1870ea6cf424d7f7d4da16b7f87491405db/faster3a_2607/app4b.py#L533-L556)。

## 每一步如何选词

1. 对每个 token 先减去 `alpha_frequency × count`，再减去固定的出现惩罚。每次减法分别舍入到 FP16。提示词不计入这两项历史。
2. 在调整后的 logits 上选 Top-K，对候选按温度缩放后计算 softmax。按概率降序保留累计概率首次达到 Top-P 的完整前缀。用随机数乘以该前缀的概率总和，在累计分布中查找第一个达到该值的 token。
3. 更新[两项 FP16 历史](../include/rwkv/inference/sampling_history.hpp)。所有计数乘以 `alpha_decay` 并舍入，选中项再加 1 并舍入。将该项的出现惩罚设为 `alpha_presence`。只有计数衰减，首次出现就同时计入两项。

`temperature <= 0`、`top_k = 1` 或 `top_p <= 0` 使用贪心解码，不消耗随机数。正温度最低按 0.2 处理。默认 Top-K 为 500，非正值使用全词表。原生实现同分时优先较小的 token ID。

## 复现实模长解码

在仓库根目录使用已启用 `RWKV7_FAST_BUILD_TESTS=ON` 的 Release 构建。指定同一份权重和上游源码。每组记录约 6 GiB，保留两组需超过 12 GiB 可用空间。只在离线对照环境安装 NumPy 和支持对应 GPU 的 PyTorch。ROCm 若找不到运行库，可在当前终端设置 `LD_LIBRARY_PATH=/opt/rocm/lib:$LD_LIBRARY_PATH`。

```bash
set -e
BUILD_DIR=build
MODEL=/path/to/rwkv7-g1l-7.2b-20261031-ctx34304.pth
RUN=$(mktemp -d "$BUILD_DIR/sampler.XXXXXX")
curl -fsSL https://raw.githubusercontent.com/BlinkDL/Albatross/545dd1870ea6cf424d7f7d4da16b7f87491405db/faster3a_2607/app4b.py -o "$RUN/app4b.py"
cmake --build "$BUILD_DIR" --target rwkv_sampler_test rwkv_inference_engine_test rwkv_sampler_trace
ctest --test-dir "$BUILD_DIR" -R '^rwkv_(sampler|inference_engine)_test$' --output-on-failure
for profile in default strong; do
  "$BUILD_DIR/test/rwkv_sampler_trace" "$MODEL" "$profile" "$RUN/$profile.bin"
  python3 test/inference/check_albatross.py "$RUN/app4b.py" "$RUN/$profile.bin"
done
```

[记录程序](../test/inference/sampler_trace.cu)使用单行 FP16 模型和 FP16 WKV，关闭稀疏 FFN 与 MTP。将仓库的 `README_zh.md` 循环填充并追加中文技术报告请求，按 1,024 个 token 分块预填充 24,576 个 token。固定原生 Philox 种子 123456，连续解码 8,192 步，遇到停止 token 仍继续。每步保存 65,536 个原始 logits、两项历史、Top-K 相对权重、实际抽样值和选中 ID。

[PyTorch 检查器](../test/inference/check_albatross.py)校验上游源码的 SHA-256，仅提取采样函数，传入记录的随机数并读出中间值。它从零独立维护 FP16 历史，用参考选词更新计数。对原生权重按降序重建分布，同分按 ID 升序，以双精度归一化。选词、全部历史、Top-K 集合、Top-P 截止位置和保留项顺序须完全一致。softmax、累计分布（CDF）和截断后概率的最大绝对误差均须小于 `1e-5`。

## 合并内核后复测

2026-12-22，模型 `rwkv7-g1l-7.2b-20261031-ctx34304.pth`。两组温度均为 1，Top-K 均为 500。以下数值按 `top_p / alpha_presence / alpha_frequency / alpha_decay` 排列。

- `default` 使用服务默认值 `0.5 / 1 / 0.1 / 0.99`。
- `strong` 使用 `0.75 / 0.5 / 0.8 / 0.996`。

| 设备与 PyTorch | 组别 | 选词一致 | softmax 最大绝对误差 | CDF 最大绝对误差 | 截断后概率最大绝对误差 |
|---|---|---:|---:|---:|---:|
| RTX PRO 6000 Blackwell · 2.14.0+cu130 | `default` | 8192/8192 | 5.091e-07 | 9.839e-07 | 9.005e-08 |
| RTX PRO 6000 Blackwell · 2.14.0+cu130 | `strong` | 8192/8192 | 5.419e-07 | 9.831e-07 | 1.394e-07 |
| MI250 · 2.15.0+rocm10.0 | `default` | 8192/8192 | 4.339e-07 | 8.755e-07 | 7.763e-08 |
| MI250 · 2.15.0+rocm10.0 | `strong` | 8192/8192 | 3.664e-07 | 7.153e-07 | 1.373e-07 |

四组的出现记录和频次计数最大绝对误差均为 0，Top-K 集合、Top-P 截止位置与保留项顺序全部一致。每个后端都将自己的模型输出与抽样值交给 Albatross。这个测试验证相同输入下的采样行为，不能据此推断独立随机数流、不同模型前向或其他版本的同分排序会生成完全相同的文本。

复测使用以下文件的 SHA-256。修改提示词来源会改变实际输入。

```text
ce81c2d568bc9fc8c9f7b8ddb47da070d88bf179827b311f221e1e6c5148af91  rwkv7-g1l-7.2b-20261031-ctx34304.pth
e6dee3d4e31b4d5c40ac99508ac6c701ceef4bed681bf2167ce9a908552bca89  assets/rwkv_vocab_v20230424.txt
42c7765c7389fbba941d3166693a8ade3fcef1864d990d7681769039de246e43  README_zh.md
```

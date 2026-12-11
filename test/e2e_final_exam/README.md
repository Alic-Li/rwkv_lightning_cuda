# RWKV 7.2B 端到端验收

使用 `rwkv7-g1m-7.2b-20261130-ctx65536.pth` 和仓库的 RWKV 词表，在 CUDA 上跑原始训练数据、原始字符串续写和 batch 压测。脚本需要已编译的 `rwkv_state_tune`、`rwkv_lighting_cuda` 和 Python 3.9+ 标准库。默认按训练、推理的顺序使用 GPU，并在本机随机端口启动独立 HTTP 服务。

从仓库根目录运行。每次为 `--output` 提供一个新目录。

```bash
MODEL=/mnt/nvme0n1/rwkv7-g1m-7.2b-20261130-ctx65536.pth
python3 test/e2e_final_exam/run.py --model "$MODEL" --output build/final-exam-full --full-training
```

省略 `--full-training` 时先用两条样本跑 1 个训练步。可以用 `--mode train`、`--mode inference` 或 `--mode bench` 分别运行，也可以用 `--build <目录>` 验证另一套编译产物。训练日志、PTH、HTTP/SSE 原始响应、`report.json` 和 `batch_benchmark.json` 都在指定的输出目录。

## 验收内容

| 场景 | 验证 |
| --- | --- |
| BF16 state tuning | `train_segments.jsonl` 保留 128 条原始 JSONL，含 106 条 SFT 和 22 条 Reverse-KL。第一批各覆盖一条。训练启用双 lane packed micro-batch，核对更新步数、有限 loss、有效监督 token 数和 32 个 BF16 state 张量。最终 state 与同一步的定期快照逐张量一致。 |
| 训练到部署 | 通过 `/v1/state/upload` 上传真实训练产物，用其 `state_id` 对原始字符串续写，核对它改变了基础模型在该样本上的续写，并逐字比较 SSE 和非流式输出。 |
| 字符串对齐 | `continuations.json` 保存 6 条实际生成结果，含中文技术问答、代码缩进、英译中、工具调用和两条真实训练 prompt。最长输入 13,696 token。逐条比对完整字符串、prompt token 数和结束原因，再用混合 batch 的非流式和 SSE 复核。验证一个 batch 行命中 `</tool_call>` 后，另一行继续生成。 |
| Batch 压测 | 运行 1 请求 × 1 行、1 × 24、4 × 8 和含 1,484-token 输入的 4 × 4，每行最多生成 64 token，每组预热后默认测 3 轮。核对每行的基线字符串前缀、索引和结束事件，验证并发 SSE 流重叠、请求的 state 容量超过整卡显存时返回 HTTP 400、每轮结束后请求与准入占用清零。 |

**bsz=1 验收要求**：单行吞吐和字符串续写对齐必须走稠密 FFN（Cmix）。启动服务时显式传入 `--cmix-sparse off`，并确认启动日志显示 `cmix_sparse=off`。`run.py` 已设置该参数。稀疏 FFN 路径可能让贪心续写分叉，测试该路径时应单独记录吞吐和字符串结果。下表的 **105.0 tok/s** 是稠密路径下 1 请求 × 1 行、每轮生成 64 token 的三轮端到端吞吐中位数。

压测记录服务端生成 token 计数、端到端 tok/s、各请求首个文本片段延迟与完成延迟，以及观测到的活动请求数、排队数、准入保留行数和轮次前后的空闲显存。显存读数包含全卡上其他进程的影响。默认 decode 槽位为 16，24 行场景覆盖单个请求超过槽位上限的调度。状态接口的 `hard_max_bsz` 是按默认 prefill 分块计算的启动参考值，实际准入使用该请求的 prompt 长度和运行时可用显存。64-token 输出与串行预热结果出现分叉时，报告会写入首个差异的字符位置和两段后续字符串。

## 样本来源和基线

- `training_fixture.json` 记录原数据 SHA-256、抽样种子和源文件行号。每个训练目标先取所有 segment 的 UTF-8 总字节数最短的一行作为短测入口，再用同一固定种子分层抽样，剩余样本按原文件行号排序。源数据共 1,280 行。
- `continuation_cases.json` 保存 4 条可直接发送的字符串和 2 个训练 fixture 行号。训练 prompt 取对应行的第一个未监督 segment。历史开发对话提供了长 prefill、并发准入和显存观测的测试场景。
- `continuations.json` 记录模型文件与词表的 SHA-256、服务二进制和源码版本、启动参数及贪心采样参数。实测环境为 NVIDIA RTX PRO 6000 Blackwell Workstation Edition，CUDA 驱动 620.73.04，FP16 推理 I/O、FP32 WKV state、dense Cmix，关闭 prefix cache。字符串逐字匹配，包括空格、换行和标点。该基线衡量这套配置下的输出回归，精度验证单位为解码字符串。
- 需要录制新基线时，用 `--mode capture` 指向新的输出目录。它会生成一份待审阅的 `continuations.json`，常规验收仍读取本目录中的基线。

## 2026-12-11 实测结果

完整验收通过。训练读取 128 行，完成 16 次更新，累计监督 43,792 个 token。导出的 state 通过 HTTP 上传，使真实训练 prompt 的续写发生变化，SSE 与非流式文本一致。6 条基础模型续写全部逐字通过。

| 请求数 × 每请求行数 | 中位吞吐量（tok/s） | 首段文本延迟中位数（ms） | 超出基线前缀后的分叉行数 |
| --- | ---: | ---: | ---: |
| 1 × 1 | 105.0 | 12.9 | 0 / 3 |
| 1 × 24 | 1,079.0 | 73.5 | 0 / 72 |
| 4 × 8 | 1,354.0 | 482.4 | 8 / 96 |
| 4 × 4（混合 prefill） | 772.2 | 551.6 | 5 / 48 |

13 次分叉都来自同一条英译中样例，首个差异的字符索引为 153（从 0 开始）。两组并发在首轮结束时分别少了 524 MiB 和 80 MiB 空闲显存，后两轮的轮次前后读数稳定。所有轮次结束后活动请求和准入占用均为零。3,041 行的超容量请求返回 HTTP 400，响应中的运行时上限为 2,231 行。

# Single-node multi-GPU training with NCCL or RCCL

[简体中文](NCCL_DP.md) · [BF16 training](README.md)

Linux builds can provide `rwkv_state_tune_dp` (Adam or Muon), `rwkv_miss_tune_dp` (Adam) and `rwkv_nora_tune_dp` (Adam). The backends use NCCL on CUDA and RCCL on HIP.

Linux CUDA also supports [`rwkv_mtp_train_dp`](../mtp_train/README.md#多卡数据并行) for fine-tuning an MTP drafter with a frozen teacher. Each depth uses its own global target count.

## Build

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=89 -DRWKV_NCCL_DP=ON
cmake --build build -j --target rwkv_state_tune_dp rwkv_miss_tune_dp rwkv_nora_tune_dp rwkv_mtp_train_dp

cmake -S . -B build-hip -G Ninja -DRWKV_GPU_BACKEND=HIP \
  -DCMAKE_BUILD_TYPE=Release -DRWKV_NCCL_DP=ON
cmake --build build-hip -j --target rwkv_state_tune_dp rwkv_miss_tune_dp rwkv_nora_tune_dp
```

Set the CUDA architecture for the deployment GPU. Install the matching NCCL or RCCL development package. CMake accepts `NCCL_ROOT`, `NCCL_INCLUDE_DIR` and `NCCL_LIBRARY` for custom NCCL installations, or `rccl_DIR` for RCCL. The default `RWKV_NCCL_DP=AUTO` adds the targets when the library is found. `ON` requires the dependency. `OFF` disables the multi-GPU targets.

## Launch four workers

```bash
./build/rwkv_nora_tune_dp --model /path/to/model.pth \
  --vocab assets/rwkv_vocab_v20230424.txt --data /path/to/train.jsonl \
  --output nora-dp-output --targets all --ctx 16384 --chunk 512 \
  --batch-size 32 --micro-bsz 6 --devices 0,1,2,3 \
  --warmup-steps 10 --save-every 186 --rank 16 --alpha 16 \
  --lr 0.00002 --lr-final 0.000002 --gemm-mode bf16
```

`--devices` lists distinct visible logical devices and defaults to `0`. `--batch-size` is the global sample count per update. `--micro-bsz` controls packed work per device. The default is one epoch. Use the MiSS executable with the corresponding adapter settings. The State executable accepts State optimization settings in place of adapter rank, alpha and target options.

Use `--dp-partition` to select how each global batch is assigned to ranks.

| Mode | Assignment |
| --- | --- |
| `packed_cost_v1` (default) | Estimate packed chunk cost and adapt to observed rank speeds. |
| `balanced_tokens_v1` | Balance the sum of input lengths, including masked prompt tokens. Each rank can receive a different number of samples. |
| `balanced_count_v1` | Balance input lengths with each rank receiving either floor or ceil of the global batch size divided by the number of ranks. |

The token-based modes target homogeneous devices. They preserve the global samples and supervision mask. Grouping different samples changes micro-batch shapes, peak memory and floating-point accumulation order. Use `--dp-profile` to compare wait time and peak usage on your dataset.

## Multi-node DP (TCP rendezvous)

The same `_dp` executables scale across nodes (CUDA/NCCL and HIP/RCCL) by setting `RWKV_DP_NUM_NODES`, `RWKV_DP_NODE_RANK` (`0` on master, `1..N-1` on workers), and `RWKV_DP_MASTER_ADDR=<master_ip>:<port>`. Optional tuning flags: `RWKV_DP_BF16_ALLREDUCE=1` (default `0`, FP32 reduction; opt-in 32 MiB chunked BF16 AllReduce for bandwidth-limited Ethernet) and `RWKV_DP_ASYNC_ALLREDUCE=1` (default `0`; opt-in 4-layer async AllReduce overlap). See [HIP backend docs](../../hip/doc/backend/README.md) for MI250/CDNA2 examples.

## Updates, recovery and profiling

Each worker holds the frozen model and an optimizer replica. Samples are assigned based on token count and packed chunk cost. Empty ranks contribute zero. Gradients are normalized by the global count of trained tokens, then summed in FP32 across ranks. All ranks apply the update. Rank 0 writes the outputs.

MiSS and NoRA resume with `--resume checkpoint-N`. Resume checks world size, packing and GEMM configuration. State exports contain the state tensors for inference. If any worker fails or the launcher receives SIGINT/SIGTERM, the launcher stops and reaps the workers.

Offline MiSS and NoRA checkpoints record the gradient clipping threshold and whether fast NoRA or BF16 gradient reduction was enabled. Resume with the same settings. Older checkpoints omit these fields and are interpreted as clipping at 1.0 with both reduced-precision modes off. For older runs, check the original command and environment before resuming.

The trainer reserves chunk-boundary checkpoints using the configured context and reuses them. Memory also depends on the frozen model and per-lane activations. Use `--dp-profile` for per-rank samples, tokens, compute time, reduction wait and memory. Reduction wait includes time spent waiting for other ranks.

```bash
python tools/check_nccl_dp.py --build build \
  --work /tmp/rwkv-dp-qa-new --devices 0,1,2,3
```

The test driver needs PyTorch and a fresh work directory. It compares single-device and multi-device training, exercises masked and ragged batches, checks adapter resume, and checks cleanup after errors and cancellation. The driver also accepts `--host`, `--remote-work` and `--ssh-socket` when the test binaries run on a remote machine.

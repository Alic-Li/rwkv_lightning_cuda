# Wave G · RTX PRO 6000 Blackwell

**Final build on this host.** The kernel journal stayed at **1,293 → 1,293 Xid lines** throughout verification. All 28 requested sweeps and ten additional eager sweeps completed. All 20 replay jobs were bitwise exact. Across the standard four-configuration comparison, Vulkan matched 99.55% of CUDA greedy choices. See [stress](#stress), [four configurations](#four-configurations), [logits](#logits-against-release-cuda), [throughput](#release-throughput) and [sampling](#albatross-sampling).

## Xid 13 investigation

**The reproducible trigger was the compute command buffer recording mode on NVIDIA 620.73.04.** The [runtime](../modeling_rwkv7/backend/runtime_compat.cpp) now selects `VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT` by default on discrete NVIDIA devices with cooperative matrix 2 enabled. This replaces `ONE_TIME_SUBMIT` on eager stream slots and zero usage flags on captured compute buffers. It preserves fence waits, transfer preparation, shader selection, partial layouts and reduction order. No concurrent resubmission was added. Other devices and tiers keep their existing defaults. An explicit `RWKV_VULKAN_SIMULTANEOUS_USE=0` disables this workaround and can reproduce the fault.

The exact driver instruction and internal allocation responsible remain unconfirmed. The observed failure was an invalid GPU write. Evidence points to driver-managed memory, possibly local-memory backing, but the checkpoint data cannot prove a spill instruction. A [separate Windows Blackwell investigation](https://forums.developer.nvidia.com/t/386405) found spill-store faults. Here, omitting the explicit pipeline robustness controls still resulted in device loss. That experiment did not force robust physical address access. [Wave 47](WAVE47.md) previously measured a large sustained slowdown with the original recording flags.

### Controls before the fix

All runs selected only the NVIDIA ICD, device 0, integrated GPUs disabled. The repro used `rwkv_model_bench` with three consecutive copies of `8,12,64,96,128,160,192,193,224,256` in one `--batches` argument. Each batch creates fresh state and logits, runs a 32-token prompt and then 13 decode steps. Each CMix mode starts a separate process. A failing process stopped its series. A batch listed as failing is the first uncompleted batch. Counts are kernel journal **lines containing Xid**, including per-SM records. Each failed row is one process.

| Release control | Graphs | Simultaneous use | CMix | Completed | First failure | Xid lines before → after |
| --- | --- | --- | --- | ---: | --- | --- |
| ef5dc70 | on | off | off / no-fc | 30 + 30 | none | 979 → 979 |
| 3587699 | on | off | off | 23 | pass 3 B96 | 979 → 1037 |
| F5 | on | off | off | 14 | pass 2 B128 | 1037 → 1119 |
| F5 with checkpoints | off | off | off | 13 | pass 2 B96 | 1119 → 1154 |
| Same, pipeline robustness extension omitted | off | off | off | 15 | pass 2 B160 | 1154 → 1216 |
| Constant A and B clamp modes, diagnostic build | off | off | off / no-fc | 30 + 30 | none | 1216 → 1216 |
| Unmodified F5 | on | on | off / no-fc | 30 + 30 | none | 1216 → 1216 |
| F5 with address and checkpoint tracing | off | on | off | 30 | none | 1216 → 1216 |
| Same traced binary | off | off | off | 22 | pass 3 B64 | 1216 → 1293 |

Five diagnostic or baseline processes added 308 Xid 13 lines, three Xid 109 lines and three Xid 31 lines. All preceded final verification. The two archived commits differ in many files. One clean reference run cannot establish the first bad commit, especially since the opt-in recording policy predates both.

### Fault localization

* With graph replay disabled, `VK_EXT_device_fault` reported invalid writes at B96, B160 and B64. The reported write pages were `0x47e211000`, `0x5cc458000` and `0x54c0eb000`, respectively. The reported instruction addresses differed. The first two intervals from `VK_NV_device_diagnostic_checkpoints` spanned rank-out to WKV and rank-in to its reduction, respectively. B64 spanned the layer-zero gate-480 rank-out and packed WKV. Checkpoints bound work in flight and cannot identify a single executing instruction.
* At B64 the reported write page was `0x54c0eb000` with 4 KiB precision. It intersected none of the 670 bind events recorded by `VK_EXT_device_address_binding_report`, including earlier allocations. Rank-out had three groups with output bases `0x3f0220000`, `0x3f02a0000` and `0x3f0320000`, each 512 KiB. WKV had 4,096 heads, contiguous state at `0x3afa50000` and a 512 KiB output at `0x3f0420000`. No indexed slots were supplied. The invalid page was outside all these ranges.
* The same workload and traced binary completed with the recording hint enabled. The failure with eager command buffers rules out graph replay as a prerequisite. The release path checks pending stream slots and submitted graphs before freeing device storage. Workspace destruction closes its stream and destroys its owned graphs. The command buffer change leaves this lifetime management intact.
* Changing undefined loads to constant clamping also passed a short series. It changed generated code in many kernels. The observed faults occurred across different schedules, including a Wave B B96 case where 4096-wide decode does not select the new aligned variants. There is no evidence isolating a particular clamping, transposition or shifted-tail variant as the cause. The final build keeps the original SPIR-V.

### Isolated FFN tests

A scratch program dispatched three squared-ReLU FFN key variants 5,760 times each with each recording mode. These were the aligned 128×192 at B256, 160×96 at B160 and generic 128×128 BK32 at B256, all with K = 4,096 and N = 16,384. The initial harness used an invalid FP16 expectation for squared ReLU and failed its output check. With both inputs set to 1/8, every expected result was 4,096. The corrected checks sampled the entire output and both 32 KiB guards every ten blocks of 32 dispatches and at completion. All six runs passed without Xids.

The 160×96 comparison also passed over 57,600 dispatches per mode. With one-time recording, reported memory usage rose from 1,181 MiB to 3,959 MiB by block 1,500 with no new bind events. With simultaneous use, samples stayed at 1,181 MiB. This device-wide budget measurement includes other allocations. It mirrors the earlier Wave 47 observation but does not identify the faulting allocation.

### Projection bounds

The [host planner](../modeling_rwkv7/kernels/linear/projection.cpp) and [CM2 shader](../modeling_rwkv7/kernels/linear/shaders/gemm_f16_cm2.comp) use the following bounds. Temporary integer checks covered all 18 aligned builds, 280 distinct band grids and 6,912 K partition plans.

* Aligned K and N are positive multiples of 256. Masking off three low bits leaves them unchanged. BK is 64 or 128. Splits partition **tiles**, so K need not divide evenly by BK times the split count. The final partition ends at K, still on a whole BK boundary.
* The 128×96 and 128×192 modules without row clipping run on complete 128-row groups. The 64×96, 128×96 clip and transposed 128×192 builds zero-fill the partial A tile. For aligned modules N is at least 256 and BN at most 192. The separate `SHIFT_VALUE_TAIL` builds have fixed K = 16,384, N = 4,096, BK = 128, BN = 96, one or two splits and clamped A. The last column origin is N − BN, the previous store ends there, and the physical stride remains N. The three-way grid uses the same rule. Enumerated stores covered each row once.
* Split-K sizing and dispatch both use `compute_splits`. The dispatch cap is the available byte count after alignment divided by 4MN, with an additional planner cap. For a matching plan the sizing query uses the maximum budget and includes an extra 256 bytes. Dispatch can only reduce the requested split count when less space is available. For different plans, the supplied byte limit remains binding. The cached NK path passes the KN budget explicitly. Three-way RKV accounts for all three groups per split. Spare capacity in a reused workspace cannot bypass the actual byte cap.
* Rank-in reserves each group at a 256-byte boundary and checks its end against the borrowed buffer before accepting a split count. For ranks divisible by 32 the last vector index is `splits × M × R / 4 − 1`. The tall kernel uses scalar FP32 planes of the same total size, clips M and R and checks the selected group. The staged kernel clamps input rows, suppresses excess output rows and requires whole K partitions. The B64 layer-zero ranks 128, 128 and 480 need 1,507,328 bytes at eight splits, within 2,097,152 bytes of FFN storage. The recorded partial addresses were `0x3f04a0000`, `0x3f04e0000` and `0x3f0520000`. Their FP32 planes end at `0x3f0610000` (exclusive), below the buffer end of `0x3f06a0000`.

## Release validation

On 2026-12-31, the final run used the RTX PRO 6000 Blackwell Workstation Edition at PCI 0000:01:00.0 with NVIDIA 620.73.04. Vulkan reported 1.4.357. The source was the uncommitted Wave F work on `37a2a30` plus the recording policy above. CUDA was built separately in Release for SM 120. No test used MTP during benchmarking.

A fresh CMake Release configuration and clean Ninja build under `vulkan/build-vulkan` included all default targets, the standalone tests and the sampling benchmark. All **258/258** embedded modules passed `spirv-val` using the target from their build commands (185 Vulkan 1.2, 72 Vulkan 1.3 and one Vulkan 1.4). The standalone 1.4 probe also passed. The system linker warned about libtrantor requiring libcrypto.so.3 alongside libcrypto.so.4.

### Stress

**28/28 sweeps completed with no new Xids, MMU faults or device losses.** Each model and mode loaded once and cycled its full list in one process. The script checked exit status, exact batch order and the kernel journal before and after each process. The [395 individual measurements](WAVE_G_stress.csv) cover 395 prefills and 5,135 synchronous decode calls. These are completion and stability checks. The separate logit test below checks numerical accuracy.

| Model | CMix | Sweeps | Batches per sweep | Cases |
| --- | --- | ---: | ---: | ---: |
| 7.2B FP16 | off | 5 | 10 | 50 |
| 7.2B FP16 | no-fc | 5 | 15 | 75 |
| 2.9B FP16 | off | 3 | 15 | 45 |
| 7.2B W8A16 | off and no-fc | 3 each | 15 | 90 |
| 2.9B W8A16 | off and no-fc | 3 each | 15 | 90 |
| 7.2B SB6 W4 | off | 3 | 15 | 45 |

The 10-batch list matches the repro above. The 15-batch list adds 1, 4, 7, 16 and 32 in increasing order. To repeat the principal stress cases from the repository root, use the following settings and inspect any change in the kernel log before proceeding.

```bash
export VK_DRIVER_FILES=/usr/share/vulkan/icd.d/nvidia_icd.json
export VK_ICD_FILENAMES="$VK_DRIVER_FILES"
export RWKV_VULKAN_DEVICE=0 RWKV_VULKAN_ALLOW_INTEGRATED=0
unset RWKV_VULKAN_GRAPHS RWKV_VULKAN_SIMULTANEOUS_USE
unset RWKV_VULKAN_DISABLE_COOP RWKV_VULKAN_DISABLE_COOP2 RWKV_VULKAN_DISABLE_VK14
model=/mnt/nvme0n1/rwkv7-g1n-7.2b-20261212-ctx65536.pth
for mode in off no-fc; do
  batches=8,12,64,96,128,160,192,193,224,256
  if [[ $mode == no-fc ]]; then
    batches=1,4,7,8,12,16,32,64,96,128,160,192,193,224,256
  fi
  before=$(journalctl -k --no-pager -o cat | grep -Ec 'Xid|MMU Fault|device lost')
  rc=0
  vulkan/build-vulkan/rwkv_model_bench "$model" --cmix-sparse "$mode" \
    --batches "$batches,$batches,$batches,$batches,$batches" || rc=$?
  after=$(journalctl -k --no-pager -o cat | grep -Ec 'Xid|MMU Fault|device lost')
  echo "$mode kernel matches $before -> $after exit $rc"
  [[ $before == "$after" && $rc == 0 ]] || break
done
```

An [additional 100 cases](WAVE_G_eager.csv) ran with `RWKV_VULKAN_GRAPHS=0` and the new default recording flags, using the 10-batch reproduction list five times per mode for 7.2B FP16. Those runs also completed with zero new kernel faults. Together both stress sets covered 495 batch cases and 6,435 decode calls.

The original path was used for the baseline comparison. Later tests used local copies of the 7.2B files to avoid repeated I/O stalls. The FP16 copy matched the [Wave 44 SHA-256](WAVE44.md). The quantized models were the same G1n 20261212 7.2B W8A16, SB6 W4 and SB6 W6 checkpoints on both backends. As in [Wave E](WAVE_E.md), 2.9B FP16 used `rwkv7-g1m-2.9b-dsh-zh-v3-merged.pth` and 2.9B W8A16 used `rwkv7-g1n-2.9b-native-audio-v2.1.1-w8a16.rwkvq`. Compare within each model and format.

### Four configurations

The tests exercised hardware paths on the same Blackwell GPU. The 1.2 cap limits the instance API and disables core 1.3/1.4 paths while retaining the available KHR extension. The startup log shows the physical device API separately. No other vendor or native 1.2-only device was tested.

| Configuration | Control | CTest passed / skipped | Direct MiSS | Standalone | Replay |
| --- | --- | ---: | ---: | ---: | ---: |
| CM2 | default | 24 / 1 | 1/1 | 9/9 | 5/5 |
| KHR | `RWKV_VULKAN_DISABLE_COOP2=1` | 24 / 1 | 1/1 | 9/9 | 5/5 |
| Portable | `RWKV_VULKAN_DISABLE_COOP=1` | 24 / 1 | 1/1 | 9/9 | 5/5 |
| 1.2 cap | `RWKV_VULKAN_DISABLE_VK14=1` | 24 / 1 | 1/1 | 9/9 | 5/5 |

Each `ctest --test-dir vulkan/build-vulkan --output-on-failure` used `RWKV_TEST_MODEL_PATH` for the 7.2B FP16 model and `RWKV_TEST_MTP_PATH` for `7.2B_mtp.safetensors`. The argument-free MiSS case returns 77. The first direct CM2 invocation rejected a placeholder adapter fingerprint before inference. All four direct runs passed with a regenerated rank-four fixture using the actual 2.9B FP16 fingerprint. The log retains the rejected fixture as a separate row. Standalone coverage comprised memory policy, allocator, sampling, FP16, W8A16 and SB6 projection, TimeMix, ChannelMix and WKV decode. The five replay models were the same as in the logit table below. Each run compared 21 bitwise prefill outputs and recurrent states, 36 decode outputs and three final states.

The [test log](WAVE_G_checks.csv) records exit status and kernel Xid counts for the final build, including each CTest child. Times are local to the run. Keys M and F denote 7.2B and 2.9B FP16, W and Q their respective W8A16 checkpoints, S and T the 7.2B SB6 W4 and W6 models. The first extra wide CUDA reference write stopped with an I/O error when the temporary storage quota was reached. After releasing scratch copies, both full reference writes and comparisons passed. The failed write is logged separately. The counts include the failed diagnostic controls in the baseline. A finite stress run establishes the observed result on this stack, without guaranteeing fault freedom on other drivers or workloads.

## Logits against Release CUDA

The [per-case CSV](WAVE_G_logits.csv) covers 280 comparisons with CMix off. Both backends used the [same comparator](../test/prefill_replay_test.cpp) and seed 1380668983. Four teacher-forced decode calls followed a 32-token prompt at B1, 4, 8, 12, 16, 24, 32, 40, 48 and 64. Prefill cases were 1×256, 4×256, 8×256 and 1×1024. The comparator checks finiteness, shapes and file length. It reports errors without imposing a tolerance.

Each cell gives **greedy matches out of 1,010 / maximum absolute error / maximum case-relative L2**. Replay equality within Vulkan and numerical agreement with CUDA are separate checks.

| Model | CM2 | KHR | Portable | 1.2 cap |
| --- | ---: | ---: | ---: | ---: |
| 7.2B FP16 | 1004 / 0.265467 / 0.00152481 | 1005 / 0.195057 / 0.00152481 | 1006 / 0.195602 / 0.00189083 | 1005 / 0.195057 / 0.00152481 |
| 2.9B FP16 | 1004 / 0.0770016 / 0.00189668 | 1004 / 0.0668755 / 0.00189668 | 1003 / 0.0765839 / 0.0038131 | 1004 / 0.0668755 / 0.00189668 |
| 7.2B W8A16 | 1007 / 0.15625 / 0.00154547 | 1008 / 0.15625 / 0.00139426 | 1008 / 0.25 / 0.00135134 | 1008 / 0.15625 / 0.00139426 |
| 2.9B W8A16 | 1006 / 0.109375 / 0.00143457 | 1006 / 0.0976562 / 0.00143457 | 1007 / 0.09375 / 0.00177106 | 1006 / 0.0976562 / 0.00143457 |
| 7.2B SB6 W4 | 1007 / 0.15625 / 0.00148413 | 1003 / 0.21875 / 0.00148413 | 1006 / 0.28125 / 0.00261855 | 1003 / 0.21875 / 0.00148413 |

Across all configurations, 20,110 of 20,200 greedy choices agreed (99.55%).

### Logits on the failing batch sequence

For an additional [7.2B FP16 comparison](WAVE_G_wide.csv) I used a temporary copy of the comparator with only the case list changed. Both Release backends ran the original ten batch sizes in sequence, with the same seed, 32 prompt tokens and four teacher-forced steps per batch. The error columns are maxima across those cases.

| CMix | CM2 greedy matches | Max abs | Max relative L2 |
| --- | ---: | ---: | ---: |
| off | 5,306 / 5,332 | 0.381899 | 0.00124238 |
| no-fc | 5,307 / 5,332 | 0.381899 | 0.00151289 |

## Release throughput

[All 189 paired cases](WAVE_G.csv) use default Vulkan and Release CUDA. Each backend ran one full sweep per model and mode, with CUDA first. W8A16 used a temporary CUDA tuning cache. Each point is the median of ten synchronous decode steps after three warmups. Rates exclude prompt processing, loading and sampling. The geometric means weight all 21 batches equally, including for SB6, which used a smaller grid in Wave F. Small differences can reflect run variance.

| Model | CMix | Vulkan mean | CUDA mean | Vulkan / CUDA | B256 Vulkan | B256 CUDA |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 7.2B FP16 | off | 2,635.39 | 2,800.79 | 94.09% | 12,159.0 | 13,748.8 |
| 7.2B FP16 | no-fc | 2,814.91 | 3,012.82 | 93.43% | 12,227.5 | 13,745.3 |
| 2.9B FP16 | off | 5,387.88 | 5,992.24 | 89.91% | 23,717.6 | 28,101.8 |
| 7.2B W8A16 | off | 3,544.23 | 3,724.10 | 95.17% | 11,276.8 | 11,502.7 |
| 7.2B W8A16 | no-fc | 3,743.63 | 3,983.40 | 93.98% | 11,462.9 | 11,489.3 |
| 2.9B W8A16 | off | 7,105.23 | 7,159.63 | 99.24% | 22,965.7 | 24,003.1 |
| 2.9B W8A16 | no-fc | 7,372.57 | 7,422.94 | 99.32% | 23,682.6 | 24,044.1 |
| 7.2B SB6 W4 | off | 3,211.41 | 2,526.20 | 127.12% | 9,899.9 | 7,097.4 |
| 7.2B SB6 W6 | off | 2,783.55 | 1,866.62 | 149.12% | 8,822.4 | 5,623.8 |

### Selected batches

| Model | CMix | B | Vulkan tok/s | CUDA tok/s | Vulkan / CUDA |
| --- | --- | ---: | ---: | ---: | ---: |
| 2.9B FP16 | off | 8 | 1,760.05 | 1,847.43 | 95.27% |
| 2.9B FP16 | off | 12 | 2,572.77 | 2,716.32 | 94.72% |
| 2.9B FP16 | off | 32 | 6,246.06 | 6,761.43 | 92.38% |
| 7.2B W8A16 | off | 256 | 11,276.80 | 11,502.70 | 98.04% |
| 7.2B W8A16 | no-fc | 128 | 9,960.42 | 10,634.20 | 93.66% |
| 7.2B W8A16 | no-fc | 256 | 11,462.90 | 11,489.30 | 99.77% |
| 2.9B W8A16 | off | 128 | 20,959.40 | 21,607.30 | 97.00% |
| 2.9B W8A16 | off | 256 | 22,965.70 | 24,003.10 | 95.68% |

Compared with the [Wave E rerun recorded in Wave F](WAVE_F.csv), 2.9B FP16 gained 10.0%, 8.2% and 7.7% at B8, B12 and B32. The 2.9B W8A16 off mean reached 99.24% of CUDA here versus 99.90% in F4. The 7.2B W8A16 no-fc result at B128 was 9,960.42 tok/s versus F4’s 10,033.40. These historical comparisons use separate runs.

## Albatross sampling

[The sampling benchmark](../test/sampling_bench.cpp) used the same source on both backends. Each batch used 65,536 FP16-rounded normal logits per row, eight warmups and nine blocks of 32 calls with one synchronization per block. Times are median microseconds per call for the full batch. Greedy uses T = 0 and k = 1. Sampling uses T = 1 and p = 0.5. With k = 0 all vocabulary entries participate.

Standalone Vulkan sampling was 1.64–4.66× faster than CUDA. With per-call synchronization in the model benchmark, Vulkan used a smaller fraction of step time at B128 and a larger fraction at B1, B8 and B32.

| Batch | k | Vulkan µs | CUDA µs | CUDA time / Vulkan time |
| ---: | ---: | ---: | ---: | ---: |
| 1 | greedy | 15.39 | 40.18 | 2.61× |
| 1 | 500 | 124.67 | 207.90 | 1.67× |
| 1 | 0 | 153.64 | 708.12 | 4.61× |
| 8 | greedy | 15.65 | 43.10 | 2.75× |
| 8 | 500 | 127.93 | 218.92 | 1.71× |
| 8 | 0 | 155.80 | 726.17 | 4.66× |
| 32 | greedy | 15.72 | 43.14 | 2.75× |
| 32 | 500 | 128.42 | 219.04 | 1.71× |
| 32 | 0 | 157.51 | 729.98 | 4.63× |
| 128 | greedy | 16.99 | 43.44 | 2.56× |
| 128 | 500 | 135.57 | 221.85 | 1.64× |
| 128 | 0 | 165.41 | 734.16 | 4.44× |

On 7.2B FP16 with CMix off and k = 500, the synchronous test measured 60 steps after ten warmups. Shares are medians of the per-step sampling fraction, including separate synchronization for decode and sampling.

| B | Vulkan µs | CUDA µs | Vulkan share | CUDA share |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 196.05 | 186.06 | 2.11% | 2.03% |
| 8 | 244.85 | 215.93 | 2.48% | 2.25% |
| 32 | 264.68 | 241.97 | 2.44% | 2.30% |
| 128 | 251.58 | 266.18 | 1.78% | 1.95% |

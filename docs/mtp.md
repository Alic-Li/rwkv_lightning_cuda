# Native CUDA / HIP MTP for RWKV7 7.2B

[Run and test](run.md#mtp) · [中文](mtp.zh-CN.md) · [OpenMOSE weights](https://huggingface.co/OpenMOSE/RWKV7-MTP-Exp/tree/main/RWKV7-G1l-7.2B-20261031) · [Upstream design](https://github.com/OpenMOSE/RWKV-Infer-Next/blob/b22a905/docs/mtp.md)

A shared draft block predicts K candidates in sequence. The main model processes the current token and all K candidates in one pass, saving the state and full logits at each position. The original sampler still selects one token at a time. Whenever its selection matches the next candidate, the decoder reuses the saved result and skips a main forward pass.

**Fine-tuning an existing drafter.** The [CUDA trainer](../src/mtp_train/README.md) requires `--mtp-init` and starts a fresh optimizer. Try `--lr 2e-5 --lr-final 2e-6 --warmup-steps 10` for fine-tuning. These rates and warm-up steps match the [NoRA example](../src/nora/README.md#build-and-training). MTP uses cosine decay after warm-up. Omit `--lr-final` to hold the peak instead. The [OpenMOSE recipe](https://github.com/OpenMOSE/RWKV-Infer-Next/blob/b22a905/docs/mtp.md#7-training-a-sidecar-summary) of `1e-3` with 200 warm-up steps is a reference for training from scratch. This CLI has no random initialization mode.

`--batch-size 8 --micro-bsz 2` packs up to two samples on one GPU and accumulates four micro-batches per full AdamW update. `--micro-batch-size` is an alias for `--micro-bsz`.

## 1. Weights and tensor layout

The [configuration](../cuda/modeling_rwkv7/include/mtp_config.hpp) uses the architecture shared by G1l, G1m and G1n 7.2B with 32 layers, C=4096 channels, WKV head size 64 and vocabulary V=65536. Draft attention has its own head dimensions. Runtime depth `--mtp-k` ranges from 1 to 8 and defaults to 6 (with `--mtp-min-confidence 0.4` and `--mtp-copy-match 4`; packed multi-batch clamps to `min(k, 3)` and sizes buffers by `effective_depth()`). All depths share block weights and index separate rows of the depth bias. Only the first three depths were trained. [MtpOptions](../include/rwkv/runtime/mtp_options.hpp) holds startup settings and [mtp_adaptive.hpp](../include/rwkv/runtime/mtp_adaptive.hpp) holds shared backend-agnostic adaptive/copy/trace/`Lease` helpers. Only `--mtp-path` enables MTP.

The [loader](../cuda/modeling_rwkv7/mtp/weights.cu) reads safetensors directly and checks each required tensor's type, shape, offsets and byte count. It converts BF16 weights to FP16 on the GPU. The vocabulary uses I64. Linear weights below follow [output, input] order. Shape checks alone cannot distinguish releases of the same architecture when base model metadata is absent.

| File keys | Shape | Use |
| --- | --- | --- |
| `draft_vocab` | [65536] | Permutation of all token IDs, first 16384 form the shortlist |
| `lh`, `lf.0`, `lf.1`, `le`, `lhd`, `lo`, `blk.ln0/1/2` | [4096] each for weight and bias | LayerNorm for features, embeddings, recurrent input, output and block, ε=1e-5 |
| `fproj.weight`, `proj.weight`, `dep` | [4096,12288], [4096,8192], [8,4096] | Feature fusion, embedding fusion and depth bias |
| `attn.{q,g,k,v,o}.weight` | Q/G [2048,4096], K/V [512,4096], O [4096,2048] | Grouped-query attention and elementwise gating |
| `attn.{q_norm,k_norm}.weight` | [128] each | Per-head RMSNorm scales |
| `blk.ffn.x_k`, `blk.ffn.{key,value}.weight` | [1,1,4096], [16384,4096], [4096,16384] | ChannelMix time mixing, expansion and contraction |

The drafter shares the main model's GPU embedding after ln0. At load time it gathers selected rows of the main head into a [16384,4096] FP16 draft head (128 MiB). FP16 rows are copied directly. W8A16 requires a non-transposed head with per-row scales. The loader reverses packing when needed and dequantizes selected rows. CUDA and HIP decode SB6 W4/W6 heads with per-group scales and signed offsets, rounding to FP16. Only the selected rows are dequantized at load time. The main sampler retains access to all 65536 tokens.

## 2. From main features to K candidates

The [drafter](../cuda/modeling_rwkv7/mtp/drafter.cu) pairs features from the previous sweep with known tokens. For a sweep of width T with a consecutive hits, the input contains those a tokens followed by the current sample, giving n=a+1 rows. Each feature row comes from the position that predicted the paired token. The feature buffer is [3,B,T,C] with plane stride B×T×C. Each sequence has its own cursor, position, ring and shift. In batches, depth zero pads on the right to T and selects the last valid shift and hidden vector per sequence. Later depths process one position per sequence.

```text
d = 0     u = fproj(concat(lh(final_ln_out), lf.0(layer[9]), lf.1(layer[19])))
d > 0     u = lhd(previous_draft_hidden)
          x = ln0(proj(concat(u, le(embedding[token]))) + dep[d])
          z = ln1(x)
          r = x + O(attention(Q(z), K(z), V(z)) * sigmoid(G(z)))
          b = ln2(r)
          m = b + (previous_b - b) * x_k
          h = lo(r + value(relu(key(m))²))
          next = draft_vocab[argmax(draft_head(h))]
```

- Depth 0 combines the final normalized main output with residual outputs of zero-based layers 9 and 19. All n rows update KV and the [ChannelMix](../cuda/modeling_rwkv7/kernels/mixing/time_channel_mix.cu) shift. Only the last row needs the two large FFN projections and draft head. The sparse switch controls the main model. Draft FFN projections use dense FP16.
- Each later depth consumes one row with the previous hidden vector h and predicted token. A copy of the committed shift isolates speculative updates. A CUB reduction selects the largest logit, breaking ties by lower shortlist index. All K IDs return to the host in one transfer.

## 3. Native sliding-window attention

[Attention](../cuda/modeling_rwkv7/mtp/attention.cu) uses CUDA, CUB and [two strided batched cuBLAS GEMMs](../cuda/modeling_rwkv7/kernels/linear/projection.cu). It has no LibTorch or PyTorch SDPA dependency.

1. Four groups of four query heads share four KV heads. Head width is 128. Q and K receive per-head RMSNorm (ε=1e-6) and partial RoPE on the first 32 channels, pairing i with i+16 at base 10⁶. Queries pack into [4,n,4,128]. Keys and values go straight into separate [4,520,128] rings.
2. Compute grouped QKᵀ and scale by 1/√128. At position p, slot i has age `(p % 520 + 520 - i) % 520`. Only ages below 512 and at most p participate in softmax. This masks future rows and empty slots at startup.
3. Each row uses 256 threads for FP32 maximum subtraction, exponentiation and normalization. Multiply by V, restore head order and apply the sigmoid gate. Both GEMMs use FP16 inputs and outputs with FP32 accumulation.
4. The [ring length](../cuda/modeling_rwkv7/include/mtp_attention.cuh) of 512+8 protects the oldest visible entry when writing up to nine rows together. Only depth 0 advances the committed position by n. Later depths extend the ring temporarily. The next sweep overwrites speculative positions along the actual prefix and masks stale entries. The 512-position window applies only to the drafter. The main model retains its recurrent state.

## 4. Verification, rejection and state commits

In the pure decode branch of `step_hybrid`, the [scheduler](../src/inference/engine_modules/hybrid.cpp) creates a CUDA or HIP decoder for active groups within `--mtp-max-batch-size` (inclusive, default 32, range 1–128) without adapters. Matching rows commit and sample again. Each miss retains its sampled token until the next joint verification. Membership changes and mixed prefill discard draft context. Prompts and restored session states do not prefill draft KV.

On the first step the [decoder](../cuda/modeling_rwkv7/mtp/speculative_decode.cu) processes only the sampled token to collect features. Subsequent sweeps copy the active slot into private working state and verify B sequences of length T=K+1 together. CUDA keeps the initial WKV matrix and records update vectors, both shifts and logits at each position. To commit position t, it replays updates 0 through t from the initial matrix and writes the resulting WKV state, corresponding shifts, `elapsed[t]=initial+t+1` and next-token logits to the active slot.

Consider K=3 with sample A and candidates B, C and D.

| Event | Main model operation | Published state |
| --- | --- | --- |
| Consume A | Verify [A,B,C,D] | Prefix A with row 0 logits |
| Sample B | Hit, reuse row 1 | Prefix AB |
| Sample X where X ≠ C | Discard C and D, verify [X,new candidates…] from AB | Prefix ABX |

Rejected suffixes never reach the active slot, so rollback needs no inverse state update. After all candidates match, the sampler uses the last row of logits to start the next sweep. Penalties and stop conditions still apply per token. Rounding differences between verification and single-step decode can change near ties.

During multi-position verification the [FP16 WKV sequence kernel](../cuda/modeling_rwkv7/kernels/wkv/rwkv7_wkv_fp16_v2.cu) records the rounded `w`, `k`, `v`, `b` and `Sa` vectors. Verification and replay share the same FP16 fused multiply-add sequence to preserve rounding at each step. The [CUDA Graph key](../cuda/modeling_rwkv7/forward/forward.cu) includes the feature, shift and delta buffer addresses. WKV deltas take 32×4096×5×2 bytes per position, or 1.25 MiB. At K=3 this costs 5 MiB per sequence and 640 MiB for B=128. The initial matrix uses the existing private working state. Active slots, working state, shifts, logits, draft weights and scratch space are additional.

For a fixed batch and depth, the [CUDA drafter](../cuda/modeling_rwkv7/mtp/drafter.cu) allocates one device buffer for its KV cache, shifts, hidden state, token IDs, tapped features and verification prefixes. The number of accepted tokens only moves a cursor. Once prefix replay finishes, the next draft uses the prefix region as scratch on the same stream. The tapped features stay separate because the draft still reads them. The first verification reserves forward scratch and logits for B×(K+1) rows even though it computes only B rows. These buffers are released with the decoder when the group changes.

<a id="hip"></a>

## ROCm implementation

The [HIP build](../hip/modeling_rwkv7/CMakeLists.txt) compiles its own [loader](../hip/modeling_rwkv7/mtp/weights.hip), [drafter](../hip/modeling_rwkv7/mtp/drafter.hip), [HIP kernels](../hip/modeling_rwkv7/mtp/kernels.hip), [attention](../hip/modeling_rwkv7/mtp/attention.hip) and [verifier](../hip/modeling_rwkv7/mtp/speculative_decode.hip). CUDA keeps its matching kernels in [mtp/kernels.cu](../cuda/modeling_rwkv7/mtp/kernels.cu). Sources and headers live under `hip/modeling_rwkv7/`. Building this path requires no `cuda/` directory. See [MI250 build and validation](run.md#mtp-hip).

- **Default optimizations**: CUDA SM≥80 and HIP `gfx90a` enable W8A16 drafter quantization (`RWKV_MTP_W8=0` disables; HIP uses `W8BLayout::NK`, CUDA uses `PackedNK` + `KN` value), single-row sparse FFN down-projection (`RWKV_MTP_SPARSE=0` disables) and single-row draft CUDA/HIP Graphs (`RWKV_MTP_DRAFT_GRAPHS=0` disables). Single-row decoders reuse buffers across requests via `Lease`. On HIP `gfx90a`, verification buffers pre-allocate to `row_capacity` and `seen_verify` captures HIP Graphs across all `verify_rows=1..9` (`copy_prefix` overrides layer stride with `verified.rows`). See [adaptive + W8/sparse benchmarks](benchmark.md#mtp-adaptive).

- [Model loading](../hip/modeling_rwkv7/backend/lifecycle.hip) requires FP16 WKV and resident GPU embeddings. Set `RWKV_HIP_GPU_EMB=1` and check `gpu_emb_mib`. Low VRAM can prevent residency.
- HIP stores W8A16 head rows in signed INT8 [N,K] order. The loader applies each selected row's FP16 scale. For SB6 W4/W6, [the HIP kernels](../hip/quant/rwkv_asym_a16.hip) share the same unpacker between the drafter and main projections. The verifier's `copy_prefix` kernel copies both shifts and WKV per layer in 16-byte vectors on the verification stream and updates the slot's elapsed count.
- On MI250 wave64, RoPE exchanges channels 16 apart within the low 32 lanes using a width-32 shuffle. hipCUB reduces softmax maxima and candidate argmax. [hipBLAS](../hip/modeling_rwkv7/kernels/linear/projection.hip) performs QKᵀ and PV with two `hipblasGemmStridedBatchedEx` calls batched across four KV groups.
- The [HIP forward](../hip/modeling_rwkv7/forward/forward.hip) uses a private workspace. Multi-row verification writes both LayerNorm outputs directly into each layer's shift prefixes. [FP16 WKV](../hip/modeling_rwkv7/kernels/wkv/rwkv7_wkv_fp16_v2.hip) saves every step via `SavePrefixes`. Only the selected prefix is committed.
- On gfx90a, single-row draft projections reuse wave64 kernels. Two waves split each 16384-element dot product in the draft FFN down projection and accumulate in FP32 before rounding to FP16.
- K=3 verifies four positions per sequence. The following optimizations apply at B=1. On gfx90a with C=4096, FFN=16384 and an FP16 head, low-rank projections process four rows together and cache activations in shared memory. hipBLAS splits the FP16 FFN up projection and head into 8 and 16 groups respectively, sharing inputs and writing disjoint output columns.
- The [multi-row FFN down projection](../hip/modeling_rwkv7/kernels/mixing/sparse_ffn.hip) follows the [shared FP16 row limits](../include/rwkv/runtime/rwkv7_fast_v4_common.hpp). G1l uses sparse down projection for 1–12 physical rows, covering ordinary BSZ 1–8 and single-sequence MTP K=1–8 (K+1 verification rows). Count B×T for regular forward, bucket size for indexed decode and padded rows for variable-length input. Multi-row adapters and quantized down projections retain their existing paths. `--cmix-sparse off` forces dense execution. At K=3, batched verification processes 4B physical rows after the cold start.
- On gfx90a with C=4096 and FFN=16384, the grid z axis selects the row. Each thread loads eight consecutive FP16 weights and skips nonpositive activations. A fixed FP32 tree sums 64 FP16 partial tiles per row using 512 KiB of scratch per row. Other compatible shapes use portable kernels, preferring 512-element tiles from eight rows onward. The up projection remains dense.
- Eligible K=3 verification sweeps attempt HIP Graph capture for all supported batch sizes. The cache key includes the verification width and addresses of features, shifts, WKV prefixes and sparse scratch space. Look for `verify_rows=4` with `RWKV_HIP_GRAPH_LOG=1`. Set `RWKV_HIP_DECODE_GRAPH=0` to disable graphs.

## 5. Validation and tuning

Follow the [run guide](run.md#mtp) for the CUDA tests. The [attention test](../test/kernels/mtp_attention_test.cpp) checks overwrites, wraparound, nine rows and position 32768 against a CPU reference with absolute error below 0.002. The [decode test](../test/inference/mtp_test.cpp) runs 96 dense steps with periodic input substitutions to exercise rejection. It requires per-step relative L2 error below 0.01 across full logits, elapsed advancing only in slot 1, slot 0 elapsed unchanged and at least one hit. The [batch test](../test/inference/mtp_batch_test.cpp) compares three independent references at noncontiguous slots and checks rejection and unused slots. Run `rwkv_mtp_batch_test --large` with sufficient VRAM to check the first, middle and last sequences at B=128. CTest repeats the decode test at K=6. HIP also compares K=1–8 against sparse single-step decoding. Use `--default-limit` to probe the first, middle and last rows at 32. Disable sparse FFN for accuracy comparisons with `--cmix-sparse off` on both servers.

Keep the base model, sparse mode, prompt, sampling, cache and output length fixed. Run the same binary with MTP off and K=3 enabled. Set both batch limits high enough to cover the sweep. After warmup, repeat long decodes (e.g. 1024 tokens per row). For each setting divide total committed tokens by total decode seconds from `[decode-request]` with `RWKV_DECODE_STATS=1`. Divide enabled throughput by baseline throughput and sample more batch sizes near 1×. Report steady full-batch `[decode-window]` throughput separately. Each segment should satisfy `tokens = batch × sweeps + accepted` and `accepted = sum(hits_by_depth)`. If fixed-length decoding repeats end tokens, also measure realistic requests with normal stopping.

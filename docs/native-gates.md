# Native gates in NoRA SFT

The BF16 NoRA tuning executables accept the following optional arguments on CUDA and HIP.
The default trains the two adapter factors only. This mode does not change online RL.

| Argument | Default | Effect |
|---|---|---|
| `--native-gates wag` | none | Select native low-rank matrix pairs by individual letter. Use any unique subset of `wagv`. Requires `--targets all`. |
| `--lr-gate-mult 6.666667` | 1 | Multiply the scheduled learning rate for all selected native matrices. Must be positive. |
| `--lr-a-mult 100` | 1 | Multiply the scheduled learning rate for adapter A. Zero freezes A. |
| `--lr-b-mult 0` | 1 | Freeze B at zero for a gates-only experiment. Set A to zero learning rate too. Requires native matrices. |

The native groups are decay w1/w2, update a1/a2, output g1/g2 and value mixing v1/v2.
Value mixing skips layer zero. Bias vectors, channel parameters, shifts, norms and base
projections remain frozen. Uppercase A and B refer to the projection adapters.

Gradients for selected matrices accumulate in FP32 and share the global norm and
clipping factor with the adapter. Multipliers change Adam step sizes after clipping.
A frozen factor retains storage and participates in forward computation. In particular,
B starts at zero, so the first step has no data gradient for A. Native tuning requires
synchronous DP reduction. Do not enable asynchronous layer buckets.

Resume from a full checkpoint with the same group string and multipliers. The
training archive includes the native FP32 masters, gradient buffers and both Adam
moments. Actor snapshots and cold adapter initialization are unsupported for this mode.

## Apply a weight patch and deploy

Keep `adapter-final.pth` together with its weight patch `adapter-final.pth.patch.pth`
(legacy exports use `.gates.pth`). The patch file stores the final BF16 values of the
unfrozen native matrices; `adapter-final.pth` pins its SHA-256 (`patch_sha256`) so
runtimes cannot silently load the BA factors alone.

1. **Patch a W8A16 inference runtime or a BF16 `.pth` base** (pure CPU C++, keeps the NoRA adapter separate and rebinds it to the patched base):

```sh
# W8A16 runtime (requires adjacent base.w8a16.rwkvq.source.json)
./build-peft-cpu/rwkv_weight_patch \
  --base base.w8a16.rwkvq --adapter adapter-final.pth --output-dir new-directory

# BF16 training base (.pth)
./build-peft-cpu/rwkv_weight_patch \
  --base base.pth --adapter adapter-final.pth --output-dir new-directory
```

`rwkv_weight_patch` verifies the base/source SHA-256, adapter `content_version`, patch
SHA-256, BF16 shapes and non-overlapping storage bounds, writes a patched `model.w8a16.rwkvq`
or streaming ZIP64 `model.pth` with byte-for-byte readback verification, strips `patch_sha256`,
rebinds `adapter.pth` to the new base SHA-256 (self-checked by the adapter loader), and writes
`receipt.json` atomically. Deploy the patched `model.w8a16.rwkvq` without the old `.source.json`
sidecar and register its matching `adapter.pth`.

2. **Patch + merge NoRA into a new `.pth` base in one step** (for further SFT/RL or re-quantization):

```sh
./build-peft-cpu/rwkv_peft_weight_merge \
  --method nora --model base.pth --adapter adapter-final.pth --output merged.pth --threads 16
```

`rwkv_peft_weight_merge` and `rwkv_quantize --adapter` both verify and apply the sibling
`.patch.pth` (or legacy `.gates.pth`) directly alongside the NoRA `B @ A` merge. Weight
patches replace their target tensors directly and are unaffected by `--scale`.

## Checks

Build and run `rwkv_native_gate_test` on each GPU backend. It compares both gradient
matrices with a CPU reference, including an empty packed lane, a document reset,
incoming shifts and two accumulation passes. The test covers cached and recomputed
hidden activations. It does not test end-to-end convergence. Validate resumed losses,
DP consistency and the effective runtime separately for each deployment.

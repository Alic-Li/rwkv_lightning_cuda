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

## Deploy a native export

Keep `adapter-final.pth` together with `adapter-final.pth.gates.pth`. The latter stores
the final BF16 values of selected native matrices. The former pins its digest. Older
experimental binaries may ignore that digest, so never attach the original BA file
directly. Use the source-pinned W8A16 runtime and its adjacent `.source.json` file.

```sh
python3 tools/materialize_native_gates.py base.w8a16.rwkvq adapter-final.pth new-directory
```

This Python 3.11+ tool accepts the native C++ writer format. It verifies the original
runtime digest, source fingerprint, adapter version, sidecar digest and BF16 shapes,
copies the runtime and overwrites only the selected BF16 records. It checks all
written records and rebinds the adapter to the new runtime SHA-256. Deploy the
resulting `model.w8a16.rwkvq` without the old source sidecar and register its matching
`adapter.pth`. Record both hashes from `receipt.json`. The large quantized projection
weights remain unchanged. No model should be served from a partially staged folder.

## Checks

Build and run `rwkv_native_gate_test` on each GPU backend. It compares both gradient
matrices with a CPU reference, including an empty packed lane, a document reset,
incoming shifts and two accumulation passes. The test covers cached and recomputed
hidden activations. It does not test end-to-end convergence. Validate resumed losses,
DP consistency and the effective runtime separately for each deployment.

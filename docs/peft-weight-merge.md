# Merge MiSS and NoRA weights on CPU

[简体中文](peft-weight-merge.zh-CN.md) · [MiSS](../src/miss/README.md) · [NoRA](../src/nora/README.md)

`rwkv_peft_weight_merge` merges one trained adapter into its original floating-point base checkpoint and writes a new PTH. It uses the repository's PTH reader, fingerprint code and a streaming ZIP64 writer. Inputs remain available for independent use.

## Build and package

```bash
cmake --build build --target rwkv_peft_weight_merge -j

# Standalone CPU build
cmake -S . -B build-peft-cpu -G Ninja -DRWKV_PEFT_MERGE_ONLY=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build-peft-cpu -j
```

The standalone build requires C++17, CMake, JsonCpp, OpenSSL Crypto and zlib. OpenMP is optional. Release builds include the binary by default and check its `--help`, `--version` and `-v` output. The release workflow input is `build_peft_merge`. Use `RWKV_BUILD_PEFT_MERGE=OFF` for the release environment or the full project's CMake configuration to omit the tool. A configured full build provides `bundle_rwkv_peft_weight_merge`.

## Usage

```bash
./build-peft-cpu/rwkv_peft_weight_merge \
  --method miss --model /path/to/base.pth \
  --adapter /path/to/miss/adapter-final.pth --output merged-miss.pth --threads 16

./build-peft-cpu/rwkv_peft_weight_merge \
  --method nora --model /path/to/base.pth \
  --adapter /path/to/nora/adapter-final.pth --output merged-nora.pth --threads 16
```

`--method` is required and case-insensitive. `--scale` overrides the effective scale from the adapter metadata. It accepts zero and negative values. A zero scale preserves the original weight bits. NoRA's exported default is 1. `--threads` takes a positive integer and otherwise defaults to the OpenMP thread count.

The tool accepts exported `adapter-final.pth` files (including NoRA exports paired with a `.patch.pth` / legacy `.gates.pth` weight patch), a directory with `adapter.pth` and `adapter.json`, or a training PTH/checkpoint directory with embedded metadata. Weight patches directly overwrite their matching base tensors and are not scaled by `--scale`. Training masters are rounded to the declared forward dtype before merging. Export adapters from older training checkpoints that lack embedded metadata. Quantize the resulting PTH after merging if a quantized model is needed.

## Arithmetic and output

For `W[out,in]`, MiSS adds `scale * D[o, i % rank]`. NoRA adds `scale * (B @ A)` using the trained factors as stored. The tool accumulates in FP32 and rounds to the original weight dtype. It validates fingerprints, method, targets, shapes, storage bounds and finite values. Contiguous 2D target weights may share storage with other tensors if their ranges do not overlap.

The archive preserves tensor names, shapes, dtypes and untouched storage. Output requires a filesystem that supports hard links for atomic publication. Existing output paths are rejected. The writer streams uncompressed little-endian PTH archives and supports files above 4 GiB through ZIP64. Memory use is dominated by adapter factors, the current target weight, per-thread row scratch and a 4 MiB copy buffer. Merging and dynamic adapter inference can differ numerically because they round at different points.

## Verify

```bash
python test/training/peft_weight_merge_test.py --binary build-peft-cpu/rwkv_peft_weight_merge -v
```

The test uses PyTorch as a CPU reference and covers both adapter methods, dtype conversion, checkpoint inputs, shared storage, signed scales, archive integrity and failure without partial output.

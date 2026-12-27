# NoRA configuration checks

Build both parsers on a C++17 host with JsonCpp and Python 3, without CUDA, HIP or model files.

```sh
cmake -S test/nora_config -B build-nora-config
cmake --build build-nora-config --parallel
ctest --test-dir build-nora-config --output-on-failure
```

Pinned single-header `CLI11` (v2.7.2) and `toml++` (v3.4.0) are vendored under
`third_party/cli11` and `third_party/tomlplusplus`, so builds work offline
with no configure-time downloads. `third_party/cli11/CLI11.hpp` carries a
one-line patch in `Option::_add_result` restricting `[[...]]` vector-escape
decoding to multi-value options so scalar paths like `[[xx]]` are preserved
verbatim.

```sh
build-nora-config/nora_config_dp --config configs/training/nora-mi250.toml \
  --model base.pth --data train.jsonl --output new-run \
  --lr 1e-6 --print-effective-config=json
```

Production binaries `rwkv_nora_tune` and `rwkv_nora_tune_dp` accept the same
`--check-config` and `--print-effective-config=json` modes. Both modes exit before
GPU initialization. They validate options and make paths absolute. Model, vocabulary, data, deployment and disk are checked separately.

The file has `schema_version = 1` and one `[nora]` table. TOML names use
underscores in place of dashes in canonical long options. Devices are a quoted
comma-separated string. DP-only settings are invalid for the single-device
binary. TOML paths resolve relative to the file, CLI paths relative to the
working directory. The order is built-in defaults, legacy environment overrides,
TOML and explicit CLI values. A flag such as `--no-nora-fast-bf16` explicitly turns
a setting off. Duplicate CLI scalar values and unknown fields are errors.

The JSON contains resolved `nora` options, per-option `sources` and a replayable
`trainer_argv`. The launcher supplies model, data and output separately. The
CPU-only test drivers never run training.

#pragma once

#include <cstdint>
#include <filesystem>
#include <map>
#include <string>
#include <utility>
#include <vector>

#include "rwkv/io/pth_archive.hpp"
#include "rwkv/io/pth_tensor.hpp"

namespace llm_infer {
namespace peft {

struct Target {
  std::string name;
  int in = 0;
  int out = 0;
  int rank = 0;
  std::vector<float> b;  // [out, rank]: B for NoRA, D for MiSS.
  std::vector<float> a;  // [rank, in]: A for NoRA, empty for MiSS.
};

struct PatchTensor {
  std::string name;
  std::vector<std::int64_t> shape;
  std::vector<std::uint16_t> bf16;  // Final BF16 replacement values from .patch.pth.
};

struct Adapter {
  std::string method;           // Resolved lowercase method: "miss" or "nora".
  std::string base;             // 64-hex SHA256 of unquantized base PTH.
  std::string content_version;  // 64-hex SHA256 of canonical manifest + factors.
  float scale = 1.0f;
  int rank = 0;
  std::vector<Target> targets;
  std::vector<PatchTensor> patches;  // Optional weight patch tensors (.patch.pth / legacy .gates.pth).
};

struct StoragePatch {
  const Target* target = nullptr;
  const PatchTensor* patch = nullptr;  // Mutually exclusive with target.
  std::uint64_t begin = 0;
  std::uint64_t end = 0;
};

// Lowercases ASCII letters in method names ("MiSS" -> "miss", "NoRA" -> "nora").
std::string normalize_method(std::string method);

// Parses and validates a finite floating-point --scale argument.
float parse_scale(const std::string& text);

// Parses and validates a positive --threads argument in [1, 1024].
int parse_threads(const std::string& text);

// Configures OpenMP thread count (requires n == 1 when built without OpenMP).
void configure_threads(int threads);

// Validates that the host is little-endian.
void require_little_endian();

// Validates archive layout (unique stored entries, unambiguous data.pkl,
// little-endian byteorder) and returns the archive root prefix.
std::string pth_prefix(const PthArchive& archive);

// Parses tensor records and rejects duplicate tensor names.
std::map<std::string, TensorRecord> pth_records_map(const PthArchive& archive);

// Computes the checked [begin, end) byte span of a tensor view within its storage.
std::pair<std::uint64_t, std::uint64_t> tensor_byte_span(const TensorRecord& weight);

// Resolves a package/checkpoint directory to the actual PTH file it supplies.
std::filesystem::path adapter_archive_path(std::filesystem::path path);

// Loads and verifies a MiSS or NoRA adapter from an exported PTH, legacy package
// directory (adapter.pth + adapter.json), or embedded training.pth checkpoint.
// `method` accepts "miss", "nora", or "auto" (case-insensitive).
Adapter load_adapter(std::filesystem::path path, const std::string& method);

// Validates that every adapter target exists in `weights`, is contiguous [out, in],
// fits its storage bounds, has no overlapping storage alias with another tensor,
// and matches the backing storage entry size. Returns sorted patches per storage.
std::map<std::string, std::vector<StoragePatch>> validate_base_targets(
    const PthArchive& base,
    const std::string& root,
    const std::map<std::string, TensorRecord>& weights,
    const Adapter& adapter);

// IEEE round-to-nearest, ties-to-even FP16 conversion (including subnormals).
std::uint16_t half_rne(float value);

// Applies `W += scale * delta` in-place to a raw tensor storage slice, rounding
// back to `weight.dtype` and rejecting non-finite/overflowing results.
void merge_into_storage(std::vector<std::uint8_t>& storage,
                        const TensorRecord& weight,
                        const Target& target,
                        float scale);

// Applies `W += scale * delta` in-place to an FP32 row-major tensor buffer,
// rounding each element through `base_dtype` so the resulting values match
// `rwkv_peft_weight_merge` followed by reloading the merged PTH bit-for-bit.
void merge_into_float(std::vector<float>& values,
                      TensorDType base_dtype,
                      const Target& target,
                      float scale);

// Overwrites a raw tensor storage slice with BF16 patch weights, preserving
// `weight.dtype` (bit-exact for BF16, rounded for FP16/FP32) and rejecting
// non-finite/overflowing results.
void apply_patch_to_storage(std::vector<std::uint8_t>& storage,
                            const TensorRecord& weight,
                            const PatchTensor& patch);

// Overwrites an FP32 tensor buffer with BF16 patch weights rounded through
// `base_dtype` so the resulting values match `rwkv_peft_weight_merge` bit-for-bit.
void apply_patch_to_float(std::vector<float>& values,
                          TensorDType base_dtype,
                          const PatchTensor& patch);

}  // namespace peft
}  // namespace llm_infer

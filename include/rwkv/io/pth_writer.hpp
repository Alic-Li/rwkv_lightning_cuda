#pragma once
#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>
namespace llm_infer {
struct WriteTensor {
  std::string name;
  std::vector<int> shape;
  bool fp16 = false;
  std::vector<std::uint8_t> data;
  bool bf16 = false; // exclusive with fp16; defaults retain the existing ABI

};
struct StreamingTensorMeta {
  std::string name;
  std::vector<int> shape;
  bool fp16 = false;
  bool bf16 = false;
};
// Atomic stored-ZIP PyTorch state dictionary. No Python runtime dependency.
void write_pth(const std::string &, const std::vector<WriteTensor> &,
               const std::string &adapter_manifest = {},
               const std::string &manifest_entry = "archive/miss.json");
// Streaming stored-ZIP64 PyTorch state dictionary: materializes one tensor at
// a time via `fill_tensor(index, out_bytes)` so multi-GB checkpoints (e.g.
// 7.2B BF16 = 14.4 GB) use bounded host RAM (~1 tensor).
void write_pth_streaming(
    const std::string &path, const std::vector<StreamingTensorMeta> &metas,
    const std::function<void(std::size_t, std::vector<std::uint8_t> &)>
        &fill_tensor,
    const std::string &adapter_manifest = {},
    const std::string &manifest_entry = "archive/miss.json");
} // namespace llm_infer

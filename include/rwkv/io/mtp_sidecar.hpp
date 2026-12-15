#pragma once
#include <cstdint>
#include <fstream>
#include <json/json.h>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace rwkv::mtp_io {
// Only read tensors with the precise shape and byte range required by v1.
class Sidecar {
  std::ifstream file;
  Json::Value header;
  uint64_t base, length;

public:
  explicit Sidecar(const std::string &path)
      : file(path, std::ios::binary | std::ios::ate) {
    if (!file)
      throw std::runtime_error("cannot open MTP file " + path);
    length = file.tellg();
    file.seekg(0);
    uint64_t size = 0;
    if (!file.read(reinterpret_cast<char *>(&size), 8) || size > (1 << 20) ||
        size + 8 > length)
      throw std::runtime_error("invalid MTP safetensors header length");
    base = 8 + size;
    std::string json(size, '\0'), error;
    Json::CharReaderBuilder builder;
    builder["rejectDupKeys"] = true;
    std::unique_ptr<Json::CharReader> reader(builder.newCharReader());
    if (!file.read(json.data(), size) ||
        !reader->parse(json.data(), json.data() + size, &header, &error))
      throw std::runtime_error("invalid MTP safetensors header " + error);
  }
  template <class T>
  std::vector<T> read(const std::string &key, const std::vector<int> &shape) {
    const auto &entry = header[key];
    const auto &offsets = entry["data_offsets"];
    Json::Value dims(Json::arrayValue);
    size_t count = 1;
    for (auto dim : shape) {
      dims.append(Json::Int64(dim));
      count *= dim;
    }
    const size_t bytes = count * sizeof(T);
    std::vector<T> data(count);
    if (entry["dtype"].asString() != (sizeof(T) == 8 ? "I64" : "BF16") ||
        entry["shape"] != dims || offsets.size() != 2 ||
        !offsets[0].isUInt64() || !offsets[1].isUInt64() ||
        offsets[1].asUInt64() > length - base ||
        offsets[0].asUInt64() > offsets[1].asUInt64() ||
        offsets[1].asUInt64() - offsets[0].asUInt64() != bytes ||
        !file.seekg(base + offsets[0].asUInt64())
             .read(reinterpret_cast<char *>(data.data()), bytes))
      throw std::runtime_error("invalid or missing MTP tensor " + key);
    return data;
  }
};

inline std::vector<int64_t> read_vocab(Sidecar &file, int size) {
  auto ids = file.read<int64_t>("draft_vocab", {size});
  std::vector<bool> seen(size);
  for (auto id : ids) {
    if (id < 0 || id >= size || seen[id])
      throw std::runtime_error("invalid MTP draft_vocab");
    seen[id] = true;
  }
  return ids;
}
} // namespace rwkv::mtp_io

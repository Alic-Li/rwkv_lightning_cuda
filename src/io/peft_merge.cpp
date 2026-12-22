#include "rwkv/io/peft_merge.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <json/json.h>
#include <limits>
#include <memory>
#include <openssl/evp.h>
#include <set>
#include <sstream>
#include <stdexcept>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace llm_infer {
namespace peft {
namespace {

namespace fs = std::filesystem;

void require(bool ok, const std::string& message) {
  if (!ok)
    throw std::runtime_error(message);
}

template <class T>
T take(Result<T> result) {
  require(result.ok(), result.status().message());
  return std::move(result.value());
}

struct Hash {
  std::unique_ptr<EVP_MD_CTX, decltype(&EVP_MD_CTX_free)> ctx{
      EVP_MD_CTX_new(), EVP_MD_CTX_free};
  Hash() {
    require(ctx && EVP_DigestInit_ex(ctx.get(), EVP_sha256(), nullptr) == 1,
            "SHA256 init failed");
  }
  void add(const void* p, std::size_t n) {
    require(EVP_DigestUpdate(ctx.get(), p, n) == 1, "SHA256 update failed");
  }
  std::string finish() {
    unsigned char bytes[32];
    unsigned n = 0;
    require(EVP_DigestFinal_ex(ctx.get(), bytes, &n) == 1 && n == 32,
            "SHA256 finalize failed");
    std::ostringstream out;
    for (auto b : bytes)
      out << std::hex << std::setw(2) << std::setfill('0') << int(b);
    return out.str();
  }
};

std::string hash_file(const fs::path& path) {
  std::ifstream f(path, std::ios::binary);
  require(bool(f), "cannot open file for SHA256: " + path.string());
  Hash hash;
  std::vector<char> buf(1 << 20);
  while (f) {
    f.read(buf.data(), static_cast<std::streamsize>(buf.size()));
    const auto got = f.gcount();
    if (got > 0)
      hash.add(buf.data(), static_cast<std::size_t>(got));
  }
  require(f.eof(), "error reading file for SHA256: " + path.string());
  return hash.finish();
}

std::uint64_t contiguous_numel(const TensorRecord& w) {
  require(!w.shape.empty() && w.shape.size() == w.stride.size(),
          "invalid shape/stride: " + w.name);
  std::uint64_t expected = 1;
  for (std::size_t i = w.shape.size(); i-- > 0;) {
    require(w.shape[i] > 0 && w.stride[i] >= 0,
            "invalid tensor dimensions: " + w.name);
    require(w.shape[i] == 1 || static_cast<std::uint64_t>(w.stride[i]) == expected,
            "tensor must be contiguous: " + w.name);
    const auto dim = static_cast<std::uint64_t>(w.shape[i]);
    require(expected <= UINT64_MAX / dim, "tensor size overflow: " + w.name);
    expected *= dim;
  }
  return expected;
}

float read_value(const std::uint8_t* p, TensorDType dtype) {
  if (dtype == TensorDType::kFloat32) {
    float v = 0.0f;
    std::memcpy(&v, p, 4);
    return v;
  }
  std::uint16_t bits = 0;
  std::memcpy(&bits, p, 2);
  return dtype == TensorDType::kBFloat16 ? bf16_bits_to_float(bits)
                                         : f16_bits_to_float(bits);
}

bool write_value(std::uint8_t* p, TensorDType dtype, float value) {
  if (!std::isfinite(value))
    return false;
  if (dtype == TensorDType::kFloat32) {
    std::memcpy(p, &value, 4);
    return true;
  }
  const auto bits =
      dtype == TensorDType::kBFloat16 ? float_to_bf16_bits(value) : half_rne(value);
  std::memcpy(p, &bits, 2);
  return std::isfinite(read_value(p, dtype));
}

bool round_to_dtype(float* value, TensorDType dtype) {
  if (!std::isfinite(*value))
    return false;
  if (dtype == TensorDType::kFloat32)
    return true;
  if (dtype == TensorDType::kBFloat16) {
    const std::uint16_t bits = float_to_bf16_bits(*value);
    *value = bf16_bits_to_float(bits);
    return std::isfinite(*value);
  }
  const std::uint16_t bits = half_rne(*value);
  *value = f16_bits_to_float(bits);
  return std::isfinite(*value);
}

void compute_row_delta(const Target& t, int row, float* delta) {
  if (t.a.empty()) {
    const float* d_row = t.b.data() + static_cast<std::size_t>(row) * t.rank;
    for (int col = 0; col < t.in; ++col)
      delta[col] = d_row[col % t.rank];
  } else {
    std::fill(delta, delta + t.in, 0.0f);
    for (int k = 0; k < t.rank; ++k) {
      const float b = t.b[static_cast<std::size_t>(row) * t.rank + k];
      const float* a = t.a.data() + static_cast<std::size_t>(k) * t.in;
      // SIMD requires OpenMP 4.0; MSVC's default /openmp supports 2.0.
#if defined(_OPENMP) && _OPENMP >= 201307
#pragma omp simd
#endif
      for (int col = 0; col < t.in; ++col)
        delta[col] += b * a[col];
    }
  }
}

}  // namespace

std::string normalize_method(std::string method) {
  for (auto& c : method) {
    if (c >= 'A' && c <= 'Z')
      c = static_cast<char>(c + ('a' - 'A'));
  }
  return method;
}

float parse_scale(const std::string& text) {
  std::size_t end = 0;
  float scale = 0.0f;
  try {
    scale = std::stof(text, &end);
  } catch (const std::exception&) {
    throw std::runtime_error("invalid --scale");
  }
  require(end == text.size() && std::isfinite(scale), "invalid --scale");
  return scale;
}

int parse_threads(const std::string& text) {
  std::size_t end = 0;
  int n = 0;
  try {
    n = std::stoi(text, &end);
  } catch (const std::exception&) {
    throw std::runtime_error("invalid --threads");
  }
  require(end == text.size() && n > 0 && n <= 1024, "invalid --threads");
  return n;
}

void configure_threads(int threads) {
  require(threads > 0 && threads <= 1024, "invalid --threads");
#ifdef _OPENMP
  omp_set_num_threads(threads);
#else
  require(threads == 1, "this build has no OpenMP; --threads must be 1");
#endif
}

void require_little_endian() {
  std::uint16_t endian = 1;
  require(*reinterpret_cast<std::uint8_t*>(&endian) == 1,
          "little-endian host required");
}

std::string pth_prefix(const PthArchive& archive) {
  std::string result;
  std::set<std::string> names;
  for (const auto& e : archive.entries()) {
    require(names.insert(e.name).second, "duplicate ZIP entry: " + e.name);
    require(e.is_stored(), "compressed PTH entries are unsupported: " + e.name);
    const std::string suffix = "/data.pkl";
    if (e.name.size() > suffix.size() &&
        e.name.compare(e.name.size() - suffix.size(), suffix.size(), suffix) == 0) {
      require(result.empty(), "ambiguous PTH root");
      result = e.name.substr(0, e.name.size() - suffix.size());
    }
  }
  require(!result.empty(), "PTH data.pkl not found");
  if (const auto* entry = archive.find_entry(result + "/byteorder")) {
    auto data = take(archive.read_stored_entry(*entry));
    require(std::string(data.begin(), data.end()) == "little",
            "only little-endian PTH is supported");
  }
  return result;
}

std::map<std::string, TensorRecord> pth_records_map(const PthArchive& archive) {
  std::map<std::string, TensorRecord> result;
  for (auto& t : take(parse_pth_tensor_records(archive)))
    require(result.emplace(t.name, t).second, "duplicate tensor: " + t.name);
  return result;
}

std::pair<std::uint64_t, std::uint64_t> tensor_byte_span(const TensorRecord& w) {
  require(w.shape.size() == w.stride.size(), "invalid shape/stride: " + w.name);
  std::uint64_t last = w.storage_offset;
  for (std::size_t i = 0; i < w.shape.size(); ++i) {
    require(w.shape[i] >= 0 && w.stride[i] >= 0, "invalid tensor view: " + w.name);
    if (!w.shape[i])
      return {0, 0};
    const std::uint64_t dim = static_cast<std::uint64_t>(w.shape[i] - 1);
    const std::uint64_t stride = static_cast<std::uint64_t>(w.stride[i]);
    require(!dim || stride <= (UINT64_MAX - last) / dim,
            "tensor view overflow: " + w.name);
    last += dim * stride;
  }
  const auto width = dtype_size_bytes(w.dtype);
  require(last < w.storage_size && w.storage_size <= UINT64_MAX / width,
          "tensor view exceeds storage: " + w.name);
  return {w.storage_offset * width, (last + 1) * width};
}

fs::path adapter_archive_path(fs::path path) {
  if (fs::is_directory(path))
    path /= fs::exists(path / "adapter.pth") ? "adapter.pth" : "training.pth";
  return path;
}

Adapter load_adapter(fs::path path, const std::string& requested_method) {
  const std::string req = normalize_method(requested_method);
  require(req == "miss" || req == "nora" || req == "auto",
          "--method must be auto, miss or nora");
  path = adapter_archive_path(path);
  auto archive = take(PthArchive::open(path.string(), true));
  const auto root = pth_prefix(archive);
  const auto tensors = pth_records_map(archive);

  const auto* miss_entry = archive.find_entry(root + "/miss.json");
  const auto* nora_entry = archive.find_entry(root + "/nora.json");
  require(!(miss_entry && nora_entry),
          "Adapter manifests are ambiguous (both miss.json and nora.json present)");

  const PthEntry* entry = nullptr;
  std::string method;
  if (req == "miss") {
    require(!nora_entry,
            "Adapter method does not match --method (or manifests are ambiguous)");
    entry = miss_entry;
    method = "miss";
  } else if (req == "nora") {
    require(!miss_entry,
            "Adapter method does not match --method (or manifests are ambiguous)");
    entry = nora_entry;
    method = "nora";
  } else {
    entry = nora_entry ? nora_entry : miss_entry;
    if (entry)
      method = (entry == nora_entry) ? "nora" : "miss";
  }

  std::string metadata;
  if (entry) {
    require(entry->uncompressed_size <= (8ULL << 20), "Adapter metadata too large");
    auto data = take(archive.read_stored_entry(*entry));
    metadata.assign(data.begin(), data.end());
  } else {
    const auto sidecar = path.parent_path() / "adapter.json";
    require(fs::exists(sidecar) && fs::file_size(sidecar) <= (8ULL << 20),
            "Adapter requires embedded metadata or sibling adapter.json; "
            "re-export legacy checkpoints first");
    std::ifstream f(sidecar);
    metadata.assign(std::istreambuf_iterator<char>(f), {});
  }

  Json::Value m;
  Json::CharReaderBuilder reader;
  reader["rejectDupKeys"] = true;
  std::string errors;
  std::istringstream stream(metadata);
  require(Json::parseFromStream(reader, stream, &m, &errors),
          "invalid Adapter JSON: " + errors);
  const bool has_patch = m.isMember("patch_sha256");
  const bool has_legacy_native = m.isMember("native_sha256");
  require(!(has_patch && has_legacy_native),
          "ambiguous Adapter manifest: both patch_sha256 and native_sha256 present");
  const bool has_sidecar = has_patch || has_legacy_native;

  if (method.empty()) {
    require(m["method"].isString() &&
                (m["method"].asString() == "miss" || m["method"].asString() == "nora"),
            "unsupported Adapter method in adapter.json");
    method = m["method"].asString();
  }

  const bool nora = method == "nora";
  const bool bf16 = m["dtype"] == "bfloat16";
  require(m["format_version"] == 1 && m["method"] == method &&
              m["kind"] == "inference_adapter" &&
              (bf16 || m["dtype"] == "float16") &&
              m["layout"] == (nora ? "low_rank_ba" : "modulo_rank_zero_pad"),
          "unsupported Adapter format/method/layout/dtype");
  require(m["rank"].isInt() && m["rank"].asInt() > 0 &&
              m["rank"].asInt() <= 1024 && m["scale"].isNumeric() &&
              std::isfinite(m["scale"].asFloat()) && m["alpha"].isNumeric() &&
              std::isfinite(m["alpha"].asFloat()),
          "invalid Adapter rank/scale/alpha");
  const int rank = m["rank"].asInt();
  require(!nora || (m["initialization"] == "nora_init" &&
                    m["alpha"].asFloat() == rank && m["scale"].asFloat() == 1),
          "invalid NoRA initialization/scale");

  const bool has_tensor_source = m.isMember("tensor_source");
  const std::string source =
      has_tensor_source ? m["tensor_source"].asString() : (nora ? "BA" : "D");
  const bool master = source == "master";
  if (has_sidecar) {
    require(nora && bf16,
            "weight patch sidecar is only supported for BF16 NoRA adapters");
    require(!has_tensor_source || source == "patch_bundle" ||
                source == "native_bundle",
            "unsupported Adapter tensor_source for weight patch");
  } else {
    require(master || source == (nora ? "BA" : "D"),
            "unsupported Adapter tensor_source");
  }

  const auto version = m["content_version"].asString();
  Adapter result;
  result.method = method;
  result.base = m["base_fingerprint"].asString();
  result.content_version = version;
  result.scale = m["scale"].asFloat();
  result.rank = rank;

  require(version.size() == 64 && result.base.size() == 64 &&
              m["targets"].isArray() && !m["targets"].empty(),
          "invalid Adapter identity/targets");
  require(tensors.size() ==
              m["targets"].size() * (nora ? 2 : 1) * (master ? 4 : 1) +
                  (master ? 1 : 0),
          "Adapter tensor count mismatch");

  m.removeMember("tensor_source");
  auto hashed = m;
  hashed.removeMember("content_version");
  Json::StreamWriterBuilder writer;
  writer["indentation"] = "";
  const auto canonical = Json::writeString(writer, hashed);
  Hash hash;
  hash.add(canonical.data(), canonical.size());

  std::set<std::string> seen;
  const std::set<std::string> allowed{
      "att.receptance.weight", "att.key.weight", "att.value.weight",
      "att.output.weight",     "ffn.key.weight", "ffn.value.weight"};
  for (const auto& v : m["targets"]) {
    require(v["layer"].isInt() && v["layer"].asInt() >= 0 &&
                v["layer"].asInt() < 1024 &&
                allowed.count(v["target"].asString()) &&
                v["in_features"].isInt() && v["shape"].isArray() &&
                v["shape"].size() == 2 && v["shape"][0].isInt() &&
                v["shape"][1] == rank,
            "invalid Adapter target");
    Target t{"blocks." + std::to_string(v["layer"].asInt()) + "." +
                 v["target"].asString(),
             v["in_features"].asInt(),
             v["shape"][0].asInt(),
             rank,
             {},
             {}};
    require(t.in > 0 && t.in <= (1 << 20) && t.out > 0 && t.out <= (1 << 20) &&
                seen.insert(t.name).second,
            "invalid/duplicate target: " + t.name);
    auto load = [&](const char* factor, int rows, int cols) {
      const auto name = t.name + "." + factor;
      const bool a = factor[0] == 'A';
      require(v[a ? "a_name" : "name"] == name, "Adapter factor name mismatch");
      if (a) {
        require(v["a_shape"].isArray() && v["a_shape"].size() == 2 &&
                    v["a_shape"][0] == rows && v["a_shape"][1] == cols,
                "NoRA A shape mismatch");
      }
      const auto it = tensors.find(name + (master ? ".master" : ""));
      require(it != tensors.end() &&
                  it->second.shape == std::vector<std::int64_t>{rows, cols} &&
                  it->second.dtype == (master ? TensorDType::kFloat32
                                              : (bf16 ? TensorDType::kBFloat16
                                                      : TensorDType::kFloat16)),
              "missing or mismatched factor: " + name);
      auto data =
          take(load_tensor_select(archive, it->second, bf16, !bf16, true));
      // Checkpoint masters are rounded to the declared forward dtype, exactly
      // as adapter-final.pth export; optimizer and initial State are not
      // merged.
      const auto& bits = bf16 ? data.values_bf16 : data.values_f16;
      hash.add(bits.data(), bits.size() * 2);
      for (std::size_t i = 0; i < bits.size(); ++i) {
        require(std::isfinite(data.values[i]), "nonfinite Adapter factor: " + name);
        data.values[i] =
            bf16 ? bf16_bits_to_float(bits[i]) : f16_bits_to_float(bits[i]);
        require(std::isfinite(data.values[i]), "Adapter factor overflow: " + name);
      }
      return std::move(data.values);
    };
    t.b = load(nora ? "B" : "D", t.out, rank);
    if (nora)
      t.a = load("A", rank, t.in);
    result.targets.push_back(std::move(t));
  }
  require(hash.finish() == version, "Adapter content digest mismatch");
  if (has_sidecar) {
    const std::string key = has_patch ? "patch_sha256" : "native_sha256";
    const std::string suffix = has_patch ? ".patch.pth" : ".gates.pth";
    require(m[key].isString() && m[key].asString().size() == 64,
            "invalid " + key + " in Adapter manifest");
    const fs::path sidecar = fs::path(path.string() + suffix);
    require(fs::is_regular_file(sidecar),
            "missing weight patch sidecar: " + sidecar.string());
    require(hash_file(sidecar) == m[key].asString(),
            "weight patch digest mismatch: " + sidecar.string());
    auto side_archive = take(PthArchive::open(sidecar.string(), true));
    pth_prefix(side_archive);
    const auto side_records = pth_records_map(side_archive);
    require(!side_records.empty(), "empty weight patch sidecar");
    for (const auto& [name, rec] : side_records) {
      require(seen.insert(name).second,
              "weight patch collides with adapter target: " + name);
      require(rec.dtype == TensorDType::kBFloat16,
              "weight patch tensor must be bfloat16: " + name);
      contiguous_numel(rec);
      auto data = take(load_tensor_select(side_archive, rec, true, false, true));
      for (float v : data.values)
        require(std::isfinite(v), "nonfinite weight patch value: " + name);
      result.patches.push_back(
          PatchTensor{name, rec.shape, std::move(data.values_bf16)});
    }
  }
  return result;
}

std::map<std::string, std::vector<StoragePatch>> validate_base_targets(
    const PthArchive& base,
    const std::string& root,
    const std::map<std::string, TensorRecord>& weights,
    const Adapter& adapter) {
  std::map<std::string, std::vector<StoragePatch>> replacements;
  for (const auto& t : adapter.targets) {
    const auto it = weights.find(t.name);
    require(it != weights.end(), "base target missing: " + t.name);
    const auto& w = it->second;
    require(w.shape == std::vector<std::int64_t>{t.out, t.in} &&
                w.stride == std::vector<std::int64_t>{t.in, 1},
            "base target must be contiguous [out,in]: " + t.name);
    const std::uint64_t count = static_cast<std::uint64_t>(t.out) * t.in;
    const std::uint64_t width = dtype_size_bytes(w.dtype);
    require(w.storage_offset <= w.storage_size &&
                count <= w.storage_size - w.storage_offset &&
                w.storage_size <= std::numeric_limits<std::size_t>::max() / width,
            "invalid base storage bounds: " + t.name);
    const auto span = tensor_byte_span(w);
    // Packed bases commonly put disjoint tensor views in one storage.
    // Reject overlapping aliases rather than silently changing another weight.
    for (const auto& [name, other] : weights) {
      if (name == t.name || other.storage_key != w.storage_key)
        continue;
      const auto other_span = tensor_byte_span(other);
      require(span.second <= other_span.first || other_span.second <= span.first,
              "target overlaps another tensor: " + t.name + " / " + name);
    }
    const auto storage = root + "/data/" + w.storage_key;
    const auto* e = base.find_entry(storage);
    require(e && e->uncompressed_size == w.storage_size * width,
            "base storage size mismatch: " + t.name);
    replacements[storage].push_back({&t, nullptr, span.first, span.second});
  }
  for (const auto& p : adapter.patches) {
    const auto it = weights.find(p.name);
    require(it != weights.end(), "base patch tensor missing: " + p.name);
    const auto& w = it->second;
    require(w.shape == p.shape, "base patch shape mismatch: " + p.name);
    const std::uint64_t count = contiguous_numel(w);
    require(count == p.bf16.size(), "base patch element count mismatch: " + p.name);
    const std::uint64_t width = dtype_size_bytes(w.dtype);
    require(w.storage_offset <= w.storage_size &&
                count <= w.storage_size - w.storage_offset &&
                w.storage_size <= std::numeric_limits<std::size_t>::max() / width,
            "invalid base storage bounds: " + p.name);
    const auto span = tensor_byte_span(w);
    for (const auto& [name, other] : weights) {
      if (name == p.name || other.storage_key != w.storage_key)
        continue;
      const auto other_span = tensor_byte_span(other);
      require(span.second <= other_span.first || other_span.second <= span.first,
              "patch tensor overlaps another tensor: " + p.name + " / " + name);
    }
    const auto storage = root + "/data/" + w.storage_key;
    const auto* e = base.find_entry(storage);
    require(e && e->uncompressed_size == w.storage_size * width,
            "base storage size mismatch: " + p.name);
    replacements[storage].push_back({nullptr, &p, span.first, span.second});
  }
  for (auto& [name, patches] : replacements) {
    std::sort(patches.begin(), patches.end(),
              [](const StoragePatch& a, const StoragePatch& b) {
                return a.begin < b.begin;
              });
  }
  return replacements;
}

// IEEE round-to-nearest, ties-to-even, including FP16 subnormals. The legacy
// reader's float_to_f16_bits rounds ties away and is unsuitable for new
// weights.
std::uint16_t half_rne(float value) {
  std::uint32_t bits = 0;
  std::memcpy(&bits, &value, 4);
  const std::uint32_t sign = (bits >> 16) & 0x8000u;
  const std::uint32_t magnitude = bits & 0x7fffffffu;
  const unsigned exponent = magnitude >> 23;
  if (exponent >= 143)
    return static_cast<std::uint16_t>(sign | 0x7c00u);
  if (exponent >= 113) {
    return static_cast<std::uint16_t>(
        sign |
        ((magnitude + 0xfffu + ((magnitude >> 13) & 1u) - 0x38000000u) >> 13));
  }
  if (exponent < 102)
    return static_cast<std::uint16_t>(sign);
  const unsigned shift = 126 - exponent;
  const std::uint32_t mantissa = (magnitude & 0x7fffffu) | 0x800000u;
  std::uint32_t rounded = mantissa >> shift;
  const std::uint32_t remainder = mantissa & ((1u << shift) - 1u);
  const std::uint32_t midpoint = 1u << (shift - 1);
  rounded += remainder > midpoint || (remainder == midpoint && (rounded & 1u));
  return static_cast<std::uint16_t>(sign | rounded);
}

void merge_into_storage(std::vector<std::uint8_t>& storage,
                        const TensorRecord& weight,
                        const Target& t,
                        float scale) {
  if (scale == 0.0f)
    return;  // Preserve original bits for an explicitly disabled delta.
  const auto width = dtype_size_bytes(weight.dtype);
  const std::uint64_t required =
      (weight.storage_offset + static_cast<std::uint64_t>(t.out) * t.in) * width;
  require(required <= storage.size(), "target storage slice out of bounds: " + t.name);
  auto* base = storage.data() + weight.storage_offset * width;
  int bad = 0;
#pragma omp parallel for reduction(| : bad) schedule(static)
  for (int row = 0; row < t.out; ++row) {
    // No full-size FP32 base/delta copy: one row per CPU thread.
    std::vector<float> delta(t.in);
    compute_row_delta(t, row, delta.data());
    for (int col = 0; col < t.in; ++col) {
      auto* p = base + (static_cast<std::size_t>(row) * t.in + col) * width;
      const float value = read_value(p, weight.dtype) + scale * delta[col];
      if (!write_value(p, weight.dtype, value))
        bad = 1;
    }
  }
  require(!bad,
          "merged weight is nonfinite or overflows its original dtype: " + t.name);
}

void merge_into_float(std::vector<float>& values,
                      TensorDType base_dtype,
                      const Target& t,
                      float scale) {
  require(values.size() == static_cast<std::size_t>(t.out) * static_cast<std::size_t>(t.in),
          "target float buffer size mismatch: " + t.name);
  if (scale == 0.0f)
    return;  // Preserve original values for an explicitly disabled delta.
  int bad = 0;
#pragma omp parallel for reduction(| : bad) schedule(static)
  for (int row = 0; row < t.out; ++row) {
    std::vector<float> delta(t.in);
    compute_row_delta(t, row, delta.data());
    float* row_values = values.data() + static_cast<std::size_t>(row) * t.in;
    for (int col = 0; col < t.in; ++col) {
      float value = row_values[col] + scale * delta[col];
      if (!round_to_dtype(&value, base_dtype))
        bad = 1;
      else
        row_values[col] = value;
    }
  }
  require(!bad,
          "merged weight is nonfinite or overflows its original dtype: " + t.name);
}

void apply_patch_to_storage(std::vector<std::uint8_t>& storage,
                            const TensorRecord& weight,
                            const PatchTensor& patch) {
  const std::uint64_t count = patch.bf16.size();
  const auto width = dtype_size_bytes(weight.dtype);
  const std::uint64_t required = (weight.storage_offset + count) * width;
  require(required <= storage.size(),
          "patch storage slice out of bounds: " + patch.name);
  auto* dst = storage.data() + weight.storage_offset * width;
  if (weight.dtype == TensorDType::kBFloat16) {
    std::memcpy(dst, patch.bf16.data(), static_cast<std::size_t>(count * 2));
    return;
  }
  for (std::uint64_t i = 0; i < count; ++i) {
    const float value = bf16_bits_to_float(patch.bf16[static_cast<std::size_t>(i)]);
    require(write_value(dst + i * width, weight.dtype, value),
            "patched weight is nonfinite or overflows its original dtype: " + patch.name);
  }
}

void apply_patch_to_float(std::vector<float>& values,
                          TensorDType base_dtype,
                          const PatchTensor& patch) {
  require(values.size() == patch.bf16.size(),
          "patch float buffer size mismatch: " + patch.name);
  for (std::size_t i = 0; i < patch.bf16.size(); ++i) {
    float value = bf16_bits_to_float(patch.bf16[i]);
    require(round_to_dtype(&value, base_dtype),
            "patched weight is nonfinite or overflows its original dtype: " + patch.name);
    values[i] = value;
  }
}

}  // namespace peft
}  // namespace llm_infer

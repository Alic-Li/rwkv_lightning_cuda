// Pure-CPU integration and numerical equivalence tests comparing:
//   1. Two-step: rwkv_peft_weight_merge -> rwkv_quantize
//   2. One-step: rwkv_quantize --adapter ...
// Usage: rwkv_quantize_peft_merge_test <rwkv_quantize> <rwkv_peft_weight_merge>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <json/json.h>
#include <limits>
#include <map>
#include <memory>
#include <openssl/evp.h>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef _WIN32
#include <process.h>
#else
#include <fcntl.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

#include "rwkv/io/fingerprint.hpp"
#include "rwkv/io/peft_merge.hpp"
#include "rwkv/io/pth_archive.hpp"
#include "rwkv/io/pth_tensor.hpp"
#include "rwkv/io/pth_writer.hpp"
#include "rwkv_quantized.hpp"

namespace {

namespace fs = std::filesystem;
using namespace llm_infer;

const std::array<const char*, 6> kTargetSuffixes = {
    "att.receptance.weight", "att.key.weight", "att.value.weight",
    "att.output.weight",     "ffn.key.weight", "ffn.value.weight"};

void check(bool cond, const std::string& msg) {
  if (!cond)
    throw std::runtime_error("TEST FAILED: " + msg);
}

std::string sha256_bytes(const void* data, std::size_t size) {
  std::unique_ptr<EVP_MD_CTX, decltype(&EVP_MD_CTX_free)> ctx(
      EVP_MD_CTX_new(), EVP_MD_CTX_free);
  check(ctx && EVP_DigestInit_ex(ctx.get(), EVP_sha256(), nullptr) == 1, "sha256 init");
  check(EVP_DigestUpdate(ctx.get(), data, size) == 1, "sha256 update");
  unsigned char out[32];
  unsigned int len = 0;
  check(EVP_DigestFinal_ex(ctx.get(), out, &len) == 1 && len == 32, "sha256 final");
  std::ostringstream oss;
  for (auto b : out)
    oss << std::hex << std::setw(2) << std::setfill('0') << int(b);
  return oss.str();
}

std::vector<std::uint8_t> read_file(const fs::path& path) {
  std::ifstream f(path, std::ios::binary | std::ios::ate);
  check(bool(f), "cannot open file: " + path.string());
  const auto sz = f.tellg();
  check(sz >= 0, "tellg failed: " + path.string());
  f.seekg(0);
  std::vector<std::uint8_t> buf(static_cast<std::size_t>(sz));
  if (!buf.empty()) {
    f.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
    check(bool(f), "read failed: " + path.string());
  }
  return buf;
}

void write_text(const fs::path& path, const std::string& text) {
  std::ofstream f(path, std::ios::binary | std::ios::trunc);
  check(bool(f), "cannot write text: " + path.string());
  f.write(text.data(), static_cast<std::streamsize>(text.size()));
  check(bool(f), "write text failed: " + path.string());
}

std::string canonical_json(const Json::Value& v) {
  Json::StreamWriterBuilder w;
  w["indentation"] = "";
  return Json::writeString(w, v);
}

int run_cmd(const std::vector<std::string>& args, std::string* output = nullptr) {
#ifdef _WIN32
  std::vector<const char*> argv;
  argv.reserve(args.size() + 1);
  for (const auto& s : args) argv.push_back(s.c_str());
  argv.push_back(nullptr);
  if (output) output->clear();
  return static_cast<int>(_spawnv(_P_WAIT, args[0].c_str(), argv.data()));
#else
  int pipefd[2];
  check(::pipe(pipefd) == 0, "pipe failed");
  const pid_t pid = ::fork();
  check(pid >= 0, "fork failed");
  if (pid == 0) {
    ::close(pipefd[0]);
    ::dup2(pipefd[1], STDOUT_FILENO);
    ::dup2(pipefd[1], STDERR_FILENO);
    ::close(pipefd[1]);
    std::vector<char*> argv;
    argv.reserve(args.size() + 1);
    for (const auto& s : args) argv.push_back(const_cast<char*>(s.c_str()));
    argv.push_back(nullptr);
    ::execv(args[0].c_str(), argv.data());
    ::_exit(127);
  }
  ::close(pipefd[1]);
  std::string captured;
  char buf[4096];
  ssize_t n = 0;
  while ((n = ::read(pipefd[0], buf, sizeof(buf))) > 0)
    captured.append(buf, static_cast<std::size_t>(n));
  ::close(pipefd[0]);
  int status = 0;
  check(::waitpid(pid, &status, 0) == pid, "waitpid failed");
  if (output) *output = std::move(captured);
  if (WIFEXITED(status)) return WEXITSTATUS(status);
  return 128;
#endif
}

std::vector<std::uint8_t> encode_floats(const std::vector<float>& vals, TensorDType dtype) {
  std::vector<std::uint8_t> out;
  if (dtype == TensorDType::kFloat32) {
    out.resize(vals.size() * 4);
    std::memcpy(out.data(), vals.data(), out.size());
    return out;
  }
  out.resize(vals.size() * 2);
  for (std::size_t i = 0; i < vals.size(); ++i) {
    const std::uint16_t bits = dtype == TensorDType::kBFloat16
                                   ? float_to_bf16_bits(vals[i])
                                   : peft::half_rne(vals[i]);
    out[2 * i] = static_cast<std::uint8_t>(bits);
    out[2 * i + 1] = static_cast<std::uint8_t>(bits >> 8);
  }
  return out;
}

std::vector<std::uint8_t> encode_factor_bits(const std::vector<float>& vals, TensorDType factor_dtype) {
  std::vector<std::uint8_t> out(vals.size() * 2);
  for (std::size_t i = 0; i < vals.size(); ++i) {
    // Match load_tensor_select's conversion for master->forward dtype.
    const std::uint16_t bits = factor_dtype == TensorDType::kBFloat16
                                   ? float_to_bf16_bits(vals[i])
                                   : float_to_f16_bits(vals[i]);
    out[2 * i] = static_cast<std::uint8_t>(bits);
    out[2 * i + 1] = static_cast<std::uint8_t>(bits >> 8);
  }
  return out;
}

float round_base_float(float v, TensorDType dtype) {
  if (dtype == TensorDType::kFloat32) return v;
  if (dtype == TensorDType::kBFloat16) return bf16_bits_to_float(float_to_bf16_bits(v));
  return f16_bits_to_float(peft::half_rne(v));
}

WriteTensor make_write_tensor(const std::string& name,
                              const std::vector<int>& shape,
                              const std::vector<float>& vals,
                              TensorDType dtype) {
  WriteTensor t;
  t.name = name;
  t.shape = shape;
  t.bf16 = (dtype == TensorDType::kBFloat16);
  t.fp16 = (dtype == TensorDType::kFloat16);
  t.data = encode_floats(vals, dtype);
  return t;
}

// Minimal stored-ZIP writer for testing packed shared storages & custom ZIP entries
// (like overlapping aliases or dual ambiguous manifests).
namespace mini_zip {
void u16(std::vector<std::uint8_t>& out, std::uint16_t v) {
  out.push_back(static_cast<std::uint8_t>(v));
  out.push_back(static_cast<std::uint8_t>(v >> 8));
}
void u32(std::vector<std::uint8_t>& out, std::uint32_t v) {
  for (int i = 0; i < 4; ++i) out.push_back(static_cast<std::uint8_t>(v >> (8 * i)));
}
void bytes(std::vector<std::uint8_t>& out, const void* p, std::size_t n) {
  const auto* b = static_cast<const std::uint8_t*>(p);
  out.insert(out.end(), b, b + n);
}
void str(std::vector<std::uint8_t>& out, const std::string& s) {
  bytes(out, s.data(), s.size());
}
std::uint32_t crc32_calc(const std::vector<std::uint8_t>& data) {
  std::uint32_t crc = 0xffffffffu;
  for (std::uint8_t byte : data) {
    crc ^= byte;
    for (int bit = 0; bit < 8; ++bit)
      crc = (crc >> 1) ^ (0xedb88320u & (0u - (crc & 1u)));
  }
  return ~crc;
}
void pickle_str(std::vector<std::uint8_t>& out, const std::string& s) {
  out.push_back('X');
  u32(out, static_cast<std::uint32_t>(s.size()));
  str(out, s);
}
void pickle_int(std::vector<std::uint8_t>& out, std::int32_t v) {
  if (v >= 0 && v <= 255) {
    out.push_back('K');
    out.push_back(static_cast<std::uint8_t>(v));
  } else if (v >= 0 && v <= 65535) {
    out.push_back('M');
    u16(out, static_cast<std::uint16_t>(v));
  } else {
    out.push_back('J');
    u32(out, static_cast<std::uint32_t>(v));
  }
}
void pickle_global(std::vector<std::uint8_t>& out, const char* mod, const char* name) {
  out.push_back('c');
  str(out, mod);
  out.push_back('\n');
  str(out, name);
  out.push_back('\n');
}
struct Entry {
  std::string name;
  std::vector<std::uint8_t> data;
};
void write_zip(const fs::path& path, const std::vector<Entry>& entries) {
  std::vector<std::uint8_t> out;
  std::vector<std::uint32_t> crcs(entries.size()), offsets(entries.size());
  for (std::size_t i = 0; i < entries.size(); ++i) {
    crcs[i] = crc32_calc(entries[i].data);
    offsets[i] = static_cast<std::uint32_t>(out.size());
    u32(out, 0x04034b50u);
    u16(out, 20); u16(out, 0); u16(out, 0); u16(out, 0); u16(out, 0);
    u32(out, crcs[i]);
    u32(out, static_cast<std::uint32_t>(entries[i].data.size()));
    u32(out, static_cast<std::uint32_t>(entries[i].data.size()));
    u16(out, static_cast<std::uint16_t>(entries[i].name.size()));
    u16(out, 0);
    str(out, entries[i].name);
    bytes(out, entries[i].data.data(), entries[i].data.size());
  }
  const auto cd_off = static_cast<std::uint32_t>(out.size());
  for (std::size_t i = 0; i < entries.size(); ++i) {
    u32(out, 0x02014b50u);
    u16(out, 20); u16(out, 20); u16(out, 0); u16(out, 0); u16(out, 0); u16(out, 0);
    u32(out, crcs[i]);
    u32(out, static_cast<std::uint32_t>(entries[i].data.size()));
    u32(out, static_cast<std::uint32_t>(entries[i].data.size()));
    u16(out, static_cast<std::uint16_t>(entries[i].name.size()));
    u16(out, 0); u16(out, 0); u16(out, 0); u16(out, 0); u32(out, 0);
    u32(out, offsets[i]);
    str(out, entries[i].name);
  }
  const auto cd_size = static_cast<std::uint32_t>(out.size()) - cd_off;
  u32(out, 0x06054b50u);
  u16(out, 0); u16(out, 0);
  u16(out, static_cast<std::uint16_t>(entries.size()));
  u16(out, static_cast<std::uint16_t>(entries.size()));
  u32(out, cd_size); u32(out, cd_off); u16(out, 0);
  std::ofstream f(path, std::ios::binary | std::ios::trunc);
  check(bool(f), "write_zip open failed");
  f.write(reinterpret_cast<const char*>(out.data()), static_cast<std::streamsize>(out.size()));
  check(bool(f), "write_zip write failed");
}

struct PackedSpec {
  std::string name;
  std::vector<int> shape;
  int offset_elems = 0;
};

void write_packed_pth(const fs::path& path,
                      TensorDType dtype,
                      const std::vector<float>& shared_storage,
                      const std::vector<PackedSpec>& specs) {
  std::vector<std::uint8_t> p{0x80, 2, '}', '('};
  const char* storage_cls = dtype == TensorDType::kBFloat16
                                ? "BFloat16Storage"
                                : (dtype == TensorDType::kFloat16 ? "HalfStorage" : "FloatStorage");
  for (const auto& s : specs) {
    pickle_str(p, s.name);
    pickle_global(p, "torch._utils", "_rebuild_tensor_v2");
    p.push_back('(');
    p.push_back('(');
    pickle_str(p, "storage");
    pickle_global(p, "torch", storage_cls);
    pickle_str(p, "0");
    pickle_str(p, "cpu");
    pickle_int(p, static_cast<std::int32_t>(shared_storage.size()));
    p.push_back('t');
    p.push_back('Q');
    pickle_int(p, s.offset_elems);
    p.push_back('(');
    for (int d : s.shape) pickle_int(p, d);
    p.push_back('t');
    std::vector<int> stride(s.shape.size());
    int step = 1;
    for (int j = static_cast<int>(stride.size()) - 1; j >= 0; --j) {
      stride[j] = step;
      step *= s.shape[j];
    }
    p.push_back('(');
    for (int d : stride) pickle_int(p, d);
    p.push_back('t');
    p.push_back(0x89);
    p.push_back('}');
    p.push_back('t');
    p.push_back('R');
  }
  p.push_back('u');
  p.push_back('.');
  auto data_of = [](const std::string& s) {
    return std::vector<std::uint8_t>(s.begin(), s.end());
  };
  write_zip(path, {
      {"archive/data/0", encode_floats(shared_storage, dtype)},
      {"archive/data.pkl", p},
      {"archive/byteorder", data_of("little")},
      {"archive/version", data_of("3\n")},
  });
}
}  // namespace mini_zip

struct Fixture {
  fs::path base_pth;
  fs::path adapter_path;
  TensorDType base_dtype = TensorDType::kBFloat16;
  std::map<std::string, std::vector<float>> base_floats;  // rounded as stored in base_pth
  std::map<std::string, std::pair<int, int>> target_shapes;
  std::map<std::string, std::vector<float>> factor_b;     // rounded forward-dtype floats
  std::map<std::string, std::vector<float>> factor_a;     // rounded forward-dtype floats
  int rank = 3;
  float default_scale = 1.0f;
};

enum class AdapterLayout {
  EmbeddedPth,
  PackageDir,
  CheckpointDir,
  AmbiguousManifests,
  CorruptDigest,
};

Fixture make_fixture(const fs::path& dir,
                     const std::string& method,
                     TensorDType base_dtype,
                     TensorDType factor_dtype,
                     bool master,
                     AdapterLayout layout,
                     int rank,
                     float meta_scale,
                     bool packed,
                     bool alias,
                     std::mt19937& rng) {
  fs::create_directories(dir);
  std::normal_distribution<float> dist(0.0f, 0.2f);
  std::normal_distribution<float> fdist(0.0f, 0.1f);
  auto rand_vec = [&](std::size_t n, std::normal_distribution<float>& d) {
    std::vector<float> v(n);
    for (auto& x : v) x = d(rng);
    return v;
  };

  Fixture fx;
  fx.base_pth = dir / "base.pth";
  fx.base_dtype = base_dtype;
  fx.rank = rank;
  fx.default_scale = meta_scale;

  // Non-target tensors + target matrices (ragged cols, non-square).
  std::vector<WriteTensor> base_tensors;
  auto add_base = [&](const std::string& name, const std::vector<int>& shape, TensorDType dt) {
    std::size_t n = 1;
    for (int d : shape) n *= static_cast<std::size_t>(d);
    auto raw = rand_vec(n, dist);
    std::vector<float> rounded(n);
    for (std::size_t i = 0; i < n; ++i) rounded[i] = round_base_float(raw[i], dt);
    fx.base_floats[name] = rounded;
    base_tensors.push_back(make_write_tensor(name, shape, raw, dt));
  };

  if (!packed) {
    add_base("emb.weight", {8, 7}, base_dtype);
    add_base("ln_out.weight", {7}, TensorDType::kFloat32);
    add_base("head.weight", {8, 7}, base_dtype);
    for (int i = 0; i < 6; ++i) {
      const std::string name = std::string("blocks.0.") + kTargetSuffixes[i];
      const int rows = 4 + i, cols = 7 + i;
      fx.target_shapes[name] = {rows, cols};
      add_base(name, {rows, cols}, base_dtype);
    }
    write_pth(fx.base_pth.string(), base_tensors);
  } else {
    std::vector<float> storage(5, 0.0f);  // leading padding (non-zero offset)
    std::vector<mini_zip::PackedSpec> specs;
    auto push_packed = [&](const std::string& name, const std::vector<int>& shape) {
      std::size_t n = 1;
      for (int d : shape) n *= static_cast<std::size_t>(d);
      const int off = static_cast<int>(storage.size());
      auto raw = rand_vec(n, dist);
      std::vector<float> rounded(n);
      for (std::size_t i = 0; i < n; ++i) {
        rounded[i] = round_base_float(raw[i], base_dtype);
        storage.push_back(raw[i]);
      }
      fx.base_floats[name] = rounded;
      specs.push_back({name, shape, off});
    };
    push_packed("emb.weight", {6, 5});
    push_packed("head.weight", {6, 5});
    for (int i = 0; i < 6; ++i) {
      const std::string name = std::string("blocks.0.") + kTargetSuffixes[i];
      const int rows = 4 + i, cols = 7 + i;
      fx.target_shapes[name] = {rows, cols};
      push_packed(name, {rows, cols});
    }
    push_packed("packed_untouched", {17});
    if (alias) {
      // Overlap with blocks.0.att.receptance.weight (specs[2]).
      specs.push_back({"overlapping_alias", specs[2].shape, specs[2].offset_elems});
    }
    mini_zip::write_packed_pth(fx.base_pth, base_dtype, storage, specs);
  }

  // Build adapter factors + canonical metadata + content_version digest.
  const bool nora = (method == "nora");
  Json::Value meta(Json::objectValue);
  meta["format_version"] = 1;
  meta["method"] = method;
  meta["dtype"] = (factor_dtype == TensorDType::kBFloat16) ? "bfloat16" : "float16";
  meta["layout"] = nora ? "low_rank_ba" : "modulo_rank_zero_pad";
  meta["kind"] = "inference_adapter";
  meta["rank"] = rank;
  meta["alpha"] = static_cast<double>(rank) * static_cast<double>(meta_scale);
  meta["scale"] = static_cast<double>(meta_scale);
  meta["base_fingerprint"] = rwkv7_miss::fingerprint_file(fx.base_pth.string());
  if (nora) meta["initialization"] = "nora_init";
  meta["targets"] = Json::Value(Json::arrayValue);

  std::vector<WriteTensor> adapter_tensors;
  std::vector<std::uint8_t> raw_factor_bytes;

  for (int i = 0; i < 6; ++i) {
    const std::string suffix = kTargetSuffixes[i];
    const std::string name = "blocks.0." + suffix;
    const auto [rows, cols] = fx.target_shapes.at(name);
    const std::string bname = name + (nora ? ".B" : ".D");
    Json::Value tv(Json::objectValue);
    tv["name"] = bname;
    tv["layer"] = 0;
    tv["target"] = suffix;
    tv["in_features"] = cols;
    tv["shape"].append(rows);
    tv["shape"].append(rank);
    if (nora) {
      tv["a_name"] = name + ".A";
      tv["a_shape"].append(rank);
      tv["a_shape"].append(cols);
    }
    meta["targets"].append(tv);

    auto add_factor = [&](const std::string& key, int r, int c, std::map<std::string, std::vector<float>>& store) {
      auto raw = rand_vec(static_cast<std::size_t>(r) * c, fdist);
      auto fwd_bytes = encode_factor_bits(raw, factor_dtype);
      raw_factor_bytes.insert(raw_factor_bytes.end(), fwd_bytes.begin(), fwd_bytes.end());
      // Decode exact forward-dtype floats for reference math.
      std::vector<float> fwd_floats(raw.size());
      for (std::size_t j = 0; j < raw.size(); ++j) {
        const std::uint16_t bits = static_cast<std::uint16_t>(fwd_bytes[2 * j]) |
                                   (static_cast<std::uint16_t>(fwd_bytes[2 * j + 1]) << 8);
        fwd_floats[j] = factor_dtype == TensorDType::kBFloat16 ? bf16_bits_to_float(bits)
                                                               : f16_bits_to_float(bits);
      }
      store[name] = std::move(fwd_floats);

      if (master) {
        std::vector<float> zeros(raw.size(), 0.0f);
        adapter_tensors.push_back(make_write_tensor(key + ".master", {r, c}, raw, TensorDType::kFloat32));
        adapter_tensors.push_back(make_write_tensor(key + ".gradient", {r, c}, zeros, TensorDType::kFloat32));
        adapter_tensors.push_back(make_write_tensor(key + ".adam_m", {r, c}, zeros, TensorDType::kFloat32));
        adapter_tensors.push_back(make_write_tensor(key + ".adam_v", {r, c}, zeros, TensorDType::kFloat32));
      } else {
        WriteTensor wt;
        wt.name = key;
        wt.shape = {r, c};
        wt.bf16 = (factor_dtype == TensorDType::kBFloat16);
        wt.fp16 = (factor_dtype == TensorDType::kFloat16);
        wt.data = fwd_bytes;
        adapter_tensors.push_back(std::move(wt));
      }
    };

    add_factor(bname, rows, rank, fx.factor_b);
    if (nora) add_factor(name + ".A", rank, cols, fx.factor_a);
  }

  const std::string canon = canonical_json(meta);
  std::vector<std::uint8_t> hash_input(canon.begin(), canon.end());
  hash_input.insert(hash_input.end(), raw_factor_bytes.begin(), raw_factor_bytes.end());
  meta["content_version"] = sha256_bytes(hash_input.data(), hash_input.size());
  if (layout == AdapterLayout::CorruptDigest) {
    // Flip a hex char in content_version to simulate corruption.
    std::string bad = meta["content_version"].asString();
    bad[0] = (bad[0] == '0') ? '1' : '0';
    meta["content_version"] = bad;
  }
  if (master) {
    meta["tensor_source"] = "master";
    adapter_tensors.push_back(
        make_write_tensor("initial_state", {10}, std::vector<float>(10, 0.0f), TensorDType::kFloat32));
  }

  const std::string meta_str = canonical_json(meta);
  const std::string manifest_entry = nora ? "archive/nora.json" : "archive/miss.json";

  if (layout == AdapterLayout::EmbeddedPth || layout == AdapterLayout::CorruptDigest) {
    fx.adapter_path = dir / "adapter.pth";
    write_pth(fx.adapter_path.string(), adapter_tensors, meta_str, manifest_entry);
  } else if (layout == AdapterLayout::PackageDir) {
    const fs::path pkg = dir / "pkg";
    fs::create_directories(pkg);
    write_pth((pkg / "adapter.pth").string(), adapter_tensors);
    write_text(pkg / "adapter.json", meta_str);
    fx.adapter_path = pkg;
  } else if (layout == AdapterLayout::CheckpointDir) {
    const fs::path ckpt = dir / "ckpt";
    fs::create_directories(ckpt);
    write_pth((ckpt / "training.pth").string(), adapter_tensors, meta_str, manifest_entry);
    fx.adapter_path = ckpt;
  } else if (layout == AdapterLayout::AmbiguousManifests) {
    // Write a single PTH containing BOTH archive/miss.json and archive/nora.json.
    const fs::path tmp = dir / "tmp_adapter.pth";
    write_pth(tmp.string(), adapter_tensors, meta_str, "archive/miss.json");
    auto orig = PthArchive::open(tmp.string(), false);
    check(orig.ok(), "open tmp adapter");
    std::vector<mini_zip::Entry> entries;
    for (const auto& e : orig.value().entries()) {
      auto d = orig.value().read_stored_entry(e);
      check(d.ok(), "read entry");
      entries.push_back({e.name, std::move(d.value())});
    }
    entries.push_back({"archive/nora.json", std::vector<std::uint8_t>(meta_str.begin(), meta_str.end())});
    fx.adapter_path = dir / "ambiguous.pth";
    mini_zip::write_zip(fx.adapter_path, entries);
    fs::remove(tmp);
  }
  return fx;
}

// Independent reference check for W8A16 quantization of merged weights.
void verify_quantized_values(const fs::path& rwkvq_path,
                             const Fixture& fx,
                             const std::string& method,
                             float effective_scale,
                             const std::map<std::string, std::string>& policy) {
  auto qa = QuantizedArchive::open(rwkvq_path.string());
  check(qa.ok(), "open rwkvq: " + qa.status().message());
  const bool nora = (method == "nora");

  for (const auto& [name, base_vals] : fx.base_floats) {
    const auto* rec = qa.value().find(name);
    check(rec != nullptr, "missing tensor in rwkvq: " + name);
    std::vector<float> expected = base_vals;
    if (fx.target_shapes.count(name) && effective_scale != 0.0f) {
      const auto [rows, cols] = fx.target_shapes.at(name);
      const auto& b = fx.factor_b.at(name);
      for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
          float delta = 0.0f;
          if (!nora) {
            delta = b[static_cast<std::size_t>(r) * fx.rank + (c % fx.rank)];
          } else {
            const auto& a = fx.factor_a.at(name);
            for (int k = 0; k < fx.rank; ++k)
              delta += b[static_cast<std::size_t>(r) * fx.rank + k] *
                       a[static_cast<std::size_t>(k) * cols + c];
          }
          const std::size_t idx = static_cast<std::size_t>(r) * cols + c;
          expected[idx] = round_base_float(expected[idx] + effective_scale * delta, fx.base_dtype);
        }
      }
    }

    std::vector<std::uint8_t> data;
    check(qa.value().read_data(*rec, &data).ok_status(), "read_data: " + name);
    std::string expect_type = (fx.target_shapes.count(name) || name == "head.weight")
                                  ? "w8a16"
                                  : (fx.base_dtype == TensorDType::kFloat16 && name != "ln_out.weight"
                                         ? "fp16"
                                         : "bf16");
    if (policy.count(name)) expect_type = policy.at(name);

    if (expect_type == "w8a16") {
      check(rec->dtype == QuantizedDType::kInt8, "expected kInt8 for " + name);
      std::vector<std::uint16_t> scales;
      check(qa.value().read_scales(*rec, &scales).ok_status(), "read_scales: " + name);
      const std::size_t rows = static_cast<std::size_t>(rec->shape[0]);
      const std::size_t cols = static_cast<std::size_t>(rec->shape[1]);
      check(scales.size() == rows && data.size() == rows * cols, "w8a16 size mismatch: " + name);
      for (std::size_t r = 0; r < rows; ++r) {
        float max_abs = 0.0f;
        for (std::size_t c = 0; c < cols; ++c)
          max_abs = std::max(max_abs, std::fabs(expected[r * cols + c]));
        const float s = std::max(max_abs / 127.0f, std::numeric_limits<float>::min());
        const float s_f16 = std::max(f16_bits_to_float(float_to_f16_bits(s)), 5.9604644775390625e-8f);
        check(scales[r] == float_to_f16_bits(s_f16), "scale bit mismatch: " + name);
        for (std::size_t c = 0; c < cols; ++c) {
          const long q = std::max(-127L, std::min(127L, static_cast<long>(std::nearbyint(expected[r * cols + c] / s_f16))));
          const auto got = static_cast<std::int8_t>(data[r * cols + c]);
          check(got == static_cast<std::int8_t>(q), "int8 value mismatch: " + name);
        }
      }
    } else if (expect_type == "bf16") {
      check(rec->dtype == QuantizedDType::kBFloat16, "expected kBFloat16 for " + name);
      check(data.size() == expected.size() * 2, "bf16 size mismatch: " + name);
      for (std::size_t i = 0; i < expected.size(); ++i) {
        const std::uint16_t got = static_cast<std::uint16_t>(data[2 * i]) |
                                  (static_cast<std::uint16_t>(data[2 * i + 1]) << 8);
        check(got == float_to_bf16_bits(expected[i]), "bf16 mismatch: " + name);
      }
    } else if (expect_type == "fp16") {
      check(rec->dtype == QuantizedDType::kFloat16, "expected kFloat16 for " + name);
      check(data.size() == expected.size() * 2, "fp16 size mismatch: " + name);
      for (std::size_t i = 0; i < expected.size(); ++i) {
        const std::uint16_t got = static_cast<std::uint16_t>(data[2 * i]) |
                                  (static_cast<std::uint16_t>(data[2 * i + 1]) << 8);
        check(got == peft::half_rne(expected[i]), "fp16 mismatch: " + name);
      }
    }
  }
}

struct TempDir {
  fs::path path;
  TempDir() {
    const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
    path = fs::temp_directory_path() / ("rwkv_qpeft_test_" + std::to_string(stamp));
    fs::create_directories(path);
  }
  ~TempDir() {
    std::error_code ignored;
    fs::remove_all(path, ignored);
  }
};

}  // namespace

int main(int argc, char** argv) {
  if (argc != 3) {
    std::cerr << "usage: " << argv[0] << " <rwkv_quantize> <rwkv_peft_weight_merge>\n";
    return 2;
  }
  const std::string quantizer = argv[1];
  const std::string merger = argv[2];
  TempDir tmp;
  std::mt19937 rng(20261208u);
  int case_id = 0;
  auto next_dir = [&]() { return tmp.path / ("case_" + std::to_string(++case_id)); };

  try {
    // 1. CLI --help and --version / -v smoke checks.
    {
      std::string out;
      check(run_cmd({quantizer, "--help"}, &out) == 0 && out.find("--adapter") != std::string::npos,
            "quantize --help");
      check(run_cmd({quantizer, "--version"}, &out) == 0 && out.rfind("rwkv_quantize ", 0) == 0,
            "quantize --version");
      check(run_cmd({quantizer, "-v"}, &out) == 0 && out.rfind("rwkv_quantize ", 0) == 0,
            "quantize -v");
      check(run_cmd({merger, "--help"}, &out) == 0, "merger --help");
      check(run_cmd({merger, "--version"}, &out) == 0 && out.rfind("rwkv_peft_weight_merge ", 0) == 0,
            "merger --version");
    }

    // 2. Full matrix: method x base_dtype x factor_dtype x master.
    //    Verify exact BYTE-FOR-BYTE match between two-step and one-step, plus
    //    independent numerical verification!
    for (const std::string& method : {"miss", "nora"}) {
      for (TensorDType base_dt : {TensorDType::kBFloat16, TensorDType::kFloat16, TensorDType::kFloat32}) {
        for (TensorDType fac_dt : {TensorDType::kBFloat16, TensorDType::kFloat16}) {
          for (bool master : {false, true}) {
            const fs::path d = next_dir();
            const float meta_scale = (method == "miss") ? 0.25f : 1.0f;
            auto fx = make_fixture(d, method, base_dt, fac_dt, master,
                                   AdapterLayout::EmbeddedPth, 3, meta_scale, false, false, rng);
            const fs::path merged_pth = d / "merged.pth";
            const fs::path two_step = d / "two_step.rwkvq";
            const fs::path one_step = d / "one_step.rwkvq";
            std::string log;
            check(run_cmd({merger, "--method", method, "--model", fx.base_pth.string(),
                           "--adapter", fx.adapter_path.string(), "--output", merged_pth.string(),
                           "--scale", "-0.5", "--threads", "1"}, &log) == 0,
                  "two-step merge failed: " + log);
            check(run_cmd({quantizer, "--threads", "1", merged_pth.string(), two_step.string()}, &log) == 0,
                  "two-step quantize failed: " + log);
            check(run_cmd({quantizer, "--adapter", fx.adapter_path.string(),
                           "--scale", "-0.5", "--threads", "1",
                           fx.base_pth.string(), one_step.string()}, &log) == 0,
                  "one-step quantize failed: " + log);
            check(read_file(one_step) == read_file(two_step),
                  "byte mismatch for " + method + " base=" + dtype_name(base_dt) +
                      " factor=" + dtype_name(fac_dt) + (master ? " master" : " exported"));
            check(!fs::exists(one_step.string() + ".source.json"),
                  "inline merged output must not create .source.json");
            verify_quantized_values(one_step, fx, method, -0.5f, {});
          }
        }
      }
    }
    std::cout << "[PASS] 24-combo method x base_dtype x factor_dtype x master byte-exact matrix\n";

    // 3. Default metadata scale, explicit case-insensitive --method, and --scale 0.
    for (const std::string& method : {"miss", "nora"}) {
      const fs::path d = next_dir();
      const float meta_scale = (method == "miss") ? 0.25f : 1.0f;
      auto fx = make_fixture(d, method, TensorDType::kBFloat16, TensorDType::kBFloat16, false,
                             AdapterLayout::EmbeddedPth, 3, meta_scale, false, false, rng);
      const fs::path merged_pth = d / "merged.pth";
      const fs::path two_step = d / "two_step.rwkvq";
      const fs::path one_step = d / "one_step.rwkvq";
      const fs::path baseline = d / "baseline.rwkvq";
      const fs::path zero_step = d / "zero_step.rwkvq";
      std::string upper = method;
      for (auto& c : upper) c = static_cast<char>(c - 'a' + 'A');
      std::string log;

      check(run_cmd({merger, "--method", upper, "--model", fx.base_pth.string(),
                     "--adapter", fx.adapter_path.string(), "--output", merged_pth.string(),
                     "--threads", "1"}, &log) == 0, "default scale merge: " + log);
      check(run_cmd({quantizer, merged_pth.string(), two_step.string()}, &log) == 0,
            "default scale quant: " + log);
      check(run_cmd({quantizer, "--adapter", fx.adapter_path.string(), "--method", upper,
                     fx.base_pth.string(), one_step.string()}, &log) == 0,
            "default scale one-step: " + log);
      check(read_file(one_step) == read_file(two_step), "default scale byte mismatch: " + method);
      verify_quantized_values(one_step, fx, method, meta_scale, {});

      // --scale 0 matches unmerged baseline byte-for-byte.
      check(run_cmd({quantizer, fx.base_pth.string(), baseline.string()}, &log) == 0,
            "baseline quant: " + log);
      check(run_cmd({quantizer, "--adapter", fx.adapter_path.string(), "--scale", "0",
                     fx.base_pth.string(), zero_step.string()}, &log) == 0,
            "zero scale quant: " + log);
      check(read_file(zero_step) == read_file(baseline), "scale=0 must match unmodified baseline");
    }
    std::cout << "[PASS] default metadata scale, explicit --method, and --scale 0\n";

    // 4. Package directory (adapter.pth + adapter.json) and checkpoint directory (training.pth) with --method auto.
    for (const std::string& method : {"miss", "nora"}) {
      for (AdapterLayout layout : {AdapterLayout::PackageDir, AdapterLayout::CheckpointDir}) {
        const fs::path d = next_dir();
        const bool master = (layout == AdapterLayout::CheckpointDir);
        auto fx = make_fixture(d, method, TensorDType::kBFloat16, TensorDType::kBFloat16, master,
                               layout, 3, 1.0f, false, false, rng);
        const fs::path merged_pth = d / "merged.pth";
        const fs::path two_step = d / "two_step.rwkvq";
        const fs::path one_step = d / "one_step.rwkvq";
        std::string log;
        check(run_cmd({merger, "--method", method, "--model", fx.base_pth.string(),
                       "--adapter", fx.adapter_path.string(), "--output", merged_pth.string(),
                       "--threads", "1"}, &log) == 0, "dir merge: " + log);
        check(run_cmd({quantizer, merged_pth.string(), two_step.string()}, &log) == 0,
              "dir two-step quant: " + log);
        check(run_cmd({quantizer, "--adapter", fx.adapter_path.string(),
                       fx.base_pth.string(), one_step.string()}, &log) == 0,
              "dir one-step quant: " + log);
        check(read_file(one_step) == read_file(two_step), "dir layout byte mismatch: " + method);
        std::vector<fs::path> package_inputs{
            fx.adapter_path / (master ? "training.pth" : "adapter.pth")};
        if (!master) package_inputs.push_back(fx.adapter_path / "adapter.json");
        for (const auto& input : package_inputs) {
          const auto original = read_file(input);
          check(run_cmd({quantizer, "--adapter", fx.adapter_path.string(),
                         fx.base_pth.string(), input.string()}, &log) != 0,
                "output overwrote a package input: " + input.string());
          check(read_file(input) == original, "package input changed: " + input.string());
        }
      }
    }
    std::cout << "[PASS] package directory and checkpoint directory auto-detection\n";

    // 5. Policy overrides (bf16 & fp16 on merged targets) + packed shared storage + rank > in_features.
    {
      for (const std::string& method : {"miss", "nora"}) {
        const fs::path d = next_dir();
        auto fx = make_fixture(d, method, TensorDType::kBFloat16, TensorDType::kBFloat16, false,
                               AdapterLayout::EmbeddedPth, 16, 1.0f, true, false, rng);
        const fs::path policy_path = d / "policy.json";
        write_text(policy_path,
                   R"({"blocks.0.att.output.weight":"bf16","blocks.0.att.key.weight":"fp16"})");
        const fs::path merged_pth = d / "merged.pth";
        const fs::path two_step = d / "two_step.rwkvq";
        const fs::path one_step = d / "one_step.rwkvq";
        std::string log;
        check(run_cmd({merger, "--method", method, "--model", fx.base_pth.string(),
                       "--adapter", fx.adapter_path.string(), "--output", merged_pth.string(),
                       "--threads", "1"}, &log) == 0, "packed merge: " + log);
        check(run_cmd({quantizer, "--policy", policy_path.string(),
                       merged_pth.string(), two_step.string()}, &log) == 0,
              "packed two-step quant: " + log);
        check(run_cmd({quantizer, "--policy", policy_path.string(),
                       "--adapter", fx.adapter_path.string(),
                       fx.base_pth.string(), one_step.string()}, &log) == 0,
              "packed one-step quant: " + log);
        check(read_file(one_step) == read_file(two_step), "packed+policy byte mismatch: " + method);
        verify_quantized_values(one_step, fx, method, 1.0f,
                                {{"blocks.0.att.output.weight", "bf16"},
                                 {"blocks.0.att.key.weight", "fp16"}});
      }
    }
    std::cout << "[PASS] packed shared storage, rank > in_features, and --policy overrides\n";

    // 6. .source.json lifecycle: created without --adapter, omitted and stale sidecar removed with --adapter.
    {
      const fs::path d = next_dir();
      auto fx = make_fixture(d, "nora", TensorDType::kBFloat16, TensorDType::kBFloat16, false,
                             AdapterLayout::EmbeddedPth, 3, 1.0f, false, false, rng);
      const fs::path out = d / "model.rwkvq";
      const fs::path sidecar = d / "model.rwkvq.source.json";
      std::string log;
      check(run_cmd({quantizer, fx.base_pth.string(), out.string()}, &log) == 0,
            "plain quantize: " + log);
      check(fs::exists(sidecar), "plain quantize must write .source.json");
      const std::string base_sha = rwkv7_miss::fingerprint_file(fx.base_pth.string());
      check(rwkv7_miss::source_fingerprint(out.string()) == base_sha,
            "plain quantize source_fingerprint must match base PTH");

      // Overwrite the same output path with --adapter: stale sidecar must be removed!
      check(run_cmd({quantizer, "--adapter", fx.adapter_path.string(),
                     fx.base_pth.string(), out.string()}, &log) == 0,
            "overwrite with adapter: " + log);
      check(!fs::exists(sidecar), "stale .source.json must be removed on inline-merged overwrite");
      const std::string merged_sha = rwkv7_miss::fingerprint_file(out.string());
      check(rwkv7_miss::source_fingerprint(out.string()) == merged_sha,
            "inline-merged source_fingerprint must fall back to archive SHA256");
      check(merged_sha != base_sha, "merged archive SHA256 must differ from base PTH SHA256");
    }
    std::cout << "[PASS] .source.json creation and stale sidecar cleanup\n";

    // 7. Error & safety checks (all must fail non-zero and leave output untouched/clean).
    {
      const fs::path d = next_dir();
      auto fx = make_fixture(d, "miss", TensorDType::kFloat16, TensorDType::kBFloat16, false,
                             AdapterLayout::EmbeddedPth, 3, 1.0f, false, false, rng);
      const fs::path out = d / "sentinel.rwkvq";
      write_text(out, "keep-me");
      auto assert_fails_clean = [&](const std::vector<std::string>& cmd, const std::string& label) {
        std::string log;
        const int rc = run_cmd(cmd, &log);
        check(rc != 0, label + " unexpectedly succeeded: " + log);
        check(read_file(out) == std::vector<std::uint8_t>({'k', 'e', 'e', 'p', '-', 'm', 'e'}),
              label + " corrupted existing output");
      };

      const fs::path sidecar = out.string() + ".source.json";
      const auto check_sidecar_collision = [&](const fs::path& input, bool is_adapter) {
        fs::copy_file(input, sidecar);
        assert_fails_clean({quantizer, "--adapter", (is_adapter ? sidecar : fx.adapter_path).string(),
                            (is_adapter ? fx.base_pth : sidecar).string(), out.string()},
                           "input equals output sidecar");
        check(read_file(sidecar) == read_file(input), "sidecar collision damaged input");
        fs::remove(sidecar);
      };
      check_sidecar_collision(fx.adapter_path, true);
      check_sidecar_collision(fx.base_pth, false);
      fs::create_directory(sidecar);
      write_text(sidecar / "child", "keep child");
      assert_fails_clean({quantizer, "--adapter", fx.adapter_path.string(),
                          fx.base_pth.string(), out.string()}, "sidecar is a nonempty directory");
      check(fs::exists(sidecar / "child"), "sidecar directory changed");
      fs::remove_all(sidecar);

      // Wrong explicit --method
      assert_fails_clean({quantizer, "--adapter", fx.adapter_path.string(), "--method", "nora",
                          fx.base_pth.string(), out.string()}, "wrong method");
      // Invalid --scale values
      for (const std::string& bad_scale : {"nan", "inf", "1junk"}) {
        assert_fails_clean({quantizer, "--adapter", fx.adapter_path.string(), "--scale", bad_scale,
                            fx.base_pth.string(), out.string()}, "bad scale " + bad_scale);
      }
      // --method / --scale without --adapter
      assert_fails_clean({quantizer, "--method", "nora", fx.base_pth.string(), out.string()},
                         "--method without --adapter");
      assert_fails_clean({quantizer, "--scale", "1.0", fx.base_pth.string(), out.string()},
                         "--scale without --adapter");
      // --adapter combined with --calibrated
      const fs::path cal = d / "cal.json";
      write_text(cal, "{}");
      assert_fails_clean({quantizer, "--adapter", fx.adapter_path.string(),
                          "--calibrated", cal.string(), fx.base_pth.string(), out.string()},
                         "--adapter + --calibrated");
      // Wrong base model (SHA256 mismatch)
      const fs::path other_base = d / "other.pth";
      write_pth(other_base.string(),
                {make_write_tensor("unrelated", {2}, {1.0f, 2.0f}, TensorDType::kFloat32)});
      assert_fails_clean({quantizer, "--adapter", fx.adapter_path.string(),
                          other_base.string(), out.string()}, "wrong base SHA256");
      // FP16 overflow
      assert_fails_clean({quantizer, "--adapter", fx.adapter_path.string(), "--scale", "1e30",
                          fx.base_pth.string(), out.string()}, "fp16 overflow");

      // Ambiguous manifests (both miss.json and nora.json)
      auto amb = make_fixture(next_dir(), "miss", TensorDType::kBFloat16, TensorDType::kBFloat16, false,
                              AdapterLayout::AmbiguousManifests, 3, 1.0f, false, false, rng);
      assert_fails_clean({quantizer, "--adapter", amb.adapter_path.string(),
                          amb.base_pth.string(), out.string()}, "ambiguous manifests auto");
      assert_fails_clean({quantizer, "--adapter", amb.adapter_path.string(), "--method", "miss",
                          amb.base_pth.string(), out.string()}, "ambiguous manifests explicit");

      // Corrupt content_version digest
      auto bad_dig = make_fixture(next_dir(), "nora", TensorDType::kBFloat16, TensorDType::kBFloat16, false,
                                  AdapterLayout::CorruptDigest, 3, 1.0f, false, false, rng);
      assert_fails_clean({quantizer, "--adapter", bad_dig.adapter_path.string(),
                          bad_dig.base_pth.string(), out.string()}, "corrupt digest");

      // Overlapping storage alias in base
      auto aliased = make_fixture(next_dir(), "miss", TensorDType::kBFloat16, TensorDType::kBFloat16, false,
                                  AdapterLayout::EmbeddedPth, 3, 1.0f, true, true, rng);
      assert_fails_clean({quantizer, "--adapter", aliased.adapter_path.string(),
                          aliased.base_pth.string(), out.string()}, "overlapping alias");

      // Duplicate option, missing value, output == adapter, invalid --threads
      assert_fails_clean({quantizer, "--adapter", fx.adapter_path.string(),
                          "--adapter", fx.adapter_path.string(),
                          fx.base_pth.string(), out.string()}, "duplicate --adapter");
      assert_fails_clean({quantizer, fx.base_pth.string(), out.string(), "--adapter"},
                         "missing option value");
      assert_fails_clean({quantizer, "--adapter", fx.adapter_path.string(),
                          fx.base_pth.string(), fx.adapter_path.string()}, "output == adapter");
      assert_fails_clean({quantizer, "--threads", "0", fx.base_pth.string(), out.string()},
                         "threads=0");

      // Multi-thread OpenMP determinism vs no-OpenMP rejection
      const fs::path mt_d = next_dir();
      auto mt_fx = make_fixture(mt_d, "nora", TensorDType::kBFloat16, TensorDType::kBFloat16, false,
                                AdapterLayout::EmbeddedPth, 8, 1.0f, false, false, rng);
      const fs::path t1 = mt_d / "t1.rwkvq";
      const fs::path t4 = mt_d / "t4.rwkvq";
      std::string log;
      check(run_cmd({quantizer, "--adapter", mt_fx.adapter_path.string(), "--threads", "1",
                     mt_fx.base_pth.string(), t1.string()}, &log) == 0, "t1 failed: " + log);
#ifdef RWKV_TEST_HAS_OPENMP
      check(run_cmd({quantizer, "--adapter", mt_fx.adapter_path.string(), "--threads", "4",
                     mt_fx.base_pth.string(), t4.string()}, &log) == 0, "t4 failed: " + log);
      check(read_file(t4) == read_file(t1), "OpenMP --threads 4 must match --threads 1 byte-for-byte");
#else
      check(run_cmd({quantizer, "--adapter", mt_fx.adapter_path.string(), "--threads", "2",
                     mt_fx.base_pth.string(), t4.string()}, &log) != 0,
            "no-OpenMP build must reject --threads > 1");
      check(!fs::exists(t4), "failed --threads 2 must not leave output");
#endif
    }
    std::cout << "[PASS] all error, safety & threading checks\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << "\n";
    return 1;
  }
}

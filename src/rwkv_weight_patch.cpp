// CPU-only weight patch applier for NoRA exports with .patch.pth (or legacy
// .gates.pth) sidecars. Patches either a source-pinned W8A16 .rwkvq runtime or
// a floating-point .pth base, writes a rebound adapter.pth (stripped of
// patch_sha256/native_sha256), and emits receipt.json atomically.
#include "rwkv/io/fingerprint.hpp"
#include "rwkv/io/peft_merge.hpp"
#include "rwkv/io/pth_tensor.hpp"
#include "rwkv/version.hpp"
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <json/json.h>
#include <map>
#include <openssl/evp.h>
#include <random>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
#include <zlib.h>

namespace {
namespace fs = std::filesystem;
using namespace llm_infer;

void require(bool ok, const std::string &message) {
  if (!ok)
    throw std::runtime_error(message);
}

template <class T> T take(Result<T> result) {
  require(result.ok(), result.status().message());
  return std::move(result.value());
}

struct Sha256 {
  EVP_MD_CTX *ctx = EVP_MD_CTX_new();
  Sha256() {
    require(ctx && EVP_DigestInit_ex(ctx, EVP_sha256(), nullptr) == 1,
            "SHA256 init failed");
  }
  ~Sha256() { EVP_MD_CTX_free(ctx); }
  void add(const void *p, size_t n) {
    require(EVP_DigestUpdate(ctx, p, n) == 1, "SHA256 update failed");
  }
  std::string finish() {
    unsigned char bytes[32];
    unsigned n = 0;
    require(EVP_DigestFinal_ex(ctx, bytes, &n) == 1 && n == 32,
            "SHA256 finalize failed");
    std::ostringstream out;
    for (auto b : bytes)
      out << std::hex << std::setw(2) << std::setfill('0') << int(b);
    return out.str();
  }
};

std::string canonical_json(const Json::Value &v) {
  Json::StreamWriterBuilder w;
  w["indentation"] = "";
  return Json::writeString(w, v);
}

Json::Value parse_json_text(const std::string &text, const std::string &what) {
  Json::Value v;
  Json::CharReaderBuilder r;
  r["rejectDupKeys"] = true;
  std::string errs;
  std::istringstream ss(text);
  require(Json::parseFromStream(r, ss, &v, &errs),
          "invalid " + what + ": " + errs);
  return v;
}

// Stored ZIP64 writer with valid CRCs, readable by torch.load, unzip and
// PthArchive. Deterministic (zero timestamps).
class ZipWriter {
  struct Entry {
    std::string name;
    uint64_t offset, size;
    uint32_t crc;
  };
  std::ofstream file;
  std::vector<Entry> entries;
  void integer(uint64_t value, unsigned n) {
    for (unsigned i = 0; i < n; ++i)
      file.put(char(value >> (8 * i)));
  }

public:
  explicit ZipWriter(const fs::path &path) : file(path, std::ios::binary) {
    require(bool(file), "cannot create output staging file: " + path.string());
    file.exceptions(std::ios::badbit | std::ios::failbit);
  }
  template <class Producer>
  void add(const std::string &name, uint64_t size, Producer produce) {
    require(name.size() <= 65535, "ZIP entry name too long");
    Entry e{name, uint64_t(file.tellp()), size, 0};
    integer(0x04034b50, 4);
    integer(45, 2);
    integer(0x800, 2);
    integer(0, 2);
    integer(0, 4);
    integer(0, 4);
    integer(0xffffffff, 4);
    integer(0xffffffff, 4);
    integer(e.name.size(), 2);
    integer(20, 2);
    file.write(e.name.data(), e.name.size());
    integer(1, 2);
    integer(16, 2);
    integer(e.size, 8);
    integer(e.size, 8);
    uint64_t written = 0;
    produce([&](const uint8_t *data, size_t n) {
      require(n <= e.size - written, "ZIP payload exceeds declared size");
      written += n;
      while (n) {
        const size_t chunk = std::min<size_t>(n, 4 << 20);
        e.crc = uint32_t(crc32(e.crc, data, uInt(chunk)));
        file.write(reinterpret_cast<const char *>(data), chunk);
        data += chunk;
        n -= chunk;
      }
    });
    require(written == e.size, "ZIP payload shorter than declared size");
    auto end = file.tellp();
    file.seekp(e.offset + 14);
    integer(e.crc, 4);
    file.seekp(end);
    entries.push_back(std::move(e));
  }
  void finish() {
    const uint64_t start = uint64_t(file.tellp());
    for (const auto &e : entries) {
      integer(0x02014b50, 4);
      integer(45, 2);
      integer(45, 2);
      integer(0x800, 2);
      integer(0, 2);
      integer(0, 4);
      integer(e.crc, 4);
      integer(0xffffffff, 4);
      integer(0xffffffff, 4);
      integer(e.name.size(), 2);
      integer(28, 2);
      integer(0, 2);
      integer(0, 2);
      integer(0, 2);
      integer(0, 4);
      integer(0xffffffff, 4);
      file.write(e.name.data(), e.name.size());
      integer(1, 2);
      integer(24, 2);
      integer(e.size, 8);
      integer(e.size, 8);
      integer(e.offset, 8);
    }
    const uint64_t end = uint64_t(file.tellp());
    integer(0x06064b50, 4);
    integer(44, 8);
    integer(45, 2);
    integer(45, 2);
    integer(0, 4);
    integer(0, 4);
    integer(entries.size(), 8);
    integer(entries.size(), 8);
    integer(end - start, 8);
    integer(start, 8);
    integer(0x07064b50, 4);
    integer(0, 4);
    integer(end, 8);
    integer(1, 4);
    integer(0x06054b50, 4);
    integer(0, 4);
    integer(0xffffffff, 4);
    integer(0xffffffff, 4);
    integer(0xffffffff, 4);
    integer(0, 2);
    file.close();
  }
};

struct Staging {
  fs::path dir;
  bool published = false;
  explicit Staging(const fs::path &output) {
    const auto parent = output.parent_path();
    require(parent.empty() || fs::is_directory(parent),
            "output parent directory does not exist: " + parent.string());
    std::random_device random;
    std::error_code last_error;
    for (int i = 0; i < 100; ++i) {
      auto candidate = output;
      candidate += ".patch-" + std::to_string(random());
      if (fs::create_directory(candidate, last_error)) {
        dir = candidate;
        return;
      }
    }
    throw std::runtime_error("cannot reserve output staging directory" +
                             (last_error ? ": " + last_error.message() : ""));
  }
  ~Staging() {
    if (!published && !dir.empty()) {
      std::error_code error;
      fs::remove_all(dir, error);
    }
  }
};

struct RwkvqRecord {
  std::vector<int64_t> shape;
  uint8_t dtype = 0;
  uint64_t data_pos = 0;
  uint64_t count = 0;
};

template <class T> T read_le(std::istream &s, const char *what) {
  T v{};
  s.read(reinterpret_cast<char *>(&v), sizeof(T));
  require(bool(s), std::string("unexpected EOF reading RWKVQ ") + what);
  return v;
}

std::map<std::string, RwkvqRecord> index_rwkvq(std::fstream &f) {
  f.seekg(0, std::ios::end);
  const uint64_t file_size = uint64_t(f.tellg());
  f.seekg(0, std::ios::beg);
  char magic[8];
  f.read(magic, 8);
  require(bool(f) && std::memcmp(magic, "RWKVQ\0\1\0", 8) == 0, "not RWKVQ");
  const uint32_t fmt = read_le<uint32_t>(f, "format");
  const uint32_t num = read_le<uint32_t>(f, "count");
  require(fmt == 1, "unsupported RWKVQ version");
  std::map<std::string, RwkvqRecord> table;
  for (uint32_t i = 0; i < num; ++i) {
    const uint32_t name_len = read_le<uint32_t>(f, "name_len");
    const uint8_t dtype = read_le<uint8_t>(f, "dtype");
    const uint8_t rank = read_le<uint8_t>(f, "rank");
    (void)read_le<uint16_t>(f, "reserved");
    const uint64_t count = read_le<uint64_t>(f, "numel");
    require(dtype <= 2, "unsupported RWKVQ dtype");
    std::string key(name_len, '\0');
    f.read(key.data(), name_len);
    require(bool(f), "unexpected EOF reading RWKVQ key");
    std::vector<int64_t> shape(rank);
    uint64_t prod = 1;
    for (uint8_t d = 0; d < rank; ++d) {
      shape[d] = read_le<int64_t>(f, "dim");
      require(shape[d] > 0, "invalid RWKVQ dim: " + key);
      require(prod <= UINT64_MAX / uint64_t(shape[d]),
              "RWKVQ shape overflow: " + key);
      prod *= uint64_t(shape[d]);
    }
    require(prod == count, "RWKVQ count mismatch: " + key);
    const uint64_t data_pos = uint64_t(f.tellg());
    require(table.emplace(key, RwkvqRecord{std::move(shape), dtype, data_pos,
                                           count})
                .second,
            "duplicate RWKVQ record: " + key);
    const uint64_t data_bytes = count * (dtype == 2 ? 1ULL : 2ULL);
    f.seekg(std::streamoff(data_bytes), std::ios::cur);
    require(bool(f), "truncated RWKVQ payload: " + key);
    if (dtype == 2) {
      const uint64_t nscales = read_le<uint64_t>(f, "scale_count");
      f.seekg(std::streamoff(nscales * 2ULL), std::ios::cur);
      require(bool(f), "truncated RWKVQ scales: " + key);
    }
  }
  require(uint64_t(f.tellg()) == file_size, "wrong RWKVQ file length");
  return table;
}

bool is_rwkvq_file(const fs::path &path) {
  std::ifstream f(path, std::ios::binary);
  require(bool(f), "cannot open base file: " + path.string());
  char magic[8] = {};
  f.read(magic, 8);
  return f.gcount() == 8 && std::memcmp(magic, "RWKVQ\0\1\0", 8) == 0;
}

struct ReboundInfo {
  std::string adapter_sha256;
  std::string content_version;
  std::string patch_file;
  std::string patch_sha256;
};

ReboundInfo write_rebound_adapter(const fs::path &adapter_path,
                                  const std::string &new_base_sha,
                                  const fs::path &dest_path) {
  auto arc = take(PthArchive::open(adapter_path.string(), true));
  const auto root = peft::pth_prefix(arc);
  const auto records = peft::pth_records_map(arc);
  const std::string meta_name = root + "/nora.json";
  const auto *meta_entry = arc.find_entry(meta_name);
  require(meta_entry != nullptr, "adapter missing embedded nora.json");
  auto meta_bytes = take(arc.read_stored_entry(*meta_entry));
  Json::Value m = parse_json_text(
      std::string(meta_bytes.begin(), meta_bytes.end()), "nora.json");

  const bool has_patch = m.isMember("patch_sha256");
  const bool has_legacy = m.isMember("native_sha256");
  require(has_patch != has_legacy,
          "adapter must specify exactly one of patch_sha256 or native_sha256");
  const std::string patch_key = has_patch ? "patch_sha256" : "native_sha256";
  const std::string patch_suffix = has_patch ? ".patch.pth" : ".gates.pth";
  const std::string patch_sha = m[patch_key].asString();
  const fs::path patch_path = fs::path(adapter_path.string() + patch_suffix);

  m.removeMember("patch_sha256");
  m.removeMember("native_sha256");
  m.removeMember("tensor_source");
  m.removeMember("content_version");
  m["base_fingerprint"] = new_base_sha;

  const std::string canon = canonical_json(m);
  Sha256 h;
  h.add(canon.data(), canon.size());
  for (const auto &v : m["targets"]) {
    for (const char *field : {"name", "a_name"}) {
      const std::string tname = v[field].asString();
      const auto it = records.find(tname);
      require(it != records.end(), "missing adapter factor: " + tname);
      const auto span = peft::tensor_byte_span(it->second);
      const std::string storage_entry =
          root + "/data/" + it->second.storage_key;
      const auto *e = arc.find_entry(storage_entry);
      require(e != nullptr, "missing adapter storage: " + storage_entry);
      std::vector<uint8_t> buf(size_t(span.second - span.first));
      auto st = arc.read_stored_entry_range(*e, span.first, buf.data(),
                                            buf.size());
      require(st.ok_status(), st.message());
      h.add(buf.data(), buf.size());
    }
  }
  const std::string new_ver = h.finish();
  m["content_version"] = new_ver;
  const std::string final_meta = canonical_json(m);

  ZipWriter zw(dest_path);
  std::vector<uint8_t> buf(4 << 20);
  for (const auto &entry : arc.entries()) {
    if (entry.name == meta_name) {
      zw.add(entry.name, final_meta.size(), [&](auto emit) {
        emit(reinterpret_cast<const uint8_t *>(final_meta.data()),
             final_meta.size());
      });
    } else {
      zw.add(entry.name, entry.uncompressed_size, [&](auto emit) {
        uint64_t at = 0;
        while (at < entry.uncompressed_size) {
          const size_t n = size_t(std::min<uint64_t>(
              buf.size(), entry.uncompressed_size - at));
          auto st = arc.read_stored_entry_range(entry, at, buf.data(), n);
          require(st.ok_status(), st.message());
          emit(buf.data(), n);
          at += n;
        }
      });
    }
  }
  zw.finish();

  // Self-check the rebound adapter via the canonical loader.
  auto check = peft::load_adapter(dest_path, "nora");
  require(check.base == new_base_sha && check.patches.empty() &&
              check.content_version == new_ver,
          "rebound adapter self-check failed");

  return ReboundInfo{rwkv7_miss::fingerprint_file(dest_path.string()), new_ver,
                     patch_path.filename().string(), patch_sha};
}

Json::Value patch_rwkvq(const fs::path &base, const fs::path &adapter_path,
                        const peft::Adapter &adapter, const fs::path &work) {
  const fs::path source_path = fs::path(base.string() + ".source.json");
  require(fs::is_regular_file(source_path),
          "missing source sidecar: " + source_path.string());
  std::ifstream sf(source_path);
  require(bool(sf), "cannot open source sidecar: " + source_path.string());
  const std::string source_text((std::istreambuf_iterator<char>(sf)), {});
  const Json::Value source = parse_json_text(source_text, "source.json");
  require(source["runtime_sha256"].isString() &&
              source["source_sha256"].isString(),
          "invalid source.json fields");
  std::cout << "Checking runtime SHA256..." << std::endl;
  require(rwkv7_miss::fingerprint_file(base.string()) ==
              source["runtime_sha256"].asString(),
          "runtime digest mismatch");
  require(adapter.base == source["source_sha256"].asString(),
          "adapter base_fingerprint does not match runtime source_sha256");

  const fs::path out = work / "model.w8a16.rwkvq";
  fs::copy_file(base, out);
  {
    std::fstream f(out, std::ios::in | std::ios::out | std::ios::binary);
    require(bool(f), "cannot open copied RWKVQ for patching");
    const auto records = index_rwkvq(f);
    for (const auto &p : adapter.patches) {
      const auto it = records.find(p.name);
      require(it != records.end(), "base RWKVQ missing patch tensor: " + p.name);
      require(it->second.dtype == 0 && it->second.shape == p.shape &&
                  it->second.count == p.bf16.size(),
              "expected matching BF16 tensor in RWKVQ: " + p.name);
      f.seekp(std::streamoff(it->second.data_pos), std::ios::beg);
      f.write(reinterpret_cast<const char *>(p.bf16.data()),
              std::streamsize(p.bf16.size() * 2));
      require(bool(f), "failed writing patch tensor to RWKVQ: " + p.name);
    }
    f.flush();
    std::vector<uint16_t> verify;
    for (const auto &p : adapter.patches) {
      const auto &rec = records.at(p.name);
      verify.resize(p.bf16.size());
      f.seekg(std::streamoff(rec.data_pos), std::ios::beg);
      f.read(reinterpret_cast<char *>(verify.data()),
             std::streamsize(verify.size() * 2));
      require(bool(f) && verify == p.bf16,
              "RWKVQ patch readback mismatch: " + p.name);
    }
  }

  const std::string new_sha = rwkv7_miss::fingerprint_file(out.string());
  const auto rebound =
      write_rebound_adapter(adapter_path, new_sha, work / "adapter.pth");

  Json::Value receipt;
  receipt["kind"] = "w8a16_rwkvq";
  receipt["model"] = out.filename().string();
  receipt["runtime"] = new_sha;
  receipt["adapter"] = rebound.adapter_sha256;
  receipt["content_version"] = rebound.content_version;
  receipt["patched_tensors"] = Json::UInt64(adapter.patches.size());
  receipt["source"] = source;
  receipt["original_adapter"] =
      rwkv7_miss::fingerprint_file(adapter_path.string());
  receipt["patch_file"] = rebound.patch_file;
  receipt["patch_sha256"] = rebound.patch_sha256;
  return receipt;
}

Json::Value patch_pth(const fs::path &base, const fs::path &adapter_path,
                      const peft::Adapter &adapter, const fs::path &work) {
  std::cout << "Checking base PTH SHA256..." << std::endl;
  const std::string base_sha = rwkv7_miss::fingerprint_file(base.string());
  require(base_sha == adapter.base,
          "base fingerprint mismatch: use the exact unquantized training base");

  auto base_arc = take(PthArchive::open(base.string(), true));
  const auto root = peft::pth_prefix(base_arc);
  const auto weights = peft::pth_records_map(base_arc);

  peft::Adapter patch_only;
  patch_only.patches = adapter.patches;
  const auto replacements =
      peft::validate_base_targets(base_arc, root, weights, patch_only);

  const fs::path out = work / "model.pth";
  ZipWriter zip(out);
  std::vector<uint8_t> buffer(4 << 20);
  size_t done = 0;
  std::cout << "Applying " << adapter.patches.size() << " weight patches..."
            << std::endl;
  for (const auto &entry : base_arc.entries()) {
    zip.add(entry.name, entry.uncompressed_size, [&](auto emit) {
      uint64_t at = 0;
      auto copy_until = [&](uint64_t end) {
        while (at < end) {
          const size_t n = size_t(std::min<uint64_t>(buffer.size(), end - at));
          auto st = base_arc.read_stored_entry_range(entry, at, buffer.data(), n);
          require(st.ok_status(), st.message());
          emit(buffer.data(), n);
          at += n;
        }
      };
      auto it = replacements.find(entry.name);
      if (it != replacements.end()) {
        for (const auto &sp : it->second) {
          copy_until(sp.begin);
          const auto &p = *sp.patch;
          std::vector<uint8_t> data(size_t(sp.end - sp.begin));
          auto st = base_arc.read_stored_entry_range(entry, sp.begin,
                                                     data.data(), data.size());
          require(st.ok_status(), st.message());
          auto local = weights.at(p.name);
          local.storage_offset = 0;
          peft::apply_patch_to_storage(data, local, p);
          emit(data.data(), data.size());
          at = sp.end;
          ++done;
        }
      }
      copy_until(entry.uncompressed_size);
    });
  }
  zip.finish();
  require(done == adapter.patches.size(), "incomplete PTH patch application");

  // Readback self-check on every patched tensor.
  auto check_arc = take(PthArchive::open(out.string(), true));
  const auto check_root = peft::pth_prefix(check_arc);
  const auto check_weights = peft::pth_records_map(check_arc);
  require(check_weights.size() == weights.size(),
          "output PTH tensor count self-check failed");
  for (const auto &p : adapter.patches) {
    const auto &rec = check_weights.at(p.name);
    if (rec.dtype == TensorDType::kBFloat16) {
      const auto span = peft::tensor_byte_span(rec);
      const auto *e =
          check_arc.find_entry(check_root + "/data/" + rec.storage_key);
      require(e != nullptr, "missing output storage: " + p.name);
      std::vector<uint16_t> got(p.bf16.size());
      auto st = check_arc.read_stored_entry_range(
          *e, span.first, reinterpret_cast<uint8_t *>(got.data()),
          got.size() * 2);
      require(st.ok_status() && got == p.bf16,
              "PTH patch readback mismatch: " + p.name);
    }
  }

  const std::string new_sha = rwkv7_miss::fingerprint_file(out.string());
  const auto rebound =
      write_rebound_adapter(adapter_path, new_sha, work / "adapter.pth");

  Json::Value receipt;
  receipt["kind"] = "pth";
  receipt["model"] = out.filename().string();
  receipt["model_sha256"] = new_sha;
  receipt["adapter"] = rebound.adapter_sha256;
  receipt["content_version"] = rebound.content_version;
  receipt["patched_tensors"] = Json::UInt64(adapter.patches.size());
  receipt["original_base_sha256"] = base_sha;
  receipt["original_adapter"] =
      rwkv7_miss::fingerprint_file(adapter_path.string());
  receipt["patch_file"] = rebound.patch_file;
  receipt["patch_sha256"] = rebound.patch_sha256;
  return receipt;
}

void help() {
  std::cout
      << "Usage: rwkv_weight_patch --base BASE.pth|BASE.w8a16.rwkvq\n"
         "       --adapter ADAPTER.pth --output-dir OUTPUT_DIR\n"
         "CPU only. Applies a BF16 weight patch sidecar (.patch.pth or legacy\n"
         ".gates.pth) to either a source-pinned W8A16 .rwkvq runtime or a\n"
         "floating-point .pth base, writes a rebound adapter.pth (stripped of\n"
         "patch_sha256/native_sha256), and emits receipt.json atomically.\n"
         "To patch and merge NoRA B@A into one .pth in a single step, use\n"
         "rwkv_peft_weight_merge directly.\n";
}

} // namespace

int main(int argc, char **argv) {
  if (argc >= 2 && rwkv::is_version_flag(argv[1]))
    return rwkv::print_version("rwkv_weight_patch");
  try {
    peft::require_little_endian();
    std::map<std::string, std::string> args;
    const std::set<std::string> options{"--base", "--adapter", "--output-dir"};
    for (int i = 1; i < argc; ++i) {
      std::string key = argv[i];
      if (key == "--help" || key == "-h") {
        help();
        return 0;
      }
      require(options.count(key) && i + 1 < argc,
              "unknown option or missing value: " + key);
      require(args.emplace(key, argv[++i]).second, "duplicate option: " + key);
    }
    for (auto key : {"--base", "--adapter", "--output-dir"})
      require(args.count(key) && !args[key].empty(),
              std::string("required: ") + key);

    const fs::path base = args.at("--base");
    const fs::path adapter_path =
        peft::adapter_archive_path(args.at("--adapter"));
    const fs::path output_dir = fs::weakly_canonical(args.at("--output-dir"));
    require(!fs::exists(fs::symlink_status(output_dir)),
            "output directory already exists: " + output_dir.string());

    auto adapter = peft::load_adapter(adapter_path, "nora");
    require(!adapter.patches.empty(),
            "adapter has no weight patch sidecar (.patch.pth or .gates.pth)");

    Staging staging(output_dir);
    Json::Value receipt = is_rwkvq_file(base)
                              ? patch_rwkvq(base, adapter_path, adapter, staging.dir)
                              : patch_pth(base, adapter_path, adapter, staging.dir);
    const std::string receipt_text = canonical_json(receipt);
    {
      std::ofstream rf(staging.dir / "receipt.json", std::ios::binary);
      rf << receipt_text << '\n';
      require(bool(rf), "failed writing receipt.json");
    }
    fs::rename(staging.dir, output_dir);
    staging.published = true;
    std::cout << receipt_text << '\n';
    return 0;
  } catch (const std::exception &error) {
    std::cerr << "rwkv_weight_patch: " << error.what() << '\n';
    return 1;
  }
}

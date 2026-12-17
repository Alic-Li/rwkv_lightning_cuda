// CPU-only MiSS / NoRA merger. Reuses only the host PTH reader, shared PEFT
// merge helpers, and SHA256 helper. The ZIP64 writer here streams unchanged
// storages instead of materializing a second full model. No runtime, trainer,
// CUDA/HIP header or GPU library is used.
#include "rwkv/io/fingerprint.hpp"
#include "rwkv/io/peft_merge.hpp"
#include "rwkv/io/pth_tensor.hpp"
#include "rwkv/version.hpp"
#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <random>
#include <set>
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

// Stored ZIP64, including valid CRCs, readable by torch.load and unzip. Each
// entry is streamed, with its local CRC patched before publishing the archive.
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
    require(bool(file), "cannot create output staging file");
    file.exceptions(std::ios::badbit | std::ios::failbit);
  }
  template <class Producer> void add(const PthEntry &source, Producer produce) {
    require(source.name.size() <= 65535, "ZIP entry name too long");
    Entry e{source.name, uint64_t(file.tellp()), source.uncompressed_size, 0};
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
    produce([&](const uint8_t *data, size_t size) {
      require(size <= e.size - written, "ZIP payload exceeds declared size");
      written += size;
      while (size) {
        const size_t n = std::min<size_t>(size, 4 << 20);
        e.crc = uint32_t(crc32(e.crc, data, uInt(n)));
        file.write(reinterpret_cast<const char *>(data), n);
        data += n;
        size -= n;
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
  explicit Staging(const fs::path &output) {
    const auto parent = output.parent_path();
    require(parent.empty() || fs::is_directory(parent),
            "output parent directory does not exist: " + parent.string());
    std::random_device random;
    std::error_code last_error;
    for (int i = 0; i < 100; ++i) {
      auto candidate = output;
      candidate += ".merge-" + std::to_string(random());
      if (fs::create_directory(candidate, last_error)) {
        dir = candidate;
        return;
      }
    }
    throw std::runtime_error(
        "cannot reserve output staging directory" +
        (last_error ? ": " + last_error.message() : ""));
  }
  ~Staging() {
    std::error_code error;
    fs::remove_all(dir, error);
  }
};

void help() {
  std::cout
      << "Usage: rwkv_peft_weight_merge --method miss|nora --model BASE.pth\n"
         "       --adapter ADAPTER.pth --output MERGED.pth [--scale FLOAT] "
         "[--threads N]\n"
         "CPU only. --method is case-insensitive. Scale defaults to Adapter "
         "metadata;\n"
         "--scale overrides that effective scale (0 preserves original "
         "weights).\n"
         "MiSS: W[o,i] += scale * D[o,i % rank]. NoRA: W += scale * B @ A.\n"
         "Accepts exported PTH (including sibling .patch.pth / legacy .gates.pth\n"
         "weight patches), package directory, or current embedded training.pth.\n"
         "Weight patches replace matching base tensors directly (unaffected by --scale).\n"
         "Checkpoint masters use the declared export dtype. Preserves base "
         "dtypes;\n"
         "requires matching base SHA256. Existing output is never "
         "overwritten.\n";
}
} // namespace

int main(int argc, char **argv) {
  if (argc >= 2 && rwkv::is_version_flag(argv[1]))
    return rwkv::print_version("rwkv_peft_weight_merge");
  try {
    peft::require_little_endian();
    std::map<std::string, std::string> args;
    const std::set<std::string> options{"--method", "--model", "--adapter",
                                        "--output", "--scale", "--threads"};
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
    for (auto key : {"--method", "--model", "--adapter", "--output"})
      require(args.count(key) && !args[key].empty(),
              std::string("required: ") + key);
    const std::string method = peft::normalize_method(args.at("--method"));
    require(method == "miss" || method == "nora",
            "--method must be miss or nora");
    if (args.count("--threads"))
      peft::configure_threads(peft::parse_threads(args.at("--threads")));
    const fs::path output = args.at("--output");
    require(!fs::exists(fs::symlink_status(output)),
            "output already exists: " + output.string());
    require(output.extension() == ".pth", "output must end in .pth");
    auto adapter = peft::load_adapter(args.at("--adapter"), method);
    float scale = adapter.scale;
    if (args.count("--scale"))
      scale = peft::parse_scale(args.at("--scale"));
    std::cout << "Checking base SHA256..." << std::endl;
    require(
        rwkv7_miss::fingerprint_file(args.at("--model")) == adapter.base,
        "base fingerprint mismatch: use the exact unquantized training base");
    auto base = take(PthArchive::open(args.at("--model"), true));
    const auto root = peft::pth_prefix(base);
    const auto weights = peft::pth_records_map(base);
    const auto replacements =
        peft::validate_base_targets(base, root, weights, adapter);
    Staging staging(output);
    const auto temp = staging.dir / "model.pth";
    ZipWriter zip(temp);
    size_t merged = 0;
    const size_t total_ops = adapter.targets.size() + adapter.patches.size();
    std::cout << "Merging " << method << ", scale=" << scale
              << ", targets=" << adapter.targets.size();
    if (!adapter.patches.empty())
      std::cout << ", patches=" << adapter.patches.size();
    std::cout << std::endl;
    std::vector<uint8_t> buffer(4 << 20);
    for (const auto &entry : base.entries()) {
      zip.add(entry, [&](auto emit) {
        uint64_t at = 0;
        auto copy_until = [&](uint64_t end) {
          while (at < end) {
            const auto n = size_t(std::min<uint64_t>(buffer.size(), end - at));
            const auto status =
                base.read_stored_entry_range(entry, at, buffer.data(), n);
            require(status.ok_status(), status.message());
            emit(buffer.data(), n);
            at += n;
          }
        };
        auto it = replacements.find(entry.name);
        if (it != replacements.end())
          for (const auto &patch : it->second) {
            copy_until(patch.begin);
            std::vector<uint8_t> data(size_t(patch.end - patch.begin));
            const auto status = base.read_stored_entry_range(
                entry, patch.begin, data.data(), data.size());
            require(status.ok_status(), status.message());
            const std::string &name =
                patch.patch ? patch.patch->name : patch.target->name;
            auto local = weights.at(name);
            local.storage_offset = 0;
            if (patch.patch)
              peft::apply_patch_to_storage(data, local, *patch.patch);
            else
              peft::merge_into_storage(data, local, *patch.target, scale);
            emit(data.data(), data.size());
            at = patch.end;
            std::cout << "[" << ++merged << "/" << total_ops << "] "
                      << (patch.patch ? "(patch) " : "") << name << std::endl;
          }
        copy_until(entry.uncompressed_size);
      });
    }
    zip.finish();
    auto check = take(PthArchive::open(temp.string(), true));
    require(peft::pth_records_map(check).size() == weights.size(),
            "output PTH tensor self-check failed");
    // Same filesystem, atomic no-replace publication; a concurrent creator is
    // never overwritten. The staging hard link is removed by the RAII guard.
    fs::create_hard_link(temp, output);
    std::cout << "Saved: " << output.string()
              << " (CPU only, original dtypes, ZIP64)\n";
    return 0;
  } catch (const std::exception &error) {
    std::cerr << "rwkv_peft_weight_merge: " << error.what() << '\n';
    return 1;
  }
}

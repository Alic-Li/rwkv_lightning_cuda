#include "rwkv/io/pth_writer.hpp"
#include "rwkv/io/pth_tensor.hpp"
#include <filesystem>
#include <fstream>
#include <limits>
#include <stdexcept>
namespace llm_infer {
namespace {
void u16(std::vector<std::uint8_t> &out, std::uint16_t value) {
  out.push_back(static_cast<std::uint8_t>(value));
  out.push_back(static_cast<std::uint8_t>(value >> 8));
}

void u32(std::vector<std::uint8_t> &out, std::uint32_t value) {
  for (int i = 0; i < 4; ++i)
    out.push_back(static_cast<std::uint8_t>(value >> (8 * i)));
}

void u64(std::vector<std::uint8_t> &out, std::uint64_t value) {
  for (int i = 0; i < 8; ++i)
    out.push_back(static_cast<std::uint8_t>(value >> (8 * i)));
}

void bytes(std::vector<std::uint8_t> &out, const void *data, std::size_t size) {
  const auto *p = static_cast<const std::uint8_t *>(data);
  out.insert(out.end(), p, p + size);
}

void string_bytes(std::vector<std::uint8_t> &out, const std::string &value) {
  bytes(out, value.data(), value.size());
}

std::uint32_t crc32(const std::vector<std::uint8_t> &data) {
  std::uint32_t crc = 0xffffffffu;
  for (std::uint8_t byte : data) {
    crc ^= byte;
    for (int bit = 0; bit < 8; ++bit)
      crc = (crc >> 1) ^ (0xedb88320u & (0u - (crc & 1u)));
  }
  return ~crc;
}

void pickle_string(std::vector<std::uint8_t> &out, const std::string &value) {
  out.push_back('X');
  u32(out, static_cast<std::uint32_t>(value.size()));
  string_bytes(out, value);
}

void pickle_int(std::vector<std::uint8_t> &out, std::int32_t value) {
  if (value >= 0 && value <= 255) {
    out.push_back('K');
    out.push_back(static_cast<std::uint8_t>(value));
  } else if (value >= 0 && value <= 65535) {
    out.push_back('M');
    u16(out, static_cast<std::uint16_t>(value));
  } else {
    out.push_back('J');
    u32(out, static_cast<std::uint32_t>(value));
  }
}

void pickle_global(std::vector<std::uint8_t> &out, const char *module,
                   const char *name) {
  out.push_back('c');
  string_bytes(out, module);
  out.push_back('\n');
  string_bytes(out, name);
  out.push_back('\n');
}

void pickle_tuple3(std::vector<std::uint8_t> &out, int a, int b, int c) {
  out.push_back('(');
  pickle_int(out, a);
  pickle_int(out, b);
  pickle_int(out, c);
  out.push_back('t');
}

struct Entry {
  std::string name;
  std::vector<std::uint8_t> data;
  std::uint32_t crc = 0;
  std::uint64_t offset = 0;
};

void write_all(std::ofstream &file, const void *data, std::size_t size,
               const std::filesystem::path &path) {
  if (size == 0)
    return;
  file.write(reinterpret_cast<const char *>(data),
             static_cast<std::streamsize>(size));
  if (!file)
    throw std::runtime_error("failed to write " + path.string());
}

void write_zip(const std::filesystem::path &path, std::vector<Entry> entries) {
  constexpr std::uint64_t kMaxU32 = 0xffffffffull;
  constexpr std::uint64_t kMaxU16 = 0xffffull;

  std::ofstream file(path, std::ios::binary | std::ios::trunc);
  if (!file)
    throw std::runtime_error("failed to create " + path.string());

  std::uint64_t written = 0;
  std::vector<std::uint8_t> hdr;
  for (auto &entry : entries) {
    if (entry.name.size() > kMaxU16)
      throw std::runtime_error("checkpoint entry name exceeds ZIP limit");
    const std::uint64_t sz = entry.data.size();
    const bool need_sz64 = sz >= kMaxU32;
    entry.crc = crc32(entry.data);
    entry.offset = written;

    hdr.clear();
    u32(hdr, 0x04034b50u);
    u16(hdr, need_sz64 ? 45 : 20);
    u16(hdr, 0);
    u16(hdr, 0);
    u16(hdr, 0);
    u16(hdr, 0);
    u32(hdr, entry.crc);
    u32(hdr, need_sz64 ? 0xffffffffu : static_cast<std::uint32_t>(sz));
    u32(hdr, need_sz64 ? 0xffffffffu : static_cast<std::uint32_t>(sz));
    u16(hdr, static_cast<std::uint16_t>(entry.name.size()));
    u16(hdr, need_sz64 ? 20 : 0);
    string_bytes(hdr, entry.name);
    if (need_sz64) {
      u16(hdr, 0x0001u);
      u16(hdr, 16);
      u64(hdr, sz);
      u64(hdr, sz);
    }
    write_all(file, hdr.data(), hdr.size(), path);
    write_all(file, entry.data.data(), entry.data.size(), path);
    written += hdr.size() + sz;
  }

  const std::uint64_t central_offset = written;
  bool need_zip64_archive =
      entries.size() >= kMaxU16 || central_offset >= kMaxU32;

  std::vector<std::uint8_t> cd;
  std::vector<std::uint8_t> extra;
  for (const auto &entry : entries) {
    const std::uint64_t sz = entry.data.size();
    const bool need_sz64 = sz >= kMaxU32;
    const bool need_off64 = entry.offset >= kMaxU32;
    extra.clear();
    if (need_sz64 || need_off64) {
      need_zip64_archive = true;
      std::vector<std::uint8_t> z64;
      if (need_sz64) {
        u64(z64, sz);
        u64(z64, sz);
      }
      if (need_off64) {
        u64(z64, entry.offset);
      }
      u16(extra, 0x0001u);
      u16(extra, static_cast<std::uint16_t>(z64.size()));
      bytes(extra, z64.data(), z64.size());
    }
    const std::uint16_t ver = (need_sz64 || need_off64) ? 45 : 20;
    u32(cd, 0x02014b50u);
    u16(cd, ver);
    u16(cd, ver);
    u16(cd, 0);
    u16(cd, 0);
    u16(cd, 0);
    u16(cd, 0);
    u32(cd, entry.crc);
    u32(cd, need_sz64 ? 0xffffffffu : static_cast<std::uint32_t>(sz));
    u32(cd, need_sz64 ? 0xffffffffu : static_cast<std::uint32_t>(sz));
    u16(cd, static_cast<std::uint16_t>(entry.name.size()));
    u16(cd, static_cast<std::uint16_t>(extra.size()));
    u16(cd, 0);
    u16(cd, 0);
    u16(cd, 0);
    u32(cd, 0);
    u32(cd, need_off64 ? 0xffffffffu : static_cast<std::uint32_t>(entry.offset));
    string_bytes(cd, entry.name);
    if (!extra.empty())
      bytes(cd, extra.data(), extra.size());
  }

  const std::uint64_t central_size = cd.size();
  if (central_size >= kMaxU32)
    need_zip64_archive = true;
  write_all(file, cd.data(), cd.size(), path);
  written += central_size;

  std::vector<std::uint8_t> tail;
  if (need_zip64_archive) {
    const std::uint64_t zip64_eocd_offset = written;
    // ZIP64 End of Central Directory record (56 bytes)
    u32(tail, 0x06064b50u);
    u64(tail, 44);
    u16(tail, 45);
    u16(tail, 45);
    u32(tail, 0);
    u32(tail, 0);
    u64(tail, entries.size());
    u64(tail, entries.size());
    u64(tail, central_size);
    u64(tail, central_offset);
    // ZIP64 End of Central Directory locator (20 bytes)
    u32(tail, 0x07064b50u);
    u32(tail, 0);
    u64(tail, zip64_eocd_offset);
    u32(tail, 1);
  }
  // Standard End of Central Directory record (22 bytes)
  u32(tail, 0x06054b50u);
  u16(tail, 0);
  u16(tail, 0);
  u16(tail, entries.size() >= kMaxU16
                ? 0xffffu
                : static_cast<std::uint16_t>(entries.size()));
  u16(tail, entries.size() >= kMaxU16
                ? 0xffffu
                : static_cast<std::uint16_t>(entries.size()));
  u32(tail, central_size >= kMaxU32 ? 0xffffffffu
                                    : static_cast<std::uint32_t>(central_size));
  u32(tail, central_offset >= kMaxU32
                ? 0xffffffffu
                : static_cast<std::uint32_t>(central_offset));
  u16(tail, 0);
  write_all(file, tail.data(), tail.size(), path);
  file.flush();
  if (!file)
    throw std::runtime_error("failed to flush " + path.string());
}

std::vector<std::uint8_t> data_of(const std::string &value) {
  return {value.begin(), value.end()};
}

} // namespace
void write_pth(const std::string &path, const std::vector<WriteTensor> &tensors,
               const std::string &adapter_manifest,
               const std::string &manifest_entry) {
  std::vector<std::uint8_t> p{0x80, 2, '}', '('};
  std::vector<Entry> entries;
  for (size_t i = 0; i < tensors.size(); ++i) {
    const auto &t = tensors[i];
    if (t.fp16 && t.bf16) throw std::invalid_argument("ambiguous PTH dtype");
    size_t n = 1;
    for (int d : t.shape) {
      if (d <= 0 || n > size_t(INT32_MAX) / d)
        throw std::invalid_argument("invalid PTH shape");
      n *= d;
    }
    if (t.data.size() != n * ((t.fp16 || t.bf16) ? 2 : 4))
      throw std::invalid_argument("PTH data size mismatch");
    pickle_string(p, t.name);
    pickle_global(p, "torch._utils", "_rebuild_tensor_v2");
    p.push_back('(');
    p.push_back('(');
    pickle_string(p, "storage");
    pickle_global(p, "torch", t.bf16 ? "BFloat16Storage" : (t.fp16 ? "HalfStorage" : "FloatStorage"));
    pickle_string(p, std::to_string(i));
    pickle_string(p, "cpu");
    pickle_int(p, n);
    p.push_back('t');
    p.push_back('Q');
    pickle_int(p, 0);
    p.push_back('(');
    for (int d : t.shape)
      pickle_int(p, d);
    p.push_back('t');
    std::vector<int> stride(t.shape.size());
    int step = 1;
    for (int j = int(stride.size()) - 1; j >= 0; --j) {
      stride[j] = step;
      step *= t.shape[j];
    }
    p.push_back('(');
    for (int d : stride)
      pickle_int(p, d);
    p.push_back('t');
    p.push_back(0x89);
    p.push_back('}');
    p.push_back('t');
    p.push_back('R');
    entries.push_back({"archive/data/" + std::to_string(i), t.data});
  }
  p.push_back('u');
  p.push_back('.');
  entries.push_back({"archive/data.pkl", p});
  entries.push_back({"archive/byteorder", data_of("little")});
  entries.push_back({"archive/version", data_of("3\n")});
  if (!adapter_manifest.empty())
    entries.push_back({manifest_entry, data_of(adapter_manifest)});
  const auto temp = path + ".tmp";
  write_zip(temp, std::move(entries));
  auto archive = PthArchive::open(temp);
  if (!archive.ok())
    throw std::runtime_error("PTH self-check failed");
  auto records = parse_pth_tensor_records(archive.value());
  if (!records.ok() || records.value().size() != tensors.size())
    throw std::runtime_error("PTH self-check count");
  std::filesystem::rename(temp, path);
}

void write_pth_streaming(
    const std::string &path, const std::vector<StreamingTensorMeta> &metas,
    const std::function<void(std::size_t, std::vector<std::uint8_t> &)>
        &fill_tensor,
    const std::string &adapter_manifest, const std::string &manifest_entry) {
  constexpr std::uint64_t kMaxU32 = 0xffffffffull;
  constexpr std::uint64_t kMaxU16 = 0xffffull;

  std::vector<std::uint8_t> p{0x80, 2, '}', '('};
  std::vector<std::size_t> expected_bytes(metas.size(), 0);
  for (std::size_t i = 0; i < metas.size(); ++i) {
    const auto &t = metas[i];
    if (t.fp16 && t.bf16)
      throw std::invalid_argument("ambiguous PTH dtype");
    std::size_t n = 1;
    for (int d : t.shape) {
      if (d <= 0 || n > static_cast<std::size_t>(INT32_MAX) / d)
        throw std::invalid_argument("invalid PTH shape: " + t.name);
      n *= static_cast<std::size_t>(d);
    }
    expected_bytes[i] = n * ((t.fp16 || t.bf16) ? 2u : 4u);
    pickle_string(p, t.name);
    pickle_global(p, "torch._utils", "_rebuild_tensor_v2");
    p.push_back('(');
    p.push_back('(');
    pickle_string(p, "storage");
    pickle_global(p, "torch",
                  t.bf16 ? "BFloat16Storage"
                         : (t.fp16 ? "HalfStorage" : "FloatStorage"));
    pickle_string(p, std::to_string(i));
    pickle_string(p, "cpu");
    pickle_int(p, static_cast<std::int32_t>(n));
    p.push_back('t');
    p.push_back('Q');
    pickle_int(p, 0);
    p.push_back('(');
    for (int d : t.shape)
      pickle_int(p, d);
    p.push_back('t');
    std::vector<int> stride(t.shape.size());
    int step = 1;
    for (int j = static_cast<int>(stride.size()) - 1; j >= 0; --j) {
      stride[j] = step;
      step *= t.shape[j];
    }
    p.push_back('(');
    for (int d : stride)
      pickle_int(p, d);
    p.push_back('t');
    p.push_back(0x89);
    p.push_back('}');
    p.push_back('t');
    p.push_back('R');
  }
  p.push_back('u');
  p.push_back('.');

  const std::filesystem::path temp(path + ".tmp");
  std::ofstream file(temp, std::ios::binary | std::ios::trunc);
  if (!file)
    throw std::runtime_error("failed to create " + temp.string());

  struct CdRecord {
    std::string name;
    std::uint64_t size = 0;
    std::uint32_t crc = 0;
    std::uint64_t offset = 0;
  };
  std::vector<CdRecord> records;
  records.reserve(metas.size() + 4);
  std::uint64_t written = 0;
  std::vector<std::uint8_t> hdr;

  auto write_entry = [&](const std::string &name,
                         const std::vector<std::uint8_t> &buf) {
    if (name.size() > kMaxU16)
      throw std::runtime_error("checkpoint entry name exceeds ZIP limit");
    const std::uint64_t sz = buf.size();
    const bool need_sz64 = sz >= kMaxU32;
    const std::uint32_t c = crc32(buf);
    const std::uint64_t off = written;
    hdr.clear();
    u32(hdr, 0x04034b50u);
    u16(hdr, need_sz64 ? 45 : 20);
    u16(hdr, 0);
    u16(hdr, 0);
    u16(hdr, 0);
    u16(hdr, 0);
    u32(hdr, c);
    u32(hdr, need_sz64 ? 0xffffffffu : static_cast<std::uint32_t>(sz));
    u32(hdr, need_sz64 ? 0xffffffffu : static_cast<std::uint32_t>(sz));
    u16(hdr, static_cast<std::uint16_t>(name.size()));
    u16(hdr, need_sz64 ? 20 : 0);
    string_bytes(hdr, name);
    if (need_sz64) {
      u16(hdr, 0x0001u);
      u16(hdr, 16);
      u64(hdr, sz);
      u64(hdr, sz);
    }
    write_all(file, hdr.data(), hdr.size(), temp);
    write_all(file, buf.data(), buf.size(), temp);
    written += hdr.size() + sz;
    records.push_back({name, sz, c, off});
  };

  std::vector<std::uint8_t> scratch;
  for (std::size_t i = 0; i < metas.size(); ++i) {
    scratch.resize(expected_bytes[i]);
    fill_tensor(i, scratch);
    if (scratch.size() != expected_bytes[i])
      throw std::runtime_error("streaming PTH tensor size mismatch: " +
                               metas[i].name);
    write_entry("archive/data/" + std::to_string(i), scratch);
  }
  scratch.clear();
  scratch.shrink_to_fit();

  write_entry("archive/data.pkl", p);
  write_entry("archive/byteorder", data_of("little"));
  write_entry("archive/version", data_of("3\n"));
  if (!adapter_manifest.empty())
    write_entry(manifest_entry, data_of(adapter_manifest));

  const std::uint64_t central_offset = written;
  bool need_zip64_archive =
      records.size() >= kMaxU16 || central_offset >= kMaxU32;
  std::vector<std::uint8_t> cd;
  std::vector<std::uint8_t> extra;
  for (const auto &entry : records) {
    const bool need_sz64 = entry.size >= kMaxU32;
    const bool need_off64 = entry.offset >= kMaxU32;
    extra.clear();
    if (need_sz64 || need_off64) {
      need_zip64_archive = true;
      std::vector<std::uint8_t> z64;
      if (need_sz64) {
        u64(z64, entry.size);
        u64(z64, entry.size);
      }
      if (need_off64)
        u64(z64, entry.offset);
      u16(extra, 0x0001u);
      u16(extra, static_cast<std::uint16_t>(z64.size()));
      bytes(extra, z64.data(), z64.size());
    }
    const std::uint16_t ver = (need_sz64 || need_off64) ? 45 : 20;
    u32(cd, 0x02014b50u);
    u16(cd, ver);
    u16(cd, ver);
    u16(cd, 0);
    u16(cd, 0);
    u16(cd, 0);
    u16(cd, 0);
    u32(cd, entry.crc);
    u32(cd, need_sz64 ? 0xffffffffu : static_cast<std::uint32_t>(entry.size));
    u32(cd, need_sz64 ? 0xffffffffu : static_cast<std::uint32_t>(entry.size));
    u16(cd, static_cast<std::uint16_t>(entry.name.size()));
    u16(cd, static_cast<std::uint16_t>(extra.size()));
    u16(cd, 0);
    u16(cd, 0);
    u16(cd, 0);
    u32(cd, 0);
    u32(cd, need_off64 ? 0xffffffffu : static_cast<std::uint32_t>(entry.offset));
    string_bytes(cd, entry.name);
    if (!extra.empty())
      bytes(cd, extra.data(), extra.size());
  }

  const std::uint64_t central_size = cd.size();
  if (central_size >= kMaxU32)
    need_zip64_archive = true;
  write_all(file, cd.data(), cd.size(), temp);
  written += central_size;

  std::vector<std::uint8_t> tail;
  if (need_zip64_archive) {
    const std::uint64_t zip64_eocd_offset = written;
    u32(tail, 0x06064b50u);
    u64(tail, 44);
    u16(tail, 45);
    u16(tail, 45);
    u32(tail, 0);
    u32(tail, 0);
    u64(tail, records.size());
    u64(tail, records.size());
    u64(tail, central_size);
    u64(tail, central_offset);
    u32(tail, 0x07064b50u);
    u32(tail, 0);
    u64(tail, zip64_eocd_offset);
    u32(tail, 1);
  }
  u32(tail, 0x06054b50u);
  u16(tail, 0);
  u16(tail, 0);
  u16(tail, records.size() >= kMaxU16
                ? 0xffffu
                : static_cast<std::uint16_t>(records.size()));
  u16(tail, records.size() >= kMaxU16
                ? 0xffffu
                : static_cast<std::uint16_t>(records.size()));
  u32(tail, central_size >= kMaxU32 ? 0xffffffffu
                                    : static_cast<std::uint32_t>(central_size));
  u32(tail, central_offset >= kMaxU32
                ? 0xffffffffu
                : static_cast<std::uint32_t>(central_offset));
  u16(tail, 0);
  write_all(file, tail.data(), tail.size(), temp);
  file.flush();
  file.close();
  if (!file)
    throw std::runtime_error("failed to flush " + temp.string());

  {
    auto archive = PthArchive::open(temp.string(), true);
    if (!archive.ok())
      throw std::runtime_error("streaming PTH self-check failed");
    auto parsed = parse_pth_tensor_records(archive.value());
    if (!parsed.ok() || parsed.value().size() != metas.size())
      throw std::runtime_error("streaming PTH self-check count mismatch");
  }
  std::filesystem::rename(temp, path);
}
} // namespace llm_infer

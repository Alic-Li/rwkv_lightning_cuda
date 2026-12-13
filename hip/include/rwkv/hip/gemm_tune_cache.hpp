#pragma once
// Persistent disk cache for hipBLASLt / rocBLAS GEMM auto-tuning on ROCm.
//
// Enabled via RWKV_HIP_GEMM_CACHE:
//   - unset / "0" / "off" / "false": disabled (default)
//   - "1" / "on" / "true": ${HOME}/.cache/rwkv_lightning/hip_gemm_cache_<arch>.bin
//   - any other non-empty value: treated as explicit file path
//
// Persists only genuinely benchmarked (tuned) plans using the portable
// hipblaslt_ext algorithm index (never raw pointers/handles), validated on
// restore via getAlgosFromIndex + matmulIsAlgoSupported + workspace check, and
// written atomically via temp-file + rename so multi-rank DP is safe.
#include <hip/hip_runtime.h>
#include <hipblaslt/hipblaslt-ext.hpp>
#include <hipblaslt/hipblaslt.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <mutex>
#include <string>
#include <unistd.h>
#include <vector>

namespace rwkv_hip_gemm_cache {

struct Key {
  std::uint32_t domain = 0; // 0 = bf16_ops, 1 = nora
  std::int32_t M = 0;
  std::int32_t N = 0;
  std::int32_t K = 0;
  std::int32_t lda = 0;
  std::int32_t ldb = 0;
  std::uint32_t flags = 0; // bit0:ta, bit1:tb, bit2:out_f32, bit3:beta_nz

  bool operator<(const Key &o) const {
    if (domain != o.domain) return domain < o.domain;
    if (M != o.M) return M < o.M;
    if (N != o.N) return N < o.N;
    if (K != o.K) return K < o.K;
    if (lda != o.lda) return lda < o.lda;
    if (ldb != o.ldb) return ldb < o.ldb;
    return flags < o.flags;
  }
};

struct StoredEntry {
  std::int32_t algo_index = -1;
  bool use_rocblas = false;
  float best_ms = 0.0f;
};

namespace detail {

constexpr char kMagic[8] = {'R', 'W', 'K', 'V', 'H', 'G', 'C', '2'};

struct FileHeader {
  char magic[8];
  std::uint64_t arch_hash;
  std::uint32_t cu_count;
  std::uint32_t lt_version;
  std::uint32_t entry_count;
  std::uint32_t reserved;
};

struct DiskRecord {
  Key key;
  std::int32_t algo_index;
  std::uint32_t use_rocblas;
  float best_ms;
};

inline std::uint64_t fnv1a_64(const char *s) {
  std::uint64_t h = 14695981039346656037ULL;
  while (s && *s) {
    h ^= static_cast<unsigned char>(*s++);
    h *= 1099511628211ULL;
  }
  return h;
}

struct EnvFingerprint {
  std::string arch_name;
  std::uint64_t arch_hash = 0;
  std::uint32_t cu_count = 0;
  std::uint32_t lt_version = 0;
};

inline EnvFingerprint query_env(hipblasLtHandle_t lt) {
  EnvFingerprint fp;
  int dev = 0;
  hipDeviceProp_t prop{};
  if (hipGetDevice(&dev) == hipSuccess &&
      hipGetDeviceProperties(&prop, dev) == hipSuccess) {
    fp.arch_name = prop.gcnArchName;
    fp.arch_hash = fnv1a_64(prop.gcnArchName);
    fp.cu_count = static_cast<std::uint32_t>(prop.multiProcessorCount);
  }
  int ver = 0;
  if (lt && hipblasLtGetVersion(lt, &ver) == HIPBLAS_STATUS_SUCCESS) {
    fp.lt_version = static_cast<std::uint32_t>(ver);
  }
  return fp;
}

inline std::string resolve_cache_path(const EnvFingerprint &fp) {
  const char *v = std::getenv("RWKV_HIP_GEMM_CACHE");
  if (!v || v[0] == '\0' || std::strcmp(v, "0") == 0 ||
      std::strcmp(v, "off") == 0 || std::strcmp(v, "false") == 0) {
    return {};
  }
  if (std::strcmp(v, "1") == 0 || std::strcmp(v, "on") == 0 ||
      std::strcmp(v, "true") == 0) {
    const char *home = std::getenv("HOME");
    std::string dir = (home && home[0]) ? (std::string(home) + "/.cache/rwkv_lightning")
                                        : "/tmp/rwkv_lightning";
    std::string clean_arch = fp.arch_name.empty() ? "unknown" : fp.arch_name;
    for (char &c : clean_arch) {
      if (c == ':' || c == '/' || c == ' ') c = '_';
    }
    return dir + "/hip_gemm_cache_" + clean_arch + ".bin";
  }
  return std::string(v);
}

class Store {
public:
  bool lookup_and_restore(hipblasLtHandle_t lt, const Key &k,
                          hipblasLtMatmulDesc_t desc, const void *alpha,
                          hipblasLtMatrixLayout_t la,
                          hipblasLtMatrixLayout_t lb, const void *beta,
                          hipblasLtMatrixLayout_t lc, std::size_t max_ws_bytes,
                          hipblasLtMatmulAlgo_t &out_algo,
                          bool &out_use_rocblas) {
    StoredEntry se{};
    {
      std::lock_guard<std::mutex> lock(mu_);
      ensure_loaded(lt);
      if (path_.empty()) return false;
      auto it = entries_.find(k);
      if (it == entries_.end()) {
        ++misses_;
        return false;
      }
      se = it->second;
    }
    if (se.use_rocblas) {
      std::lock_guard<std::mutex> lock(mu_);
      ++hits_;
      out_use_rocblas = true;
      return true;
    }
    if (se.algo_index < 0) {
      std::lock_guard<std::mutex> lock(mu_);
      ++misses_;
      return false;
    }
    std::vector<int> indices{se.algo_index};
    std::vector<hipblasLtMatmulHeuristicResult_t> results;
    if (hipblaslt_ext::getAlgosFromIndex(lt, indices, results) ==
            HIPBLAS_STATUS_SUCCESS &&
        !results.empty()) {
      std::size_t req_ws = 0;
      if (hipblaslt_ext::matmulIsAlgoSupported(
              lt, desc, alpha, la, lb, beta, lc, lc, results[0].algo, req_ws) ==
              HIPBLAS_STATUS_SUCCESS &&
          req_ws <= max_ws_bytes) {
        std::lock_guard<std::mutex> lock(mu_);
        ++hits_;
        out_algo = results[0].algo;
        out_use_rocblas = false;
        return true;
      }
    }
    std::lock_guard<std::mutex> lock(mu_);
    ++invalidated_;
    return false;
  }

  void insert(hipblasLtHandle_t lt, const Key &k, hipblasLtMatmulAlgo_t algo,
              bool use_rocblas, float best_ms) {
    std::int32_t idx = -1;
    if (!use_rocblas) {
      idx = hipblaslt_ext::getIndexFromAlgo(algo);
      if (idx < 0) return;
    }
    std::lock_guard<std::mutex> lock(mu_);
    ensure_loaded(lt);
    if (path_.empty()) return;
    entries_[k] = StoredEntry{idx, use_rocblas, best_ms};
    dirty_ = true;
    ++saves_;
  }

  ~Store() {
    std::lock_guard<std::mutex> lock(mu_);
    if (dirty_ && !path_.empty()) {
      flush_locked();
    }
    const char *ps = std::getenv("RWKV_PROFILE_SUMMARY");
    const bool show = ps && ps[0] != '\0' && std::strcmp(ps, "0") != 0 &&
                      std::strcmp(ps, "false") != 0 && std::strcmp(ps, "off") != 0;
    if (show && !path_.empty() && (hits_ + misses_ + invalidated_ > 0)) {
      std::fprintf(
          stderr,
          "\n[RWKV_PROFILE_SUMMARY] HIP GEMM tune cache (%s):\n"
          "  hits=%llu misses=%llu invalidated=%llu saved=%llu total_entries=%zu\n",
          path_.c_str(), static_cast<unsigned long long>(hits_),
          static_cast<unsigned long long>(misses_),
          static_cast<unsigned long long>(invalidated_),
          static_cast<unsigned long long>(saves_), entries_.size());
    }
  }

private:
  void ensure_loaded(hipblasLtHandle_t lt) {
    if (initialized_) return;
    initialized_ = true;
    fp_ = query_env(lt);
    path_ = resolve_cache_path(fp_);
    if (path_.empty()) return;

    std::ifstream in(path_, std::ios::binary);
    if (!in) return;
    FileHeader hdr{};
    if (!in.read(reinterpret_cast<char *>(&hdr), sizeof(hdr))) return;
    if (std::memcmp(hdr.magic, kMagic, sizeof(kMagic)) != 0 ||
        hdr.arch_hash != fp_.arch_hash || hdr.cu_count != fp_.cu_count ||
        hdr.lt_version != fp_.lt_version || hdr.entry_count > 65536u) {
      return;
    }
    for (std::uint32_t i = 0; i < hdr.entry_count; ++i) {
      DiskRecord rec{};
      if (!in.read(reinterpret_cast<char *>(&rec), sizeof(rec))) break;
      entries_[rec.key] =
          StoredEntry{rec.algo_index, rec.use_rocblas != 0, rec.best_ms};
    }
  }

  void flush_locked() {
    try {
      std::filesystem::path p(path_);
      if (p.has_parent_path()) {
        std::filesystem::create_directories(p.parent_path());
      }
      std::map<Key, StoredEntry> merged = entries_;
      {
        std::ifstream in(path_, std::ios::binary);
        FileHeader hdr{};
        if (in && in.read(reinterpret_cast<char *>(&hdr), sizeof(hdr)) &&
            std::memcmp(hdr.magic, kMagic, sizeof(kMagic)) == 0 &&
            hdr.arch_hash == fp_.arch_hash && hdr.cu_count == fp_.cu_count &&
            hdr.lt_version == fp_.lt_version && hdr.entry_count <= 65536u) {
          for (std::uint32_t i = 0; i < hdr.entry_count; ++i) {
            DiskRecord rec{};
            if (!in.read(reinterpret_cast<char *>(&rec), sizeof(rec))) break;
            merged.emplace(rec.key, StoredEntry{rec.algo_index,
                                                rec.use_rocblas != 0,
                                                rec.best_ms});
          }
        }
      }
      const std::string tmp = path_ + ".tmp." + std::to_string(::getpid());
      {
        std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
        if (!out) return;
        FileHeader hdr{};
        std::memcpy(hdr.magic, kMagic, sizeof(kMagic));
        hdr.arch_hash = fp_.arch_hash;
        hdr.cu_count = fp_.cu_count;
        hdr.lt_version = fp_.lt_version;
        hdr.entry_count = static_cast<std::uint32_t>(merged.size());
        hdr.reserved = 0;
        out.write(reinterpret_cast<const char *>(&hdr), sizeof(hdr));
        for (const auto &kv : merged) {
          DiskRecord rec{};
          rec.key = kv.first;
          rec.algo_index = kv.second.algo_index;
          rec.use_rocblas = kv.second.use_rocblas ? 1u : 0u;
          rec.best_ms = kv.second.best_ms;
          out.write(reinterpret_cast<const char *>(&rec), sizeof(rec));
        }
        out.flush();
        if (!out.good()) {
          std::remove(tmp.c_str());
          return;
        }
      }
      std::rename(tmp.c_str(), path_.c_str());
    } catch (...) {
    }
  }

  std::mutex mu_;
  bool initialized_ = false;
  bool dirty_ = false;
  EnvFingerprint fp_;
  std::string path_;
  std::map<Key, StoredEntry> entries_;
  std::uint64_t hits_ = 0;
  std::uint64_t misses_ = 0;
  std::uint64_t invalidated_ = 0;
  std::uint64_t saves_ = 0;
};

inline Store &store() {
  static Store s;
  return s;
}

} // namespace detail

inline bool lookup_and_restore(hipblasLtHandle_t lt, const Key &k,
                               hipblasLtMatmulDesc_t desc, const void *alpha,
                               hipblasLtMatrixLayout_t la,
                               hipblasLtMatrixLayout_t lb, const void *beta,
                               hipblasLtMatrixLayout_t lc,
                               std::size_t max_ws_bytes,
                               hipblasLtMatmulAlgo_t &out_algo,
                               bool &out_use_rocblas) {
  return detail::store().lookup_and_restore(lt, k, desc, alpha, la, lb, beta,
                                            lc, max_ws_bytes, out_algo,
                                            out_use_rocblas);
}

inline void insert(hipblasLtHandle_t lt, const Key &k,
                   hipblasLtMatmulAlgo_t algo, bool use_rocblas,
                   float best_ms) {
  detail::store().insert(lt, k, algo, use_rocblas, best_ms);
}

} // namespace rwkv_hip_gemm_cache

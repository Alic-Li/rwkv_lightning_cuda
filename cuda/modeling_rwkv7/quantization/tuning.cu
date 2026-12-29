#include <array>
#include <cctype>
#include <cstdint>
#include "tuning.hpp"
#include "rwkv7_fast_v4_kernels.cuh"
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <random>

namespace rwkv7_server::modeling {

namespace {

struct W8A16TuneShape {
  std::string name;
  int K = 0;
  int N = 0;
  W8BLayout layout = W8BLayout::NK;
  const GpuTensor* tensor = nullptr;
};

struct W8A16TuneRecord {
  int K = 0;
  int N = 0;
  W8BLayout layout = W8BLayout::NK;
  int m_bucket = 0;
  int split_k = 0;
};

struct W8A16TuneCacheData {
  std::string gpu_name;
  std::string model_name;
  ModelDims dims;
  int sparse_max_rows = 0;
  std::vector<int> sparse_max_rows_by_layer;
  std::vector<W8A16TuneRecord> records;
};

std::vector<int> cuda_measured_cmix_sparse_rows_by_layer(const ModelDims& dims) {
  std::vector<int> rows(static_cast<std::size_t>(dims.layers), kDefaultQuantizedCmixSparseMaxRows);
  if (dims.layers == 32 && dims.channels == 4096 && dims.ffn == 16384) {
    // Measured per-layer ReLU^2 nonzero ratios on 7.2B:
    // L0-8 (1.6-3.8%): <=64; L9-13 & L24-28 (5.2-8.7%): <=32;
    // L14-23 & L29-30 (10.6-15.0%): <=16; L31 (23.2%): <=12.
    static constexpr int measured[] = {
        64, 64, 64, 64, 64, 64, 64, 64, 64, 32, 32, 32, 32, 32, 16, 16,
        16, 16, 16, 16, 16, 16, 16, 16, 32, 32, 32, 32, 32, 16, 16, 12};
    rows.assign(std::begin(measured), std::end(measured));
  } else if (dims.layers == 32 && dims.channels == 2560 && dims.ffn == 10240) {
    // Measured per-layer ReLU^2 nonzero ratios on 2.9B:
    // L0-5 (1.5-3.7%): <=64; L6-10 & L23-25 (4.3-10.5%): <=32;
    // L14-19 (22.7-28.3%): <=12; remaining middle/late layers (11-19%): <=16.
    static constexpr int measured[] = {
        64, 64, 64, 64, 64, 64, 32, 32, 32, 32, 32, 16,
        16, 16, 12, 12, 12, 12, 12, 12, 16, 16, 16, 32,
        32, 32, 16, 16, 16, 16, 16, 16};
    rows.assign(std::begin(measured), std::end(measured));
  }
  return rows;
}
W8BLayout w8a16_layout(const GpuTensor* tensor) {
  return tensor->i8_packed ? W8BLayout::PackedNK
                           : (tensor->i8_transposed ? W8BLayout::KN : W8BLayout::NK);
}

const char* w8a16_layout_name(W8BLayout layout) {
  switch (layout) {
    case W8BLayout::NK: return "NK";
    case W8BLayout::KN: return "KN";
    case W8BLayout::PackedNK: return "PackedNK";
  }
  return "unknown";
}

void add_w8a16_tune_shape(
    std::vector<W8A16TuneShape>& shapes,
    const std::string& name,
    int K,
    int N,
    const GpuTensor* tensor) {
  if (tensor == nullptr || !tensor->is_int8()) return;
  const W8BLayout layout = w8a16_layout(tensor);
  for (const auto& shape : shapes) {
    if (shape.K == K && shape.N == N && shape.layout == layout) return;
  }
  shapes.push_back({name, K, N, layout, tensor});
}

std::vector<W8A16TuneShape> collect_w8a16_tune_shapes(const CudaWeights& weights) {
  std::vector<W8A16TuneShape> shapes;
  for (std::size_t layer = 0; layer < weights.layers.size(); ++layer) {
    const LayerWeights& w = weights.layers[layer];
    add_w8a16_tune_shape(shapes, "att_c2c", weights.dims.channels, weights.dims.channels,
                         w.att_receptance_w);
    add_w8a16_tune_shape(shapes, "ffn_key", weights.dims.channels, weights.dims.ffn,
                         w.ffn_key_w);
    add_w8a16_tune_shape(shapes, "ffn_value_rawkn", weights.dims.ffn, weights.dims.channels,
                         w.ffn_value_w);
  }
  add_w8a16_tune_shape(shapes, "head", weights.dims.channels, weights.dims.vocab, weights.head_w);
  return shapes;
}

std::filesystem::path default_w8a16_tune_cache(
    const std::string& model_path,
    const std::string& gpu_name,
    const std::string& cache_directory) {
  std::string gpu_file = gpu_name;
  for (char& value : gpu_file) {
    if (!(std::isalnum(static_cast<unsigned char>(value)) || value == '-' || value == '_')) value = '_';
  }
  if (gpu_file.empty()) gpu_file = "gpu";
  const std::filesystem::path path(model_path);
  const std::filesystem::path directory = cache_directory.empty()
      ? std::filesystem::current_path()
      : std::filesystem::path(cache_directory);
  return directory / (path.stem().string() + "." + gpu_file + ".w8a16.tune");
}

bool same_model_dims(const ModelDims& lhs, const ModelDims& rhs) {
  return lhs.layers == rhs.layers && lhs.channels == rhs.channels && lhs.heads == rhs.heads &&
         lhs.head_size == rhs.head_size && lhs.vocab == rhs.vocab && lhs.ffn == rhs.ffn;
}

bool load_w8a16_tune_cache(
    const std::filesystem::path& path,
    const std::string& model_name,
    const ModelDims& dims,
    const std::string& gpu_name,
    const std::vector<W8A16TuneShape>& shapes,
    W8A16TuneCacheData* cache) {
  std::ifstream input(path);
  if (!input) return false;
  std::string magic;
  input >> magic;
  if (magic != "rwkv_w8a16_tune_v1") return false;
  int tune_version = -1;
  std::string key;
  while (input >> key) {
    if (key == "tune_version") {
      input >> tune_version;
    } else if (key == "gpu") {
      input >> std::quoted(cache->gpu_name);
    } else if (key == "model") {
      input >> std::quoted(cache->model_name);
    } else if (key == "dims") {
      input >> cache->dims.layers >> cache->dims.channels >> cache->dims.heads >>
          cache->dims.head_size >> cache->dims.vocab >> cache->dims.ffn;
    } else if (key == "sparse_max_rows") {
      input >> cache->sparse_max_rows;
    } else if (key == "sparse_layer_rows") {
      int layer = -1;
      int rows = -1;
      input >> layer >> rows;
      if (layer < 0 || layer >= dims.layers || rows < 0 || rows > 64) return false;
      if (cache->sparse_max_rows_by_layer.empty()) {
        cache->sparse_max_rows_by_layer.assign(static_cast<std::size_t>(dims.layers), -1);
      }
      cache->sparse_max_rows_by_layer[static_cast<std::size_t>(layer)] = rows;
    } else if (key == "split") {
      int layout = 0;
      W8A16TuneRecord record;
      input >> record.K >> record.N >> layout >> record.m_bucket >> record.split_k;
      record.layout = static_cast<W8BLayout>(layout);
      cache->records.push_back(record);
    } else {
      std::string ignored;
      std::getline(input, ignored);
    }
  }
  if (!input.good() && !input.eof()) return false;
  if (tune_version != kTuneVersion || cache->gpu_name != gpu_name || cache->model_name != model_name ||
      !same_model_dims(cache->dims, dims) || cache->sparse_max_rows < 0 ||
      cache->sparse_max_rows > 64) return false;
  if (!cache->sparse_max_rows_by_layer.empty()) {
    if (cache->sparse_max_rows_by_layer.size() != static_cast<std::size_t>(dims.layers)) return false;
    for (int rows : cache->sparse_max_rows_by_layer) {
      if (rows < 0 || rows > 64) return false;
    }
  }
  for (const auto& shape : shapes) {
    for (int m : {8, 16, 32, 64, 128}) {
      bool found = false;
      for (const auto& record : cache->records) {
        if (record.K == shape.K && record.N == shape.N && record.layout == shape.layout &&
            record.m_bucket == m && record.split_k >= 1 && record.split_k <= 4) {
          found = true;
          break;
        }
      }
      if (!found) return false;
    }
  }
  return true;
}

void save_w8a16_tune_cache(const std::filesystem::path& path, const W8A16TuneCacheData& cache) {
  if (!path.parent_path().empty()) std::filesystem::create_directories(path.parent_path());
  const std::filesystem::path temp_path = path.string() + ".tmp";
  std::ofstream output(temp_path, std::ios::trunc);
  if (!output) {
    std::cerr << "warning: cannot write W8A16 tune cache: " << temp_path << "\n";
    return;
  }
  output << "rwkv_w8a16_tune_v1\n"
         << "tune_version " << kTuneVersion << "\n"
         << "gpu " << std::quoted(cache.gpu_name) << "\n"
         << "model " << std::quoted(cache.model_name) << "\n"
         << "dims " << cache.dims.layers << ' ' << cache.dims.channels << ' '
         << cache.dims.heads << ' ' << cache.dims.head_size << ' '
         << cache.dims.vocab << ' ' << cache.dims.ffn << "\n"
         << "sparse_max_rows " << cache.sparse_max_rows << "\n";
  for (std::size_t layer = 0; layer < cache.sparse_max_rows_by_layer.size(); ++layer) {
    output << "sparse_layer_rows " << layer << ' ' << cache.sparse_max_rows_by_layer[layer] << "\n";
  }
  for (const auto& record : cache.records) {
    output << "split " << record.K << ' ' << record.N << ' '
           << static_cast<int>(record.layout) << ' ' << record.m_bucket << ' '
           << record.split_k << "\n";
  }
  output.flush();
  if (!output) {
    std::cerr << "warning: cannot flush W8A16 tune cache: " << temp_path << "\n";
    output.close();
    std::error_code remove_error;
    std::filesystem::remove(temp_path, remove_error);
    return;
  }
  output.close();
  if (!output) {
    std::cerr << "warning: cannot close W8A16 tune cache: " << temp_path << "\n";
    std::error_code remove_error;
    std::filesystem::remove(temp_path, remove_error);
    return;
  }
  std::error_code rename_error;
  std::filesystem::rename(temp_path, path, rename_error);
  if (rename_error) {
    std::cerr << "warning: cannot replace W8A16 tune cache " << path << ": "
              << rename_error.message() << "\n";
    std::error_code remove_error;
    std::filesystem::remove(temp_path, remove_error);
  }
}

double tune_linear_once(
    cudaStream_t stream,
    int M,
    const W8A16TuneShape& shape,
    const half* x,
    half* y,
    void* workspace,
    std::size_t workspace_bytes,
    int split_k) {
  constexpr int kBatch = 8;
  cudaEvent_t start = nullptr;
  cudaEvent_t stop = nullptr;
  check_cuda(cudaEventCreate(&start), "create W8A16 tuning start event");
  check_cuda(cudaEventCreate(&stop), "create W8A16 tuning stop event");
  check_cuda(cudaEventRecord(start, stream), "record W8A16 tuning start");
  for (int rep = 0; rep < kBatch; ++rep) {
    rwkv7_w8a16_linear_launch(stream, M, shape.K, shape.N, x, shape.tensor->i8.p,
                              reinterpret_cast<const half*>(shape.tensor->scale.p), shape.layout,
                              y, workspace, workspace_bytes, split_k);
  }
  check_cuda(cudaGetLastError(), "launch W8A16 tuning timed linear");
  check_cuda(cudaEventRecord(stop, stream), "record W8A16 tuning stop");
  check_cuda(cudaEventSynchronize(stop), "sync W8A16 tuning stop");
  float elapsed = 0.0f;
  check_cuda(cudaEventElapsedTime(&elapsed, start, stop), "elapsed W8A16 tuning linear");
  cudaEventDestroy(start);
  cudaEventDestroy(stop);
  return static_cast<double>(elapsed) / kBatch;
}

W8A16TuneCacheData tune_w8a16_model(
    const CudaWeights& weights,
    const std::vector<W8A16TuneShape>& shapes,
    const std::string& model_name,
    const std::string& gpu_name) {
  W8A16TuneCacheData cache;
  cache.gpu_name = gpu_name;
  cache.model_name = model_name;
  cache.dims = weights.dims;
  rwkv7_w8a16_tuning_reset();
  cudaStream_t stream = nullptr;
  check_cuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "create W8A16 tuning stream");
  DeviceBuffer<unsigned char> workspace;
  workspace.resize(static_cast<std::size_t>(128) << 20, "alloc W8A16 tuning workspace");
  DeviceBuffer<half> x;
  DeviceBuffer<half> y;
  std::mt19937 rng(1380668983u);
  for (const auto& shape : shapes) {
    for (int M : {8, 16, 32, 64, 128}) {
      x.resize(static_cast<std::size_t>(M) * shape.K, "alloc W8A16 tuning x");
      y.resize(static_cast<std::size_t>(M) * shape.N, "alloc W8A16 tuning y");
      std::vector<half> host_x(static_cast<std::size_t>(M) * shape.K);
      for (half& value : host_x) {
        value = __float2half(static_cast<float>(static_cast<int>(rng() % 2001) - 1000) / 1000.0f);
      }
      check_cuda(cudaMemcpyAsync(x.p, host_x.data(), host_x.size() * sizeof(half),
                                 cudaMemcpyHostToDevice, stream), "copy W8A16 tuning x");
      check_cuda(cudaStreamSynchronize(stream), "sync W8A16 tuning x");
      const int sm_count = std::max(1, rwkv7_w8a16_device_info().sm_count);
      const int m64 = (M + 63) / 64;
      const int n128 = shape.N / 128;
      // Wide PackedNK shapes that already saturate SMs (head N/128 >= 4*SM, or M>=64 with
      // m64*n128 >= 2*SM such as 7.2B ffn_key) never benefit from split-K's multi-MB FP32
      // scratch + atomicAdd + epilogue overhead; pin split_k=1 so clock jitter cannot poison cache.
      if (shape.layout == W8BLayout::PackedNK &&
          (n128 >= sm_count * 4 || (M >= 64 && m64 * n128 >= sm_count * 2))) {
        rwkv7_w8a16_tuning_set(shape.K, shape.N, shape.layout, M, 1);
        cache.records.push_back({shape.K, shape.N, shape.layout, M, 1});
        std::cout << "w8a16_tune_selected linear=" << shape.name << " M=" << M
                  << " split_k=1 ms=0 (saturated)\n";
        continue;
      }
      // Interleave samples in palindromic order (1,2,4 then 4,2,1) across 6 reps so
      // monotonic GPU thermal/boost-clock ramps affect all split_k candidates symmetrically.
      constexpr std::array<int, 3> kSplits{1, 2, 4};
      for (int split_k : kSplits) {
        for (int warmup = 0; warmup < 4; ++warmup) {
          rwkv7_w8a16_linear_launch(stream, M, shape.K, shape.N, x.p, shape.tensor->i8.p,
                                    reinterpret_cast<const half*>(shape.tensor->scale.p),
                                    shape.layout, y.p, workspace.p, workspace.n, split_k);
        }
      }
      check_cuda(cudaStreamSynchronize(stream), "sync W8A16 tuning warmup");
      std::array<std::array<double, 6>, 3> split_samples{};
      for (int rep = 0; rep < 6; ++rep) {
        for (std::size_t step = 0; step < kSplits.size(); ++step) {
          const std::size_t si = (rep & 1) ? (kSplits.size() - 1 - step) : step;
          split_samples[si][rep] = tune_linear_once(
              stream, M, shape, x.p, y.p, workspace.p, workspace.n, kSplits[si]);
        }
      }
      // Narrow-N shapes (N/128 < SM, e.g. ffn_value) underfill SMs without split-K and benefit
      // from a tighter (>=2%) step-up margin; wider shapes keep >=5% hysteresis.
      const double step_margin = (n128 < sm_count) ? 0.98 : 0.95;
      double best_ms = std::numeric_limits<double>::infinity();
      int best_split = 1;
      for (std::size_t si = 0; si < kSplits.size(); ++si) {
        const int split_k = kSplits[si];
        auto& samples = split_samples[si];
        std::sort(samples.begin(), samples.end());
        const double elapsed = 0.5 * (samples[2] + samples[3]);
        std::cout << "w8a16_tune linear=" << shape.name << " K=" << shape.K
                  << " N=" << shape.N << " layout=" << w8a16_layout_name(shape.layout)
                  << " M=" << M << " split_k=" << split_k << " ms=" << elapsed << "\n";
        const double threshold_ms = (split_k > best_split) ? best_ms * step_margin : best_ms;
        if (elapsed < threshold_ms) {
          best_ms = elapsed;
          best_split = split_k;
        }
      }
      rwkv7_w8a16_tuning_set(shape.K, shape.N, shape.layout, M, best_split);
      cache.records.push_back({shape.K, shape.N, shape.layout, M, best_split});
      std::cout << "w8a16_tune_selected linear=" << shape.name << " M=" << M
                << " split_k=" << best_split << " ms=" << best_ms << "\n";
    }
  }
  check_cuda(cudaStreamSynchronize(stream), "sync W8A16 tuning linear complete");
  cudaStreamDestroy(stream);
  return cache;
}

std::uint32_t mix_u32(std::uint32_t x) {
  x ^= x >> 16;
  x *= 0x7feb352du;
  x ^= x >> 15;
  x *= 0x846ca68bu;
  x ^= x >> 16;
  return x;
}

// Generate alias-free, channel-skewed synthetic ReLU^2 pre-activations with exact
// expected density `target_density` (for target_density <= 0.30). Per-channel power-law
// probability prob(f) = 3 * p * u_f^2 avoids periodic gcd(F, den) L2 cache aliasing while
// matching the heavy-hitter channel reuse observed in real RWKV7 FFN layers, and coupled
// per-(row, f) hashes guarantee sample-wise monotonicity across density tiers.
void fill_synthetic_cmix_preact(
    std::vector<half>& host, int rows, int F, float target_density) {
  host.resize(static_cast<std::size_t>(rows) * F);
  std::vector<std::uint32_t> chan_thresh(static_cast<std::size_t>(F));
  for (int f = 0; f < F; ++f) {
    const float u = static_cast<float>(mix_u32(static_cast<std::uint32_t>(f) + 1u) & 0xFFFFu) /
                    65536.0f;
    const float prob = std::min(0.95f, 3.0f * target_density * u * u);
    chan_thresh[static_cast<std::size_t>(f)] = static_cast<std::uint32_t>(prob * 65536.0f);
  }
  const half pos = __float2half(0.25f);
  const half neg = __float2half(-0.25f);
  for (int r = 0; r < rows; ++r) {
    const std::uint32_t row_seed = mix_u32(static_cast<std::uint32_t>(r) * 0x9e3779b9u + 17u);
    half* row_ptr = host.data() + static_cast<std::size_t>(r) * F;
    for (int f = 0; f < F; ++f) {
      const std::uint32_t draw = mix_u32(row_seed ^ static_cast<std::uint32_t>(f)) & 0xFFFFu;
      row_ptr[f] = draw < chan_thresh[static_cast<std::size_t>(f)] ? pos : neg;
    }
  }
}

double tune_sparse_median(
    cudaStream_t stream,
    int rows,
    int C,
    int F,
    const half* preact,
    const half* dense_input,
    half* out,
    const GpuTensor* value,
    void* workspace,
    std::size_t workspace_bytes,
    bool sparse) {
  // Real W8A16 dense forward fuses ReLU^2 into ffn_key (zero extra memcpy or relu2 kernel),
  // so dense_input is pre-activated once before timing for an apples-to-apples comparison.
  auto run_once = [&]() {
    if (sparse) {
      rwkv7_cmix_sparse_down_relu_rows_t512_i8_launch(
          stream, rows, 1, C, F, preact, value->i8.p,
          reinterpret_cast<const half*>(value->scale.p), out);
    } else {
      rwkv7_w8a16_linear_launch(
          stream, rows, F, C, dense_input, value->i8.p,
          reinterpret_cast<const half*>(value->scale.p), w8a16_layout(value), out,
          workspace, workspace_bytes);
    }
  };
  for (int warmup = 0; warmup < 3; ++warmup) run_once();
  check_cuda(cudaStreamSynchronize(stream), "sync cmix tuning warmup");
  std::array<double, 5> samples{};
  for (double& sample : samples) {
    cudaEvent_t start = nullptr;
    cudaEvent_t stop = nullptr;
    check_cuda(cudaEventCreate(&start), "create cmix tuning start event");
    check_cuda(cudaEventCreate(&stop), "create cmix tuning stop event");
    check_cuda(cudaEventRecord(start, stream), "record cmix tuning start");
    run_once();
    check_cuda(cudaGetLastError(), "launch cmix tuning path");
    check_cuda(cudaEventRecord(stop, stream), "record cmix tuning stop");
    check_cuda(cudaEventSynchronize(stop), "sync cmix tuning stop");
    float elapsed = 0.0f;
    check_cuda(cudaEventElapsedTime(&elapsed, start, stop), "elapsed cmix tuning path");
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    sample = elapsed;
  }
  std::sort(samples.begin(), samples.end());
  return samples[samples.size() / 2];
}

struct CmixSparseTiers {
  int low_max_rows = 12;   // ~2.5% nonzero (ultra-sparse early layers)
  int mid_max_rows = 12;   // ~7.5% nonzero (medium-sparse layers)
  int high_max_rows = 12;  // ~13% nonzero (standard layers)
};

CmixSparseTiers tune_cmix_sparse_tiers(const W8A16TuneShape& value_shape) {
  const int C = value_shape.N;
  const int F = value_shape.K;
  const int fallback = default_cmix_nofc_max_rows(C);
  CmixSparseTiers result{fallback, fallback, fallback};
  if (C % 256 || F % 128) return result;
  cudaStream_t stream = nullptr;
  check_cuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "create cmix tuning stream");
  DeviceBuffer<half> preact;
  DeviceBuffer<half> dense_input;
  DeviceBuffer<half> out;
  DeviceBuffer<unsigned char> workspace;
  workspace.resize(static_cast<std::size_t>(128) << 20, "alloc cmix tuning workspace");

  auto tune_density = [&](const char* label, float density) -> int {
    int threshold = fallback;
    bool sparse_wins_for_all_smaller_rows = true;
    std::vector<half> host;
    for (int rows : {16, 32, 64}) {
      preact.resize(static_cast<std::size_t>(rows) * F, "alloc cmix tuning preact");
      dense_input.resize(static_cast<std::size_t>(rows) * F, "alloc cmix tuning dense input");
      out.resize(static_cast<std::size_t>(rows) * C, "alloc cmix tuning output");
      fill_synthetic_cmix_preact(host, rows, F, density);
      check_cuda(cudaMemcpy(preact.p, host.data(), host.size() * sizeof(half), cudaMemcpyHostToDevice),
                 "copy cmix tuning preact");
      rwkv7_relu_square_launch(stream, preact.p, dense_input.p,
                               static_cast<long long>(rows) * F);
      check_cuda(cudaStreamSynchronize(stream), "sync cmix tuning preact");
      const double sparse_ms = tune_sparse_median(
          stream, rows, C, F, preact.p, dense_input.p, out.p, value_shape.tensor,
          workspace.p, workspace.n, true);
      const double dense_ms = tune_sparse_median(
          stream, rows, C, F, preact.p, dense_input.p, out.p, value_shape.tensor,
          workspace.p, workspace.n, false);
      std::cout << "w8a16_tune cmix tier=" << label << " rows=" << rows
                << " sparse_ms=" << sparse_ms << " dense_ms=" << dense_ms << "\n";
      if (sparse_wins_for_all_smaller_rows && sparse_ms < dense_ms) threshold = rows;
      else sparse_wins_for_all_smaller_rows = false;
    }
    return threshold;
  };

  result.high_max_rows = tune_density("high13", 0.13f);
  result.mid_max_rows = tune_density("mid7.5", 0.075f);
  result.low_max_rows = tune_density("low2.5", 0.025f);
  // Enforce physical monotonicity: sparser tiers must never have a lower row threshold.
  result.mid_max_rows = std::max(result.mid_max_rows, result.high_max_rows);
  result.low_max_rows = std::max(result.low_max_rows, result.mid_max_rows);
  cudaStreamDestroy(stream);
  return result;
}

std::vector<int> build_tuned_sparse_rows_by_layer(
    const ModelDims& dims, const CmixSparseTiers& tiers) {
  std::vector<int> rows = cuda_measured_cmix_sparse_rows_by_layer(dims);
  const bool has_profile =
      (dims.layers == 32 && dims.channels == 4096 && dims.ffn == 16384) ||
      (dims.layers == 32 && dims.channels == 2560 && dims.ffn == 10240);
  if (!has_profile) {
    rows.assign(static_cast<std::size_t>(dims.layers), tiers.high_max_rows);
    return rows;
  }
  for (int& limit : rows) {
    if (limit >= 64) {
      limit = std::min(64, tiers.low_max_rows);
    } else if (limit >= 32) {
      limit = std::min(32, tiers.mid_max_rows);
    } else if (limit >= 16) {
      limit = std::min(16, tiers.high_max_rows);
    } else {
      limit = std::min(limit, tiers.high_max_rows);
    }
  }
  return rows;
}

int tune_fp16_cmix_sparse_threshold(const CudaWeights& weights) {
  if (weights.layers.empty() || !weights.layers[0].ffn_value_w ||
      weights.layers[0].ffn_value_w->is_quantized()) {
    return default_cmix_nofc_max_rows(weights.dims.channels);
  }
  const int C = weights.dims.channels;
  const int F = weights.dims.ffn;
  if ((C % 2560) != 0 || (F % 1024) != 0) {
    return default_cmix_nofc_max_rows(C);
  }
  const half* value_w = hp(weights.layers[0].ffn_value_w);
  cudaStream_t stream = nullptr;
  check_cuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "create fp16 cmix tuning stream");
  DeviceBuffer<half> preact;
  DeviceBuffer<half> dense_input;
  DeviceBuffer<half> out;
  DeviceBuffer<unsigned char> workspace;
  workspace.resize(static_cast<std::size_t>(32) << 20, "alloc fp16 cmix tuning workspace");

  auto bench = [&](int rows, bool sparse) -> double {
    auto run_once = [&]() {
      if (sparse) {
        rwkv7_cmix_sparse_down_relu_rows_fp32ws_launch(
            stream, rows, 1, C, F, preact.p, value_w, workspace.p, workspace.n, out.p);
      } else {
        rwkv7_relu_square_launch(stream, preact.p, dense_input.p,
                                 static_cast<long long>(rows) * F);
        if (rwkv7_v3a_lt_autotune_enabled()) {
          rwkv7_v3a_linear_f16_lt_best_launch(
              stream, rows, F, C, dense_input.p, value_w, workspace.p, workspace.n, out.p);
        } else {
          rwkv7_v3a_linear_f16_launch(stream, rows, F, C, dense_input.p, value_w, out.p);
        }
      }
    };
    for (int warmup = 0; warmup < 3; ++warmup) run_once();
    check_cuda(cudaStreamSynchronize(stream), "sync fp16 cmix tuning warmup");
    std::array<double, 5> samples{};
    for (double& sample : samples) {
      cudaEvent_t start = nullptr;
      cudaEvent_t stop = nullptr;
      check_cuda(cudaEventCreate(&start), "create fp16 cmix tuning start event");
      check_cuda(cudaEventCreate(&stop), "create fp16 cmix tuning stop event");
      check_cuda(cudaEventRecord(start, stream), "record fp16 cmix tuning start");
      run_once();
      check_cuda(cudaGetLastError(), "launch fp16 cmix tuning path");
      check_cuda(cudaEventRecord(stop, stream), "record fp16 cmix tuning stop");
      check_cuda(cudaEventSynchronize(stop), "sync fp16 cmix tuning stop");
      float elapsed = 0.0f;
      check_cuda(cudaEventElapsedTime(&elapsed, start, stop), "elapsed fp16 cmix tuning path");
      cudaEventDestroy(start);
      cudaEventDestroy(stop);
      sample = elapsed;
    }
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
  };

  int threshold = default_cmix_nofc_max_rows(C);
  bool sparse_wins_for_all_smaller_rows = true;
  std::vector<half> host;
  for (int rows : {16, 24, 32}) {
    preact.resize(static_cast<std::size_t>(rows) * F, "alloc fp16 cmix tuning preact");
    dense_input.resize(static_cast<std::size_t>(rows) * F, "alloc fp16 cmix tuning dense input");
    out.resize(static_cast<std::size_t>(rows) * C, "alloc fp16 cmix tuning output");
    // 20% nonzero matches empirical mid-network ReLU^2 density across layers.
    fill_synthetic_cmix_preact(host, rows, F, 0.20f);
    check_cuda(cudaMemcpy(preact.p, host.data(), host.size() * sizeof(half), cudaMemcpyHostToDevice),
               "copy fp16 cmix tuning preact");
    const double sparse_ms = bench(rows, true);
    const double dense_ms = bench(rows, false);
    if (sparse_wins_for_all_smaller_rows && sparse_ms < dense_ms) threshold = rows;
    else sparse_wins_for_all_smaller_rows = false;
  }
  cudaStreamDestroy(stream);
  return threshold;
}

}  // namespace

void configure_w8a16_tuning(
    CudaWeights& weights,
    const std::string& model_path,
    const std::string& requested_cache,
    const std::string& default_cache_directory,
    bool retune) {
  const std::vector<W8A16TuneShape> shapes = collect_w8a16_tune_shapes(weights);
  if (shapes.empty()) {
    weights.cmix_sparse_max_rows = tune_fp16_cmix_sparse_threshold(weights);
    return;
  }
  const W8A16DeviceInfo device = rwkv7_w8a16_device_info();
  const std::string gpu_name(device.name);
  const std::filesystem::path cache_path = requested_cache.empty()
      ? default_w8a16_tune_cache(model_path, gpu_name, default_cache_directory)
      : std::filesystem::path(requested_cache);
  const std::string model_name = std::filesystem::path(model_path).stem().string();
  W8A16TuneCacheData cache;
  if (!retune && load_w8a16_tune_cache(cache_path, model_name, weights.dims, gpu_name, shapes, &cache)) {
    rwkv7_w8a16_tuning_reset();
    for (const auto& record : cache.records) {
      rwkv7_w8a16_tuning_set(record.K, record.N, record.layout, record.m_bucket, record.split_k);
    }
    weights.cmix_sparse_max_rows = cache.sparse_max_rows;
    weights.cmix_sparse_max_rows_by_layer = cache.sparse_max_rows_by_layer.empty()
        ? cuda_measured_cmix_sparse_rows_by_layer(weights.dims)
        : cache.sparse_max_rows_by_layer;
    std::cout << "w8a16_tune_cache hit path=" << cache_path
              << " gpu=\"" << gpu_name << "\" sparse_max_rows="
              << weights.cmix_sparse_max_rows << "\n";
    return;
  }
  std::cout << "w8a16_tune start path=" << cache_path << " gpu=\"" << gpu_name << "\"\n";
  cache = tune_w8a16_model(weights, shapes, model_name, gpu_name);
  const auto value_it = std::find_if(shapes.begin(), shapes.end(), [](const W8A16TuneShape& shape) {
    return shape.name == "ffn_value_rawkn";
  });
  if (value_it == shapes.end()) {
    cache.sparse_max_rows = default_cmix_nofc_max_rows(weights.dims.channels);
    cache.sparse_max_rows_by_layer = cuda_measured_cmix_sparse_rows_by_layer(weights.dims);
  } else {
    const CmixSparseTiers tiers = tune_cmix_sparse_tiers(*value_it);
    cache.sparse_max_rows = tiers.high_max_rows;
    cache.sparse_max_rows_by_layer = build_tuned_sparse_rows_by_layer(weights.dims, tiers);
  }
  weights.cmix_sparse_max_rows = cache.sparse_max_rows;
  weights.cmix_sparse_max_rows_by_layer = cache.sparse_max_rows_by_layer;
  save_w8a16_tune_cache(cache_path, cache);
  std::cout << "w8a16_tune complete path=" << cache_path
            << " sparse_max_rows=" << weights.cmix_sparse_max_rows << "\n";
}

}  // namespace rwkv7_server::modeling

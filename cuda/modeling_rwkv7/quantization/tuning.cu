#include <array>
#include <cctype>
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

std::vector<int> measured_cmix_sparse_rows_by_layer(const ModelDims& dims) {
  std::vector<int> rows(static_cast<std::size_t>(dims.layers), kDefaultQuantizedCmixSparseMaxRows);
  if (dims.layers == 32 && dims.channels == 4096 && dims.ffn == 16384) {
    static constexpr int measured[] = {
        64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 32, 16,
        16, 16, 16, 16, 16, 16, 16, 32, 16, 64, 64, 64, 64, 32, 32, 16};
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
  cudaEvent_t start = nullptr;
  cudaEvent_t stop = nullptr;
  check_cuda(cudaEventCreate(&start), "create W8A16 tuning start event");
  check_cuda(cudaEventCreate(&stop), "create W8A16 tuning stop event");
  check_cuda(cudaEventRecord(start, stream), "record W8A16 tuning start");
  rwkv7_w8a16_linear_launch(stream, M, shape.K, shape.N, x, shape.tensor->i8.p,
                            reinterpret_cast<const half*>(shape.tensor->scale.p), shape.layout,
                            y, workspace, workspace_bytes, split_k);
  check_cuda(cudaGetLastError(), "launch W8A16 tuning timed linear");
  check_cuda(cudaEventRecord(stop, stream), "record W8A16 tuning stop");
  check_cuda(cudaEventSynchronize(stop), "sync W8A16 tuning stop");
  float elapsed = 0.0f;
  check_cuda(cudaEventElapsedTime(&elapsed, start, stop), "elapsed W8A16 tuning linear");
  cudaEventDestroy(start);
  cudaEventDestroy(stop);
  return elapsed;
}

double tune_linear_median(
    cudaStream_t stream,
    int M,
    const W8A16TuneShape& shape,
    const half* x,
    half* y,
    void* workspace,
    std::size_t workspace_bytes,
    int split_k) {
  for (int warmup = 0; warmup < 1; ++warmup) {
    rwkv7_w8a16_linear_launch(stream, M, shape.K, shape.N, x, shape.tensor->i8.p,
                              reinterpret_cast<const half*>(shape.tensor->scale.p), shape.layout,
                              y, workspace, workspace_bytes, split_k);
  }
  check_cuda(cudaStreamSynchronize(stream), "sync W8A16 tuning warmup");
  std::array<double, 5> samples{};
  for (double& sample : samples) {
    sample = tune_linear_once(stream, M, shape, x, y, workspace, workspace_bytes, split_k);
  }
  std::sort(samples.begin(), samples.end());
  return samples[samples.size() / 2];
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
      double best_ms = std::numeric_limits<double>::infinity();
      int best_split = 1;
      for (int split_k : {1, 2, 4}) {
        const double elapsed = tune_linear_median(stream, M, shape, x.p, y.p,
                                                  workspace.p, workspace.n, split_k);
        std::cout << "w8a16_tune linear=" << shape.name << " K=" << shape.K
                  << " N=" << shape.N << " layout=" << w8a16_layout_name(shape.layout)
                  << " M=" << M << " split_k=" << split_k << " ms=" << elapsed << "\n";
        if (elapsed < best_ms) {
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

double tune_sparse_median(
    cudaStream_t stream,
    int rows,
    int C,
    int F,
    const half* preact,
    half* dense_input,
    half* out,
    const GpuTensor* value,
    void* workspace,
    std::size_t workspace_bytes,
    bool sparse) {
  for (int warmup = 0; warmup < 1; ++warmup) {
    if (sparse) {
      rwkv7_cmix_sparse_down_relu_rows_t512_i8_launch(
          stream, rows, 1, C, F, preact, value->i8.p,
          reinterpret_cast<const half*>(value->scale.p), out);
    } else {
      check_cuda(cudaMemcpyAsync(dense_input, preact,
                                 static_cast<std::size_t>(rows) * F * sizeof(half),
                                 cudaMemcpyDeviceToDevice, stream), "copy W8A16 dense tuning input");
      rwkv7_relu_square_launch(stream, dense_input, dense_input,
                               static_cast<long long>(rows) * F);
      rwkv7_w8a16_linear_launch(
          stream, rows, F, C, dense_input, value->i8.p,
          reinterpret_cast<const half*>(value->scale.p), w8a16_layout(value), out,
          workspace, workspace_bytes);
    }
  }
  check_cuda(cudaStreamSynchronize(stream), "sync cmix tuning warmup");
  std::array<double, 5> samples{};
  for (double& sample : samples) {
    cudaEvent_t start = nullptr;
    cudaEvent_t stop = nullptr;
    check_cuda(cudaEventCreate(&start), "create cmix tuning start event");
    check_cuda(cudaEventCreate(&stop), "create cmix tuning stop event");
    check_cuda(cudaEventRecord(start, stream), "record cmix tuning start");
    if (sparse) {
      rwkv7_cmix_sparse_down_relu_rows_t512_i8_launch(
          stream, rows, 1, C, F, preact, value->i8.p,
          reinterpret_cast<const half*>(value->scale.p), out);
    } else {
      check_cuda(cudaMemcpyAsync(dense_input, preact,
                                 static_cast<std::size_t>(rows) * F * sizeof(half),
                                 cudaMemcpyDeviceToDevice, stream), "copy W8A16 dense tuning input");
      rwkv7_relu_square_launch(stream, dense_input, dense_input,
                               static_cast<long long>(rows) * F);
      rwkv7_w8a16_linear_launch(
          stream, rows, F, C, dense_input, value->i8.p,
          reinterpret_cast<const half*>(value->scale.p), w8a16_layout(value), out,
          workspace, workspace_bytes);
    }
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

int tune_cmix_sparse_threshold(
    const W8A16TuneShape& value_shape) {
  const int C = value_shape.N;
  const int F = value_shape.K;
  if (C % 256 || F % 128)
    return 0; // sparse tuner has stricter shape requirements
  cudaStream_t stream = nullptr;
  check_cuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "create cmix tuning stream");
  DeviceBuffer<half> preact;
  DeviceBuffer<half> dense_input;
  DeviceBuffer<half> out;
  DeviceBuffer<unsigned char> workspace;
  workspace.resize(static_cast<std::size_t>(128) << 20, "alloc cmix tuning workspace");
  int threshold = 0;
  bool sparse_wins_for_all_smaller_rows = true;
  for (int rows : {16, 32, 64}) {
    preact.resize(static_cast<std::size_t>(rows) * F, "alloc cmix tuning preact");
    dense_input.resize(static_cast<std::size_t>(rows) * F, "alloc cmix tuning dense input");
    out.resize(static_cast<std::size_t>(rows) * C, "alloc cmix tuning output");
    std::vector<half> host(static_cast<std::size_t>(rows) * F);
    for (std::size_t index = 0; index < host.size(); ++index) {
      const bool nonzero = (index % 20) < 3;
      host[index] = __float2half(nonzero ? 0.25f : -0.25f);
    }
    check_cuda(cudaMemcpy(preact.p, host.data(), host.size() * sizeof(half), cudaMemcpyHostToDevice),
               "copy cmix tuning preact");
    const double sparse_ms = tune_sparse_median(
        stream, rows, C, F, preact.p, dense_input.p, out.p, value_shape.tensor,
        workspace.p, workspace.n, true);
    const double dense_ms = tune_sparse_median(
        stream, rows, C, F, preact.p, dense_input.p, out.p, value_shape.tensor,
        workspace.p, workspace.n, false);
    std::cout << "w8a16_tune cmix rows=" << rows << " sparse_ms=" << sparse_ms
              << " dense_ms=" << dense_ms << "\n";
    if (sparse_wins_for_all_smaller_rows && sparse_ms < dense_ms) threshold = rows;
    else sparse_wins_for_all_smaller_rows = false;
  }
  cudaStreamDestroy(stream);
  return threshold == 0 ? kDefaultQuantizedCmixSparseMaxRows : threshold;
}

}  // namespace

void configure_w8a16_tuning(
    CudaWeights& weights,
    const std::string& model_path,
    const std::string& requested_cache,
    const std::string& default_cache_directory,
    bool retune) {
  const std::vector<W8A16TuneShape> shapes = collect_w8a16_tune_shapes(weights);
  if (shapes.empty()) return;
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
    const bool uniform_default_sparse =
        !cache.sparse_max_rows_by_layer.empty() &&
        std::all_of(cache.sparse_max_rows_by_layer.begin(), cache.sparse_max_rows_by_layer.end(),
                    [](int v) { return v == kDefaultQuantizedCmixSparseMaxRows; });
    weights.cmix_sparse_max_rows_by_layer =
        (cache.sparse_max_rows_by_layer.empty() || uniform_default_sparse)
            ? measured_cmix_sparse_rows_by_layer(weights.dims)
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
  cache.sparse_max_rows = value_it == shapes.end()
      ? kDefaultQuantizedCmixSparseMaxRows
      : tune_cmix_sparse_threshold(*value_it);
  cache.sparse_max_rows_by_layer = measured_cmix_sparse_rows_by_layer(weights.dims);
  weights.cmix_sparse_max_rows = cache.sparse_max_rows;
  weights.cmix_sparse_max_rows_by_layer = cache.sparse_max_rows_by_layer;
  save_w8a16_tune_cache(cache_path, cache);
  std::cout << "w8a16_tune complete path=" << cache_path
            << " sparse_max_rows=" << weights.cmix_sparse_max_rows << "\n";
}

}  // namespace rwkv7_server::modeling

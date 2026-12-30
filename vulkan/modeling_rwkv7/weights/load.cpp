#include "weights.hpp"
#include "rwkv7_fast_v4_kernels.vk.hpp"
#include "rwkv/vulkan/memory_policy.hpp"
#include "rwkv/vulkan/vk_dispatch.hpp"
#include "rwkv_quantized.hpp"
#include "rwkv/io/pth_archive.hpp"
#include "rwkv/io/pth_tensor.hpp"
#include "rwkv/vulkan/runtime_compat.hpp"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <iostream>

namespace rwkv7_server::modeling {

constexpr std::size_t kWeightLoadChunkBytes = 32u << 20;
constexpr int kChunkLoadLayerBatch = 4;

static void copy_guarded(void* dst, const void* src, std::size_t bytes,
                         cudaMemcpyKind kind, const char* label) {
  check_cuda(cudaMemcpy(dst, src, bytes, kind), label);
}

static void sync_device_guarded(const char* label) {
  check_cuda(cudaDeviceSynchronize(), label);
}

struct TensorStorageSource {
  const llm_infer::PthEntry* entry = nullptr;
  std::uint64_t byte_offset = 0;
  std::uint64_t elems = 0;
};

static TensorStorageSource tensor_storage_source(
    const llm_infer::PthArchive& archive,
    const llm_infer::TensorRecord& rec) {
  if (rec.dtype != llm_infer::TensorDType::kBFloat16) {
    std::cerr << "error: v4 GPU model loader requires bfloat16 weights: " << rec.name << std::endl;
    std::exit(1);
  }
  if (!is_contiguous_shape(rec.shape, rec.stride)) {
    std::cerr << "error: v4 GPU loader currently requires contiguous tensor: " << rec.name << std::endl;
    std::exit(1);
  }
  const std::string prefix = archive_prefix(archive);
  if (prefix.empty()) {
    std::cerr << "error: archive prefix not found\n";
    std::exit(1);
  }
  const auto* entry = archive.find_entry(prefix + "/data/" + rec.storage_key);
  if (!entry) {
    std::cerr << "error: storage entry not found for tensor: " << rec.name << std::endl;
    std::exit(1);
  }
  if (!entry->is_stored()) {
    std::cerr << "error: compressed tensor storage is unsupported: " << rec.name << std::endl;
    std::exit(1);
  }
  if (rec.storage_size * sizeof(std::uint16_t) != entry->uncompressed_size) {
    std::cerr << "error: storage byte size mismatch for tensor: " << rec.name << std::endl;
    std::exit(1);
  }
  const std::uint64_t n = numel(rec.shape);
  if (rec.storage_offset + n > rec.storage_size) {
    std::cerr << "error: tensor data range exceeds storage: " << rec.name << std::endl;
    std::exit(1);
  }
  return {entry, rec.storage_offset * sizeof(std::uint16_t), n};
}

struct RawBf16TensorView {
  const std::uint16_t* data = nullptr;
  std::uint64_t elems = 0;
};

static RawBf16TensorView raw_bf16_tensor_view(
    const llm_infer::PthArchive& archive, const llm_infer::TensorRecord& rec) {
  const TensorStorageSource source = tensor_storage_source(archive, rec);
  auto view = archive.stored_entry_view(*source.entry);
  require_result(view.ok(), view.status().message());
  return {
      reinterpret_cast<const std::uint16_t*>(view.value().data + source.byte_offset),
      source.elems};
}

struct HostBuf {
  std::uint8_t* p = nullptr;
  std::size_t n = 0;
  HostBuf() = default;
  HostBuf(const HostBuf&) = delete;
  HostBuf& operator=(const HostBuf&) = delete;
  ~HostBuf() { release(); }
  void release() {
    if (p) rwkv_gpu::check_cleanup(cudaFreeHost(p), "cudaFreeHost");
    p = nullptr;
    n = 0;
  }
  void resize(std::size_t bytes) {
    if (bytes <= n) return;
    release();
    check_cuda(cudaHostAlloc(reinterpret_cast<void**>(&p), bytes, cudaHostAllocDefault),
               "alloc weight load host buffer");
    n = bytes;
  }
};

bool bf16_fits_finite_f16(const void* data, std::size_t count) {
  // 0x4780 is 65536 in BF16. The preceding BF16 value is 65280.
  // This also rejects both infinities and every NaN encoding.
  const auto* bytes = static_cast<const std::uint8_t*>(data);
  std::uint16_t largest = 0;
  for (std::size_t i = 0; i < count; ++i) {
    std::uint16_t bits;
    std::memcpy(&bits, bytes + i * sizeof(bits), sizeof(bits));
    largest = std::max(largest, static_cast<std::uint16_t>(bits & 0x7fffu));
  }
  return largest < 0x4780u;
}

struct WeightLoadPipeline {
  bool finite_ffn_value = false;
  DeviceBuffer<std::uint16_t> staging;
  cudaStream_t stream = nullptr;
  HostBuf host;

  explicit WeightLoadPipeline(bool chunk_load) {
    check_cuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "create weight load stream");
    if (chunk_load) {
      host.resize(kWeightLoadChunkBytes);
      staging.resize(kWeightLoadChunkBytes / sizeof(std::uint16_t), "alloc chunk-load staging");
    }
  }
  ~WeightLoadPipeline() {
    sync();
    if (stream) rwkv_gpu::check_cleanup(cudaStreamDestroy(stream), "cudaStreamDestroy");
  }
  void sync() {
    if (stream) check_cuda(cudaStreamSynchronize(stream), "sync weight load stream");
  }
  void release_buffers() {
    sync();
    host.release();
    staging = DeviceBuffer<std::uint16_t>{};
  }
};

namespace {

std::unique_ptr<GpuTensor> allocate_tensor_f16_like_v3a(
    const std::unordered_map<std::string, const llm_infer::TensorRecord*>& by_name,
    const std::string& key, bool required) {
  auto it = by_name.find(key);
  if (it == by_name.end()) {
    if (required) {
      std::cerr << "error: missing tensor: " << key << std::endl;
      std::exit(1);
    }
    return nullptr;
  }
  const auto& rec = *it->second;
  std::vector<std::int64_t> runtime_shape = rec.shape;
  if (should_transpose_like_v3a(rec.name)) {
    if (rec.shape.size() != 2) {
      std::cerr << "error: v3a transpose rule requires 2D tensor: " << rec.name << std::endl;
      std::exit(1);
    }
    runtime_shape = {rec.shape[1], rec.shape[0]};
  }
  auto tensor = std::make_unique<GpuTensor>();
  tensor->name = rec.name;
  tensor->shape = std::move(runtime_shape);
  tensor->f16.resize(static_cast<std::size_t>(numel(rec.shape)), "alloc weight tensor");
  return tensor;
}

void upload_tensor_f16_like_v3a(
    const llm_infer::PthArchive& archive,
    const llm_infer::TensorRecord& rec,
    GpuTensor& tensor,
    WeightLoadPipeline& pipeline) {
  const TensorStorageSource source = tensor_storage_source(archive, rec);
  const bool transpose = should_transpose_like_v3a(rec.name);
  const bool check_value = pipeline.finite_ffn_value && ends_with(rec.name, ".ffn.value.weight");
  if (archive.chunk_load()) {
    if (transpose) {
      const int rows = static_cast<int>(rec.shape[0]);
      const int cols = static_cast<int>(rec.shape[1]);
      const std::size_t row_bytes = static_cast<std::size_t>(cols) * sizeof(std::uint16_t);
      const int rows_per_chunk = static_cast<int>(
          std::max<std::size_t>(1, kWeightLoadChunkBytes / row_bytes));
      for (int row_offset = 0; row_offset < rows; row_offset += rows_per_chunk) {
        const int chunk_rows = std::min(rows_per_chunk, rows - row_offset);
        const std::size_t chunk_bytes = static_cast<std::size_t>(chunk_rows) * row_bytes;
        pipeline.host.resize(chunk_bytes);
        pipeline.staging.resize((chunk_bytes + 1) / 2, "alloc bf16 chunk staging");
        const auto status = archive.read_stored_entry_range(
            *source.entry,
            source.byte_offset + static_cast<std::uint64_t>(row_offset) * row_bytes,
            pipeline.host.p, chunk_bytes);
        require_result(status.ok_status(), status.message());
        if (check_value && !bf16_fits_finite_f16(pipeline.host.p, chunk_bytes / sizeof(std::uint16_t)))
          pipeline.finite_ffn_value = false;
        check_cuda(cudaMemcpyAsync(pipeline.staging.p, pipeline.host.p, chunk_bytes,
                                   cudaMemcpyHostToDevice, pipeline.stream),
                   "copy bf16 weight chunk");
        rwkv7_v4_bf16_to_f16_transpose_rows_launch(
            pipeline.stream, pipeline.staging.p, tensor.f16.p,
            chunk_rows, cols, rows, row_offset);
        check_cuda(cudaGetLastError(), "launch chunked bf16 transpose");
      }
    } else {
      const std::size_t max_chunk_elems = kWeightLoadChunkBytes / sizeof(std::uint16_t);
      for (std::uint64_t elem_offset = 0; elem_offset < source.elems;) {
        const std::size_t chunk_elems = static_cast<std::size_t>(
            std::min<std::uint64_t>(max_chunk_elems, source.elems - elem_offset));
        const std::size_t chunk_bytes = chunk_elems * sizeof(std::uint16_t);
        pipeline.host.resize(chunk_bytes);
        pipeline.staging.resize(chunk_elems, "alloc bf16 chunk staging");
        const auto status = archive.read_stored_entry_range(
            *source.entry,
            source.byte_offset + elem_offset * sizeof(std::uint16_t),
            pipeline.host.p, chunk_bytes);
        require_result(status.ok_status(), status.message());
        if (check_value && !bf16_fits_finite_f16(pipeline.host.p, chunk_bytes / sizeof(std::uint16_t)))
          pipeline.finite_ffn_value = false;
        check_cuda(cudaMemcpyAsync(pipeline.staging.p, pipeline.host.p, chunk_bytes,
                                   cudaMemcpyHostToDevice, pipeline.stream),
                   "copy bf16 weight chunk");
        rwkv7_v4_bf16_to_f16_launch(
            pipeline.stream, pipeline.staging.p, tensor.f16.p + elem_offset, chunk_elems);
        check_cuda(cudaGetLastError(), "launch chunked bf16 preprocess");
        elem_offset += chunk_elems;
      }
    }
  } else {
    const RawBf16TensorView raw = raw_bf16_tensor_view(archive, rec);
    if (check_value && !bf16_fits_finite_f16(raw.data, raw.elems)) pipeline.finite_ffn_value = false;
    pipeline.staging.resize(static_cast<std::size_t>(raw.elems), "alloc bf16 staging");
    check_cuda(cudaMemcpyAsync(pipeline.staging.p, raw.data, raw.elems * sizeof(std::uint16_t),
                               cudaMemcpyHostToDevice, pipeline.stream),
               "copy raw bf16 weight");
    if (transpose) {
      rwkv7_v4_bf16_to_f16_transpose_launch(
          pipeline.stream, pipeline.staging.p, tensor.f16.p,
          static_cast<int>(rec.shape[0]), static_cast<int>(rec.shape[1]));
    } else {
      rwkv7_v4_bf16_to_f16_launch(pipeline.stream, pipeline.staging.p, tensor.f16.p, raw.elems);
    }
    check_cuda(cudaGetLastError(), "launch bf16 weight preprocess");
    pipeline.sync();
  }
}

std::string block_key(int layer, const char* suffix) {
  return "blocks." + std::to_string(layer) + "." + suffix;
}

}  // namespace

const GpuTensor* VulkanWeights::optional(const std::string& key) const {
  auto it = tensors.find(key);
  return it == tensors.end() ? nullptr : it->second.get();
}

const GpuTensor* VulkanWeights::require(const std::string& key) const {
  const GpuTensor* t = optional(key);
  if (!t) {
    std::cerr << "error: tensor view missing: " << key << std::endl;
    std::exit(1);
  }
  return t;
}

GpuTensor* VulkanWeights::require_mutable(const std::string& key) {
  auto it = tensors.find(key);
  if (it == tensors.end()) {
    std::cerr << "error: mutable tensor view missing: " << key << std::endl;
    std::exit(1);
  }
  return it->second.get();
}

bool VulkanWeights::allocate(
    const std::unordered_map<std::string, const llm_infer::TensorRecord*>& by_name,
    const std::string& key, bool required) {
  auto tensor = allocate_tensor_f16_like_v3a(by_name, key, required);
  if (!tensor) return false;
  tensors.emplace(key, std::move(tensor));
  if (!required) ++optional_loaded;
  return true;
}

void VulkanWeights::upload(
    const llm_infer::PthArchive& archive,
    const std::unordered_map<std::string, const llm_infer::TensorRecord*>& by_name,
    const std::string& key, WeightLoadPipeline& pipeline) {
  auto it = by_name.find(key);
  if (it == by_name.end()) {
    std::cerr << "error: tensor record missing during upload: " << key << std::endl;
    std::exit(1);
  }
  upload_tensor_f16_like_v3a(archive, *it->second, *require_mutable(key), pipeline);
}

void VulkanWeights::load(
    const llm_infer::PthArchive& archive,
    const std::unordered_map<std::string, const llm_infer::TensorRecord*>& by_name,
    const std::string& key, bool required, WeightLoadPipeline& pipeline) {
  if (!allocate(by_name, key, required)) return;
  upload(archive, by_name, key, pipeline);
}

void VulkanWeights::allocate_t_copy(const std::string& key) {
  const GpuTensor* src = require(key);
  if (src->shape.size() != 2) {
    std::cerr << "error: .t copy requires 2D tensor: " << key << std::endl;
    std::exit(1);
  }
  const int rows = static_cast<int>(src->shape[0]);
  const int cols = static_cast<int>(src->shape[1]);
  auto tensor = std::make_unique<GpuTensor>();
  tensor->name = key + ".t";
  tensor->shape = {cols, rows};
  tensor->f16.resize(static_cast<std::size_t>(rows) * cols, "alloc .t tensor");
  const std::string tensor_name = tensor->name;
  tensors.emplace(tensor_name, std::move(tensor));
  ++t_copy_count;
}

void VulkanWeights::launch_t_copy(const std::string& key) {
  const GpuTensor* src = require(key);
  const GpuTensor* dst = require(key + ".t");
  const int rows = static_cast<int>(src->shape[0]);
  const int cols = static_cast<int>(src->shape[1]);
  rwkv7_v4_f16_transpose_launch(nullptr, src->f16.p, dst->f16.p, rows, cols);
  check_cuda(cudaGetLastError(), "launch .t transpose");
}

std::size_t VulkanWeights::bytes() const {
  std::size_t total = gpu_emb_ln0_f16.n * sizeof(half);
  for (const auto& kv : tensors) total += kv.second->bytes();
  return total + gemv_cache.bytes() + gemm_cache.bytes();
}

std::size_t PackedCache::bytes() const {
  std::size_t total = head.data.n * sizeof(std::uint32_t);
  for (const auto& layer : layers) {
    for (const auto& w : layer.rkv) total += w.data.n * sizeof(std::uint32_t);
    total += (layer.output.data.n + layer.key.data.n) * sizeof(std::uint32_t);
  }
  return total;
}

LayerWeights VulkanWeights::layer_view(int layer) const {
  LayerWeights w;
  auto req = [&](const char* suffix) { return require(block_key(layer, suffix)); };
  auto opt = [&](const char* suffix) { return optional(block_key(layer, suffix)); };
  w.ln0_w = opt("ln0.weight"); w.ln0_b = opt("ln0.bias");
  w.ln1_w = req("ln1.weight"); w.ln1_b = req("ln1.bias");
  w.ln2_w = req("ln2.weight"); w.ln2_b = req("ln2.bias");
  w.att_x_r = req("att.x_r"); w.att_x_w = req("att.x_w"); w.att_x_k = req("att.x_k");
  w.att_x_v = req("att.x_v"); w.att_x_a = req("att.x_a"); w.att_x_g = req("att.x_g");
  w.att_receptance_w = req("att.receptance.weight");
  w.att_key_w = req("att.key.weight");
  w.att_value_w = req("att.value.weight");
  w.att_output_w = req("att.output.weight");
  w.att_w0 = req("att.w0"); w.att_w1 = req("att.w1"); w.att_w2 = req("att.w2");
  w.att_w1_t = req("att.w1.t"); w.att_w2_t = req("att.w2.t");
  w.att_a0 = req("att.a0"); w.att_a1 = req("att.a1"); w.att_a2 = req("att.a2");
  w.att_a1_t = req("att.a1.t"); w.att_a2_t = req("att.a2.t");
  w.att_g1 = req("att.g1"); w.att_g2 = req("att.g2");
  w.att_g1_t = req("att.g1.t"); w.att_g2_t = req("att.g2.t");
  w.att_k_k = req("att.k_k"); w.att_k_a = req("att.k_a"); w.att_r_k = req("att.r_k");
  w.att_ln_x_w = req("att.ln_x.weight"); w.att_ln_x_b = req("att.ln_x.bias");
  w.att_v0 = opt("att.v0"); w.att_v1 = opt("att.v1"); w.att_v2 = opt("att.v2");
  w.att_v1_t = opt("att.v1.t"); w.att_v2_t = opt("att.v2.t");
  w.ffn_x_k = req("ffn.x_k");
  w.ffn_key_w = req("ffn.key.weight");
  w.ffn_value_w = req("ffn.value.weight");
  return w;
}

void VulkanWeights::build_global_view() {
  ln_out_w = require("ln_out.weight");
  ln_out_b = require("ln_out.bias");
  head_w = require("head.weight");
  if (head_w->shape.size() != 2 ||
      static_cast<int>(head_w->shape[0]) != dims.vocab ||
      static_cast<int>(head_w->shape[1]) != dims.channels) {
    std::cerr << "error: head.weight shape mismatch\n";
    std::exit(1);
  }
}

namespace {

void build_cpu_emb_ln0_f16(
    VulkanWeights& weights,
    const ModelDims& dims,
    const llm_infer::PthArchive& archive,
    const std::unordered_map<std::string, const llm_infer::TensorRecord*>& by_name) {
  auto record = [&](const std::string& key) -> const llm_infer::TensorRecord& {
    auto it = by_name.find(key);
    if (it == by_name.end()) {
      std::cerr << "error: missing tensor for emb+ln0 preprocessing: " << key << std::endl;
      std::exit(1);
    }
    return *it->second;
  };
  const auto& emb_rec = record("emb.weight");
  const auto& ln0_w_rec = record("blocks.0.ln0.weight");
  const auto& ln0_b_rec = record("blocks.0.ln0.bias");
  const std::size_t elems = static_cast<std::size_t>(dims.vocab) * dims.channels;

  if (archive.chunk_load()) {
    const TensorStorageSource emb = tensor_storage_source(archive, emb_rec);
    const TensorStorageSource ln0_w = tensor_storage_source(archive, ln0_w_rec);
    const TensorStorageSource ln0_b = tensor_storage_source(archive, ln0_b_rec);
    HostBuf host;
    host.resize(kWeightLoadChunkBytes);
    DeviceBuffer<std::uint16_t> gpu_emb, gpu_ln0_w, gpu_ln0_b, gpu_out;
    gpu_ln0_w.resize(ln0_w.elems, "alloc raw bf16 ln0 weight");
    gpu_ln0_b.resize(ln0_b.elems, "alloc raw bf16 ln0 bias");
    auto load_small = [&](const TensorStorageSource& source, std::uint16_t* dst, const char* lbl) {
      const std::size_t bytes = static_cast<std::size_t>(source.elems) * 2;
      host.resize(bytes);
      require_result(archive.read_stored_entry_range(*source.entry, source.byte_offset, host.p, bytes).ok_status(),
                     lbl);
      copy_guarded(dst, host.p, bytes, cudaMemcpyHostToDevice, lbl);
    };
    load_small(ln0_w, gpu_ln0_w.p, "copy raw bf16 ln0 weight");
    load_small(ln0_b, gpu_ln0_b.p, "copy raw bf16 ln0 bias");
    const std::size_t row_bytes = static_cast<std::size_t>(dims.channels) * 2;
    const int rows_per_chunk = static_cast<int>(std::max<std::size_t>(1, kWeightLoadChunkBytes / row_bytes));
    const std::size_t max_chunk_elems = static_cast<std::size_t>(std::min(rows_per_chunk, dims.vocab)) * dims.channels;
    gpu_emb.resize(max_chunk_elems, "alloc chunked raw bf16 emb");
    gpu_out.resize(max_chunk_elems, "alloc chunked emb+ln0 output");
    weights.cpu_emb_ln0_f16.resize(elems);
    for (int row_offset = 0; row_offset < dims.vocab; row_offset += rows_per_chunk) {
      const int chunk_rows = std::min(rows_per_chunk, dims.vocab - row_offset);
      const std::size_t chunk_bytes = static_cast<std::size_t>(chunk_rows) * row_bytes;
      host.resize(chunk_bytes);
      require_result(archive.read_stored_entry_range(
                         *emb.entry, emb.byte_offset + static_cast<std::uint64_t>(row_offset) * row_bytes,
                         host.p, chunk_bytes).ok_status(), "read emb chunk");
      copy_guarded(gpu_emb.p, host.p, chunk_bytes, cudaMemcpyHostToDevice, "copy chunked raw bf16 emb");
      rwkv7_v4_emb_ln0_bf16_to_f16_launch(
          nullptr, chunk_rows, dims.channels, gpu_emb.p, gpu_ln0_w.p, gpu_ln0_b.p, gpu_out.p, kLnEps);
      copy_guarded(weights.cpu_emb_ln0_f16.data() + static_cast<std::size_t>(row_offset) * dims.channels,
                   gpu_out.p, chunk_bytes, cudaMemcpyDeviceToHost, "copy chunked emb+ln0 to CPU");
    }
    weights.cpu_emb_bytes = weights.cpu_emb_ln0_f16.size() * 2;
    return;
  }

  RawBf16TensorView emb = raw_bf16_tensor_view(archive, emb_rec);
  RawBf16TensorView ln0_w = raw_bf16_tensor_view(archive, ln0_w_rec);
  RawBf16TensorView ln0_b = raw_bf16_tensor_view(archive, ln0_b_rec);
  DeviceBuffer<std::uint16_t> gpu_emb, gpu_ln0_w, gpu_ln0_b, gpu_out;
  gpu_emb.resize(emb.elems, "alloc raw bf16 emb");
  gpu_ln0_w.resize(ln0_w.elems, "alloc raw bf16 ln0 weight");
  gpu_ln0_b.resize(ln0_b.elems, "alloc raw bf16 ln0 bias");
  gpu_out.resize(elems, "alloc emb+ln0 gpu output");
  copy_guarded(gpu_emb.p, emb.data, emb.elems * 2, cudaMemcpyHostToDevice, "copy raw bf16 emb");
  copy_guarded(gpu_ln0_w.p, ln0_w.data, ln0_w.elems * 2, cudaMemcpyHostToDevice, "copy raw bf16 ln0 weight");
  copy_guarded(gpu_ln0_b.p, ln0_b.data, ln0_b.elems * 2, cudaMemcpyHostToDevice, "copy raw bf16 ln0 bias");
  rwkv7_v4_emb_ln0_bf16_to_f16_launch(
      nullptr, dims.vocab, dims.channels, gpu_emb.p, gpu_ln0_w.p, gpu_ln0_b.p, gpu_out.p, kLnEps);
  weights.cpu_emb_ln0_f16.resize(elems);
  copy_guarded(weights.cpu_emb_ln0_f16.data(), gpu_out.p, elems * 2,
               cudaMemcpyDeviceToHost, "copy emb+ln0 to CPU");
  sync_device_guarded("sync emb+ln0 preprocess");
  weights.cpu_emb_bytes = weights.cpu_emb_ln0_f16.size() * 2;
}

void maybe_upload_gpu_emb_ln0_f16(VulkanWeights& weights) {
  if (weights.cpu_emb_ln0_f16.empty()) return;
  const char* env = std::getenv("RWKV_VULKAN_GPU_EMB");
  bool want = true;
  if (env != nullptr && env[0] != '\0') {
    want = std::strcmp(env, "0") != 0 && std::strcmp(env, "false") != 0 &&
           std::strcmp(env, "off") != 0;
  }
  if (!want) return;
  const std::size_t elems = weights.cpu_emb_ln0_f16.size();
  const std::size_t bytes = elems * sizeof(half);
  std::size_t free_b = 0, total_b = 0;
  if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) return;
  // On discrete GPUs keep 3 GiB headroom (matching CUDA load.cu) so 7.2B W8A16 on 12 GB GPUs
  // still keeps the embedding table on GPU and enables Vulkan Graph Replay. On unified-memory /
  // integrated GPUs (e.g. Apple Silicon), scale the reserve down proportionally.
  const std::size_t reserve = rwkv::vk::caps().discrete
                                  ? (static_cast<std::size_t>(3) << 30)
                                  : std::min<std::size_t>(static_cast<std::size_t>(3) << 30,
                                                           std::max<std::size_t>(static_cast<std::size_t>(512) << 20, total_b / 16));
  if (free_b <= bytes + reserve) {
    return;
  }
  weights.gpu_emb_ln0_f16.resize(elems, "alloc gpu emb+ln0 table");
  copy_guarded(weights.gpu_emb_ln0_f16.p, weights.cpu_emb_ln0_f16.data(), bytes,
               cudaMemcpyHostToDevice, "upload gpu emb+ln0 table");
}

template <typename Fn>
void for_each_layer_source_tensor(int layer, Fn&& fn) {
  const char* required[] = {
      "ln1.weight", "ln1.bias", "ln2.weight", "ln2.bias",
      "att.x_r", "att.x_w", "att.x_k", "att.x_v", "att.x_a", "att.x_g",
      "att.receptance.weight", "att.key.weight", "att.value.weight", "att.output.weight",
      "att.w0", "att.w1", "att.w2", "att.a0", "att.a1", "att.a2", "att.g1", "att.g2",
      "att.k_k", "att.k_a", "att.r_k", "att.ln_x.weight", "att.ln_x.bias",
      "ffn.x_k", "ffn.key.weight", "ffn.value.weight",
  };
  if (layer == 0) {
    fn(block_key(layer, "ln0.weight"));
    fn(block_key(layer, "ln0.bias"));
  }
  for (const char* suffix : required) fn(block_key(layer, suffix));
  if (layer > 0) {
    fn(block_key(layer, "att.v0"));
    fn(block_key(layer, "att.v1"));
    fn(block_key(layer, "att.v2"));
  }
}

template <typename Fn>
void for_each_layer_t_copy(int layer, Fn&& fn) {
  const char* lowrank_t[] = {"att.w1", "att.w2", "att.a1", "att.a2", "att.g1", "att.g2"};
  for (const char* suffix : lowrank_t) fn(block_key(layer, suffix));
  if (layer > 0) {
    fn(block_key(layer, "att.v1"));
    fn(block_key(layer, "att.v2"));
  }
}

void maybe_cache_ffn_value_nk(VulkanWeights& weights) {
  const char* env = std::getenv("RWKV_VULKAN_FFN_TRANSPOSE");
  if (!env || std::strcmp(env, "1") != 0) return;
  const auto& caps = rwkv::vk::caps();
  const auto& dims = weights.dims;
  if (!caps.coop_mat2 || caps.cm2_max_wg_size < 256u || dims.channels != 4096 || dims.ffn != 16384) return;
  // The cache costs 128 MiB per layer. Check the budget after the
  // mandatory weights and embedding table, keeping the same reserve
  // as maybe_upload_gpu_emb_ln0_f16.
  const std::size_t bytes = weights.layers.size() * dims.channels * dims.ffn * sizeof(half);
  std::size_t free_b = 0, total_b = 0;
  if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess || free_b <= bytes + (std::size_t{4} << 30)) {
    std::cerr << "[rwkv-vulkan] insufficient memory for FFN transpose cache, using KN weights\n";
    return;
  }
  for (const auto& layer : weights.layers) {
    const auto& shape = layer.ffn_value_w->shape;
    if (shape.size() != 2 || shape[0] != dims.ffn || shape[1] != dims.channels) return;
  }
  weights.ffn_value_nk.reserve(weights.layers.size());
  for (const auto& layer : weights.layers) {
    const auto& key = layer.ffn_value_w->name;
    weights.allocate_t_copy(key);
    weights.launch_t_copy(key);
    weights.ffn_value_nk.push_back(hp(weights.require(key + ".t")));
  }
  sync_device_guarded("sync FFN transpose cache");
  std::cout << "load_model ffn_value_nk_mib=" << mib(bytes) << std::endl;
}

static void maybe_cache_projections(VulkanWeights& weights, PackedLayout layout) {
  const bool gemm = layout == PackedLayout::Fragment;
  const char* env = std::getenv(gemm ? "RWKV_VULKAN_GEMM_CACHE" : "RWKV_VULKAN_GEMV_CACHE");
  const auto& dims = weights.dims;
  if (!env || std::strcmp(env, "1") != 0 || dims.channels != 4096 || dims.ffn != 16384 ||
      dims.vocab != 65536 || !packed_projection_supported(layout)) return;

  const auto eligible = [](const GpuTensor* w, int columns) {
    return w && !w->is_quantized() && w->shape.size() == 2 && w->shape[0] == columns &&
           w->shape[1] == 4096 && w->f16.n == std::size_t(columns) * 4096 &&
           (rwkv::vk::bda(hp(w)) & 15u) == 0;
  };
  if (!eligible(weights.head_w, dims.vocab)) return;
  for (const auto& w : weights.layers) {
    if (!eligible(w.att_receptance_w, 4096) || !eligible(w.att_key_w, 4096) ||
        !eligible(w.att_value_w, 4096) || !eligible(w.att_output_w, 4096) ||
        !eligible(w.ffn_key_w, dims.ffn)) return;
  }
  const std::size_t columns = weights.layers.size() * (4 * dims.channels + dims.ffn) + dims.vocab;
  const std::size_t bytes = PackedProjection::words(columns, layout) * sizeof(std::uint32_t);
  std::size_t free_b = 0, total_b = 0;
  if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess || free_b <= bytes + (std::size_t{4} << 30)) {
    std::cerr << "[rwkv-vulkan] insufficient memory for packed projection cache, using FP16 weights\n";
    return;
  }
  auto& cache = gemm ? weights.gemm_cache : weights.gemv_cache;
  cache.layers.resize(weights.layers.size());
  for (std::size_t i = 0; i < weights.layers.size(); ++i) {
    const auto& w = weights.layers[i];
    auto& layer = cache.layers[i];
    pack_projection_f16(layer.rkv[0], hp(w.att_receptance_w), dims.channels, layout);
    pack_projection_f16(layer.rkv[1], hp(w.att_key_w), dims.channels, layout);
    pack_projection_f16(layer.rkv[2], hp(w.att_value_w), dims.channels, layout);
    pack_projection_f16(layer.output, hp(w.att_output_w), dims.channels, layout);
    pack_projection_f16(layer.key, hp(w.ffn_key_w), dims.ffn, layout);
  }
  pack_projection_f16(cache.head, hp(weights.head_w), dims.vocab, layout);
  sync_device_guarded("sync packed projection cache");
  std::cout << (gemm ? "load_model packed_gemm_mib=" : "load_model packed_gemv_mib=") << mib(bytes) << std::endl;
}

VulkanWeights load_model_weights(
    const ModelDims& dims,
    const llm_infer::PthArchive& archive,
    const std::unordered_map<std::string, const llm_infer::TensorRecord*>& by_name, bool sparse) {
  VulkanWeights weights;
  weights.coop_f16 = rwkv::vk::caps().coop_f16;
  weights.dims = dims;
  weights.layers.reserve(static_cast<std::size_t>(dims.layers));
  auto emb = by_name.find("emb.weight");
  if (emb != by_name.end()) weights.cpu_emb_bytes = numel(emb->second->shape) * 2;
  WeightLoadPipeline pipeline(archive.chunk_load());
  const auto& caps = rwkv::vk::caps();
  pipeline.finite_ffn_value = sparse && dims.channels == 4096 && dims.ffn == 16384 &&
      caps.coop_mat2 && caps.coop_f16 && caps.subgroup_ballot && caps.subgroup_size_control &&
      caps.subgroup_size == 32 && caps.shared_memory_bytes >= 16u * 1024u;
  auto load_globals = [&]() {
    const char* globals[] = {"ln_out.weight", "ln_out.bias", "head.weight"};
    for (const char* key : globals) weights.allocate(by_name, key, true);
    for (const char* key : globals) weights.upload(archive, by_name, key, pipeline);
    std::cout << "load_model global done gpu_mib=" << mib(weights.bytes())
              << " cpu_emb_mib=" << mib(weights.cpu_emb_bytes) << std::endl;
  };
  if (!archive.chunk_load()) load_globals();
  const int layers_per_batch = archive.chunk_load() ? kChunkLoadLayerBatch : 1;
  for (int first_layer = 0; first_layer < dims.layers; first_layer += layers_per_batch) {
    const int last_layer = std::min(first_layer + layers_per_batch, dims.layers);
    for (int layer = first_layer; layer < last_layer; ++layer)
      for_each_layer_source_tensor(layer, [&](const std::string& key) { weights.allocate(by_name, key, true); });
    for (int layer = first_layer; layer < last_layer; ++layer)
      for_each_layer_source_tensor(layer, [&](const std::string& key) { weights.upload(archive, by_name, key, pipeline); });
    pipeline.sync();
    for (int layer = first_layer; layer < last_layer; ++layer)
      for_each_layer_t_copy(layer, [&](const std::string& key) { weights.allocate_t_copy(key); });
    for (int layer = first_layer; layer < last_layer; ++layer)
      for_each_layer_t_copy(layer, [&](const std::string& key) { weights.launch_t_copy(key); });
    sync_device_guarded("sync layer load batch");
    for (int layer = first_layer; layer < last_layer; ++layer)
      weights.layers.push_back(weights.layer_view(layer));
  }
  if (archive.chunk_load()) load_globals();
  pipeline.sync();
  pipeline.release_buffers();
  weights.finite_ffn_value = pipeline.finite_ffn_value;
  sync_device_guarded("sync model weight load");
  weights.build_global_view();
  build_cpu_emb_ln0_f16(weights, dims, archive, by_name);
  maybe_upload_gpu_emb_ln0_f16(weights);
  maybe_cache_ffn_value_nk(weights);
  maybe_cache_projections(weights, PackedLayout::Row);
  maybe_cache_projections(weights, PackedLayout::Fragment);
  std::cout << "load_model (vulkan) done layers=" << weights.layers.size()
            << " tensors=" << weights.tensors.size()
            << " gpu_mib=" << mib(weights.bytes())
            << " cpu_emb_mib=" << mib(weights.cpu_emb_bytes)
            << " gpu_emb_mib=" << mib(weights.gpu_emb_ln0_f16.n * sizeof(half)) << std::endl;
  return weights;
}

void build_cpu_emb_ln0_f16_quantized(
    VulkanWeights& weights,
    const ModelDims& dims,
    const llm_infer::QuantizedArchive& archive) {
  const auto* emb = archive.find("emb.weight");
  const auto* ln0_w = archive.find("blocks.0.ln0.weight");
  const auto* ln0_b = archive.find("blocks.0.ln0.bias");
  if (!emb || !ln0_w || !ln0_b) {
    std::cerr << "error: quantized model is missing emb/ln0 tensors\n";
    std::exit(1);
  }
  const std::size_t elems = static_cast<std::size_t>(dims.vocab) * dims.channels;
  std::vector<std::uint8_t> emb_data, w_data, b_data;
  require_result(archive.read_data(*emb, &emb_data).ok_status(), "read quantized emb");
  require_result(archive.read_data(*ln0_w, &w_data).ok_status(), "read quantized ln0 weight");
  require_result(archive.read_data(*ln0_b, &b_data).ok_status(), "read quantized ln0 bias");
  const std::size_t row_bytes = static_cast<std::size_t>(dims.channels) * 2;
  const int rows_per_chunk = static_cast<int>(std::max<std::size_t>(1, kWeightLoadChunkBytes / row_bytes));
  const std::size_t chunk_elems = static_cast<std::size_t>(std::min(rows_per_chunk, dims.vocab)) * dims.channels;
  DeviceBuffer<std::uint16_t> gpu_emb, gpu_w, gpu_b, gpu_out;
  gpu_emb.resize(chunk_elems, "alloc quantized emb chunk");
  gpu_w.resize(dims.channels, "alloc quantized ln0 weight");
  gpu_b.resize(dims.channels, "alloc quantized ln0 bias");
  gpu_out.resize(chunk_elems, "alloc quantized emb output chunk");
  copy_guarded(gpu_w.p, w_data.data(), w_data.size(), cudaMemcpyHostToDevice, "copy quantized ln0 weight");
  copy_guarded(gpu_b.p, b_data.data(), b_data.size(), cudaMemcpyHostToDevice, "copy quantized ln0 bias");
  weights.cpu_emb_ln0_f16.resize(elems);
  for (int row_offset = 0; row_offset < dims.vocab; row_offset += rows_per_chunk) {
    const int rows_this_chunk = std::min(rows_per_chunk, dims.vocab - row_offset);
    const std::size_t bytes_this_chunk = static_cast<std::size_t>(rows_this_chunk) * row_bytes;
    copy_guarded(gpu_emb.p, emb_data.data() + static_cast<std::size_t>(row_offset) * row_bytes,
                 bytes_this_chunk, cudaMemcpyHostToDevice, "copy quantized emb chunk");
    rwkv7_v4_emb_ln0_bf16_to_f16_launch(nullptr, rows_this_chunk, dims.channels,
                                         gpu_emb.p, gpu_w.p, gpu_b.p, gpu_out.p, kLnEps);
    copy_guarded(weights.cpu_emb_ln0_f16.data() + static_cast<std::size_t>(row_offset) * dims.channels,
                 gpu_out.p, bytes_this_chunk, cudaMemcpyDeviceToHost, "copy quantized emb+ln0 chunk");
  }
  sync_device_guarded("sync quantized emb+ln0 preprocess");
  weights.cpu_emb_bytes = weights.cpu_emb_ln0_f16.size() * 2;
}

ModelDims infer_quantized_model_dims(const llm_infer::QuantizedArchive& archive) {
  ModelDims d;
  for (const auto& rec : archive.records()) {
    if (rec.name == "emb.weight" && rec.shape.size() == 2) {
      d.vocab = static_cast<int>(rec.shape[0]);
      d.channels = static_cast<int>(rec.shape[1]);
    } else if (rec.name == "blocks.0.att.r_k" && rec.shape.size() == 2) {
      d.heads = static_cast<int>(rec.shape[0]);
      d.head_size = static_cast<int>(rec.shape[1]);
    } else if (rec.name == "blocks.0.ffn.key.weight" && rec.shape.size() == 2) {
      d.ffn = static_cast<int>(rec.shape[0]);
    }
    if (rec.name.rfind("blocks.", 0) == 0) {
      char* end = nullptr;
      const long layer = std::strtol(rec.name.c_str() + 7, &end, 10);
      if (end && *end == '.' && layer >= 0) d.layers = std::max(d.layers, static_cast<int>(layer) + 1);
    }
  }
  require_result(d.layers > 0 && d.channels > 0 && d.heads > 0 && d.head_size > 0 &&
                     d.vocab > 0 && d.ffn > 0, "could not infer quantized model dims");
  require_result(d.channels == d.heads * d.head_size && d.head_size == 64, "invalid model head dims");
  return d;
}

void load_quantized_tensor(
    const llm_infer::QuantizedArchive& archive,
    const llm_infer::QuantizedTensorRecord& rec,
    GpuTensor* tensor, bool sparse) {
  std::vector<std::uint8_t> data;
  require_result(archive.read_data(rec, &data).ok_status(), "read quantized tensor " + rec.name);

  if (tensor->is_asym()) {
    std::vector<std::uint16_t> metadata;
    require_result(archive.read_scales(rec, &metadata).ok_status(), "read SB6 metadata " + rec.name);
    auto params = llm_infer::expand_asym_metadata(rec, metadata);
    require_result(params.ok(), "invalid SB6 metadata for " + rec.name);
    tensor->planes.resize(data.size(), "alloc SB6 bit planes");
    tensor->scale.resize(params.value().size(), "alloc SB6 group parameters");
    copy_guarded(tensor->planes.p, data.data(), data.size(), cudaMemcpyHostToDevice, "copy SB6 planes");
    copy_guarded(tensor->scale.p, params.value().data(), params.value().size() * 2,
                 cudaMemcpyHostToDevice, "copy SB6 group parameters");
    return;
  }
  if (rec.dtype == llm_infer::QuantizedDType::kInt8) {
    tensor->dtype = GpuTensor::DType::I8;
    tensor->i8.resize(static_cast<std::size_t>(rec.numel), "alloc int8 weight");
    tensor->scale.resize(static_cast<std::size_t>(rec.scale_count), "alloc int8 scales");
    std::vector<std::uint16_t> scales;
    require_result(archive.read_scales(rec, &scales).ok_status(), "read quantized scales");
    // Keep a single copy. Sparse rows read contiguous output channels,
    // and the dense W8 dispatcher can consume the same KN layout.
    if (sparse && ends_with(rec.name, ".ffn.value.weight")) {
      require_result(rec.shape.size() == 2 && rec.shape[0] > 0 && rec.shape[1] > 0,
                     "invalid W8 FFN value shape");
      const std::size_t n = rec.shape[0], k = rec.shape[1];
      require_result(data.size() / n == k && data.size() % n == 0 && scales.size() == n,
                     "invalid W8 FFN value data or scales");
      std::vector<std::uint8_t> kn(data.size());
      for (std::size_t base = 0; base < n; base += 64) {
        for (std::size_t j = 0; j < k; ++j) {
          for (std::size_t i = base; i < std::min(base + 64, n); ++i)
            kn[j * n + i] = data[i * k + j];
        }
      }
      data.swap(kn);
      tensor->i8_transposed = true;
    }
    copy_guarded(tensor->i8.p, data.data(), data.size(), cudaMemcpyHostToDevice, "copy raw int8");
    copy_guarded(tensor->scale.p, scales.data(), scales.size() * 2, cudaMemcpyHostToDevice, "copy int8 scales");
    return;
  }
  tensor->dtype = GpuTensor::DType::F16;
  tensor->f16.resize(static_cast<std::size_t>(rec.numel), "alloc floating weight");
  DeviceBuffer<std::uint16_t> staging;
  staging.resize(static_cast<std::size_t>(rec.numel), "alloc quantized staging");
  copy_guarded(staging.p, data.data(), data.size(), cudaMemcpyHostToDevice, "copy floating weight");
  const bool transpose = should_transpose_like_v3a(rec.name);
  if (rec.dtype == llm_infer::QuantizedDType::kFloat16 && transpose) {
    rwkv7_v4_f16_transpose_launch(nullptr, staging.p, tensor->f16.p,
                                   static_cast<int>(rec.shape[0]), static_cast<int>(rec.shape[1]));
  } else if (rec.dtype == llm_infer::QuantizedDType::kFloat16) {
    copy_guarded(tensor->f16.p, staging.p, data.size(), cudaMemcpyDeviceToDevice, "copy f16 weight");
  } else if (transpose) {
    rwkv7_v4_bf16_to_f16_transpose_launch(nullptr, staging.p, tensor->f16.p,
                                           static_cast<int>(rec.shape[0]), static_cast<int>(rec.shape[1]));
  } else {
    rwkv7_v4_bf16_to_f16_launch(nullptr, staging.p, tensor->f16.p, static_cast<long long>(rec.numel));
  }
  sync_device_guarded("sync quantized floating weight");
}

VulkanWeights load_quantized_model_weights(
    const ModelDims& dims,
    const llm_infer::QuantizedArchive& archive, bool sparse) {
  VulkanWeights weights;
  weights.cmix_sparse_max_rows_by_layer = measured_cmix_sparse_rows_by_layer(dims);
  weights.coop_f16 = rwkv::vk::caps().coop_f16;
  weights.dims = dims;
  std::unordered_map<std::string, const llm_infer::QuantizedTensorRecord*> by_name;
  for (const auto& rec : archive.records()) by_name.emplace(rec.name, &rec);
  auto allocate = [&](const std::string& key, bool required) {
    const auto it = by_name.find(key);
    if (it == by_name.end()) {
      if (required) {
        std::cerr << "error: quantized model missing tensor: " << key << "\n";
        std::exit(1);
      }
      return;
    }
    const auto& rec = *it->second;
    const int bits = llm_infer::asym_bits(rec.dtype);
    const bool int8 = rec.dtype == llm_infer::QuantizedDType::kInt8;
    auto tensor = std::make_unique<GpuTensor>();
    tensor->name = rec.name;
    tensor->shape = rec.shape;
    if (bits) {
      tensor->dtype = GpuTensor::DType::Asym;
      tensor->quant_bits = bits;
      tensor->quant_group_size = rec.quant_group_size;
    } else if (!int8 && should_transpose_like_v3a(rec.name)) {
      tensor->shape = {rec.shape[1], rec.shape[0]};
    }
    weights.tensors.emplace(key, std::move(tensor));
  };
  auto upload = [&](const std::string& key) {
    const auto it = by_name.find(key);
    if (it == by_name.end()) {
      std::cerr << "error: quantized model missing tensor during upload: " << key << "\n";
      std::exit(1);
    }
    load_quantized_tensor(archive, *it->second, weights.require_mutable(key), sparse);
  };
  for (const char* key : {"ln_out.weight", "ln_out.bias", "head.weight"}) allocate(key, true);
  for (const char* key : {"ln_out.weight", "ln_out.bias", "head.weight"}) upload(key);
  for (int layer = 0; layer < dims.layers; ++layer) {
    for_each_layer_source_tensor(layer, [&](const std::string& key) { allocate(key, true); });
    for_each_layer_source_tensor(layer, upload);
    for_each_layer_t_copy(layer, [&](const std::string& key) { weights.allocate_t_copy(key); });
    for_each_layer_t_copy(layer, [&](const std::string& key) { weights.launch_t_copy(key); });
    sync_device_guarded("sync quantized layer load");
    weights.layers.push_back(weights.layer_view(layer));
  }
  weights.build_global_view();
  build_cpu_emb_ln0_f16_quantized(weights, dims, archive);
  maybe_upload_gpu_emb_ln0_f16(weights);
  std::cout << "load_model (vulkan quantized) done tensors=" << weights.tensors.size()
            << " gpu_mib=" << mib(weights.bytes()) << " cpu_emb_mib=" << mib(weights.cpu_emb_bytes)
            << " gpu_emb_mib=" << mib(weights.gpu_emb_ln0_f16.n * sizeof(half)) << "\n";
  return weights;
}

}  // namespace

VulkanWeights load_backend_weights(const std::string& model_path, bool chunk_load, bool sparse) {
  if (llm_infer::is_quantized_archive(model_path)) {
    auto archive = llm_infer::QuantizedArchive::open(model_path);
    require_result(archive.ok(), archive.status().message());
    return load_quantized_model_weights(infer_quantized_model_dims(archive.value()), archive.value(),
                                        sparse && rwkv::vk::caps().subgroup_ballot);
  }
  // Integrated/UMA GPUs share physical RAM between host and device allocations;
  // streaming .pth tensors in 32 MiB chunks avoids holding a duplicate multi-GiB
  // archive buffer in host RAM while allocating unified GPU buffers.
  const bool stream_pth = rwkv::vk::resolve_pth_chunk_load(
      chunk_load, rwkv::vk::caps().discrete, std::getenv("RWKV_PTH_CHUNK_LOAD"));
  auto archive = llm_infer::PthArchive::open(model_path, stream_pth);
  require_result(archive.ok(), archive.status().message());
  auto records = llm_infer::parse_pth_tensor_records(archive.value());
  require_result(records.ok(), records.status().message());
  std::unordered_map<std::string, const llm_infer::TensorRecord*> by_name;
  for (const auto& rec : records.value()) by_name.emplace(rec.name, &rec);
  return load_model_weights(infer_model_dims(records.value()), archive.value(), by_name, sparse);
}

void load_raw_emb_f16_gpu(
    const std::string& model_path,
    const ModelDims& dims,
    DeviceBuffer<half>& d_emb_raw) {
  const std::size_t elems = static_cast<std::size_t>(dims.vocab) * dims.channels;
  d_emb_raw.resize(elems, "alloc raw gpu emb.weight");
  if (llm_infer::is_quantized_archive(model_path)) {
    auto archive = llm_infer::QuantizedArchive::open(model_path);
    if (!archive.ok()) throw std::runtime_error(archive.status().message());
    const auto* emb = archive.value().find("emb.weight");
    if (!emb) throw std::runtime_error("quantized archive missing emb.weight");
    std::vector<std::uint8_t> emb_data;
    require_result(archive.value().read_data(*emb, &emb_data).ok_status(), "read quantized emb.weight");
    if (emb->dtype == llm_infer::QuantizedDType::kFloat16) {
      copy_guarded(d_emb_raw.p, emb_data.data(), emb_data.size(), cudaMemcpyHostToDevice, "copy f16 raw emb");
      return;
    }
    const std::size_t max_chunk_elems = kWeightLoadChunkBytes / 2;
    DeviceBuffer<std::uint16_t> gpu_bf16;
    gpu_bf16.resize(std::min(elems, max_chunk_elems), "alloc raw emb bf16 chunk");
    for (std::size_t off = 0; off < elems; off += max_chunk_elems) {
      const std::size_t chunk_elems = std::min(max_chunk_elems, elems - off);
      copy_guarded(gpu_bf16.p, emb_data.data() + off * 2, chunk_elems * 2,
                   cudaMemcpyHostToDevice, "copy quantized raw emb chunk");
      rwkv7_v4_bf16_to_f16_launch(
          nullptr, gpu_bf16.p, reinterpret_cast<std::uint16_t*>(d_emb_raw.p) + off,
          static_cast<long long>(chunk_elems));
    }
    sync_device_guarded("sync quantized raw emb load");
    return;
  }
  auto archive = llm_infer::PthArchive::open(model_path, true);
  if (!archive.ok()) throw std::runtime_error(archive.status().message());
  auto records = llm_infer::parse_pth_tensor_records(archive.value());
  if (!records.ok()) throw std::runtime_error(records.status().message());
  const llm_infer::TensorRecord* emb_rec = nullptr;
  for (const auto& rec : records.value()) {
    if (rec.name == "emb.weight") { emb_rec = &rec; break; }
  }
  if (!emb_rec) throw std::runtime_error("pth archive missing emb.weight");
  const std::string prefix = archive_prefix(archive.value());
  const auto* entry = prefix.empty() ? nullptr
      : archive.value().find_entry(prefix + "/data/" + emb_rec->storage_key);
  if (!entry || !entry->is_stored()) throw std::runtime_error("stored emb.weight entry not found");
  const std::uint64_t base_offset = emb_rec->storage_offset * 2;
  const std::size_t max_chunk_elems = kWeightLoadChunkBytes / 2;
  std::vector<std::uint16_t> host_chunk(std::min(elems, max_chunk_elems));
  DeviceBuffer<std::uint16_t> gpu_bf16;
  if (emb_rec->dtype == llm_infer::TensorDType::kBFloat16) {
    gpu_bf16.resize(host_chunk.size(), "alloc pth raw emb bf16 chunk");
  }
  for (std::size_t off = 0; off < elems; off += max_chunk_elems) {
    const std::size_t chunk_elems = std::min(max_chunk_elems, elems - off);
    const std::size_t chunk_bytes = chunk_elems * 2;
    require_result(archive.value().read_stored_entry_range(
                       *entry, base_offset + static_cast<std::uint64_t>(off) * 2,
                       host_chunk.data(), chunk_bytes).ok_status(), "read emb chunk");
    if (emb_rec->dtype == llm_infer::TensorDType::kFloat16) {
      copy_guarded(reinterpret_cast<std::uint16_t*>(d_emb_raw.p) + off, host_chunk.data(),
                   chunk_bytes, cudaMemcpyHostToDevice, "copy pth f16 raw emb chunk");
    } else {
      copy_guarded(gpu_bf16.p, host_chunk.data(), chunk_bytes, cudaMemcpyHostToDevice, "copy pth bf16 raw emb chunk");
      rwkv7_v4_bf16_to_f16_launch(
          nullptr, gpu_bf16.p, reinterpret_cast<std::uint16_t*>(d_emb_raw.p) + off,
          static_cast<long long>(chunk_elems));
    }
  }
  sync_device_guarded("sync pth raw emb load");
}

}  // namespace rwkv7_server::modeling

#include <algorithm>
#include <array>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <future>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <mutex>
#include <random>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "rwkv/io/fingerprint.hpp"
#include "rwkv/io/pth_archive.hpp"
#include "rwkv/io/pth_tensor.hpp"
#include "rwkv/runtime/rwkv7_fast_v4_common.hpp"
#include "rwkv/runtime/rwkv_server_backend.hpp"
#include "rwkv7_fast_v4_kernels.cuh"
#include "rwkv_quantized.hpp"
#include "rwkv_asym_a16.cuh"

namespace {

using namespace rwkv7_fast_v4;

constexpr std::size_t kWeightLoadChunkBytes = 32u << 20;
constexpr int kChunkLoadLayerBatch = 4;
constexpr int kDefaultQuantizedCmixSparseMaxRows = 32;

struct TensorStorageSource {
  const llm_infer::PthEntry* entry = nullptr;
  std::uint64_t byte_offset = 0;
  std::uint64_t elems = 0;
};

TensorStorageSource tensor_storage_source(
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

RawBf16TensorView raw_bf16_tensor_view(const llm_infer::PthArchive& archive, const llm_infer::TensorRecord& rec) {
  const TensorStorageSource source = tensor_storage_source(archive, rec);
  auto view = archive.stored_entry_view(*source.entry);
  require_result(view.ok(), view.status().message());
  return {
      reinterpret_cast<const std::uint16_t*>(view.value().data + source.byte_offset),
      source.elems};
}

struct PinnedHostBuffer {
  std::uint8_t* p = nullptr;
  std::size_t n = 0;

  PinnedHostBuffer() = default;
  PinnedHostBuffer(const PinnedHostBuffer&) = delete;
  PinnedHostBuffer& operator=(const PinnedHostBuffer&) = delete;
  ~PinnedHostBuffer() {
    release();
  }

  void release() {
    if (p) cudaFreeHost(p);
    p = nullptr;
    n = 0;
  }

  void resize(std::size_t bytes) {
    if (bytes <= n) return;
    if (p) check_cuda(cudaFreeHost(p), "free chunk-load host buffer");
    check_cuda(cudaHostAlloc(reinterpret_cast<void**>(&p), bytes, cudaHostAllocPortable),
               "alloc chunk-load host buffer");
    n = bytes;
  }
};

struct WeightLoadPipeline {
  struct Slot {
    DeviceBuffer<std::uint16_t> staging;
    cudaStream_t copy = nullptr;
    cudaStream_t compute = nullptr;
    cudaEvent_t copied = nullptr;
    cudaEvent_t done = nullptr;
    bool in_flight = false;
    PinnedHostBuffer host;
  };

  Slot slots[2];
  int next = 0;

  explicit WeightLoadPipeline(bool chunk_load) {
    for (auto& s : slots) {
      check_cuda(cudaStreamCreateWithFlags(&s.copy, cudaStreamNonBlocking), "create weight copy stream");
      check_cuda(cudaStreamCreateWithFlags(&s.compute, cudaStreamNonBlocking), "create weight compute stream");
      check_cuda(cudaEventCreateWithFlags(&s.copied, cudaEventDisableTiming), "create weight copied event");
      check_cuda(cudaEventCreateWithFlags(&s.done, cudaEventDisableTiming), "create weight done event");
      if (chunk_load) {
        s.host.resize(kWeightLoadChunkBytes);
        s.staging.resize(
            kWeightLoadChunkBytes / sizeof(std::uint16_t),
            "alloc chunk-load device staging");
      }
    }
  }

  ~WeightLoadPipeline() {
    sync();
    for (auto& s : slots) {
      cudaEventDestroy(s.copied);
      cudaEventDestroy(s.done);
      cudaStreamDestroy(s.copy);
      cudaStreamDestroy(s.compute);
    }
  }

  Slot& acquire(std::size_t elems) {
    Slot& s = slots[next++ & 1];
    if (s.in_flight) {
      check_cuda(cudaEventSynchronize(s.done), "wait weight slot");
      s.in_flight = false;
    }
    s.staging.resize(elems, "alloc bf16 staging");
    return s;
  }

  Slot& acquire_chunk(std::size_t bytes) {
    Slot& s = acquire((bytes + sizeof(std::uint16_t) - 1) / sizeof(std::uint16_t));
    s.host.resize(bytes);
    return s;
  }

  void sync() {
    for (auto& s : slots) {
      if (s.in_flight) {
        check_cuda(cudaEventSynchronize(s.done), "sync weight load");
        s.in_flight = false;
      }
    }
  }

  void release_buffers() {
    sync();
    for (auto& s : slots) {
      s.host.release();
      s.staging = DeviceBuffer<std::uint16_t>{};
    }
  }
};

std::unique_ptr<GpuTensor> allocate_tensor_f16_like_v3a(
    const std::unordered_map<std::string, const llm_infer::TensorRecord*>& by_name,
    const std::string& key,
    bool required) {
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
  const bool transpose = should_transpose_like_v3a(rec.name);
  if (transpose) {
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
        auto& slot = pipeline.acquire_chunk(chunk_bytes);
        const auto status = archive.read_stored_entry_range(
            *source.entry,
            source.byte_offset + static_cast<std::uint64_t>(row_offset) * row_bytes,
            slot.host.p,
            chunk_bytes);
        require_result(status.ok_status(), status.message());
        check_cuda(cudaMemcpyAsync(slot.staging.p, slot.host.p, chunk_bytes,
                                   cudaMemcpyHostToDevice, slot.copy), "copy bf16 weight chunk");
        check_cuda(cudaEventRecord(slot.copied, slot.copy), "record bf16 chunk copied");
        check_cuda(cudaStreamWaitEvent(slot.compute, slot.copied, 0), "wait bf16 chunk copied");
        rwkv7_v4_bf16_to_f16_transpose_rows_launch(
            slot.compute, slot.staging.p, tensor.f16.p,
            chunk_rows, cols, rows, row_offset);
        check_cuda(cudaGetLastError(), "launch chunked bf16 transpose");
        check_cuda(cudaEventRecord(slot.done, slot.compute), "record chunk preprocess done");
        slot.in_flight = true;
      }
    } else {
      const std::size_t max_chunk_elems = kWeightLoadChunkBytes / sizeof(std::uint16_t);
      for (std::uint64_t elem_offset = 0; elem_offset < source.elems;) {
        const std::size_t chunk_elems = static_cast<std::size_t>(
            std::min<std::uint64_t>(max_chunk_elems, source.elems - elem_offset));
        const std::size_t chunk_bytes = chunk_elems * sizeof(std::uint16_t);
        auto& slot = pipeline.acquire_chunk(chunk_bytes);
        const auto status = archive.read_stored_entry_range(
            *source.entry,
            source.byte_offset + elem_offset * sizeof(std::uint16_t),
            slot.host.p,
            chunk_bytes);
        require_result(status.ok_status(), status.message());
        check_cuda(cudaMemcpyAsync(slot.staging.p, slot.host.p, chunk_bytes,
                                   cudaMemcpyHostToDevice, slot.copy), "copy bf16 weight chunk");
        check_cuda(cudaEventRecord(slot.copied, slot.copy), "record bf16 chunk copied");
        check_cuda(cudaStreamWaitEvent(slot.compute, slot.copied, 0), "wait bf16 chunk copied");
        rwkv7_v4_bf16_to_f16_launch(
            slot.compute, slot.staging.p, tensor.f16.p + elem_offset, chunk_elems);
        check_cuda(cudaGetLastError(), "launch chunked bf16 preprocess");
        check_cuda(cudaEventRecord(slot.done, slot.compute), "record chunk preprocess done");
        slot.in_flight = true;
        elem_offset += chunk_elems;
      }
    }
  } else {
    const RawBf16TensorView raw = raw_bf16_tensor_view(archive, rec);
    auto& slot = pipeline.acquire(static_cast<std::size_t>(raw.elems));
    check_cuda(cudaMemcpyAsync(slot.staging.p, raw.data, raw.elems * sizeof(std::uint16_t),
                               cudaMemcpyHostToDevice, slot.copy), "copy raw bf16 weight");
    check_cuda(cudaEventRecord(slot.copied, slot.copy), "record raw bf16 copied");
    check_cuda(cudaStreamWaitEvent(slot.compute, slot.copied, 0), "wait raw bf16 copied");
    if (transpose) {
      rwkv7_v4_bf16_to_f16_transpose_launch(
          slot.compute, slot.staging.p, tensor.f16.p,
          static_cast<int>(rec.shape[0]), static_cast<int>(rec.shape[1]));
    } else {
      rwkv7_v4_bf16_to_f16_launch(slot.compute, slot.staging.p, tensor.f16.p, raw.elems);
    }
    check_cuda(cudaGetLastError(), "launch bf16 weight preprocess");
    check_cuda(cudaEventRecord(slot.done, slot.compute), "record weight preprocess done");
    slot.in_flight = true;
  }
}

std::string block_key(int layer, const char* suffix) {
  return "blocks." + std::to_string(layer) + "." + suffix;
}

struct CudaWeights {
  struct CmixStatsBuffers {
    bool enabled = false;
    DeviceBuffer<unsigned long long> nonzero;
    DeviceBuffer<unsigned long long> total;
    DeviceBuffer<unsigned int> max_bits;

    void initialize(int layers) {
      enabled = true;
      nonzero.resize(static_cast<std::size_t>(layers), "alloc cmix stats nonzero");
      total.resize(static_cast<std::size_t>(layers), "alloc cmix stats total");
      max_bits.resize(static_cast<std::size_t>(layers), "alloc cmix stats max");
      nonzero.zero("zero cmix stats nonzero");
      total.zero("zero cmix stats total");
      max_bits.zero("zero cmix stats max");
      check_cuda(cudaDeviceSynchronize(), "sync cmix stats init");
    }
  };

  ModelDims dims;
  std::unordered_map<std::string, std::unique_ptr<GpuTensor>> tensors;
  std::vector<LayerWeights> layers;
  const GpuTensor* ln_out_w = nullptr;
  const GpuTensor* ln_out_b = nullptr;
  const GpuTensor* head_w = nullptr;
  int optional_loaded = 0;
  int t_copy_count = 0;
  std::size_t cpu_emb_bytes = 0;
  std::vector<std::uint16_t> cpu_emb_ln0_f16;
  CmixStatsBuffers cmix_stats;
  int cmix_sparse_max_rows = kDefaultQuantizedCmixSparseMaxRows;
  std::vector<int> cmix_sparse_max_rows_by_layer;

  const GpuTensor* optional(const std::string& key) const {
    auto it = tensors.find(key);
    return it == tensors.end() ? nullptr : it->second.get();
  }

  const GpuTensor* require(const std::string& key) const {
    const GpuTensor* t = optional(key);
    if (!t) {
      std::cerr << "error: tensor view missing: " << key << std::endl;
      std::exit(1);
    }
    return t;
  }

  GpuTensor* require_mutable(const std::string& key) {
    auto it = tensors.find(key);
    if (it == tensors.end()) {
      std::cerr << "error: mutable tensor view missing: " << key << std::endl;
      std::exit(1);
    }
    return it->second.get();
  }

  bool allocate(
      const std::unordered_map<std::string, const llm_infer::TensorRecord*>& by_name,
      const std::string& key,
      bool required) {
    auto tensor = allocate_tensor_f16_like_v3a(by_name, key, required);
    if (!tensor) return false;
    tensors.emplace(key, std::move(tensor));
    if (!required) ++optional_loaded;
    return true;
  }

  void upload(
      const llm_infer::PthArchive& archive,
      const std::unordered_map<std::string, const llm_infer::TensorRecord*>& by_name,
      const std::string& key,
      WeightLoadPipeline& pipeline) {
    auto it = by_name.find(key);
    if (it == by_name.end()) {
      std::cerr << "error: tensor record missing during upload: " << key << std::endl;
      std::exit(1);
    }
    upload_tensor_f16_like_v3a(archive, *it->second, *require_mutable(key), pipeline);
  }

  void load(
      const llm_infer::PthArchive& archive,
      const std::unordered_map<std::string, const llm_infer::TensorRecord*>& by_name,
      const std::string& key,
      bool required,
      WeightLoadPipeline& pipeline) {
    if (!allocate(by_name, key, required)) return;
    upload(archive, by_name, key, pipeline);
  }

  void allocate_t_copy(const std::string& key) {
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

  void launch_t_copy(const std::string& key) {
    const GpuTensor* src = require(key);
    const GpuTensor* dst = require(key + ".t");
    const int rows = static_cast<int>(src->shape[0]);
    const int cols = static_cast<int>(src->shape[1]);
    rwkv7_v4_f16_transpose_launch(nullptr, src->f16.p, dst->f16.p, rows, cols);
    check_cuda(cudaGetLastError(), "launch .t transpose");
  }

  std::size_t bytes() const {
    std::size_t total = 0;
    for (const auto& kv : tensors) {
      total += kv.second->bytes();
    }
    return total;
  }

  LayerWeights layer_view(int layer) const {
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

  void build_global_view() {
    ln_out_w = require("ln_out.weight");
    ln_out_b = require("ln_out.bias");
    head_w = require("head.weight");
    if (head_w->shape.size() != 2 ||
        static_cast<int>(head_w->shape[0]) != dims.vocab ||
        static_cast<int>(head_w->shape[1]) != dims.channels) {
      std::cerr << "error: head.weight shape mismatch"
                << " expected=[" << dims.vocab << "," << dims.channels << "]"
                << " actual=[";
      if (!head_w->shape.empty()) {
        std::cerr << head_w->shape[0];
        if (head_w->shape.size() > 1) {
          std::cerr << "," << head_w->shape[1];
        }
      }
      std::cerr << "]\n";
      std::exit(1);
    }
  }
};

struct BackendProfile {
  struct Event {
    std::string name;
    cudaEvent_t start = nullptr;
    cudaEvent_t stop = nullptr;
  };

  explicit BackendProfile(bool enabled_) : enabled(enabled_) {}

  int begin(cudaStream_t stream, const char* name) {
    if (!enabled) return -1;
    Event event;
    event.name = name;
    check_cuda(cudaEventCreate(&event.start), "create profile start event");
    check_cuda(cudaEventCreate(&event.stop), "create profile stop event");
    check_cuda(cudaEventRecord(event.start, stream), "record profile start event");
    events.push_back(std::move(event));
    return static_cast<int>(events.size() - 1);
  }

  void end(cudaStream_t stream, int index) {
    if (index < 0) return;
    check_cuda(cudaEventRecord(events[static_cast<std::size_t>(index)].stop, stream), "record profile stop event");
  }

  void report() {
    if (!enabled) return;
    std::unordered_map<std::string, double> totals;
    for (auto& event : events) {
      float elapsed = 0.0f;
      check_cuda(cudaEventElapsedTime(&elapsed, event.start, event.stop), "profile event elapsed");
      totals[event.name] += elapsed;
      cudaEventDestroy(event.start);
      cudaEventDestroy(event.stop);
    }
    for (const auto& item : totals) {
      std::cout << "profile kernel=" << item.first << " ms=" << item.second << "\n";
    }
    events.clear();
  }

  bool enabled = false;
  std::vector<Event> events;
};

struct ForwardResources {
  HalfArena arena;
  PinnedHostBuffer host_x;
  DeviceBuffer<float> adapter_latent;
  DeviceBuffer<rwkv7_miss::Linear> uniform_table;
  std::vector<std::uint8_t> uniform_present;
  int uniform_max_rank = 0;
  const rwkv7_miss::GpuLease* uniform_lease = nullptr;
  const half* uniform_data = nullptr;
  float uniform_scale = 0.0f;
  std::string uniform_version;
  DeviceBuffer<unsigned char> lt_workspace;
  cudaStream_t stream = nullptr;

  ~ForwardResources() {
    if (stream != nullptr) {
      cudaStreamDestroy(stream);
    }
  }

  void ensure_stream() {
    if (stream == nullptr) {
      check_cuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "create backend stream");
    }
  }
};

void build_cpu_emb_ln0_f16(
    CudaWeights& weights,
    const ModelDims& dims,
    const llm_infer::PthArchive& archive,
    const std::unordered_map<std::string, const llm_infer::TensorRecord*>& by_name) {
  if (weights.layers.empty() || !weights.layers[0].ln0_w || !weights.layers[0].ln0_b) {
    std::cerr << "error: layer0 ln0 weights are required before emb+ln0 preprocessing\n";
    std::exit(1);
  }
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
    if (emb.elems != elems || ln0_w.elems != static_cast<std::size_t>(dims.channels) ||
        ln0_b.elems != static_cast<std::size_t>(dims.channels)) {
      std::cerr << "error: emb/ln0 shape mismatch for chunked emb+ln0 preprocessing\n";
      std::exit(1);
    }

    PinnedHostBuffer host;
    host.resize(kWeightLoadChunkBytes);
    DeviceBuffer<std::uint16_t> gpu_emb;
    DeviceBuffer<std::uint16_t> gpu_ln0_w;
    DeviceBuffer<std::uint16_t> gpu_ln0_b;
    DeviceBuffer<std::uint16_t> gpu_out;
    gpu_ln0_w.resize(ln0_w.elems, "alloc raw bf16 ln0 weight");
    gpu_ln0_b.resize(ln0_b.elems, "alloc raw bf16 ln0 bias");

    auto load_small = [&](const TensorStorageSource& source, std::uint16_t* destination,
                          const char* copy_label) {
      const std::size_t bytes = static_cast<std::size_t>(source.elems) * sizeof(std::uint16_t);
      host.resize(bytes);
      const auto status = archive.read_stored_entry_range(
          *source.entry, source.byte_offset, host.p, bytes);
      require_result(status.ok_status(), status.message());
      check_cuda(cudaMemcpy(destination, host.p, bytes, cudaMemcpyHostToDevice), copy_label);
    };
    load_small(ln0_w, gpu_ln0_w.p, "copy raw bf16 ln0 weight");
    load_small(ln0_b, gpu_ln0_b.p, "copy raw bf16 ln0 bias");

    const std::size_t row_bytes = static_cast<std::size_t>(dims.channels) * sizeof(std::uint16_t);
    const int rows_per_chunk = static_cast<int>(
        std::max<std::size_t>(1, kWeightLoadChunkBytes / row_bytes));
    const std::size_t max_chunk_elems =
        static_cast<std::size_t>(std::min(rows_per_chunk, dims.vocab)) * dims.channels;
    gpu_emb.resize(max_chunk_elems, "alloc chunked raw bf16 emb");
    gpu_out.resize(max_chunk_elems, "alloc chunked emb+ln0 output");
    weights.cpu_emb_ln0_f16.resize(elems);
    for (int row_offset = 0; row_offset < dims.vocab; row_offset += rows_per_chunk) {
      const int chunk_rows = std::min(rows_per_chunk, dims.vocab - row_offset);
      const std::size_t chunk_elems = static_cast<std::size_t>(chunk_rows) * dims.channels;
      const std::size_t chunk_bytes = chunk_elems * sizeof(std::uint16_t);
      host.resize(chunk_bytes);
      const auto status = archive.read_stored_entry_range(
          *emb.entry,
          emb.byte_offset + static_cast<std::uint64_t>(row_offset) * row_bytes,
          host.p,
          chunk_bytes);
      require_result(status.ok_status(), status.message());
      check_cuda(cudaMemcpy(gpu_emb.p, host.p, chunk_bytes, cudaMemcpyHostToDevice),
                 "copy chunked raw bf16 emb");
      rwkv7_v4_emb_ln0_bf16_to_f16_launch(
          nullptr, chunk_rows, dims.channels,
          gpu_emb.p, gpu_ln0_w.p, gpu_ln0_b.p, gpu_out.p, kLnEps);
      check_cuda(cudaGetLastError(), "launch chunked emb+ln0 preprocess");
      check_cuda(cudaMemcpy(
          weights.cpu_emb_ln0_f16.data() + static_cast<std::size_t>(row_offset) * dims.channels,
          gpu_out.p,
          chunk_bytes,
          cudaMemcpyDeviceToHost),
          "copy chunked emb+ln0 to CPU");
    }
    weights.cpu_emb_bytes = weights.cpu_emb_ln0_f16.size() * sizeof(std::uint16_t);
    return;
  }

  auto raw = [&](const std::string& key) -> RawBf16TensorView {
    return raw_bf16_tensor_view(archive, record(key));
  };
  RawBf16TensorView emb = raw("emb.weight");
  RawBf16TensorView ln0_w = raw("blocks.0.ln0.weight");
  RawBf16TensorView ln0_b = raw("blocks.0.ln0.bias");
  if (emb.elems != elems || ln0_w.elems != static_cast<std::size_t>(dims.channels) ||
      ln0_b.elems != static_cast<std::size_t>(dims.channels)) {
    std::cerr << "error: emb/ln0 shape mismatch for emb+ln0 preprocessing\n";
    std::exit(1);
  }
  DeviceBuffer<std::uint16_t> gpu_emb;
  DeviceBuffer<std::uint16_t> gpu_ln0_w;
  DeviceBuffer<std::uint16_t> gpu_ln0_b;
  DeviceBuffer<std::uint16_t> gpu_out;
  gpu_emb.resize(emb.elems, "alloc raw bf16 emb");
  gpu_ln0_w.resize(ln0_w.elems, "alloc raw bf16 ln0 weight");
  gpu_ln0_b.resize(ln0_b.elems, "alloc raw bf16 ln0 bias");
  gpu_out.resize(elems, "alloc emb+ln0 gpu output");
  check_cuda(cudaMemcpy(gpu_emb.p, emb.data, emb.elems * sizeof(std::uint16_t), cudaMemcpyHostToDevice),
             "copy raw bf16 emb");
  check_cuda(cudaMemcpy(gpu_ln0_w.p, ln0_w.data, ln0_w.elems * sizeof(std::uint16_t), cudaMemcpyHostToDevice),
             "copy raw bf16 ln0 weight");
  check_cuda(cudaMemcpy(gpu_ln0_b.p, ln0_b.data, ln0_b.elems * sizeof(std::uint16_t), cudaMemcpyHostToDevice),
             "copy raw bf16 ln0 bias");
  rwkv7_v4_emb_ln0_bf16_to_f16_launch(
      nullptr, dims.vocab, dims.channels, gpu_emb.p, gpu_ln0_w.p, gpu_ln0_b.p, gpu_out.p, kLnEps);
  check_cuda(cudaGetLastError(), "launch emb+ln0 preprocess");
  weights.cpu_emb_ln0_f16.resize(elems);
  check_cuda(cudaMemcpy(weights.cpu_emb_ln0_f16.data(), gpu_out.p, elems * sizeof(std::uint16_t),
                        cudaMemcpyDeviceToHost), "copy emb+ln0 to CPU");
  check_cuda(cudaDeviceSynchronize(), "sync emb+ln0 preprocess");
  weights.cpu_emb_bytes = weights.cpu_emb_ln0_f16.size() * sizeof(std::uint16_t);
}

void build_cpu_emb_ln0_f16_quantized(
    CudaWeights& weights,
    const ModelDims& dims,
    const llm_infer::QuantizedArchive& archive) {
  const auto* emb = archive.find("emb.weight");
  const auto* ln0_w = archive.find("blocks.0.ln0.weight");
  const auto* ln0_b = archive.find("blocks.0.ln0.bias");
  if (!emb || !ln0_w || !ln0_b) {
    std::cerr << "error: quantized model is missing emb/ln0 tensors\n";
    std::exit(1);
  }
  if (static_cast<int>(emb->dtype) >= 2 ||
      static_cast<int>(ln0_w->dtype) >= 2 ||
      static_cast<int>(ln0_b->dtype) >= 2) {
    std::cerr << "error: emb/ln0 tensors must remain floating point in quantized model\n";
    std::exit(1);
  }
  const std::size_t elems = static_cast<std::size_t>(dims.vocab) * dims.channels;
  std::vector<std::uint8_t> emb_data, w_data, b_data;
  require_result(archive.read_data(*emb, &emb_data).ok_status(), "read quantized emb");
  require_result(archive.read_data(*ln0_w, &w_data).ok_status(), "read quantized ln0 weight");
  require_result(archive.read_data(*ln0_b, &b_data).ok_status(), "read quantized ln0 bias");
  if (emb_data.size() != elems * 2 || w_data.size() != static_cast<std::size_t>(dims.channels) * 2 ||
      b_data.size() != static_cast<std::size_t>(dims.channels) * 2) {
    std::cerr << "error: quantized emb/ln0 shape mismatch\n";
    std::exit(1);
  }
  if (emb->dtype != llm_infer::QuantizedDType::kBFloat16) {
    std::cerr << "error: float16 emb preprocessing is not supported\n";
    std::exit(1);
  }
  // Preprocess the embedding table in row chunks so the peak device footprint is
  // two chunk buffers instead of two full vocab x channels tables. The quantized
  // weights are already resident at this point, so allocating both full-size
  // tables at once can exhaust VRAM on large models.
  const std::size_t row_bytes = static_cast<std::size_t>(dims.channels) * sizeof(std::uint16_t);
  const int rows_per_chunk = static_cast<int>(
      std::max<std::size_t>(1, kWeightLoadChunkBytes / row_bytes));
  const int chunk_rows = std::min(rows_per_chunk, dims.vocab);
  const std::size_t chunk_elems = static_cast<std::size_t>(chunk_rows) * dims.channels;
  DeviceBuffer<std::uint16_t> gpu_emb, gpu_w, gpu_b, gpu_out;
  gpu_emb.resize(chunk_elems, "alloc quantized emb chunk");
  gpu_w.resize(dims.channels, "alloc quantized ln0 weight");
  gpu_b.resize(dims.channels, "alloc quantized ln0 bias");
  gpu_out.resize(chunk_elems, "alloc quantized emb output chunk");
  check_cuda(cudaMemcpy(gpu_w.p, w_data.data(), w_data.size(), cudaMemcpyHostToDevice), "copy quantized ln0 weight");
  check_cuda(cudaMemcpy(gpu_b.p, b_data.data(), b_data.size(), cudaMemcpyHostToDevice), "copy quantized ln0 bias");
  weights.cpu_emb_ln0_f16.resize(elems);
  for (int row_offset = 0; row_offset < dims.vocab; row_offset += rows_per_chunk) {
    const int rows_this_chunk = std::min(rows_per_chunk, dims.vocab - row_offset);
    const std::size_t bytes_this_chunk = static_cast<std::size_t>(rows_this_chunk) * row_bytes;
    check_cuda(cudaMemcpy(gpu_emb.p, emb_data.data() + static_cast<std::size_t>(row_offset) * row_bytes,
                          bytes_this_chunk, cudaMemcpyHostToDevice), "copy quantized emb chunk");
    rwkv7_v4_emb_ln0_bf16_to_f16_launch(nullptr, rows_this_chunk, dims.channels,
                                         gpu_emb.p, gpu_w.p, gpu_b.p, gpu_out.p, kLnEps);
    check_cuda(cudaGetLastError(), "launch quantized emb+ln0 preprocess");
    check_cuda(cudaMemcpy(weights.cpu_emb_ln0_f16.data() + static_cast<std::size_t>(row_offset) * dims.channels,
                          gpu_out.p, bytes_this_chunk, cudaMemcpyDeviceToHost),
               "copy quantized emb+ln0 chunk");
  }
  check_cuda(cudaDeviceSynchronize(), "sync quantized emb+ln0 preprocess");
  weights.cpu_emb_bytes = weights.cpu_emb_ln0_f16.size() * sizeof(std::uint16_t);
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
  for (const char* suffix : required) {
    fn(block_key(layer, suffix));
  }
  if (layer > 0) {
    fn(block_key(layer, "att.v0"));
    fn(block_key(layer, "att.v1"));
    fn(block_key(layer, "att.v2"));
  }
}

void allocate_layer_tensors(
    CudaWeights& weights,
    const std::unordered_map<std::string, const llm_infer::TensorRecord*>& by_name,
    int layer) {
  for_each_layer_source_tensor(layer, [&](const std::string& key) {
    weights.allocate(by_name, key, true);
  });
}

void upload_layer_tensors(
    CudaWeights& weights,
    const llm_infer::PthArchive& archive,
    const std::unordered_map<std::string, const llm_infer::TensorRecord*>& by_name,
    int layer,
    WeightLoadPipeline& pipeline) {
  for_each_layer_source_tensor(layer, [&](const std::string& key) {
    weights.upload(archive, by_name, key, pipeline);
  });
}

template <typename Fn>
void for_each_layer_t_copy(int layer, Fn&& fn) {
  const char* lowrank_t[] = {"att.w1", "att.w2", "att.a1", "att.a2", "att.g1", "att.g2"};
  for (const char* suffix : lowrank_t) {
    fn(block_key(layer, suffix));
  }
  if (layer > 0) {
    fn(block_key(layer, "att.v1"));
    fn(block_key(layer, "att.v2"));
  }
}

CudaWeights load_model_weights(
    const ModelDims& dims,
    const llm_infer::PthArchive& archive,
    const std::unordered_map<std::string, const llm_infer::TensorRecord*>& by_name) {
  CudaWeights weights;
  weights.dims = dims;
  weights.layers.reserve(static_cast<std::size_t>(dims.layers));
  auto emb = by_name.find("emb.weight");
  if (emb != by_name.end()) {
    weights.cpu_emb_bytes = numel(emb->second->shape) * sizeof(std::uint16_t);
  }
  WeightLoadPipeline pipeline(archive.chunk_load());
  auto load_globals = [&]() {
    const char* globals[] = {"ln_out.weight", "ln_out.bias", "head.weight"};
    if (archive.chunk_load()) {
      for (const char* key : globals) weights.allocate(by_name, key, true);
      for (const char* key : globals) weights.upload(archive, by_name, key, pipeline);
    } else {
      for (const char* key : globals) weights.load(archive, by_name, key, true, pipeline);
    }
    std::cout << "load_model global done gpu_mib=" << mib(weights.bytes())
              << " cpu_emb_mib=" << mib(weights.cpu_emb_bytes) << std::endl;
  };
  if (!archive.chunk_load()) {
    load_globals();
  }
  const int layers_per_batch = archive.chunk_load() ? kChunkLoadLayerBatch : 1;
  for (int first_layer = 0; first_layer < dims.layers; first_layer += layers_per_batch) {
    const int last_layer = std::min(first_layer + layers_per_batch, dims.layers);
    for (int layer = first_layer; layer < last_layer; ++layer) {
      allocate_layer_tensors(weights, by_name, layer);
    }
    for (int layer = first_layer; layer < last_layer; ++layer) {
      upload_layer_tensors(weights, archive, by_name, layer, pipeline);
    }

    // All source weights for this batch must be resident before allocating and
    // launching the derived transpose copies. Allocate every destination first
    // so cudaMalloc cannot serialize the transpose kernels one by one.
    pipeline.sync();
    for (int layer = first_layer; layer < last_layer; ++layer) {
      for_each_layer_t_copy(layer, [&](const std::string& key) {
        weights.allocate_t_copy(key);
      });
    }
    for (int layer = first_layer; layer < last_layer; ++layer) {
      for_each_layer_t_copy(layer, [&](const std::string& key) {
        weights.launch_t_copy(key);
      });
    }
    check_cuda(cudaDeviceSynchronize(), "sync layer load batch");
    for (int layer = first_layer; layer < last_layer; ++layer) {
      weights.layers.push_back(weights.layer_view(layer));
    }
    std::cout << "load_model layer_batch=" << first_layer << "-" << (last_layer - 1)
              << " done layers=" << weights.layers.size()
              << " tensors=" << weights.tensors.size()
              << " t_copies=" << weights.t_copy_count
              << " gpu_mib=" << mib(weights.bytes()) << std::endl;
  }
  if (archive.chunk_load()) {
    load_globals();
  }
  pipeline.sync();
  pipeline.release_buffers();
  check_cuda(cudaDeviceSynchronize(), "sync model weight load");
  weights.build_global_view();
  build_cpu_emb_ln0_f16(weights, dims, archive, by_name);
  std::cout << "load_model emb+ln0 done cpu_emb_mib=" << mib(weights.cpu_emb_bytes)
            << " entries=" << weights.cpu_emb_ln0_f16.size() << std::endl;
  if (std::getenv("RWKV_CMIX_STATS") != nullptr) weights.cmix_stats.initialize(dims.layers);
  return weights;
}

ModelDims infer_quantized_model_dims(const llm_infer::QuantizedArchive& archive) {
  ModelDims dimensions;
  for (const auto& rec : archive.records()) {
    if (rec.name == "emb.weight" && rec.shape.size() == 2) {
      dimensions.vocab = static_cast<int>(rec.shape[0]);
      dimensions.channels = static_cast<int>(rec.shape[1]);
    } else if (rec.name == "blocks.0.att.r_k" && rec.shape.size() == 2) {
      dimensions.heads = static_cast<int>(rec.shape[0]);
      dimensions.head_size = static_cast<int>(rec.shape[1]);
    } else if (rec.name == "blocks.0.ffn.key.weight" && rec.shape.size() == 2) {
      dimensions.ffn = static_cast<int>(rec.shape[0]);
    }
    if (rec.name.rfind("blocks.", 0) == 0) {
      const char* begin = rec.name.c_str() + 7;
      char* end = nullptr;
      const long layer = std::strtol(begin, &end, 10);
      if (end && *end == '.' && layer >= 0) {
        dimensions.layers = std::max(dimensions.layers, static_cast<int>(layer) + 1);
      }
    }
  }
  require_result(dimensions.layers > 0 && dimensions.channels > 0 && dimensions.heads > 0 &&
                     dimensions.head_size > 0 && dimensions.vocab > 0 && dimensions.ffn > 0,
                 "could not infer model dimensions from quantized model");
  require_result(dimensions.channels == dimensions.heads * dimensions.head_size, "C must equal H*N");
  require_result(dimensions.head_size == 64, "current kernels require head size 64");
  return dimensions;
}

void load_quantized_tensor(
    const llm_infer::QuantizedArchive& archive,
    const llm_infer::QuantizedTensorRecord& rec,
    GpuTensor* tensor) {
  std::vector<std::uint8_t> data;
  require_result(archive.read_data(rec, &data).ok_status(), "read quantized tensor " + rec.name);
  if (llm_infer::asym_bits(rec.dtype)) {
#ifdef RWKV_USE_HIP
    throw std::runtime_error("SB6 archives currently require the CUDA backend");
#else
    tensor->dtype = GpuTensor::DType::Asym;
    tensor->quant_bits = llm_infer::asym_bits(rec.dtype);
    tensor->quant_group_size = 32;
    std::vector<std::uint16_t> metadata;
    require_result(archive.read_scales(rec, &metadata).ok_status(), "read SB6 metadata");
    auto expanded = llm_infer::expand_asym_metadata(rec, metadata);
    require_result(expanded.ok(), "invalid SB6 metadata for " + rec.name);
    tensor->planes.resize(data.size(), "alloc SB6 bit planes");
    tensor->scale.resize(expanded.value().size(), "alloc SB6 half2 parameters");
    check_cuda(cudaMemcpy(tensor->planes.p, data.data(), data.size(), cudaMemcpyHostToDevice), "copy SB6 planes");
    check_cuda(cudaMemcpy(tensor->scale.p, expanded.value().data(), expanded.value().size()*2, cudaMemcpyHostToDevice), "copy SB6 parameters");
    return;
#endif
  }

  if (rec.dtype == llm_infer::QuantizedDType::kInt8) {
    tensor->dtype = GpuTensor::DType::I8;
    tensor->i8.resize(static_cast<std::size_t>(rec.numel), "alloc int8 weight");
    tensor->scale.resize(static_cast<std::size_t>(rec.scale_count), "alloc int8 scales");
    std::vector<std::uint16_t> scales;
    require_result(archive.read_scales(rec, &scales).ok_status(), "read quantized scales");
    const bool transpose = should_transpose_like_v3a(rec.name);
    if (transpose) {
      DeviceBuffer<std::int8_t> staging;
      staging.resize(static_cast<std::size_t>(rec.numel), "alloc quantized int8 staging");
      check_cuda(cudaMemcpy(staging.p, data.data(), data.size(), cudaMemcpyHostToDevice), "copy int8 weight staging");
      rwkv7_v4_i8_transpose_launch(nullptr, staging.p, tensor->i8.p,
                                    static_cast<int>(rec.shape[0]), static_cast<int>(rec.shape[1]));
      check_cuda(cudaGetLastError(), "launch quantized int8 transpose");
      check_cuda(cudaDeviceSynchronize(), "sync quantized int8 transpose");
      tensor->i8_transposed = true;
    } else {
      DeviceBuffer<std::int8_t> staging;
      staging.resize(static_cast<std::size_t>(rec.numel), "alloc quantized int8 staging");
      check_cuda(cudaMemcpy(staging.p, data.data(), data.size(), cudaMemcpyHostToDevice), "copy int8 weight staging");
      require_result(rec.shape.size() == 2, "packed int8 weight must be rank-2: " + rec.name);
      const int compute_major = rwkv7_w8a16_device_info().compute_major;
      if (compute_major >= 8) {
        rwkv7_v4_i8_pack_launch(nullptr, staging.p, tensor->i8.p,
                                static_cast<int>(rec.shape[0]), static_cast<int>(rec.shape[1]));
        check_cuda(cudaGetLastError(), "launch quantized int8 pack");
        check_cuda(cudaDeviceSynchronize(), "sync quantized int8 pack");
        tensor->i8_packed = true;
      } else {
        check_cuda(cudaMemcpy(tensor->i8.p, staging.p, data.size(), cudaMemcpyDeviceToDevice),
                   "copy raw int8 weight");
      }
    }
    check_cuda(cudaMemcpy(tensor->scale.p, scales.data(), scales.size() * sizeof(std::uint16_t), cudaMemcpyHostToDevice),
               "copy int8 scales");
    return;
  }
  tensor->dtype = GpuTensor::DType::F16;
  tensor->f16.resize(static_cast<std::size_t>(rec.numel), "alloc floating weight");
  DeviceBuffer<std::uint16_t> staging;
  staging.resize(static_cast<std::size_t>(rec.numel), "alloc quantized staging");
  check_cuda(cudaMemcpy(staging.p, data.data(), data.size(), cudaMemcpyHostToDevice), "copy floating weight");
  const bool transpose = should_transpose_like_v3a(rec.name);
  if (rec.dtype == llm_infer::QuantizedDType::kFloat16 && transpose) {
    rwkv7_v4_f16_transpose_launch(nullptr, staging.p, tensor->f16.p,
                                   static_cast<int>(rec.shape[0]), static_cast<int>(rec.shape[1]));
  } else if (rec.dtype == llm_infer::QuantizedDType::kFloat16) {
    check_cuda(cudaMemcpy(tensor->f16.p, staging.p, data.size(), cudaMemcpyDeviceToDevice),
               "copy quantized f16 weight");
  } else if (transpose) {
    rwkv7_v4_bf16_to_f16_transpose_launch(nullptr, staging.p, tensor->f16.p,
                                           static_cast<int>(rec.shape[0]), static_cast<int>(rec.shape[1]));
  } else {
    rwkv7_v4_bf16_to_f16_launch(nullptr, staging.p, tensor->f16.p, static_cast<long long>(rec.numel));
  }
  check_cuda(cudaGetLastError(), "preprocess quantized floating weight");
  check_cuda(cudaDeviceSynchronize(), "sync quantized floating weight");
}

CudaWeights load_quantized_model_weights(
    const ModelDims& dims,
    const llm_infer::QuantizedArchive& archive) {
  CudaWeights weights;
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
    auto tensor = std::make_unique<GpuTensor>();
    tensor->name = rec.name;
    tensor->shape = rec.shape;
    if (!llm_infer::asym_bits(rec.dtype) && should_transpose_like_v3a(rec.name)) {
      tensor->shape = {rec.shape[1], rec.shape[0]};
    }
    if (llm_infer::asym_bits(rec.dtype)) {
      tensor->dtype = GpuTensor::DType::Asym;
      tensor->quant_bits = llm_infer::asym_bits(rec.dtype);
      weights.tensors.emplace(key, std::move(tensor));
      return;
    }
    tensor->dtype = rec.dtype == llm_infer::QuantizedDType::kInt8
                        ? GpuTensor::DType::I8
                        : GpuTensor::DType::F16;
    if (tensor->is_int8()) {
      tensor->i8.resize(static_cast<std::size_t>(rec.numel), "alloc int8 tensor");
      tensor->scale.resize(static_cast<std::size_t>(rec.scale_count), "alloc int8 tensor scales");
    } else {
      tensor->f16.resize(static_cast<std::size_t>(rec.numel), "alloc quantized f16 tensor");
    }
    weights.tensors.emplace(key, std::move(tensor));
  };
  auto upload = [&](const std::string& key) {
    const auto it = by_name.find(key);
    if (it == by_name.end()) {
      std::cerr << "error: quantized model missing tensor during upload: " << key << "\n";
      std::exit(1);
    }
    load_quantized_tensor(archive, *it->second, weights.require_mutable(key));
  };
  for (const char* key : {"ln_out.weight", "ln_out.bias", "head.weight"}) allocate(key, true);
  for (const char* key : {"ln_out.weight", "ln_out.bias", "head.weight"}) upload(key);
  for (int layer = 0; layer < dims.layers; ++layer) {
    for_each_layer_source_tensor(layer, [&](const std::string& key) { allocate(key, true); });
    for_each_layer_source_tensor(layer, upload);
    for_each_layer_t_copy(layer, [&](const std::string& key) { weights.allocate_t_copy(key); });
    for_each_layer_t_copy(layer, [&](const std::string& key) { weights.launch_t_copy(key); });
    check_cuda(cudaDeviceSynchronize(), "sync quantized layer load");
    weights.layers.push_back(weights.layer_view(layer));
  }
  weights.build_global_view();
  build_cpu_emb_ln0_f16_quantized(weights, dims, archive);
  std::cout << "load_model quantized done tensors=" << weights.tensors.size()
            << " gpu_mib=" << mib(weights.bytes()) << " cpu_emb_mib=" << mib(weights.cpu_emb_bytes) << "\n";
  if (std::getenv("RWKV_CMIX_STATS") != nullptr) weights.cmix_stats.initialize(dims.layers);
  return weights;
}

enum class LinearGroup {
  AttC2C,
  FfnKey,
  Head,
};

void linear_orig_layout_launch(
    cudaStream_t stream,
    const PathConfig& path,
    LinearGroup group,
    int M,
    int K,
    int N,
    const half* x,
    const GpuTensor* weight_tensor,
    void* workspace,
    std::size_t workspace_bytes,
    half* y) {
  if (weight_tensor == nullptr) {
    std::cerr << "error: null linear weight\n";
    std::exit(1);
  }
  if (weight_tensor->is_asym()) {
    rwkv7_asym_linear_launch(stream, M, K, N, x, weight_tensor->planes.p,
        reinterpret_cast<const half2*>(weight_tensor->scale.p), y, weight_tensor->quant_bits,
        workspace, workspace_bytes);
    return;
  }
  if (weight_tensor->is_int8()) {
    rwkv7_w8a16_linear_launch(
        stream, M, K, N, x, weight_tensor->i8.p,
        reinterpret_cast<const half*>(weight_tensor->scale.p),
        weight_tensor->i8_packed ? W8BLayout::PackedNK
                                 : (weight_tensor->i8_transposed ? W8BLayout::KN : W8BLayout::NK),
        y, workspace, workspace_bytes);
    return;
  }

  const half* weight_orig = hp(weight_tensor);
  if (path.rows == 1) {
    if (group == LinearGroup::FfnKey) {
      if (K == 2560) {
        rwkv7_v3a_linear_orig_rows_exact_f16_launch(stream, M, K, N, x, weight_orig, 128, 2, true, y);
        return;
      }
      rwkv7_v3a_linear_orig_rows_exact_f16_launch(stream, M, K, N, x, weight_orig, 128, 2, K <= 1024, y);
    } else {
      rwkv7_v3a_linear_orig_rows_exact_f16_launch(stream, M, K, N, x, weight_orig, 128, 2, group != LinearGroup::AttC2C || K < 2048, y);
    }
    return;
  }
  if (path.rows == 2) {
    if (group == LinearGroup::AttC2C) {
      rwkv7_v3a_linear_orig_rows_exact_f16_launch(stream, M, K, N, x, weight_orig, 64, 2, true, y);
    } else if (group == LinearGroup::FfnKey) {
      if (K == 2560) {
        rwkv7_v3a_linear_orig_rows_exact_f16_launch(stream, M, K, N, x, weight_orig, 128, 2, false, y);
        return;
      }
      if (K < 4096) {
        rwkv7_v3a_linear_orig_rows_exact_f16_launch(stream, M, K, N, x, weight_orig, 64, 2, true, y);
      } else {
        rwkv7_v3a_linear_orig_rows_exact_f16_launch(stream, M, K, N, x, weight_orig, 128, 2, false, y);
      }
    } else if (group == LinearGroup::Head && K == 2560) {
      rwkv7_v3a_linear_orig_rows_exact_f16_launch(stream, M, K, N, x, weight_orig, 128, 2, false, y);
    } else {
      rwkv7_v3a_linear_orig_rows_exact_f16_launch(stream, M, K, N, x, weight_orig, 64, 2, true, y);
    }
    return;
  }
  auto lt = [&](int workspace_mb, int algo) {
    const std::size_t bytes = static_cast<std::size_t>(workspace_mb) << 20;
    if (bytes > workspace_bytes) {
      std::cerr << "error: cublasLt workspace too small\n";
      std::exit(1);
    }
    rwkv7_v3a_linear_f16_orig_lt_cfg_launch(stream, M, K, N, x, weight_orig, workspace, bytes, algo, y);
  };
  if (path.rows == 3) {
    if (group == LinearGroup::Head) {
      if (K <= 2048) {
        rwkv7_v3a_linear_f16_orig_launch(stream, M, K, N, x, weight_orig, y);
        return;
      }
      if (K == 2560) {
        rwkv7_v3a_linear_f16_orig_launch(stream, M, K, N, x, weight_orig, y);
        return;
      }
      rwkv7_v3a_linear_orig_rows_f16_launch(stream, M, K, N, x, weight_orig, 3, 2, y);
    } else if (group == LinearGroup::FfnKey) {
      if (K <= 1024) {
        rwkv7_v3a_linear_orig_rows_cfg_f16_launch(stream, M, K, N, x, weight_orig, 64, 3, 4, y);
        return;
      }
      if (K == 2048) {
        rwkv7_v3a_linear_f16_orig_launch(stream, M, K, N, x, weight_orig, y);
        return;
      }
      if (K == 2560) {
        rwkv7_v3a_linear_f16_orig_launch(stream, M, K, N, x, weight_orig, y);
        return;
      }
      lt(0, 0);
    } else {
      if (K == 768) {
        rwkv7_v3a_linear_orig_rows_f16_launch(stream, M, K, N, x, weight_orig, 1, 2, y);
        return;
      }
      if (K == 1024) {
        rwkv7_v3a_linear_orig_rows_f16_launch(stream, M, K, N, x, weight_orig, 2, 2, y);
        return;
      }
      if (K == 2048) {
        rwkv7_v3a_linear_orig_rows_f16_launch(stream, M, K, N, x, weight_orig, 3, 4, y);
        return;
      }
      if (K == 2560) {
        rwkv7_v3a_linear_orig_rows_f16_launch(stream, M, K, N, x, weight_orig, 3, 2, y);
        return;
      }
      lt(0, 2);
    }
    return;
  }
  if (path.rows == 4) {
    if (group == LinearGroup::FfnKey) {
      if (K <= 1024) {
        rwkv7_v3a_linear_orig_rows_cfg_f16_launch(stream, M, K, N, x, weight_orig, 64, 2, 4, y);
        return;
      }
      if (K == 2048) {
        rwkv7_v3a_linear_f16_orig_launch(stream, M, K, N, x, weight_orig, y);
        return;
      }
      if (K == 2560) {
        rwkv7_v3a_linear_f16_orig_launch(stream, M, K, N, x, weight_orig, y);
        return;
      }
      return lt(0, 0);
    }
    if (group == LinearGroup::AttC2C) {
      if (K <= 1024) {
        rwkv7_v3a_linear_orig_rows_f16_launch(stream, M, K, N, x, weight_orig, 2, 2, y);
        return;
      }
      if (K == 2048) {
        rwkv7_v3a_linear_orig_rows_f16_launch(stream, M, K, N, x, weight_orig, 4, 2, y);
        return;
      }
      if (K == 2560) {
        rwkv7_v3a_linear_orig_rows_f16_launch(stream, M, K, N, x, weight_orig, 4, 2, y);
        return;
      }
      return lt(0, 2);
    }
  }
  if (group == LinearGroup::Head) {
    if (K == 768) {
      if (path.rows >= 192 && path.rows < 256) return lt(128, 3);
      if (path.rows >= 96 && path.rows < 160) return lt(0, 1);
    }
    if (K == 1024) {
      if (path.rows >= 256 && path.rows < 384) {
        rwkv7_v3a_linear_f16_orig_launch(stream, M, K, N, x, weight_orig, y);
        return;
      }
      if (path.rows >= 192 && path.rows < 256) return lt(0, 2);
      if (path.rows >= 96 && path.rows < 160) return lt(32, 1);
    }
    if (K == 2048) {
      if (path.rows >= 256 && path.rows < 384) return lt(32, 0);
      if (path.rows >= 192 && path.rows < 256) return lt(32, 6);
      if (path.rows >= 128 && path.rows < 160) return lt(0, 1);
      if (path.rows >= 96 && path.rows < 112) return lt(0, 0);
    }
    if (K == 2560) {
      if (path.rows >= 128 && path.rows < 160) return lt(0, 1);
      if (path.rows >= 80) return lt(0, 0);
      if (path.rows >= 72) return lt(32, 1);
    }
    if (path.rows >= 1024) return lt(128, 0);
    if (path.rows >= 512) return lt(0, 2);
    if (path.rows >= 384) return lt(128, 2);
    if (path.rows >= 256) return lt(0, 1);
    if (path.rows >= 192) return lt(128, 0);
    if (path.rows >= 160) return lt(32, 0);
    if (path.rows >= 128) return lt(128, 0);
    if (path.rows >= 112) return lt(32, 0);
    if (path.rows >= 96) return lt(32, 1);
    if (path.rows >= 80) return lt(32, 2);
    if (path.rows >= 72) return lt(128, 2);
  } else if (group == LinearGroup::AttC2C) {
    if (K == 768) {
      if (path.rows >= 256 && path.rows < 384) return lt(128, 1);
      if (path.rows >= 96 && path.rows < 112) return lt(32, 3);
    }
    if (K == 1024) {
      if (path.rows >= 256 && path.rows < 384) return lt(128, 0);
      if (path.rows >= 96 && path.rows < 112) return lt(32, 6);
    }
    if (K == 2048) {
      if (path.rows >= 256 && path.rows < 384) return lt(32, 3);
      if (path.rows >= 192 && path.rows < 256) return lt(128, 0);
      if (path.rows >= 96 && path.rows < 112) return lt(32, 4);
    }
    if (K == 2560) {
      if (path.rows >= 128 && path.rows < 160) return lt(128, 2);
      if (path.rows >= 112) return lt(128, 3);
      if (path.rows >= 72) return lt(128, 2);
      if (path.rows >= 5) {
        rwkv7_v3a_linear_f16_orig_launch(stream, M, K, N, x, weight_orig, y);
        return;
      }
    }
    if (path.rows >= 1024) return lt(32, 4);
    if (path.rows >= 768) return lt(32, 0);
    if (path.rows >= 512) return lt(32, 1);
    if (path.rows >= 384) return lt(128, 2);
    if (path.rows >= 256) return lt(128, 0);
    if (path.rows >= 192) return lt(0, 0);
    if (path.rows >= 160) return lt(128, 1);
    if (path.rows >= 128) return lt(128, 0);
    if (path.rows >= 112) {
      rwkv7_v3a_linear_f16_orig_launch(stream, M, K, N, x, weight_orig, y);
      return;
    }
    if (path.rows >= 96) return lt(0, 5);
    if (path.rows >= 72) return lt(32, 0);
    if (path.rows >= 48) return lt(32, 6);
    if (path.rows >= 32) return lt(0, 0);
    if (path.rows >= 24) return lt(0, 6);
    if (path.rows >= 12) return lt(0, 0);
    if (path.rows >= 5) return lt(0, 2);
  } else {
    if (K == 768) {
      if (path.rows >= 256 && path.rows < 384) {
        rwkv7_v3a_linear_f16_orig_launch(stream, M, K, N, x, weight_orig, y);
        return;
      }
      if (path.rows >= 96 && path.rows < 112) {
        rwkv7_v3a_linear_f16_orig_launch(stream, M, K, N, x, weight_orig, y);
        return;
      }
    }
    if (K == 1024) {
      if (path.rows >= 256 && path.rows < 384) return lt(32, 2);
      if (path.rows >= 192 && path.rows < 256) return lt(0, 0);
      if (path.rows >= 96 && path.rows < 160) return lt(32, 2);
    }
    if (K == 2048 && path.rows >= 128 && path.rows < 160) return lt(0, 3);
    if (K == 2560) {
      if (path.rows >= 128 && path.rows < 160) return lt(32, 5);
      if (path.rows >= 112) return lt(128, 4);
      if (path.rows >= 80) return lt(0, 3);
      if (path.rows >= 72) return lt(32, 4);
      if (path.rows >= 3) {
        rwkv7_v3a_linear_f16_orig_launch(stream, M, K, N, x, weight_orig, y);
        return;
      }
    }
    if (path.rows >= 1024) return lt(0, 0);
    if (path.rows >= 768) return lt(32, 1);
    if (path.rows >= 512) return lt(128, 3);
    if (path.rows >= 384) return lt(32, 0);
    if (path.rows >= 256) return lt(0, 0);
    if (path.rows >= 192) return lt(0, 3);
    if (path.rows >= 160) return lt(0, 2);
    if (path.rows >= 128) return lt(32, 0);
    if (path.rows >= 112) return lt(32, 3);
    if (path.rows >= 96) return lt(32, 1);
    if (path.rows >= 72) return lt(128, 1);
    if (path.rows >= 64) return lt(0, 0);
    if (path.rows >= 12) return lt(0, 0);
    if (path.rows == 5 || path.rows == 6) return lt(0, 1);
  }
  rwkv7_v3a_linear_f16_orig_launch(stream, M, K, N, x, weight_orig, y);
}

void linear_rank_in_launch(
    cudaStream_t stream,
    int rows,
    int K,
    int N,
    const half* x,
    const half* weight,
    const half* weight_t,
    half* y) {
  if (rows <= kLowrankInRowsT) {
    rwkv7_v3a_linear_t_f16_launch(stream, rows, K, N, x, weight_t, y);
  } else {
    rwkv7_v3a_linear_f16_launch(stream, rows, K, N, x, weight, y);
  }
}

void linear_rank_out_launch(
    cudaStream_t stream,
    int rows,
    int K,
    int N,
    const half* x,
    const half* weight,
    const half* weight_t,
    half* y) {
  if (rows <= kLowrankOutRowsT && N >= kLowrankFusedMinC) {
    rwkv7_v3a_linear_t_f16_launch(stream, rows, K, N, x, weight_t, y);
  } else {
    rwkv7_v3a_linear_f16_launch(stream, rows, K, N, x, weight, y);
  }
}

void linear_rank_out_act_launch(
    cudaStream_t stream,
    int rows,
    int K,
    int N,
    const half* x,
    const half* weight,
    const half* weight_t,
    int act,
    half* act_scratch,
    half* y) {
  if (rows <= kLowrankOutRowsT && N >= kLowrankFusedMinC) {
    rwkv7_v3a_linear_t_act_f16_launch(stream, rows, K, N, x, weight_t, act, y);
    return;
  }
  if (act == 1) {
    rwkv7_act_tanh_launch(stream, x, act_scratch, static_cast<long long>(rows) * K);
  } else {
    rwkv7_act_sigmoid_launch(stream, x, act_scratch, static_cast<long long>(rows) * K);
  }
  rwkv7_v3a_linear_f16_launch(stream, rows, K, N, act_scratch, weight, y);
}

}  // namespace

namespace rwkv7_server {
namespace {

std::string basename_without_extension(const std::string& path) {
  const std::filesystem::path fs_path(path);
  return fs_path.stem().string();
}

CudaWeights load_backend_weights(const std::string& model_path, bool chunk_load) {
  if (llm_infer::is_quantized_archive(model_path)) {
    auto archive = llm_infer::QuantizedArchive::open(model_path);
    require_result(archive.ok(), archive.status().message());
    const ModelDims dims = infer_quantized_model_dims(archive.value());
    return load_quantized_model_weights(dims, archive.value());
  }
  std::cout << "load_model mode=" << (chunk_load ? "chunked" : "whole-file");
  if (chunk_load) {
    std::cout << " chunk_mib=" << mib(kWeightLoadChunkBytes)
              << " host_buffers=2"
              << " layer_batch=" << kChunkLoadLayerBatch;
  }
  std::cout << std::endl;
  auto archive = llm_infer::PthArchive::open(model_path, chunk_load);
  require_result(archive.ok(), archive.status().message());
  auto records = llm_infer::parse_pth_tensor_records(archive.value());
  require_result(records.ok(), records.status().message());
  std::unordered_map<std::string, const llm_infer::TensorRecord*> by_name;
  for (const auto& rec : records.value()) {
    by_name.emplace(rec.name, &rec);
  }
  const ModelDims dims = infer_model_dims(records.value());
  return load_model_weights(dims, archive.value(), by_name);
}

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
  const std::string model_name = basename_without_extension(model_path);
  W8A16TuneCacheData cache;
  if (!retune && load_w8a16_tune_cache(cache_path, model_name, weights.dims, gpu_name, shapes, &cache)) {
    rwkv7_w8a16_tuning_reset();
    for (const auto& record : cache.records) {
      rwkv7_w8a16_tuning_set(record.K, record.N, record.layout, record.m_bucket, record.split_k);
    }
    weights.cmix_sparse_max_rows = cache.sparse_max_rows;
    weights.cmix_sparse_max_rows_by_layer = cache.sparse_max_rows_by_layer.empty()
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

void validate_adapter_dims(const rwkv7_miss::AdapterHandle& adapter, const ModelDims& dims) {
  for (const auto& t : adapter.package->tensors)
    if (t.layer < 0 || t.layer >= dims.layers || t.target < 0 ||
        t.target >= rwkv7_miss::TargetCount ||
        t.in != (t.target == rwkv7_miss::FfnValue ? dims.ffn : dims.channels) ||
        t.out != (t.target == rwkv7_miss::FfnKey ? dims.ffn : dims.channels))
      throw std::runtime_error("MiSS target incompatible with base model dimensions");
}

// [layer][target][slot] table of (lease, scale) slots plus which layer/target
// pairs any slot covers (absent pairs launch nothing).
void build_adapter_table(const std::vector<std::pair<const rwkv7_miss::GpuLease*, float>>& keys,
                         const ModelDims& dims, std::vector<rwkv7_miss::Linear>& table,
                         std::vector<std::uint8_t>& present, int& max_rank) {
  const int slots = static_cast<int>(keys.size());
  const std::size_t per_slot = static_cast<std::size_t>(dims.layers) * rwkv7_miss::TargetCount;
  table.assign(per_slot * static_cast<std::size_t>(slots), rwkv7_miss::Linear{});
  present.assign(per_slot, 0);
  max_rank = 0;
  for (int slot = 0; slot < slots; ++slot) {
    const auto& blocks = keys[static_cast<std::size_t>(slot)].first->blocks;
    for (int layer = 0; layer < dims.layers && layer < static_cast<int>(blocks.size()); ++layer) {
      for (int target = 0; target < rwkv7_miss::TargetCount; ++target) {
        auto linear = blocks[static_cast<std::size_t>(layer)][static_cast<std::size_t>(target)];
        if (!linear.d) continue;
        linear.scale = keys[static_cast<std::size_t>(slot)].second;
        const std::size_t index = static_cast<std::size_t>(layer) * rwkv7_miss::TargetCount + target;
        table[index * slots + slot] = linear;
        present[index] = 1;
        max_rank = std::max(max_rank, linear.rank);
      }
    }
  }
}

// Rebuild the device mirror of a packed batch's adapters. Slots deduplicate
// (lease, scale) pairs; the table is [layer][target][slot] so each layer and
// target passes one contiguous slice to a single forward_rows launch.
void refresh_row_adapters(RowAdapters& rows, int batch, const ModelDims& dims, cudaStream_t stream) {
  if (!rows.dirty) return;
  if (static_cast<int>(rows.leases.size()) != batch || rows.scales.size() != rows.leases.size())
    throw std::runtime_error("packed adapter rows do not match decode batch");
  std::vector<int> row_slot(static_cast<std::size_t>(batch), -1);
  std::vector<std::pair<const rwkv7_miss::GpuLease*, float>> keys;
  for (int r = 0; r < batch; ++r) {
    const auto* lease = rows.leases[static_cast<std::size_t>(r)].get();
    const float scale = rows.scales[static_cast<std::size_t>(r)];
    if (!lease || scale == 0.0f) continue;
    const std::pair<const rwkv7_miss::GpuLease*, float> key{lease, scale};
    auto it = std::find(keys.begin(), keys.end(), key);
    if (it == keys.end()) it = keys.insert(keys.end(), key);
    row_slot[static_cast<std::size_t>(r)] = static_cast<int>(it - keys.begin());
  }
  const int slots = static_cast<int>(keys.size());
  std::vector<rwkv7_miss::Linear> table;
  build_adapter_table(keys, dims, table, rows.present, rows.max_rank);
  rows.slots = slots;
  if (slots > 0) {
    rows.row_slot.resize(static_cast<std::size_t>(batch), "packed adapter row slots");
    rows.table.resize(table.size(), "packed adapter table");
    check_cuda(cudaMemcpyAsync(rows.row_slot.p, row_slot.data(), row_slot.size() * sizeof(int),
                               cudaMemcpyHostToDevice, stream), "upload packed adapter row slots");
    check_cuda(cudaMemcpyAsync(rows.table.p, table.data(), table.size() * sizeof(rwkv7_miss::Linear),
                               cudaMemcpyHostToDevice, stream), "upload packed adapter table");
    // Host vectors die at return; pageable copies are staged, but make the
    // ordering explicit since this runs only on batch membership changes.
    check_cuda(cudaStreamSynchronize(stream), "sync packed adapter table");
  }
  rows.dirty = false;
}

// Single-adapter forwards (prefill) use the same kernels with every row on
// slot 0. The device table is cached in the workspace and keyed by the lease
// identity, never by an owning pointer, so it does not pin GPU residency.
void refresh_uniform_table(ForwardResources& res, const rwkv7_miss::GpuLease& lease, float scale,
                           const ModelDims& dims, cudaStream_t stream) {
  if (res.uniform_lease == &lease && res.uniform_data == lease.data.p &&
      res.uniform_scale == scale && res.uniform_version == lease.version)
    return;
  std::vector<rwkv7_miss::Linear> table;
  build_adapter_table({{&lease, scale}}, dims, table, res.uniform_present, res.uniform_max_rank);
  res.uniform_table.resize(table.size(), "uniform adapter table");
  check_cuda(cudaMemcpyAsync(res.uniform_table.p, table.data(), table.size() * sizeof(rwkv7_miss::Linear),
                             cudaMemcpyHostToDevice, stream), "upload uniform adapter table");
  check_cuda(cudaStreamSynchronize(stream), "sync uniform adapter table");
  res.uniform_lease = &lease;
  res.uniform_data = lease.data.p;
  res.uniform_scale = scale;
  res.uniform_version = lease.version;
}

struct ForwardEmbedInput {
  const half* d_embeds = nullptr;
  int B = 0;
  int T = 0;
  bool apply_ln0 = false;
  half* d_hidden_out = nullptr;
  cudaStream_t stream = nullptr;
};

void load_raw_emb_f16_gpu(
    const std::string& model_path,
    const ModelDims& dims,
    DeviceBuffer<half>& d_emb_raw) {
  const std::size_t elems = static_cast<std::size_t>(dims.vocab) * dims.channels;
  d_emb_raw.resize(elems, "alloc raw gpu emb.weight");

  if (llm_infer::is_quantized_archive(model_path)) {
    auto archive = llm_infer::QuantizedArchive::open(model_path);
    if (!archive.ok()) {
      throw std::runtime_error("open quantized archive for raw emb: " + archive.status().message());
    }
    const auto* emb = archive.value().find("emb.weight");
    if (!emb) {
      throw std::runtime_error("quantized archive missing emb.weight");
    }
    std::vector<std::uint8_t> emb_data;
    const auto st = archive.value().read_data(*emb, &emb_data);
    if (!st.ok_status()) {
      throw std::runtime_error("read quantized emb.weight: " + st.message());
    }
    if (emb_data.size() != elems * sizeof(std::uint16_t)) {
      throw std::runtime_error("quantized emb.weight byte size mismatch");
    }
    if (emb->dtype == llm_infer::QuantizedDType::kFloat16) {
      check_cuda(
          cudaMemcpy(d_emb_raw.p, emb_data.data(), emb_data.size(), cudaMemcpyHostToDevice),
          "copy f16 raw emb");
      return;
    }
    if (emb->dtype != llm_infer::QuantizedDType::kBFloat16) {
      throw std::runtime_error("emb.weight must be BF16 or FP16");
    }
    const std::size_t max_chunk_elems = kWeightLoadChunkBytes / sizeof(std::uint16_t);
    DeviceBuffer<std::uint16_t> gpu_bf16;
    gpu_bf16.resize(std::min<std::size_t>(elems, max_chunk_elems), "alloc raw emb bf16 chunk");
    for (std::size_t off = 0; off < elems; off += max_chunk_elems) {
      const std::size_t chunk_elems = std::min(max_chunk_elems, elems - off);
      check_cuda(
          cudaMemcpy(
              gpu_bf16.p,
              emb_data.data() + off * sizeof(std::uint16_t),
              chunk_elems * sizeof(std::uint16_t),
              cudaMemcpyHostToDevice),
          "copy quantized raw emb chunk");
      rwkv7_v4_bf16_to_f16_launch(
          nullptr,
          gpu_bf16.p,
          reinterpret_cast<std::uint16_t*>(d_emb_raw.p) + off,
          static_cast<long long>(chunk_elems));
      check_cuda(cudaGetLastError(), "convert quantized raw emb bf16->f16");
    }
    check_cuda(cudaDeviceSynchronize(), "sync quantized raw emb load");
    return;
  }

  auto archive = llm_infer::PthArchive::open(model_path, true);
  if (!archive.ok()) {
    throw std::runtime_error("open pth archive for raw emb: " + archive.status().message());
  }
  auto records = llm_infer::parse_pth_tensor_records(archive.value());
  if (!records.ok()) {
    throw std::runtime_error("parse pth records for raw emb: " + records.status().message());
  }
  const llm_infer::TensorRecord* emb_rec = nullptr;
  for (const auto& rec : records.value()) {
    if (rec.name == "emb.weight") {
      emb_rec = &rec;
      break;
    }
  }
  if (!emb_rec) {
    throw std::runtime_error("pth archive missing emb.weight");
  }
  if (emb_rec->shape != std::vector<std::int64_t>{dims.vocab, dims.channels}) {
    throw std::runtime_error("emb.weight shape mismatch");
  }
  if (emb_rec->dtype != llm_infer::TensorDType::kBFloat16 &&
      emb_rec->dtype != llm_infer::TensorDType::kFloat16) {
    throw std::runtime_error("emb.weight must be BF16 or FP16");
  }
  if (!is_contiguous_shape(emb_rec->shape, emb_rec->stride)) {
    throw std::runtime_error("emb.weight must be contiguous");
  }
  const std::string prefix = archive_prefix(archive.value());
  const auto* entry = prefix.empty() ? nullptr
      : archive.value().find_entry(prefix + "/data/" + emb_rec->storage_key);
  if (!entry || !entry->is_stored()) {
    throw std::runtime_error("stored emb.weight entry not found");
  }
  const std::uint64_t base_offset = emb_rec->storage_offset * sizeof(std::uint16_t);
  const std::size_t max_chunk_elems = kWeightLoadChunkBytes / sizeof(std::uint16_t);
  std::vector<std::uint16_t> host_chunk(std::min<std::size_t>(elems, max_chunk_elems));
  DeviceBuffer<std::uint16_t> gpu_bf16;
  if (emb_rec->dtype == llm_infer::TensorDType::kBFloat16) {
    gpu_bf16.resize(host_chunk.size(), "alloc pth raw emb bf16 chunk");
  }
  for (std::size_t off = 0; off < elems; off += max_chunk_elems) {
    const std::size_t chunk_elems = std::min(max_chunk_elems, elems - off);
    const std::size_t chunk_bytes = chunk_elems * sizeof(std::uint16_t);
    const auto st = archive.value().read_stored_entry_range(
        *entry,
        base_offset + static_cast<std::uint64_t>(off) * sizeof(std::uint16_t),
        host_chunk.data(),
        chunk_bytes);
    if (!st.ok_status()) {
      throw std::runtime_error("read emb.weight chunk: " + st.message());
    }
    if (emb_rec->dtype == llm_infer::TensorDType::kFloat16) {
      check_cuda(
          cudaMemcpy(
              reinterpret_cast<std::uint16_t*>(d_emb_raw.p) + off,
              host_chunk.data(),
              chunk_bytes,
              cudaMemcpyHostToDevice),
          "copy pth f16 raw emb chunk");
    } else {
      check_cuda(
          cudaMemcpy(gpu_bf16.p, host_chunk.data(), chunk_bytes, cudaMemcpyHostToDevice),
          "copy pth bf16 raw emb chunk");
      rwkv7_v4_bf16_to_f16_launch(
          nullptr,
          gpu_bf16.p,
          reinterpret_cast<std::uint16_t*>(d_emb_raw.p) + off,
          static_cast<long long>(chunk_elems));
      check_cuda(cudaGetLastError(), "convert pth raw emb bf16->f16");
    }
  }
  check_cuda(cudaDeviceSynchronize(), "sync pth raw emb load");
}

void run_backend_forward(
    const CudaWeights& weights,
    const std::vector<std::vector<int64_t>>& token_batches,
    bool use_wkv32,
    const std::string& cmix_sparse,
    GenerationState& state,
    DeviceLogits& out,
    const ForwardEmbedInput* embed_in = nullptr) {
  const auto& dims = weights.dims;
  // Normal callers prepared the lease on their request thread; this fallback
  // keeps direct backend users working.
  if (state.adapter && !state.adapter_gpu) {
    validate_adapter_dims(*state.adapter, dims);
    state.adapter_gpu = rwkv7_miss::adapter_cache().acquire(
        *state.adapter, &state.adapter_cold);
    if (state.adapter_cold)
      state.adapter_h2d_ms = state.adapter_gpu->h2d_ms;
  }
  int B = 0;
  int T = 0;
  if (embed_in != nullptr) {
    if (embed_in->d_embeds == nullptr) {
      throw std::runtime_error("d_embeds must not be null");
    }
    if (embed_in->B <= 0 || embed_in->T <= 0) {
      throw std::runtime_error("embedding batch_size and seq_len must be positive");
    }
    B = embed_in->B;
    T = embed_in->T;
  } else {
    B = static_cast<int>(token_batches.size());
    if (B <= 0) {
      throw std::runtime_error("token_batches must not be empty");
    }
    T = static_cast<int>(token_batches.front().size());
    if (T <= 0) {
      throw std::runtime_error("token batch length must be positive");
    }
    for (const auto& batch : token_batches) {
      if (static_cast<int>(batch.size()) != T) {
        throw std::runtime_error("all token batches must share the same length");
      }
    }
  }
  if (state.batch_size != B) {
    throw std::runtime_error("state batch size mismatch");
  }
  // Rows per layer block: a packed decode group keeps spare slot capacity.
  const int S = state_row_stride(state);
  if (S < B) {
    throw std::runtime_error("state row capacity is smaller than the batch");
  }
  if (state.wkv32 != use_wkv32) {
    throw std::runtime_error("state wkv precision mismatch");
  }

  Case run;
  run.B = B;
  run.T = T;
  run.wkv32 = use_wkv32;
  run.cmix_sparse = cmix_sparse;
  const int C = dims.channels;
  PathConfig path = select_path(run, C);
  const int rows = B * T;
  const int output_rows = B;
  const int H = dims.heads;
  const int N = dims.head_size;
  const int V = dims.vocab;
  const int F = dims.ffn;

  if (!out.backend_workspace) {
    out.backend_workspace = std::make_shared<ForwardResources>();
  }
  auto resources = std::static_pointer_cast<ForwardResources>(out.backend_workspace);
  resources->arena.allocate(static_cast<std::size_t>(rows) * C * 21 + static_cast<std::size_t>(output_rows) * C +
                            static_cast<std::size_t>(rows) * F +
                            static_cast<std::size_t>(rows) * kLowrankMax * 4 + static_cast<std::size_t>(output_rows) * V);
  resources->lt_workspace.resize(static_cast<std::size_t>(128) << 20, "alloc backend cublasLt workspace");
  cudaStream_t stream = (embed_in != nullptr && embed_in->stream != nullptr) ? embed_in->stream : nullptr;
  if (stream == nullptr) {
    resources->ensure_stream();
    stream = resources->stream;
  }
  HalfArena& arena = resources->arena;
  DeviceBuffer<unsigned char>& lt_workspace = resources->lt_workspace;
  BackendProfile profiler(std::getenv("RWKV_PROFILE") != nullptr);

  std::size_t host_x_bytes = 0;
  std::uint16_t* host_x_ptr = nullptr;
  if (embed_in == nullptr) {
    if (weights.cpu_emb_ln0_f16.size() != static_cast<std::size_t>(V) * C) {
      throw std::runtime_error("cpu emb+ln0 table is not ready");
    }

    host_x_bytes = static_cast<std::size_t>(rows) * C * sizeof(std::uint16_t);
    resources->host_x.resize(host_x_bytes);
    host_x_ptr = reinterpret_cast<std::uint16_t*>(resources->host_x.p);
    for (int b = 0; b < B; ++b) {
      for (int t = 0; t < T; ++t) {
        const int token_id = static_cast<int>(token_batches[static_cast<size_t>(b)][static_cast<size_t>(t)]);
        if (token_id < 0 || token_id >= V) {
          throw std::runtime_error("token id out of range");
        }
        const std::size_t row = static_cast<std::size_t>(b) * T + t;
        const std::uint16_t* src = weights.cpu_emb_ln0_f16.data() + static_cast<std::size_t>(token_id) * C;
        std::copy(src, src + C, host_x_ptr + row * C);
      }
    }
  }

  // Packed decode batches carry per-row adapters; single requests (prefill,
  // direct decode) carry one adapter for every row.
  RowAdapters* row_adapters =
      T == 1 && state.row_adapters ? state.row_adapters.get() : nullptr;
  if (row_adapters) refresh_row_adapters(*row_adapters, B, dims, stream);
  const bool packed_adapters = row_adapters && row_adapters->slots > 0;
  const rwkv7_miss::GpuLease* uniform_adapter =
      row_adapters || !state.adapter ? nullptr : state.adapter_gpu.get();
  if (uniform_adapter && state.adapter->scale == 0.0f) uniform_adapter = nullptr;
  if (uniform_adapter)
    refresh_uniform_table(*resources, *uniform_adapter, state.adapter->scale, dims, stream);
  const std::size_t row_elems = static_cast<std::size_t>(rows) * C;
  half* x0 = arena.take(row_elems, "x0");
  half* x1 = arena.take(row_elems, "x1");
  half* xx0 = arena.take(row_elems, "xx0");
  half* xx1 = arena.take(row_elems, "xx1");
  half* xr = arena.take(row_elems, "xr");
  half* xw = arena.take(row_elems, "xw");
  half* xk = arena.take(row_elems, "xk");
  half* xv = arena.take(row_elems, "xv");
  half* xa = arena.take(row_elems, "xa");
  half* xg = arena.take(row_elems, "xg");
  half* r = arena.take(row_elems, "r");
  half* k = arena.take(row_elems, "k");
  half* v_base = arena.take(row_elems, "v_base");
  half* v_first = arena.take(row_elems, "v_first");
  half* v_out = arena.take(row_elems, "v_out");
  half* w1 = arena.take(static_cast<std::size_t>(rows) * kLowrankMax, "w1");
  half* a1 = arena.take(static_cast<std::size_t>(rows) * kLowrankMax, "a1");
  half* g1 = arena.take(static_cast<std::size_t>(rows) * kLowrankMax, "g1");
  half* v1 = arena.take(static_cast<std::size_t>(rows) * kLowrankMax, "v1");
  half* w12 = arena.take(row_elems, "w12");
  half* a12 = arena.take(row_elems, "a12");
  half* g = arena.take(row_elems, "g");
  half* w_raw = arena.take(row_elems, "w_raw");
  half* k2 = xr;
  half* neg_kk = xw;
  half* kka = xk;
  half* y = xv;
  half* y2 = xa;
  half* att_out = xg;
  half* x_after_att = w12;
  half* ln2_out = r;
  half* mixed = k;
  half* hid = arena.take(static_cast<std::size_t>(rows) * F, "ffn_hid");
  half* cmix_out = v_base;
  half* final_x = arena.take(static_cast<std::size_t>(output_rows) * C, "final_x");
  half* logits_f16 = arena.take(static_cast<std::size_t>(output_rows) * V, "logits_f16");

  if (embed_in != nullptr) {
    if (embed_in->apply_ln0) {
      if (!weights.layers[0].ln0_w || !weights.layers[0].ln0_b) {
        throw std::runtime_error("blocks.0.ln0 weights are required for apply_ln0=true");
      }
      rwkv7_v3a_layer_norm_f16_launch(
          stream, rows, C, embed_in->d_embeds,
          hp(weights.layers[0].ln0_w), hp(weights.layers[0].ln0_b), x0, kLnEps);
    } else {
      check_cuda(
          cudaMemcpyAsync(x0, embed_in->d_embeds, row_elems * sizeof(half), cudaMemcpyDeviceToDevice, stream),
          "copy backend input embeds");
    }
  } else {
    check_cuda(cudaMemcpyAsync(x0, host_x_ptr, host_x_bytes, cudaMemcpyHostToDevice, stream),
               "copy backend emb rows");
  }

  const int profile_ln1 = profiler.begin(stream, "layer_norm_ln1");
  rwkv7_v3a_layer_norm_f16_launch(
      stream, rows, C, x0, hp(weights.layers[0].ln1_w), hp(weights.layers[0].ln1_b), xx0, kLnEps);
  profiler.end(stream, profile_ln1);
  half* x_cur = x0;
  half* xx_cur = xx0;
  half* x_next = x1;
  half* xx_next = xx1;
  bool pre_mix_ready = false;

  for (int layer = 0; layer < dims.layers; ++layer) {
    const LayerWeights& w = weights.layers[layer];
    // relu2_input: `input` is the FFN pre-activation (sparse value kernels
    // square it internally), so the adapter must apply relu(x)^2 itself.
    const auto miss_add = [&](int target, const half *input, half *output, bool relu2_input = false) {
      const std::size_t index = static_cast<std::size_t>(layer) * rwkv7_miss::TargetCount + target;
      const int* row_slot = nullptr;
      const rwkv7_miss::Linear* table = nullptr;
      int max_rank = 0;
      if (packed_adapters) {
        if (!row_adapters->present[index]) return;
        row_slot = row_adapters->row_slot.p;
        table = row_adapters->table.p + index * row_adapters->slots;
        max_rank = row_adapters->max_rank;
      } else if (uniform_adapter) {
        if (!resources->uniform_present[index]) return;
        table = resources->uniform_table.p + index;  // one slot, all rows
        max_rank = resources->uniform_max_rank;
      } else {
        return;
      }
      const int in = target == rwkv7_miss::FfnValue ? F : C;
      const int out_features = target == rwkv7_miss::FfnKey ? F : C;
      resources->adapter_latent.resize(rwkv7_miss::forward_rows_scratch(rows, in, max_rank),
                                       "adapter latent");
      rwkv7_miss::forward_rows(stream, rows, in, out_features, max_rank, row_slot, table,
                               input, output, resources->adapter_latent.p, relu2_input);
    };

    const int Rw = static_cast<int>(w.att_w1_t->shape[0]);
    const int Ra = static_cast<int>(w.att_a1_t->shape[0]);
    const int Rg = static_cast<int>(w.att_g1_t->shape[0]);
    const int Rv = (layer == 0) ? 0 : static_cast<int>(w.att_v1_t->shape[0]);
    if (Rw > kLowrankMax || Ra > kLowrankMax || Rg > kLowrankMax || Rv > kLowrankMax) {
      throw std::runtime_error("lowrank exceeds arena max");
    }

    half* shift0 = state.shift.p + static_cast<std::size_t>(layer) * 2 * S * C;
    half* shift1 = shift0 + static_cast<std::size_t>(S) * C;
    half* layer_state16 = nullptr;
    float* layer_state32 = nullptr;
    if (use_wkv32) {
      layer_state32 = state.wkv_state32.p + static_cast<std::size_t>(layer) * S * H * N * N;
    } else {
      layer_state16 = state.wkv_state.p + static_cast<std::size_t>(layer) * S * H * N * N;
    }

    if (!pre_mix_ready) {
      const int profile_tmix = profiler.begin(stream, "tmix_mix6");
      rwkv7_tmix_mix6_launch(
          stream,
          B,
          T,
          C,
          xx_cur,
          shift0,
          hp(w.att_x_r),
          hp(w.att_x_w),
          hp(w.att_x_k),
          hp(w.att_x_v),
          hp(w.att_x_a),
          hp(w.att_x_g),
          xr,
          xw,
          xk,
          xv,
          xa,
          xg);
      profiler.end(stream, profile_tmix);
    } else {
      pre_mix_ready = false;
    }

    const int profile_att_receptance = profiler.begin(stream, "att_receptance");
    linear_orig_layout_launch(stream, path, LinearGroup::AttC2C, rows, C, C, xr, w.att_receptance_w, lt_workspace.p, lt_workspace.n, r);
    miss_add(0, xr, r);
    profiler.end(stream, profile_att_receptance);
    const int profile_att_key = profiler.begin(stream, "att_key");
    linear_orig_layout_launch(stream, path, LinearGroup::AttC2C, rows, C, C, xk, w.att_key_w, lt_workspace.p, lt_workspace.n, k);
    miss_add(1, xk, k);
    profiler.end(stream, profile_att_key);
    const int profile_att_value = profiler.begin(stream, "att_value");
    linear_orig_layout_launch(stream, path, LinearGroup::AttC2C, rows, C, C, xv, w.att_value_w, lt_workspace.p, lt_workspace.n, v_base);
    miss_add(2, xv, v_base);
    profiler.end(stream, profile_att_value);
    half* v_use = v_base;
    bool v_done = false;

    const int profile_att_lowrank = profiler.begin(stream, "att_lowrank");
    if (C >= kLowrankFusedMinC && rows <= kLowrankInRowsT && rows <= kLowrankOutRowsT && layer != 0) {
      rwkv7_v3a_linear_wagv_rank_in_f16_launch(
          stream, rows, C, Rw, Ra, Rg, Rv, xw, xa, xg, xv,
          hp(w.att_w1_t), hp(w.att_a1_t), hp(w.att_g1_t), hp(w.att_v1_t), w1, a1, g1, v1);
    } else if (C >= kLowrankFusedMinC && rows <= kLowrankInRowsT) {
      rwkv7_v3a_linear_wag_rank_in_f16_launch(
          stream, rows, C, Rw, Ra, Rg, xw, xa, xg, hp(w.att_w1_t), hp(w.att_a1_t), hp(w.att_g1_t), w1, a1, g1);
    } else {
      linear_rank_in_launch(stream, rows, C, Rw, xw, hp(w.att_w1), hp(w.att_w1_t), w1);
      linear_rank_in_launch(stream, rows, C, Ra, xa, hp(w.att_a1), hp(w.att_a1_t), a1);
      linear_rank_in_launch(stream, rows, C, Rg, xg, hp(w.att_g1), hp(w.att_g1_t), g1);
    }
    profiler.end(stream, profile_att_lowrank);

    const int profile_att_lowrank_out = profiler.begin(stream, "att_lowrank_out");
    if (C >= kLowrankFusedMinC && rows <= kLowrankOutRowsT && layer != 0 && rows <= kLowrankInRowsT) {
      rwkv7_v3a_linear_wagv_rank_out_f16_launch(
          stream, rows, C, Rw, Ra, Rg, Rv, w1, a1, g1, v1,
          hp(w.att_w2_t), hp(w.att_a2_t), hp(w.att_g2_t), hp(w.att_v2_t),
          v_base, v_first, hp(w.att_v0), w12, a12, g, v_out);
      v_use = v_out;
      v_done = true;
    } else if (C >= kLowrankFusedMinC && rows <= kLowrankOutRowsT) {
      rwkv7_v3a_linear_wag_rank_out_f16_launch(
          stream, rows, C, Rw, Ra, Rg, w1, a1, g1, hp(w.att_w2_t), hp(w.att_a2_t), hp(w.att_g2_t), w12, a12, g);
    } else {
      linear_rank_out_act_launch(stream, rows, Rw, C, w1, hp(w.att_w2), hp(w.att_w2_t), 1, w_raw, w12);
      linear_rank_out_launch(stream, rows, Ra, C, a1, hp(w.att_a2), hp(w.att_a2_t), a12);
      linear_rank_out_act_launch(stream, rows, Rg, C, g1, hp(w.att_g2), hp(w.att_g2_t), 2, w_raw, g);
    }

    if (layer == 0) {
      check_cuda(cudaMemcpyAsync(v_first, v_base, row_elems * sizeof(half), cudaMemcpyDeviceToDevice, stream), "copy v_first");
    } else if (!v_done) {
      if (C >= kLowrankFusedMinC && rows <= kLowrankOutRowsT) {
        if (rows > kLowrankInRowsT) {
          linear_rank_in_launch(stream, rows, C, Rv, xv, hp(w.att_v1), hp(w.att_v1_t), v1);
        }
        rwkv7_v3a_linear_t_vres_f16_launch(stream, rows, Rv, C, v1, hp(w.att_v2_t), v_base, v_first, hp(w.att_v0), v_out);
      } else {
        linear_rank_in_launch(stream, rows, C, Rv, xv, hp(w.att_v1), hp(w.att_v1_t), v1);
        linear_rank_out_launch(stream, rows, Rv, C, v1, hp(w.att_v2), hp(w.att_v2_t), w_raw);
        rwkv7_tmix_vres_gate_launch(stream, B, T, C, v_base, v_first, hp(w.att_v0), w_raw, v_out);
      }
      v_use = v_out;
    }
    profiler.end(stream, profile_att_lowrank_out);

    const int profile_kk_gate = profiler.begin(stream, "tmix_kk_a_gate");
    rwkv7_tmix_kk_a_gate_launch(stream, B, T, C, H, k, hp(w.att_k_k), hp(w.att_a0), a12, hp(w.att_k_a), k2, neg_kk, kka);
    profiler.end(stream, profile_kk_gate);
    const int profile_wkv = profiler.begin(stream, "wkv");
    if (use_wkv32) {
      rwkv7_add_vec_launch(stream, C, w12, hp(w.att_w0), w_raw, row_elems);
      rwkv7_wkv_fp32io16_launch(stream, B, T, C, H, 0, layer_state32, r, w_raw, k2, v_use, neg_kk, kka, y);
    } else if (T <= 16) {
      rwkv7_wkv_fp16_seq_w0_launch(stream, B, T, C, H, layer_state16, r, w12, hp(w.att_w0), k2, v_use, neg_kk, kka, y, state.elapsed.p);
    } else {
      rwkv7_add_vec_launch(stream, C, w12, hp(w.att_w0), w_raw, row_elems);
      rwkv7_wkv_fp16_seq_launch(stream, B, T, C, H, layer_state16, r, w_raw, k2, v_use, neg_kk, kka, y, state.elapsed.p);
    }
    profiler.end(stream, profile_wkv);

    const int profile_att_post = profiler.begin(stream, "tmix_lnx_rkvres_xg");
    rwkv7_tmix_lnx_rkvres_xg_launch(stream, B, T, C, H, y, r, k2, v_use, hp(w.att_r_k), hp(w.att_ln_x_w), hp(w.att_ln_x_b), g, y2);
    profiler.end(stream, profile_att_post);
    const int profile_att_output = profiler.begin(stream, "att_output");
    linear_orig_layout_launch(stream, path, LinearGroup::AttC2C, rows, C, C, y2, w.att_output_w, lt_workspace.p, lt_workspace.n, att_out);
    miss_add(3, y2, att_out);
    profiler.end(stream, profile_att_output);
    const int profile_ffn_mix = profiler.begin(stream, "ffn_mix");
    if (T == 1) {
      rwkv7_v3a_add_layer_norm_cmix_mix_f16_launch(
          stream, rows, C, x_cur, att_out, shift1, hp(w.ln2_w), hp(w.ln2_b), hp(w.ffn_x_k), x_after_att, mixed, kLnEps);
    } else {
      rwkv7_v3a_add_layer_norm_f16_launch(
          stream, rows, C, x_cur, att_out, hp(w.ln2_w), hp(w.ln2_b), x_after_att, ln2_out, kLnEps);
      rwkv7_cmix_mix_launch(stream, B, T, C, ln2_out, shift1, hp(w.ffn_x_k), mixed);
    }
    profiler.end(stream, profile_ffn_mix);

    const int profile_ffn_key = profiler.begin(stream, "ffn_key");
    linear_orig_layout_launch(stream, path, LinearGroup::FfnKey, rows, C, F, mixed, w.ffn_key_w, lt_workspace.p, lt_workspace.n, hid);
    miss_add(4, mixed, hid);
    profiler.end(stream, profile_ffn_key);
    if (weights.cmix_stats.enabled && T == 1) {
      rwkv7_cmix_stats_relu2_launch(
          stream, rows, F, hid, weights.cmix_stats.nonzero.p + layer,
          weights.cmix_stats.total.p + layer, weights.cmix_stats.max_bits.p + layer);
    }
    const int layer_sparse_max_rows =
        layer < static_cast<int>(weights.cmix_sparse_max_rows_by_layer.size())
            ? weights.cmix_sparse_max_rows_by_layer[static_cast<std::size_t>(layer)]
            : weights.cmix_sparse_max_rows;
    CmixMode cmix_mode = w.ffn_value_w->is_asym() ? CmixMode::Dense : path.cmix;
    if (run.cmix_sparse != "off" && cmix_mode == CmixMode::Dense &&
        w.ffn_value_w->is_int8() && C >= 4096 && rows <= layer_sparse_max_rows) {
      cmix_mode = CmixMode::NoFcRows2;
    }
    const int profile_ffn_value = profiler.begin(stream, "ffn_value");
    if (cmix_mode == CmixMode::NoFcOne) {
      if (w.ffn_value_w->is_int8()) {
        rwkv7_cmix_sparse_down_relu_one_i8_launch(
            stream, C, F, hid, w.ffn_value_w->i8.p,
            reinterpret_cast<const half*>(w.ffn_value_w->scale.p), cmix_out);
      } else {
        rwkv7_cmix_sparse_down_relu_one_launch(stream, C, F, hid, hp(w.ffn_value_w), cmix_out);
      }
    } else if (cmix_mode == CmixMode::NoFcRows2) {
      if (rows >= 8) {
        if (w.ffn_value_w->is_int8()) {
          rwkv7_cmix_sparse_down_relu_rows_t512_i8_launch(
              stream, B, T, C, F, hid, w.ffn_value_w->i8.p,
              reinterpret_cast<const half*>(w.ffn_value_w->scale.p), cmix_out);
        } else {
          rwkv7_cmix_sparse_down_relu_rows_t512_launch(stream, B, T, C, F, hid, hp(w.ffn_value_w), cmix_out);
        }
      } else {
        if (w.ffn_value_w->is_int8()) {
          rwkv7_cmix_sparse_down_relu_rows_i8_launch(
              stream, B, T, C, F, hid, w.ffn_value_w->i8.p,
              reinterpret_cast<const half*>(w.ffn_value_w->scale.p), cmix_out);
        } else {
          rwkv7_cmix_sparse_down_relu_rows_launch(stream, B, T, C, F, hid, hp(w.ffn_value_w), cmix_out);
        }
      }
    } else {
      rwkv7_relu_square_launch(stream, hid, hid, static_cast<long long>(rows) * F);
      if (w.ffn_value_w->is_int8()) {
        rwkv7_w8a16_linear_launch(
            stream, rows, F, C, hid, w.ffn_value_w->i8.p,
            reinterpret_cast<const half*>(w.ffn_value_w->scale.p),
            w.ffn_value_w->i8_packed ? W8BLayout::PackedNK
                                     : (w.ffn_value_w->i8_transposed ? W8BLayout::KN : W8BLayout::NK),
            cmix_out, lt_workspace.p, lt_workspace.n);
      } else if (w.ffn_value_w->is_asym()) {
        rwkv7_asym_linear_launch(stream, rows, F, C, hid, w.ffn_value_w->planes.p,
            reinterpret_cast<const half2*>(w.ffn_value_w->scale.p), cmix_out,
            w.ffn_value_w->quant_bits, lt_workspace.p, lt_workspace.n);
      } else {
        rwkv7_v3a_linear_f16_launch(stream, rows, F, C, hid, hp(w.ffn_value_w), cmix_out);
      }
    }
    // Dense mode squared `hid` in place above; sparse modes left it raw.
    miss_add(5, hid, cmix_out, cmix_mode != CmixMode::Dense);
    profiler.end(stream, profile_ffn_value);

    if (layer + 1 < dims.layers) {
      const LayerWeights& next = weights.layers[layer + 1];
      if (T == 1 && (C != 4096 || B < 512)) {
        half* next_shift0 = state.shift.p + static_cast<std::size_t>(layer + 1) * 2 * S * C;
        const int profile_next_mix = profiler.begin(stream, "layer_norm_tmix_mix6");
        rwkv7_v3a_add_layer_norm_tmix_mix6_f16_launch(
            stream, rows, C, x_after_att, cmix_out, next_shift0, hp(next.ln1_w), hp(next.ln1_b),
            hp(next.att_x_r), hp(next.att_x_w), hp(next.att_x_k), hp(next.att_x_v), hp(next.att_x_a), hp(next.att_x_g),
            x_next, xr, xw, xk, xv, xa, xg, kLnEps);
        profiler.end(stream, profile_next_mix);
        xx_next = x_next;
        pre_mix_ready = true;
      } else {
        const int profile_next_ln = profiler.begin(stream, "layer_norm_next");
        rwkv7_v3a_add_layer_norm_f16_launch(stream, rows, C, x_after_att, cmix_out, hp(next.ln1_w), hp(next.ln1_b), x_next, xx_next, kLnEps);
        profiler.end(stream, profile_next_ln);
      }
      std::swap(x_cur, x_next);
      std::swap(xx_cur, xx_next);
    } else {
      const int profile_last_ln = profiler.begin(stream, "layer_norm_last");
      rwkv7_v3a_add_last_layer_norm_f16_launch(
          stream, B, T, C, x_after_att, cmix_out, hp(weights.ln_out_w), hp(weights.ln_out_b), final_x, kLnEps);
      profiler.end(stream, profile_last_ln);
    }
    check_cuda(cudaGetLastError(), "launch backend layer");
  }

  const int profile_advance = profiler.begin(stream, "advance_elapsed");
  rwkv7_v3a_advance_i32_launch(stream, state.elapsed.p, T, B);
  profiler.end(stream, profile_advance);
  if (embed_in != nullptr && embed_in->d_hidden_out != nullptr) {
    check_cuda(
        cudaMemcpyAsync(
            embed_in->d_hidden_out,
            final_x,
            static_cast<std::size_t>(output_rows) * C * sizeof(half),
            cudaMemcpyDeviceToDevice,
            stream),
        "copy backend hidden out");
  }
  PathConfig head_path;
  head_path.rows = output_rows;
  head_path.use_batched_rkv = false;
  head_path.cmix = CmixMode::Dense;
  const int profile_head = profiler.begin(stream, "head");
  linear_orig_layout_launch(
      stream,
      head_path,
      LinearGroup::Head,
      output_rows,
      C,
      V,
      final_x,
      weights.head_w,
      lt_workspace.p,
      lt_workspace.n,
      logits_f16);
  profiler.end(stream, profile_head);
  check_cuda(cudaGetLastError(), "launch backend head");
  out.rows = output_rows;
  out.vocab_size = V;
  out.values.resize(static_cast<std::size_t>(output_rows) * V, "alloc backend logits f32");
  const int profile_logits = profiler.begin(stream, "f16_to_f32_logits");
  rwkv7_v4_f16_to_f32_launch(stream, logits_f16, out.values.p,
                             static_cast<std::size_t>(output_rows) * V);
  profiler.end(stream, profile_logits);
  check_cuda(cudaGetLastError(), "launch backend logits f16->f32");
  check_cuda(cudaStreamSynchronize(stream), "sync backend stream");
  profiler.report();
}

// Moves many small device regions (state/logits/sampler rows) in one launch.
// Each block owns one descriptor; gridDim.y blocks split a large region.
__global__ void device_copies_kernel(const DeviceCopy* copies) {
  const DeviceCopy copy = copies[blockIdx.x];
  const auto src = reinterpret_cast<std::uintptr_t>(copy.src);
  const auto dst = reinterpret_cast<std::uintptr_t>(copy.dst);
  const std::size_t first = static_cast<std::size_t>(blockIdx.y) * blockDim.x + threadIdx.x;
  const std::size_t step = static_cast<std::size_t>(gridDim.y) * blockDim.x;
  if (((src | dst | copy.bytes) & 15) == 0) {
    const std::size_t words = copy.bytes / 16;
    auto* out = reinterpret_cast<uint4*>(copy.dst);
    const auto* in = reinterpret_cast<const uint4*>(copy.src);
    for (std::size_t i = first; i < words; i += step) out[i] = in ? in[i] : make_uint4(0, 0, 0, 0);
  } else if (((src | dst | copy.bytes) & 3) == 0) {
    const std::size_t words = copy.bytes / 4;
    auto* out = reinterpret_cast<std::uint32_t*>(copy.dst);
    const auto* in = reinterpret_cast<const std::uint32_t*>(copy.src);
    for (std::size_t i = first; i < words; i += step) out[i] = in ? in[i] : 0u;
  } else {
    auto* out = reinterpret_cast<unsigned char*>(copy.dst);
    const auto* in = reinterpret_cast<const unsigned char*>(copy.src);
    for (std::size_t i = first; i < copy.bytes; i += step) out[i] = in ? in[i] : 0;
  }
}

void launch_device_copies(cudaStream_t stream, const DeviceCopy* copies, int count) {
  device_copies_kernel<<<dim3(static_cast<unsigned>(count), 8), 256, 0, stream>>>(copies);
  check_cuda(cudaGetLastError(), "launch device copies");
}

}  // namespace

struct ModelBackend::Impl {
  explicit Impl(std::string path, bool use_wkv32_, bool chunk_load_, std::string cmix_sparse_,
                std::string tune_cache_, bool retune_, std::string tune_cache_directory_)
      : model_path(std::move(path)),
        model_name(basename_without_extension(model_path)),
        use_wkv32(use_wkv32_),
        chunk_load(chunk_load_),
        cmix_sparse(std::move(cmix_sparse_)),
        tune_cache(std::move(tune_cache_)),
        retune(retune_),
        tune_cache_directory(std::move(tune_cache_directory_)),
        weights(load_backend_weights(model_path, chunk_load)) {
    configure_w8a16_tuning(weights, model_path, tune_cache, tune_cache_directory, retune);
    check_cuda(cudaGetDevice(&device), "query backend device");
    // Hash the base model off the request path so the first adapter request
    // does not wait for it; failures surface again on first adapter use.
    fingerprint_job = std::async(std::launch::async, [this] {
      try {
        fingerprint();
      } catch (...) {
      }
    });
  }

  ~Impl() {
    if (copy_stream != nullptr) cudaStreamDestroy(copy_stream);
    if (copy_ready != nullptr) cudaEventDestroy(copy_ready);
    if (!weights.cmix_stats.enabled) return;
    std::vector<unsigned long long> nonzero(weights.dims.layers);
    std::vector<unsigned long long> total(weights.dims.layers);
    std::vector<unsigned int> max_bits(weights.dims.layers);
    check_cuda(cudaMemcpy(nonzero.data(), weights.cmix_stats.nonzero.p,
                          nonzero.size() * sizeof(nonzero.front()), cudaMemcpyDeviceToHost),
               "copy cmix stats nonzero");
    check_cuda(cudaMemcpy(total.data(), weights.cmix_stats.total.p,
                          total.size() * sizeof(total.front()), cudaMemcpyDeviceToHost),
               "copy cmix stats total");
    check_cuda(cudaMemcpy(max_bits.data(), weights.cmix_stats.max_bits.p,
                          max_bits.size() * sizeof(max_bits.front()), cudaMemcpyDeviceToHost),
               "copy cmix stats max");
    std::cout << "cmix_stats_begin\n";
    for (int layer = 0; layer < weights.dims.layers; ++layer) {
      const double ratio = total[layer] == 0
                               ? 0.0
                               : static_cast<double>(nonzero[layer]) / static_cast<double>(total[layer]);
      float max_relu2 = 0.0f;
      std::memcpy(&max_relu2, &max_bits[layer], sizeof(max_relu2));
      std::cout << "cmix_stats layer=" << layer
                << " decode_steps=" << (weights.dims.ffn == 0 ? 0 : total[layer] / weights.dims.ffn)
                << " nonzero=" << nonzero[layer]
                << " total=" << total[layer]
                << " ratio=" << ratio
                << " max_relu2=" << max_relu2;
      const GpuTensor* value = weights.layers[static_cast<std::size_t>(layer)].ffn_value_w;
      if (value != nullptr && value->is_int8() && value->scale.n > 0) {
        std::vector<std::uint16_t> scales(value->scale.n);
        check_cuda(cudaMemcpy(scales.data(), value->scale.p,
                              scales.size() * sizeof(scales.front()), cudaMemcpyDeviceToHost),
                   "copy cmix stats scales");
        float min_scale = std::numeric_limits<float>::infinity();
        for (std::uint16_t bits : scales) {
          min_scale = std::min(min_scale, __half2float(*reinterpret_cast<const half*>(&bits)));
        }
        const double average_nnz = ratio * weights.dims.ffn;
        const double overflow_est = min_scale > 0.0f
                                        ? static_cast<double>(max_relu2) * average_nnz * 127.0 / min_scale
                                        : std::numeric_limits<double>::infinity();
        std::cout << " scale_min=" << min_scale << " overflow_est=" << overflow_est;
      }
      std::cout << "\n";
    }
    std::cout << "cmix_stats_end\n";
  }

  // Base digest is only needed to bind adapters; hashing a multi-GiB model at
  // startup would delay every server, so compute it on first adapter use.
  const std::string& fingerprint() const {
    std::call_once(fingerprint_once, [this] {
      fingerprint_value = llm_infer::is_quantized_archive(model_path)
                              ? rwkv7_miss::source_fingerprint(model_path)
                              : rwkv7_miss::fingerprint_file(model_path);
    });
    return fingerprint_value;
  }
  // Lazy GPU raw embedding table: zero VRAM/startup cost for text-only callers.
  const half* ensure_raw_emb_gpu() const {
    std::call_once(raw_emb_once, [this] {
      check_cuda(cudaSetDevice(device), "select raw emb device");
      load_raw_emb_f16_gpu(model_path, weights.dims, raw_emb_f16);
    });
    return raw_emb_f16.p;
  }

  mutable std::once_flag fingerprint_once;
  mutable std::once_flag raw_emb_once;
  mutable DeviceBuffer<half> raw_emb_f16;
  int device = 0;
  mutable std::string fingerprint_value;
  const std::string runtime_identity = rwkv7_miss::new_runtime_identity();
  std::string model_path;
  std::string model_name;
  bool use_wkv32 = false;
  bool chunk_load = false;
  std::string cmix_sparse = "no-fc";
  std::string tune_cache;
  bool retune = false;
  std::string tune_cache_directory;
  CudaWeights weights;
  std::mutex copy_mutex;
  cudaStream_t copy_stream = nullptr;
  cudaEvent_t copy_ready = nullptr;
  DeviceBuffer<unsigned char> copy_descriptors;
  // Last member: destroyed first, joining the hash before its inputs go.
  std::future<void> fingerprint_job;
};

ModelBackend::ModelBackend(std::string model_path, bool use_wkv32, bool chunk_load, std::string cmix_sparse,
                           std::string tune_cache, bool retune, std::string tune_cache_directory)
    : impl_(std::make_unique<Impl>(std::move(model_path), use_wkv32, chunk_load,
                                   std::move(cmix_sparse), std::move(tune_cache), retune,
                                   std::move(tune_cache_directory))) {}

ModelBackend::~ModelBackend() = default;

ModelBackend::ModelBackend(ModelBackend&&) noexcept = default;

ModelBackend& ModelBackend::operator=(ModelBackend&&) noexcept = default;

GenerationState ModelBackend::create_state(int batch_size) const {
  if (batch_size <= 0) {
    throw std::runtime_error("batch_size must be positive");
  }
  GenerationState state;
  state.batch_size = batch_size;
  state.wkv32 = impl_->use_wkv32;
  const auto& dims = impl_->weights.dims;
  const std::size_t shift_elems = static_cast<std::size_t>(dims.layers) * 2 * batch_size * dims.channels;
  const std::size_t state_elems =
      static_cast<std::size_t>(dims.layers) * batch_size * dims.heads * dims.head_size * dims.head_size;
  state.shift.resize(shift_elems, "alloc backend shift state");
  if (impl_->use_wkv32) {
    state.wkv_state32.resize(state_elems, "alloc backend wkv32 state");
  } else {
    state.wkv_state.resize(state_elems, "alloc backend wkv state");
  }
  state.elapsed.resize(batch_size, "alloc backend elapsed");
  state.shift.zero("zero backend shift");
  if (impl_->use_wkv32) {
    check_cuda(cudaMemset(state.wkv_state32.p, 0, state.wkv_state32.n * sizeof(float)), "zero backend wkv32");
  } else {
    state.wkv_state.zero("zero backend wkv");
  }
  check_cuda(cudaMemset(state.elapsed.p, 0, static_cast<std::size_t>(batch_size) * sizeof(int)), "zero backend elapsed");
  check_cuda(cudaDeviceSynchronize(), "sync backend state init");
  return state;
}

GenerationState ModelBackend::load_state_from_pth(const std::string& path, int batch_size) const {
  if (batch_size <= 0) {
    throw std::runtime_error("batch_size must be positive");
  }
  auto state = create_state(batch_size);
  state.initial_state_identity = rwkv7_miss::fingerprint_file(path);
  auto archive = llm_infer::PthArchive::open(path);
  if (!archive.ok()) {
    throw std::runtime_error("failed to open state PTH: " + archive.status().message());
  }
  auto records = llm_infer::parse_pth_tensor_records(archive.value());
  if (!records.ok()) {
    throw std::runtime_error("failed to parse state PTH: " + records.status().message());
  }

  const auto& dims = impl_->weights.dims;
  const std::size_t lane_elems = static_cast<std::size_t>(dims.heads) * dims.head_size * dims.head_size;
  std::vector<bool> loaded(static_cast<std::size_t>(dims.layers), false);
  for (const auto& record : records.value()) {
    constexpr const char* prefix = "blocks.";
    constexpr const char* suffix = ".att.time_state";
    if (record.name.rfind(prefix, 0) != 0 || record.name.size() <= std::strlen(prefix) + std::strlen(suffix) ||
        record.name.compare(record.name.size() - std::strlen(suffix), std::strlen(suffix), suffix) != 0) {
      continue;
    }
    const auto layer_text = record.name.substr(std::strlen(prefix),
                                                record.name.size() - std::strlen(prefix) - std::strlen(suffix));
    char* end = nullptr;
    const long layer = std::strtol(layer_text.c_str(), &end, 10);
    if (end == layer_text.c_str() || *end != '\0' || layer < 0 || layer >= dims.layers) {
      throw std::runtime_error("invalid state tensor name: " + record.name);
    }
    if ((record.dtype != llm_infer::TensorDType::kBFloat16 &&
         record.dtype != llm_infer::TensorDType::kFloat32) ||
        record.shape != std::vector<std::int64_t>{dims.heads, dims.head_size, dims.head_size}) {
      throw std::runtime_error("invalid shape or dtype for state tensor: " + record.name);
    }
    if (loaded[static_cast<std::size_t>(layer)]) {
      throw std::runtime_error("duplicate state tensor: " + record.name);
    }
    auto tensor = llm_infer::load_tensor_select(
        archive.value(), record, false, !impl_->use_wkv32, impl_->use_wkv32);
    if (!tensor.ok()) {
      throw std::runtime_error("failed to load state tensor " + record.name + ": " + tensor.status().message());
    }
    const auto& values = tensor.value();
    if (impl_->use_wkv32) {
      const auto runtime_values = transpose_time_state_for_runtime(
          values.values, dims.heads, dims.head_size);
      for (int batch = 0; batch < batch_size; ++batch) {
        const std::size_t offset =
            (static_cast<std::size_t>(layer) * batch_size + static_cast<std::size_t>(batch)) * lane_elems;
        const auto err = cudaMemcpy(
            state.wkv_state32.p + offset, runtime_values.data(),
            lane_elems * sizeof(float), cudaMemcpyHostToDevice);
        if (err != cudaSuccess) {
          throw std::runtime_error("failed to copy state tensor " + record.name + " to device: " + cudaGetErrorString(err));
        }
      }
    } else {
      const auto runtime_values = transpose_time_state_for_runtime(
          values.values_f16, dims.heads, dims.head_size);
      for (int batch = 0; batch < batch_size; ++batch) {
        const std::size_t offset =
            (static_cast<std::size_t>(layer) * batch_size + static_cast<std::size_t>(batch)) * lane_elems;
        const auto err = cudaMemcpy(
            state.wkv_state.p + offset, runtime_values.data(),
            lane_elems * sizeof(std::uint16_t), cudaMemcpyHostToDevice);
        if (err != cudaSuccess) {
          throw std::runtime_error("failed to copy state tensor " + record.name + " to device: " + cudaGetErrorString(err));
        }
      }
    }
    loaded[static_cast<std::size_t>(layer)] = true;
  }
  for (int layer = 0; layer < dims.layers; ++layer) {
    if (!loaded[static_cast<std::size_t>(layer)]) {
      throw std::runtime_error("state PTH is missing blocks." + std::to_string(layer) + ".att.time_state");
    }
  }
  const auto err = cudaDeviceSynchronize();
  if (err != cudaSuccess) {
    throw std::runtime_error("failed to synchronize state upload: " + std::string(cudaGetErrorString(err)));
  }
  return state;
}

void ModelBackend::prepare_adapter(GenerationState& state) const {
  if (!state.adapter) {
    state.adapter_gpu.reset();
    return;
  }
  if (state.adapter_gpu) return;
  validate_adapter_dims(*state.adapter, impl_->weights.dims);
  if (state.adapter->package->base != impl_->fingerprint())
    throw std::runtime_error("adapter base fingerprint mismatch");
  check_cuda(cudaSetDevice(impl_->device), "select adapter device");
  state.adapter_gpu = rwkv7_miss::adapter_cache().acquire(*state.adapter, &state.adapter_cold);
  if (state.adapter_cold) state.adapter_h2d_ms = state.adapter_gpu->h2d_ms;
}

void ModelBackend::forward_prefill(
    const std::vector<std::vector<int64_t>>& token_batches,
    GenerationState& state,
    DeviceLogits& logits) const {
  if (state.request_started == std::chrono::steady_clock::time_point{})
    state.request_started = std::chrono::steady_clock::now();
  const auto key = rwkv7_miss::effective_model_key(
      impl_->runtime_identity, state.adapter.get(),
      state.initial_state_identity, state.wkv32);
  if (state.advanced && state.effective_key != key)
    throw std::runtime_error(
        "incompatible model/adapter/initial-state cache identity");
  if (state.adapter && !state.adapter_gpu) prepare_adapter(state);
  state.effective_key = key;
  state.advanced = true;
  state.adapter_identity =
      state.adapter ? state.adapter->identity : std::string{};
  run_backend_forward(impl_->weights, token_batches, impl_->use_wkv32, impl_->cmix_sparse, state, logits);
}

void ModelBackend::forward_decode(
    const std::vector<int64_t>& token_batch,
    GenerationState& state,
    DeviceLogits& logits) const {
  std::vector<std::vector<int64_t>> batch;
  batch.reserve(token_batch.size());
  for (int64_t token : token_batch) {
    batch.push_back({token});
  }
  if (state.request_started == std::chrono::steady_clock::time_point{})
    state.request_started = std::chrono::steady_clock::now();
  const auto key = rwkv7_miss::effective_model_key(
      impl_->runtime_identity, state.adapter.get(),
      state.initial_state_identity, state.wkv32);
  if (state.advanced && state.effective_key != key)
    throw std::runtime_error(
        "incompatible model/adapter/initial-state cache identity");
  if (state.adapter && !state.adapter_gpu) prepare_adapter(state);
  state.effective_key = key;
  state.advanced = true;
  state.adapter_identity =
      state.adapter ? state.adapter->identity : std::string{};
  run_backend_forward(impl_->weights, batch, impl_->use_wkv32, impl_->cmix_sparse, state, logits);
}

void ModelBackend::copy_state_slice(
    const GenerationState& src,
    int src_offset,
    GenerationState& dst,
    int dst_offset,
    int count) const {
  if (src_offset < 0 || dst_offset < 0 || count <= 0) {
    throw std::runtime_error("invalid backend state slice range");
  }
  if (src.batch_size <= 0 || dst.batch_size <= 0) {
    throw std::runtime_error("state slice requires non-empty source and destination");
  }
  if (src.wkv32 != dst.wkv32 || src.wkv32 != impl_->use_wkv32) {
    throw std::runtime_error("state slice wkv precision mismatch");
  }
  if (src_offset + count > src.batch_size || dst_offset + count > dst.batch_size) {
    throw std::runtime_error("state slice range exceeds batch size");
  }

  if (dst.advanced && (src.effective_key != dst.effective_key ||
                       src.adapter_identity != dst.adapter_identity))
    throw std::runtime_error("cannot copy incompatible adapter state");
  // Host-staged states (prompt/session cache) carry no GPU lease; keep the
  // destination's lease for the same adapter so the decode loop never has to
  // re-acquire it on the scheduler thread.
  if (src.adapter_gpu || src.adapter_identity != dst.adapter_identity)
    dst.adapter_gpu = src.adapter_gpu;
  dst.adapter = src.adapter;
  dst.effective_key = src.effective_key;
  dst.adapter_identity = src.adapter_identity;
  dst.initial_state_identity = src.initial_state_identity;
  dst.advanced = src.advanced;
  if (&src == &dst && src_offset == dst_offset) return;
  if (&src != &dst || src_offset + count <= dst_offset || dst_offset + count <= src_offset) {
    const auto& dims = impl_->weights.dims;
    rwkv7_v4_copy_state_slice_launch(
        nullptr, dims.layers, state_row_stride(src), src_offset,
        state_row_stride(dst), dst_offset, count,
        static_cast<std::size_t>(dims.channels),
        static_cast<std::size_t>(dims.heads) * dims.head_size * dims.head_size,
        src.shift.p, dst.shift.p,
        impl_->use_wkv32 ? nullptr : src.wkv_state.p,
        impl_->use_wkv32 ? nullptr : dst.wkv_state.p,
        impl_->use_wkv32 ? src.wkv_state32.p : nullptr,
        impl_->use_wkv32 ? dst.wkv_state32.p : nullptr,
        src.elapsed.p, dst.elapsed.p);
    check_cuda(cudaGetLastError(), "launch copy backend state slice");
    check_cuda(cudaStreamSynchronize(nullptr), "sync copy backend state slice");
    return;
  }
  std::vector<DeviceCopy> copies;
  for (int row = 0; row < count; ++row) {
    append_state_row_copies(src, src_offset + row, dst, dst_offset + row, copies);
  }
  run_device_copies({copies});
}

void ModelBackend::append_state_row_copies(
    const GenerationState& src, int src_row,
    GenerationState& dst, int dst_row,
    std::vector<DeviceCopy>& out) const {
  // Slots are bounded by capacity: a packed group fills spare slots before
  // its live row count grows to include them.
  if (src_row < 0 || dst_row < 0 || src_row >= state_row_stride(src) ||
      dst_row >= state_row_stride(dst)) {
    throw std::runtime_error("state row copy exceeds row capacity");
  }
  if (src.wkv32 != dst.wkv32 || src.wkv32 != impl_->use_wkv32) {
    throw std::runtime_error("state row copy wkv precision mismatch");
  }
  const auto& dims = impl_->weights.dims;
  const std::size_t C = static_cast<std::size_t>(dims.channels);
  const std::size_t lane = static_cast<std::size_t>(dims.heads) * dims.head_size * dims.head_size;
  const std::size_t src_stride = static_cast<std::size_t>(state_row_stride(src));
  const std::size_t dst_stride = static_cast<std::size_t>(state_row_stride(dst));
  for (int layer = 0; layer < dims.layers; ++layer) {
    const std::size_t L = static_cast<std::size_t>(layer);
    for (std::size_t half_index = 0; half_index < 2; ++half_index) {
      out.push_back({src.shift.p + ((L * 2 + half_index) * src_stride + src_row) * C,
                     dst.shift.p + ((L * 2 + half_index) * dst_stride + dst_row) * C,
                     C * sizeof(half)});
    }
    if (impl_->use_wkv32) {
      out.push_back({src.wkv_state32.p + (L * src_stride + src_row) * lane,
                     dst.wkv_state32.p + (L * dst_stride + dst_row) * lane, lane * sizeof(float)});
    } else {
      out.push_back({src.wkv_state.p + (L * src_stride + src_row) * lane,
                     dst.wkv_state.p + (L * dst_stride + dst_row) * lane, lane * sizeof(half)});
    }
  }
  out.push_back({src.elapsed.p + src_row, dst.elapsed.p + dst_row, sizeof(int)});
}

void ModelBackend::run_device_copies(const std::vector<std::vector<DeviceCopy>>& phases) const {
  std::size_t total = 0;
  for (const auto& phase : phases) total += phase.size();
  if (total == 0) return;
  std::lock_guard<std::mutex> lock(impl_->copy_mutex);
  check_cuda(cudaSetDevice(impl_->device), "select copy device");
  if (impl_->copy_stream == nullptr) {
    check_cuda(cudaStreamCreateWithFlags(&impl_->copy_stream, cudaStreamNonBlocking), "create copy stream");
    check_cuda(cudaEventCreateWithFlags(&impl_->copy_ready, cudaEventDisableTiming), "create copy event");
  }
  // Callers' buffers may still be written by legacy-stream work (memsets,
  // sampler kernels); order the copies after it like cudaMemcpy did.
  check_cuda(cudaEventRecord(impl_->copy_ready, 0), "record legacy stream");
  check_cuda(cudaStreamWaitEvent(impl_->copy_stream, impl_->copy_ready, 0), "order device copies");
  std::vector<DeviceCopy> flat;
  flat.reserve(total);
  for (const auto& phase : phases) flat.insert(flat.end(), phase.begin(), phase.end());
  impl_->copy_descriptors.resize(flat.size() * sizeof(DeviceCopy), "alloc copy descriptors");
  check_cuda(cudaMemcpyAsync(impl_->copy_descriptors.p, flat.data(), flat.size() * sizeof(DeviceCopy),
                             cudaMemcpyHostToDevice, impl_->copy_stream),
             "upload copy descriptors");
  const auto* descriptors = reinterpret_cast<const DeviceCopy*>(impl_->copy_descriptors.p);
  std::size_t offset = 0;
  for (const auto& phase : phases) {
    if (!phase.empty()) {
      launch_device_copies(impl_->copy_stream, descriptors + offset, static_cast<int>(phase.size()));
      offset += phase.size();
    }
  }
  check_cuda(cudaStreamSynchronize(impl_->copy_stream), "sync device copies");
}

void ModelBackend::copy_logits_slice(
    const DeviceLogits& src,
    int src_offset,
    DeviceLogits& dst,
    int dst_offset,
    int count) const {
  if (src_offset < 0 || dst_offset < 0 || count <= 0) {
    throw std::runtime_error("invalid backend logits slice range");
  }
  if (src.rows <= 0 || src.vocab_size <= 0 || src.values.p == nullptr) {
    throw std::runtime_error("logits slice requires non-empty source");
  }
  if (dst.rows <= 0 || dst.vocab_size != src.vocab_size || dst.values.p == nullptr) {
    throw std::runtime_error("logits slice destination shape mismatch");
  }
  if (src_offset + count > src.rows || dst_offset + count > dst.rows) {
    throw std::runtime_error("logits slice range exceeds row count");
  }

  check_cuda(
      cudaMemcpy(
          dst.values.p + static_cast<std::size_t>(dst_offset) * dst.vocab_size,
          src.values.p + static_cast<std::size_t>(src_offset) * src.vocab_size,
          static_cast<std::size_t>(count) * src.vocab_size * sizeof(float),
          cudaMemcpyDeviceToDevice),
      "copy backend logits slice");
}

PrefillCapacity ModelBackend::query_prefill_capacity(int prefill_chunk_size) const {
  if (prefill_chunk_size <= 0) {
    throw std::runtime_error("prefill chunk size must be positive");
  }

  PrefillCapacity capacity;
  check_cuda(
      cudaMemGetInfo(&capacity.free_vram_bytes, &capacity.total_vram_bytes),
      "query prefill CUDA memory");

  const auto& dims = impl_->weights.dims;
  const std::size_t layers = static_cast<std::size_t>(dims.layers);
  const std::size_t channels = static_cast<std::size_t>(dims.channels);
  const std::size_t heads = static_cast<std::size_t>(dims.heads);
  const std::size_t head_size = static_cast<std::size_t>(dims.head_size);
  const std::size_t vocab = static_cast<std::size_t>(dims.vocab);
  const std::size_t ffn = static_cast<std::size_t>(dims.ffn);
  const std::size_t tokens = static_cast<std::size_t>(prefill_chunk_size);

  const std::size_t shift_bytes = layers * 2 * channels * sizeof(half);
  const std::size_t wkv_bytes =
      layers * heads * head_size * head_size *
      (impl_->use_wkv32 ? sizeof(float) : sizeof(half));
  const std::size_t state_bytes = shift_bytes + wkv_bytes + sizeof(int);

  // Match the peak allocations in run_backend_forward for one batch lane.
  const std::size_t arena_half_elements =
      tokens * channels * 21 + channels + tokens * ffn +
      tokens * static_cast<std::size_t>(kLowrankMax) * 4 + vocab;
  const std::size_t arena_bytes = arena_half_elements * sizeof(half);
  const std::size_t logits_bytes = vocab * sizeof(float);
  capacity.bytes_per_batch = state_bytes + arena_bytes + logits_bytes;

  constexpr std::size_t kMinimumReserveBytes = static_cast<std::size_t>(512) << 20;
  constexpr std::size_t kCublasLtWorkspaceBytes = static_cast<std::size_t>(128) << 20;
  capacity.reserve_vram_bytes = std::max(kMinimumReserveBytes, capacity.free_vram_bytes / 10);
  const std::size_t unavailable = capacity.reserve_vram_bytes + kCublasLtWorkspaceBytes;
  const std::size_t usable = capacity.free_vram_bytes > unavailable
      ? capacity.free_vram_bytes - unavailable
      : 0;
  const std::size_t max_batch = capacity.bytes_per_batch > 0
      ? usable / capacity.bytes_per_batch
      : 0;
  capacity.max_batch_size = static_cast<int>(
      std::min<std::size_t>(max_batch, static_cast<std::size_t>(std::numeric_limits<int>::max())));
  return capacity;
}

int ModelBackend::vocab_size() const {
  return impl_->weights.dims.vocab;
}

int ModelBackend::hidden_size() const {
  return impl_->weights.dims.channels;
}

int ModelBackend::num_layers() const {
  return impl_->weights.dims.layers;
}

const half* ModelBackend::raw_embedding_table_gpu() const {
  return impl_->ensure_raw_emb_gpu();
}

const half* ModelBackend::ln0_weight_gpu() const {
  if (impl_->weights.layers.empty() || !impl_->weights.layers[0].ln0_w) {
    throw std::runtime_error("blocks.0.ln0.weight is not loaded");
  }
  return hp(impl_->weights.layers[0].ln0_w);
}

const half* ModelBackend::ln0_bias_gpu() const {
  if (impl_->weights.layers.empty() || !impl_->weights.layers[0].ln0_b) {
    throw std::runtime_error("blocks.0.ln0.bias is not loaded");
  }
  return hp(impl_->weights.layers[0].ln0_b);
}

void ModelBackend::forward_embeds(
    const half* d_embeds,
    int batch_size,
    int seq_len,
    bool apply_ln0,
    GenerationState& state,
    DeviceLogits& logits,
    half* d_hidden_out,
    cudaStream_t stream) const {
  if (state.request_started == std::chrono::steady_clock::time_point{})
    state.request_started = std::chrono::steady_clock::now();
  const auto key = rwkv7_miss::effective_model_key(
      impl_->runtime_identity, state.adapter.get(),
      state.initial_state_identity, state.wkv32);
  if (state.advanced && state.effective_key != key)
    throw std::runtime_error(
        "incompatible model/adapter/initial-state cache identity");
  if (state.adapter && !state.adapter_gpu) prepare_adapter(state);
  state.effective_key = key;
  state.advanced = true;
  state.adapter_identity =
      state.adapter ? state.adapter->identity : std::string{};
  ForwardEmbedInput embed_in;
  embed_in.d_embeds = d_embeds;
  embed_in.B = batch_size;
  embed_in.T = seq_len;
  embed_in.apply_ln0 = apply_ln0;
  embed_in.d_hidden_out = d_hidden_out;
  embed_in.stream = stream;
  run_backend_forward(
      impl_->weights, {}, impl_->use_wkv32, impl_->cmix_sparse, state, logits, &embed_in);
}

const std::string& ModelBackend::model_path() const {
  return impl_->model_path;
}

std::string ModelBackend::runtime_identity() const {
  return impl_->runtime_identity + (impl_->use_wkv32 ? ":fp32" : ":fp16");
}

const std::string& ModelBackend::model_name() const {
  return impl_->model_name;
}

}  // namespace rwkv7_server

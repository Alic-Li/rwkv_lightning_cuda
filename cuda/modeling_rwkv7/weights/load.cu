#include "pinned_host_buffer.hpp"
#include "weights.hpp"
#include "rwkv7_fast_v4_kernels.cuh"
#include "rwkv_quantized.hpp"
#include "rwkv/io/pth_archive.hpp"
#include "rwkv/io/pth_tensor.hpp"

namespace rwkv7_server::modeling {

constexpr std::size_t kWeightLoadChunkBytes = 32u << 20;
constexpr int kChunkLoadLayerBatch = 4;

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

static RawBf16TensorView raw_bf16_tensor_view(const llm_infer::PthArchive& archive, const llm_infer::TensorRecord& rec) {
  const TensorStorageSource source = tensor_storage_source(archive, rec);
  auto view = archive.stored_entry_view(*source.entry);
  require_result(view.ok(), view.status().message());
  return {
      reinterpret_cast<const std::uint16_t*>(view.value().data + source.byte_offset),
      source.elems};
}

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

namespace {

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

}  // namespace

const GpuTensor* CudaWeights::optional(const std::string& key) const {
  auto it = tensors.find(key);
  return it == tensors.end() ? nullptr : it->second.get();
}

const GpuTensor* CudaWeights::require(const std::string& key) const {
  const GpuTensor* t = optional(key);
  if (!t) {
    std::cerr << "error: tensor view missing: " << key << std::endl;
    std::exit(1);
  }
  return t;
}

GpuTensor* CudaWeights::require_mutable(const std::string& key) {
  auto it = tensors.find(key);
  if (it == tensors.end()) {
    std::cerr << "error: mutable tensor view missing: " << key << std::endl;
    std::exit(1);
  }
  return it->second.get();
}

bool CudaWeights::allocate(
    const std::unordered_map<std::string, const llm_infer::TensorRecord*>& by_name,
    const std::string& key,
    bool required) {
  auto tensor = allocate_tensor_f16_like_v3a(by_name, key, required);
  if (!tensor) return false;
  tensors.emplace(key, std::move(tensor));
  if (!required) ++optional_loaded;
  return true;
}

void CudaWeights::upload(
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

void CudaWeights::load(
    const llm_infer::PthArchive& archive,
    const std::unordered_map<std::string, const llm_infer::TensorRecord*>& by_name,
    const std::string& key,
    bool required,
    WeightLoadPipeline& pipeline) {
  if (!allocate(by_name, key, required)) return;
  upload(archive, by_name, key, pipeline);
}

void CudaWeights::allocate_t_copy(const std::string& key) {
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

void CudaWeights::launch_t_copy(const std::string& key) {
  const GpuTensor* src = require(key);
  const GpuTensor* dst = require(key + ".t");
  const int rows = static_cast<int>(src->shape[0]);
  const int cols = static_cast<int>(src->shape[1]);
  rwkv7_v4_f16_transpose_launch(nullptr, src->f16.p, dst->f16.p, rows, cols);
  check_cuda(cudaGetLastError(), "launch .t transpose");
}

std::size_t CudaWeights::bytes() const {
  std::size_t total = 0;
  for (const auto& kv : tensors) {
    total += kv.second->bytes();
  }
  return total;
}

LayerWeights CudaWeights::layer_view(int layer) const {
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

void CudaWeights::build_global_view() {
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

namespace {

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

void maybe_upload_gpu_emb_ln0(CudaWeights& weights) {
  if (weights.cpu_emb_ln0_f16.empty()) return;
  int mode = -1;  // -1 = auto, 0 = off, 1 = force on
  if (const char* env = std::getenv("RWKV_GPU_EMBEDDING"); env && *env) {
    if (env[0] == '0' || std::strcmp(env, "off") == 0 || std::strcmp(env, "false") == 0) {
      mode = 0;
    } else if (env[0] == '1' || std::strcmp(env, "on") == 0 || std::strcmp(env, "true") == 0) {
      mode = 1;
    }
  }
  if (mode == 0) return;
  const std::size_t emb_bytes = weights.cpu_emb_ln0_f16.size() * sizeof(std::uint16_t);
  if (mode < 0) {
    std::size_t free_bytes = 0, total_bytes = 0;
    if (cudaMemGetInfo(&free_bytes, &total_bytes) != cudaSuccess) {
      (void)cudaGetLastError();
      return;
    }
    // Keep >= 3 GiB free VRAM for concurrent decode states + varlen arena.
    constexpr std::size_t kMinHeadroomBytes = static_cast<std::size_t>(3) << 30;
    if (free_bytes < emb_bytes + kMinHeadroomBytes) return;
  }
  weights.gpu_emb_ln0_f16.resize(weights.cpu_emb_ln0_f16.size(), "alloc gpu emb+ln0");
  check_cuda(
      cudaMemcpy(weights.gpu_emb_ln0_f16.p, weights.cpu_emb_ln0_f16.data(),
                 emb_bytes, cudaMemcpyHostToDevice),
      "upload gpu emb+ln0");
  std::cout << "load_model gpu_emb+ln0 enabled gpu_emb_mib=" << mib(emb_bytes) << std::endl;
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
  maybe_upload_gpu_emb_ln0(weights);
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
  maybe_upload_gpu_emb_ln0(weights);
  std::cout << "load_model quantized done tensors=" << weights.tensors.size()
            << " gpu_mib=" << mib(weights.bytes()) << " cpu_emb_mib=" << mib(weights.cpu_emb_bytes) << "\n";
  if (std::getenv("RWKV_CMIX_STATS") != nullptr) weights.cmix_stats.initialize(dims.layers);
  return weights;
}

}  // namespace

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

}  // namespace rwkv7_server::modeling

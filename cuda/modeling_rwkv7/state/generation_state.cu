#include "rwkv7_fast_v4_kernels.cuh"
#include <limits>
#include "backend_impl.hpp"
#include "rwkv/io/fingerprint.hpp"

namespace rwkv7_server {

using namespace modeling;

namespace {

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
  {
    // Use the dedicated non-blocking copy stream instead of legacy stream 0
    // and global cudaDeviceSynchronize() so concurrent HTTP request arrival
    // never collides with an active thread-local CUDA Graph stream capture.
    std::lock_guard<std::mutex> lock(impl_->copy_mutex);
    check_cuda(cudaSetDevice(impl_->device), "select state init device");
    if (impl_->copy_stream == nullptr) {
      check_cuda(cudaStreamCreateWithFlags(&impl_->copy_stream, cudaStreamNonBlocking), "create copy stream");
      check_cuda(cudaEventCreateWithFlags(&impl_->copy_ready, cudaEventDisableTiming), "create copy event");
    }
    check_cuda(cudaMemsetAsync(state.shift.p, 0, state.shift.n * sizeof(half), impl_->copy_stream),
               "zero backend shift");
    if (impl_->use_wkv32) {
      check_cuda(cudaMemsetAsync(state.wkv_state32.p, 0, state.wkv_state32.n * sizeof(float), impl_->copy_stream),
                 "zero backend wkv32");
    } else {
      check_cuda(cudaMemsetAsync(state.wkv_state.p, 0, state.wkv_state.n * sizeof(half), impl_->copy_stream),
                 "zero backend wkv");
    }
    check_cuda(cudaMemsetAsync(state.elapsed.p, 0, static_cast<std::size_t>(batch_size) * sizeof(int), impl_->copy_stream),
               "zero backend elapsed");
    check_cuda(cudaStreamSynchronize(impl_->copy_stream), "sync backend state init");
  }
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

PrefixRowLayout ModelBackend::prefix_row_layout() const {
  const auto& dims = impl_->weights.dims;
  const size_t layers = dims.layers;
  const size_t lane = size_t(dims.heads) * dims.head_size * dims.head_size;
  return {size_t(dims.channels) * sizeof(half), 2 * layers,
          lane * (impl_->use_wkv32 ? sizeof(float) : sizeof(half)), layers, sizeof(int)};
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

void ModelBackend::append_state_row_zero(
    GenerationState& dst, int dst_row,
    std::vector<DeviceCopy>& out) const {
  if (dst_row < 0 || dst_row >= state_row_stride(dst)) {
    throw std::runtime_error("state row zero exceeds row capacity");
  }
  if (dst.wkv32 != impl_->use_wkv32) {
    throw std::runtime_error("state row zero wkv precision mismatch");
  }
  const auto& dims = impl_->weights.dims;
  const std::size_t C = static_cast<std::size_t>(dims.channels);
  const std::size_t lane = static_cast<std::size_t>(dims.heads) * dims.head_size * dims.head_size;
  const std::size_t dst_stride = static_cast<std::size_t>(state_row_stride(dst));
  for (int layer = 0; layer < dims.layers; ++layer) {
    const std::size_t L = static_cast<std::size_t>(layer);
    for (std::size_t half_index = 0; half_index < 2; ++half_index) {
      out.push_back({nullptr,
                     dst.shift.p + ((L * 2 + half_index) * dst_stride + dst_row) * C,
                     C * sizeof(half)});
    }
    if (impl_->use_wkv32) {
      out.push_back({nullptr,
                     dst.wkv_state32.p + (L * dst_stride + dst_row) * lane,
                     lane * sizeof(float)});
    } else {
      out.push_back({nullptr,
                     dst.wkv_state.p + (L * dst_stride + dst_row) * lane,
                     lane * sizeof(half)});
    }
  }
  out.push_back({nullptr, dst.elapsed.p + dst_row, sizeof(int)});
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
  const std::size_t desc_bytes = total * sizeof(DeviceCopy);
  impl_->copy_descriptors_host.resize(desc_bytes);
  auto* host_desc = reinterpret_cast<DeviceCopy*>(impl_->copy_descriptors_host.p);
  std::size_t write_pos = 0;
  for (const auto& phase : phases) {
    if (!phase.empty()) {
      std::memcpy(host_desc + write_pos, phase.data(), phase.size() * sizeof(DeviceCopy));
      write_pos += phase.size();
    }
  }
  impl_->copy_descriptors.resize(desc_bytes, "alloc copy descriptors");
  check_cuda(cudaMemcpyAsync(impl_->copy_descriptors.p, host_desc, desc_bytes,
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

  // The single GPU worker executes one prefill pass at a time (up to 4 chunks
  // via prefill_token_budget), while other admitted requests only reside in
  // decode state + per-row decode scratch. Reserve the shared prefill arena
  // once instead of multiplying it by every concurrent request.
  const std::size_t arena_bytes_per_token =
      (channels * 21 + ffn + static_cast<std::size_t>(kLowrankMax) * 4) * sizeof(half);
  const std::size_t arena_bytes_per_output_row = (channels + vocab) * sizeof(half);
  const std::size_t one_prefill_arena_bytes =
      tokens * arena_bytes_per_token + arena_bytes_per_output_row;
  const std::size_t decode_row_arena_bytes =
      arena_bytes_per_token + arena_bytes_per_output_row;
  const std::size_t logits_bytes = vocab * sizeof(float);
  // SamplerPenaltyState: penalties + probs (float[B*V] each) + outputs (int[B]) + curand states.
  const std::size_t sampler_bytes_per_row =
      2 * vocab * sizeof(float) + sizeof(int) + 64;

  constexpr std::size_t kMinimumReserveBytes = static_cast<std::size_t>(512) << 20;
  constexpr std::size_t kCublasLtWorkspaceBytes = static_cast<std::size_t>(128) << 20;

  capacity.state_bytes_per_row = state_bytes;
  capacity.logits_bytes_per_row = logits_bytes;
  capacity.sampler_bytes_per_row = sampler_bytes_per_row;
  capacity.arena_bytes_per_token = arena_bytes_per_token;
  capacity.arena_bytes_per_output_row = arena_bytes_per_output_row;
  capacity.cublas_lt_workspace_bytes = kCublasLtWorkspaceBytes;
  capacity.default_chunk_size = prefill_chunk_size;

  // Count 2x state_bytes per request (request owner + packed decode group slot).
  capacity.bytes_per_batch = 2 * state_bytes + decode_row_arena_bytes + logits_bytes;
  // Sustainable continuous decode row budget: request state+logits, packed group
  // state+logits+sampler, T=1 decode arena, plus 0.5x transient doubling headroom.
  capacity.bytes_per_decode_row =
      2 * state_bytes + 2 * logits_bytes + sampler_bytes_per_row + decode_row_arena_bytes +
      (state_bytes + logits_bytes + sampler_bytes_per_row) / 2;

  capacity.reserve_vram_bytes = std::max(kMinimumReserveBytes, capacity.free_vram_bytes / 10);
  const std::size_t shared_prefill_bytes =
      capacity.free_vram_bytes > capacity.reserve_vram_bytes + kCublasLtWorkspaceBytes + 4 * one_prefill_arena_bytes
          ? 4 * one_prefill_arena_bytes
          : one_prefill_arena_bytes;
  const std::size_t unavailable =
      capacity.reserve_vram_bytes + kCublasLtWorkspaceBytes + shared_prefill_bytes;
  const std::size_t usable = capacity.free_vram_bytes > unavailable
      ? capacity.free_vram_bytes - unavailable
      : 0;
  const std::size_t max_batch = capacity.bytes_per_batch > 0
      ? usable / capacity.bytes_per_batch
      : 0;
  capacity.max_batch_size = static_cast<int>(
      std::min<std::size_t>(max_batch, static_cast<std::size_t>(std::numeric_limits<int>::max())));

  const std::size_t min_prefill_headroom = one_prefill_arena_bytes + kCublasLtWorkspaceBytes;
  const std::size_t decode_fixed =
      capacity.reserve_vram_bytes + kCublasLtWorkspaceBytes + min_prefill_headroom;
  const std::size_t decode_usable = capacity.free_vram_bytes > decode_fixed
      ? capacity.free_vram_bytes - decode_fixed
      : 0;
  const std::size_t max_decode = capacity.bytes_per_decode_row > 0
      ? decode_usable / capacity.bytes_per_decode_row
      : 0;
  capacity.max_decode_batch_size = std::max(
      1,
      static_cast<int>(
          std::min<std::size_t>(max_decode, static_cast<std::size_t>(std::numeric_limits<int>::max()))));
  return capacity;
}

}  // namespace rwkv7_server

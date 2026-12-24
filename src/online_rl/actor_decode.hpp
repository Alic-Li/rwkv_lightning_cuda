#pragma once
#include "rwkv/bf16_training/format.hpp"
#include "rwkv/bf16_training/training.hpp"
#include "rwkv/runtime/rwkv_server_backend.hpp"
#include <algorithm>
#include <cstring>

namespace rwkv_online_rl {

// Keep the prefix cache and first prediction in BF16. Mixed-precision
// continuation states are private to the current batch and never cached.
class ActorDecode {
  rwkv7_server::ModelBackend model_;
  rwkv7_server::GenerationState state_;
  rwkv7_server::DeviceLogits logits_;
  rwkv_bf16_training::DeviceBuffer<int> ids_;
  rwkv_bf16_training::DeviceBuffer<float> draws_, lp_;
  const int cap_, layers_, channels_, vocab_;
  const size_t lane_;
  std::vector<float> input_;
  std::vector<int64_t> feed_;

public:
  ActorDecode(const std::string &path, int cap, int layers, int channels,
              int vocab)
      : model_(path, true, true, "off"), state_(model_.create_state(cap)),
        cap_(cap), layers_(layers), channels_(channels), vocab_(vocab),
        lane_(size_t(channels) * 64), input_(cap + 1) {
    if (!state_.wkv32 || state_.wkv_state32.n != lane_ * cap * layers ||
        state_.shift.n != size_t(2) * channels * cap * layers ||
        model_.vocab_size() != vocab || vocab % 8)
      throw std::invalid_argument("actor decode model dimensions differ");
    state_.row_capacity = cap;
    ids_.resize(cap + 1, "decode tokens and error flag");
    draws_.resize(cap + 1, "temperature and draws");
    lp_.resize(cap, "decode log probabilities");
  }

  bool ready() const { return bool(state_.adapter_gpu); }

  // Learner transport stores contiguous B,A pairs. Key the GPU lease by
  // content, so two runs at the same step cannot share stale factors.
  void install(const std::string &base,
               const std::vector<rwkv_bf16_miss::HostTensor> &ts,
               const void *data, size_t count) {
    auto p = std::make_shared<rwkv7_miss::Package>();
    p->base = base;
    p->data.resize(count);
    std::memcpy(p->data.data(), data, count * sizeof(uint16_t));
    for (const auto &t : ts)
      p->tensors.push_back(
          {t.layer, t.target, t.in, t.out, t.rank, t.offset, t.a_offset});
    Json::Value m;
    m["method"] = "nora";
    m["dtype"] = "bfloat16";
    m["base_fingerprint"] = base;
    m["rank"] = ts.at(0).rank;
    m["alpha"] = ts.at(0).rank;
    p->manifest = rwkv7_miss::adapter_manifest(m, p->tensors, p->data);
    p->version = p->manifest["content_version"].asString();
    if (ready() && state_.adapter->package->version == p->version)
      return;
    // A policy switch drains every active row before replacing the lease.
    // Release the previous GpuLease and trim unreferenced cache entries BEFORE
    // admitting the new adapter so large rank-64 7.2B NoRA snapshots (>256 MiB
    // each) never exceed RWKV_ADAPTER_GPU_MIB while the old lease is still held.
    auto prev_adapter = state_.adapter;
    logits_ = {};
    state_.advanced = false;
    state_.effective_key.clear();
    state_.adapter_gpu.reset();
    state_.adapter.reset();
    rwkv7_miss::adapter_cache().trim();
    try {
      rwkv7_server::GenerationState next;
      rwkv7_server::bind_adapter(
          next, std::make_shared<rwkv7_miss::AdapterHandle>(p, 1.f));
      model_.prepare_adapter(next);
      rwkv7_server::bind_adapter(state_, next.adapter);
      state_.adapter_gpu = std::move(next.adapter_gpu);
    } catch (...) {
      rwkv7_miss::adapter_cache().trim();
      if (prev_adapter) {
        try {
          rwkv7_server::GenerationState restore;
          rwkv7_server::bind_adapter(restore, prev_adapter);
          model_.prepare_adapter(restore);
          rwkv7_server::bind_adapter(state_, restore.adapter);
          state_.adapter_gpu = std::move(restore.adapter_gpu);
        } catch (...) {
          state_.adapter_gpu.reset();
          state_.adapter = std::move(prev_adapter);
          state_.effective_key.clear();
        }
      }
      throw;
    }
  }

  void invalidate() {
    logits_ = {};
    state_.advanced = false;
    state_.effective_key.clear();
    state_.adapter_gpu.reset();
    state_.adapter.reset();
    rwkv7_miss::adapter_cache().trim();
  }

  void ensure_ready() {
    if (!ready() && state_.adapter) {
      rwkv7_server::GenerationState next;
      rwkv7_server::bind_adapter(next, state_.adapter);
      model_.prepare_adapter(next);
      rwkv7_server::bind_adapter(state_, next.adapter);
      state_.adapter_gpu = std::move(next.adapter_gpu);
    }
  }

  void resize(const std::vector<int> &keep, int rows, cudaStream_t stream) {
    using rwkv_bf16_training::gpu_check;
    ensure_ready();
    if (!ready() || rows <= 0 || rows > cap_ || keep.size() > size_t(rows))
      throw std::runtime_error("invalid or unsynchronized actor decode batch");
    // Survivors remain sorted. Leftward copies cannot overwrite unread rows.
    for (int dst = 0; dst < int(keep.size()); ++dst) {
      int src = keep[dst];
      if (src < dst || src >= state_.batch_size ||
          (dst && keep[dst - 1] >= src))
        throw std::invalid_argument("invalid actor decode survivor order");
      if (src == dst)
        continue;
      auto move = [&](auto *ptr, size_t width, int height) {
        size_t bytes = width * sizeof(*ptr);
        gpu_check(cudaMemcpy2DAsync(ptr + dst * width, cap_ * bytes,
                                    ptr + src * width, cap_ * bytes, bytes,
                                    height, cudaMemcpyDeviceToDevice, stream),
                  "compact decode rows");
      };
      move(state_.wkv_state32.p, lane_, layers_);
      move(state_.shift.p, channels_, layers_ * 2);
      move(state_.elapsed.p, 1, 1);
    }
    state_.batch_size = rows;
  }

  void load(int row, const float *state, const bf16 *shifts, int elapsed,
            cudaStream_t stream) {
    if (row < 0 || row >= state_.batch_size)
      throw std::invalid_argument("invalid actor decode slot");
    // Both WKV implementations use [layer, batch, head, key, value] FP32.
    rwkv_bf16_training::gpu_check(
        cudaMemcpy2DAsync(state_.wkv_state32.p + row * lane_,
                          cap_ * lane_ * sizeof(float), state,
                          lane_ * sizeof(float), lane_ * sizeof(float), layers_,
                          cudaMemcpyDeviceToDevice, stream),
        "import decode WKV");
    rwkv_bf16_training::import_decode_shift(stream, layers_, channels_, cap_,
                                            row, shifts, state_.shift.p,
                                            elapsed, state_.elapsed.p);
  }

  void sample(const std::vector<int> &tokens, float temperature,
              const float *uniform, int *next, float *logprob) {
    using rwkv_bf16_training::gpu_check;
    const int n = state_.batch_size;
    if (int(tokens.size()) != n || !ready())
      throw std::runtime_error("actor decode batch changed");
    feed_.assign(tokens.begin(), tokens.end());
    model_.forward_decode_async(feed_, state_, logits_);
    auto stream = model_.decode_stream(logits_);
    if (logits_.rows != n || logits_.vocab_size != vocab_)
      throw std::runtime_error("actor decode logits shape changed");
    input_[0] = 1.f / temperature;
    std::copy_n(uniform, n, input_.begin() + 1);
    gpu_check(cudaMemcpyAsync(draws_.p, input_.data(), (n + 1) * sizeof(float),
                              cudaMemcpyHostToDevice, stream),
              "upload decode draws");
    rwkv_bf16_training::sample_logits_f32(stream, n, vocab_, logits_.values.p,
                                          draws_.p, draws_.p + 1, ids_.p, lp_.p,
                                          ids_.p + n);
    int bad = 0;
    gpu_check(cudaMemcpyAsync(next, ids_.p, n * sizeof(int),
                              cudaMemcpyDeviceToHost, stream),
              "decode ids");
    gpu_check(cudaMemcpyAsync(logprob, lp_.p, n * sizeof(float),
                              cudaMemcpyDeviceToHost, stream),
              "decode probabilities");
    gpu_check(cudaMemcpyAsync(&bad, ids_.p + n, sizeof(int),
                              cudaMemcpyDeviceToHost, stream),
              "decode status");
    gpu_check(cudaStreamSynchronize(stream), "finish actor sampling");
    if (bad)
      throw std::runtime_error("nonfinite actor decode logits");
  }
};

} // namespace rwkv_online_rl

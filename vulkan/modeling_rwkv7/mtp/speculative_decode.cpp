#include "forward.hpp"
#include "mtp_attention.vk.hpp"
#include "mtp_config.hpp"
#include "rwkv/runtime/mtp_adaptive.hpp"
#include "rwkv/vulkan/vk_dispatch.hpp"

#include <algorithm>
#include <cstdint>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

namespace rwkv7_server::modeling {

struct MtpWeights {
  using Buffer = DeviceBuffer<half>;
  struct Norm {
    Buffer weight, bias;
  };
  struct W8Matrix {
    DeviceBuffer<std::int8_t> i8;
    DeviceBuffer<half> scale;
  };
  int depth = mtp::DefaultDepth;  // proposals reserved per sweep
  int draft = mtp::DefaultDepth;  // longest drafted proposal
  float min_confidence = 0;
  int copy_match = 0;
  bool use_w8 = false;
  bool use_sparse_value = false;
  int effective_depth(int batch_size) const {
    return rwkv7_server::mtp::effective_depth(batch_size, depth, draft, min_confidence);
  }
  mutable std::mutex idle_mu;
  mutable std::shared_ptr<void> idle;
  bool stats = false;
  Norm hidden, tap0, tap1, embedding, recurrent, output, ln0, ln1, ln2;
  Buffer fusion, projection, depth_bias;
  Buffer q, k, v, gate, out, q_norm, k_norm;
  Buffer mix, key, value, value_kn, head;
  W8Matrix fusion_w8, projection_w8, q_w8, k_w8, v_w8, gate_w8, out_w8, key_w8, value_w8, head_w8;
  DeviceBuffer<std::int32_t> ids;
};

namespace mtp {
class Drafter {
 public:
  Drafter(const VulkanWeights& main, const MtpWeights& weights, int batch_);
  ~Drafter();
  void reset();
  void propose(cudaStream_t stream, const half* features, int width,
               const std::vector<int>& accepted, const std::vector<int64_t>& input,
               std::vector<std::vector<int64_t>>& drafts, int limit, float min_confidence);

 private:
  void block(int width, int depth, const std::int32_t* input, std::int32_t* next,
             const half* features, int stride, float* confidence = nullptr);
  const MtpWeights& m;
  const half* embedding;
  const bool coop_f16;
  const int batch;
  const int max_depth;
  std::vector<int> positions;
  cudaStream_t stream = nullptr;
  DeviceBuffer<half> keys, values, shift, hidden, sparse_partials;
  DeviceBuffer<std::int32_t> tokens;
  DeviceBuffer<unsigned char> lt_ws;
  PinnedHostBuffer host;
  HalfArena scratch;
};
}  // namespace mtp

namespace {
using namespace mtp;
using rwkv7_server::mtp::CopySource;
using rwkv7_server::mtp::TraceStats;
using rwkv7_server::mtp::acquire_single_row_decoder;
using rwkv7_server::mtp::batch_draft_depth;
using rwkv7_server::mtp::env_flag;

static const std::uint32_t kPrefixPositionsSpv[] = {
#include "mtp_prefix_positions.spv.inc"
};

static const std::uint32_t kCopyPrefixSpv[] = {
#include "mtp_copy_prefix.spv.inc"
};

constexpr int ShiftWords = static_cast<int>(C * sizeof(half) / 16);
constexpr int WkvWords = ShiftWords * HeadSize;

struct PrefixPositionsPC {
  std::uint64_t elapsed;
  std::uint64_t positions;
  std::uint32_t width;
  std::uint32_t pad;
};
static_assert(sizeof(PrefixPositionsPC) == 24 && sizeof(PrefixPositionsPC) <= 128);

struct CopyPrefixPC {
  std::uint64_t src_wkv;
  std::uint64_t dst_wkv;
  std::uint64_t src_shift;
  std::uint64_t dst_shift;
  std::uint64_t src_elapsed;
  std::uint64_t dst_elapsed;
  std::uint32_t src_stride;
  std::uint32_t dst_stride;
  std::uint32_t shift_words;
  std::uint32_t wkv_words;
};
static_assert(sizeof(CopyPrefixPC) == 64 && sizeof(CopyPrefixPC) <= 128);

void launch_prefix_positions(cudaStream_t stream, int batch, int width,
                             const int* elapsed, int* positions) {
  if (batch <= 0 || width <= 0) return;
  PrefixPositionsPC pc{
      rwkv::vk::bda(elapsed),
      rwkv::vk::bda(positions),
      static_cast<std::uint32_t>(width),
      0u,
  };
  const auto pipe = rwkv::vk::get_pipeline(
      "mtp_prefix_positions", kPrefixPositionsSpv,
      sizeof(kPrefixPositionsSpv) / sizeof(std::uint32_t), sizeof(pc), false);
  rwkv::vk::dispatch(stream, pipe, &pc, sizeof(pc), static_cast<std::uint32_t>(batch));
}

void launch_copy_prefix(cudaStream_t stream,
                        const GenerationState& src, int src_slot,
                        GenerationState& dst, int dst_slot,
                        int src_stride_override = 0) {
  const int src_stride = src_stride_override ? src_stride_override : state_row_stride(src);
  const int dst_stride = state_row_stride(dst);
  const std::uint64_t src_shift_addr =
      rwkv::vk::bda(src.shift.p) + static_cast<std::uint64_t>(src_slot) * ShiftWords * 16ull;
  const std::uint64_t dst_shift_addr =
      rwkv::vk::bda(dst.shift.p) + static_cast<std::uint64_t>(dst_slot) * ShiftWords * 16ull;
  const std::uint64_t src_wkv_addr =
      rwkv::vk::bda(src.wkv_state.p) + static_cast<std::uint64_t>(src_slot) * WkvWords * 16ull;
  const std::uint64_t dst_wkv_addr =
      rwkv::vk::bda(dst.wkv_state.p) + static_cast<std::uint64_t>(dst_slot) * WkvWords * 16ull;
  const std::uint64_t src_elapsed_addr =
      rwkv::vk::bda(src.elapsed.p) + static_cast<std::uint64_t>(src_slot) * sizeof(int);
  const std::uint64_t dst_elapsed_addr =
      rwkv::vk::bda(dst.elapsed.p) + static_cast<std::uint64_t>(dst_slot) * sizeof(int);

  CopyPrefixPC pc{
      src_wkv_addr,
      dst_wkv_addr,
      src_shift_addr,
      dst_shift_addr,
      src_elapsed_addr,
      dst_elapsed_addr,
      static_cast<std::uint32_t>(src_stride),
      static_cast<std::uint32_t>(dst_stride),
      static_cast<std::uint32_t>(ShiftWords),
      static_cast<std::uint32_t>(WkvWords),
  };
  const auto pipe = rwkv::vk::get_pipeline(
      "mtp_copy_prefix", kCopyPrefixSpv,
      sizeof(kCopyPrefixSpv) / sizeof(std::uint32_t), sizeof(pc), false);
  const std::uint32_t gx = static_cast<std::uint32_t>((WkvWords + 255) / 256);
  rwkv::vk::dispatch(stream, pipe, &pc, sizeof(pc), gx, static_cast<std::uint32_t>(Layers));
}

// A verification sweep evaluates [sampled token, draft 1, ..., draft K].
// Keep the speculative states private until the regular sampler accepts each token.
class Decoder final : public SpeculativeDecoder {
  const VulkanWeights& main;
  std::string sparse;
  Drafter drafter;
  GenerationState work, prefixes;
  DeviceBuffer<half> features;
  DeviceLogits verified;
  DecodeWorkspaceCache cache;
  const int batch, depth, draft;
  const float min_confidence;
  const bool stats, ingest, trace;
  std::unique_ptr<CopySource> source;
  TraceStats counters{};
  bool copying = false;
  std::vector<std::vector<int64_t>> drafts;
  std::vector<int> cursor;
  cudaStream_t stream = nullptr;  // Borrow the verification workspace stream after warmup.

  void copy_row(const GenerationState& src, int i, GenerationState& dst, int j, int src_stride = 0) {
    launch_copy_prefix(stream, src, i, dst, j, src_stride);
  }

  void validate(int b, int64_t token, int slot, const GenerationState& pool, const DeviceLogits& logits) {
    if (b < 0 || b >= batch || token < 0 || token >= V || slot < 0 || slot >= state_row_stride(pool) ||
        pool.wkv32 || logits.values.n < (static_cast<std::size_t>(slot) + 1) * V) {
      throw std::invalid_argument("invalid MTP decode row, slot, token or state");
    }
  }

  void publish(int b, int slot, GenerationState& pool, DeviceLogits& logits) {
    const int row = b * (verified.rows / batch) + cursor[b];
    const bool use_work = drafts[b].empty();
    copy_row(use_work ? work : prefixes, row, pool, slot, use_work ? 0 : verified.rows);
    check_cuda(
        cudaMemcpyAsync(logits.values.p + static_cast<std::size_t>(slot) * V,
                        verified.values.p + static_cast<std::size_t>(row) * V,
                        static_cast<std::size_t>(V) * sizeof(float),
                        cudaMemcpyDeviceToDevice, stream),
        "publish MTP logits");
  }

 public:
  Decoder(const ModelBackend& backend, const VulkanWeights& main_, const MtpWeights& weights,
          const std::string& sparse_, int count)
      : main(main_),
        sparse(sparse_),
        drafter(main_, weights, count),
        work(backend.create_state(count)),
        prefixes(backend.create_state(count * (weights.effective_depth(count) + 1))),
        batch(count),
        depth(weights.effective_depth(count)),
        draft(batch_draft_depth(count, weights.draft, weights.min_confidence)),
        min_confidence(weights.min_confidence),
        stats(weights.stats),
        ingest(env_flag("RWKV_MTP_COPY_INGEST")),
        trace(env_flag("RWKV_MTP_TRACE")),
        drafts(count),
        cursor(count) {
    features.resize(static_cast<std::size_t>(3) * batch * (depth + 1) * C, "MTP features");
    if (weights.copy_match && batch == 1) {
      source = std::make_unique<CopySource>(weights.copy_match);
    }
  }

  void finish() {
    report();
    counters.reset();
    copying = false;
    std::fill(cursor.begin(), cursor.end(), 0);
    for (auto& d : drafts) d.clear();
  }

  void begin(int copy_match) {
    drafter.reset();
    if (source) source = std::make_unique<CopySource>(copy_match);
  }

  void history(const std::vector<int64_t>& prompt, bool contiguous) override {
    if (!source) return;
    source->reserve(prompt.size() + 1024);
    for (int64_t token : prompt) source->append(token);
    if (!contiguous) source->append(-1);
  }

  ~Decoder() override { report(); }

  void report() const {
    if (stats) counters.report(batch, depth, bool(source), min_confidence, trace);
  }

  void verify_batch(const std::vector<int64_t>& tokens, const std::vector<int>& slots,
                    GenerationState& pool, DeviceLogits& logits) override {
    if (tokens.size() != drafts.size() || slots.size() != drafts.size()) {
      throw std::invalid_argument("invalid MTP batch size");
    }
    for (int b = 0; b < batch; ++b) validate(b, tokens[b], slots[b], pool, logits);
    const double t0 = trace ? TraceStats::now_ms() : 0;
    std::vector<int64_t> copy;
    if (source) source->append(tokens[0]);
    copying = source && source->propose(depth, copy);
    if (counters.sweeps && (!copying || ingest)) {
      drafter.propose(stream, features.p, verified.rows / batch, cursor, tokens, drafts,
                      copying ? 1 : draft, min_confidence);
      if (!copying) counters.drafted += static_cast<int>(drafts[0].size());
      if (trace) {
        const int n = static_cast<int>(drafts[0].size());
        ++counters.draft_count[n];
        counters.draft_ms[n] += TraceStats::now_ms() - t0;
      }
    }
    if (copying) {
      drafts[0] = std::move(copy);
      ++counters.copy_sweeps;
      counters.copied += static_cast<int>(drafts[0].size());
    }
    const double t1 = trace ? TraceStats::now_ms() : 0;
    std::vector<std::vector<int64_t>> input(batch);
    for (int b = 0; b < batch; ++b) {
      cursor[b] = 0;
      input[b].push_back(tokens[b]);
      input[b].insert(input[b].end(), drafts[b].begin(), drafts[b].end());
      copy_row(pool, slots[b], work, b);
    }
    const int width = static_cast<int>(input[0].size());
    if (counters.sweeps) {
      launch_prefix_positions(stream, batch, width, work.elapsed.p, prefixes.elapsed.p);
    } else {
      check_cuda(cudaStreamSynchronize(stream), "prepare first MTP verification");
    }
    VerifyOutputs taps{features.p, prefixes.shift.p, prefixes.wkv_state.p, depth + 1};
    run_backend_forward(cache, main, input, false, sparse, work, verified, nullptr, false, &taps);
    stream = backend_workspace_stream(verified);
    ++counters.sweeps;
    for (int b = 0; b < batch; ++b) publish(b, slots[b], pool, logits);
    check_cuda(cudaStreamSynchronize(stream), "publish MTP batch");
    if (trace) {
      ++counters.verify_count[width];
      counters.verify_ms[width] += TraceStats::now_ms() - t1;
    }
  }

  bool accept(int b, int token, int slot, GenerationState& pool, DeviceLogits& logits) override {
    validate(b, token, slot, pool, logits);
    if (cursor[b] >= static_cast<int>(drafts[b].size()) || drafts[b][cursor[b]] != token) return false;
    ++counters.hits[cursor[b]++];
    if (source) source->append(token);
    if (copying) ++counters.copy_hits;
    publish(b, slot, pool, logits);
    return true;
  }

  void sync_accepted() override {
    check_cuda(cudaStreamSynchronize(stream), "publish MTP state");
  }

  bool advance(int token, int slot, GenerationState& pool, DeviceLogits& logits) override {
    if (batch != 1) throw std::logic_error("advance requires a single row");
    if (accept(0, token, slot, pool, logits)) {
      sync_accepted();
      return true;
    }
    verify_batch({token}, {slot}, pool, logits);
    return false;
  }
};

}  // namespace

std::unique_ptr<SpeculativeDecoder> make_decoder(const ModelBackend& backend, const VulkanWeights& main,
                                                 const MtpWeights& m, const std::string& sparse, int batch) {
  if (batch == 1) return acquire_single_row_decoder<Decoder>(backend, main, m, sparse);
  return std::make_unique<Decoder>(backend, main, m, sparse, batch);
}

}  // namespace rwkv7_server::modeling

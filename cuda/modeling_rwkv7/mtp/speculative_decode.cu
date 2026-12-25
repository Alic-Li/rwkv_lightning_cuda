#include "drafter.cuh"
#include "copy_slice.cuh"
#include "rwkv/runtime/mtp_adaptive.hpp"
#include "wkv.cuh"

namespace rwkv7_server::modeling {
namespace {
using namespace mtp;
using rwkv7_server::mtp::CopySource;
using rwkv7_server::mtp::TraceStats;
using rwkv7_server::mtp::acquire_single_row_decoder;
using rwkv7_server::mtp::batch_draft_depth;
using rwkv7_server::mtp::env_flag;

constexpr int WkvHeads = C / HeadSize;
constexpr int ReplayThreads = 256;

// One block per layer and head. Each warp updates one K row at a time,
// pairing adjacent V channels for coalesced access to the [K,V] state.
__global__ void publish_prefix(int batch, int width, int row, int cursor, int stride, int slot,
                               const half* anchor, const Rwkv7WkvDelta* deltas,
                               const half* shifts, const int* end_positions,
                               half* state, half* dst_shifts, int* positions) {
  static_assert(HeadSize == Rwkv7WkvDelta::Width);
  constexpr int Pairs = HeadSize / 2;
  constexpr int RowsPerBlock = ReplayThreads / Pairs;
  constexpr int RowsPerThread = HeadSize / RowsPerBlock;
  const int layer = blockIdx.y, head = blockIdx.x;
  const int lane = threadIdx.x % Pairs;
  const int first_k = threadIdx.x / Pairs;
  const int src = layer * batch + row;
  const int dst = layer * stride + slot;
  const std::size_t src_head = static_cast<std::size_t>(src) * WkvHeads + head;
  const std::size_t dst_head = static_cast<std::size_t>(dst) * WkvHeads + head;
  const auto* input = reinterpret_cast<const half2*>(anchor) + src_head * HeadSize * Pairs;
  auto* output = reinterpret_cast<half2*>(state) + dst_head * HeadSize * Pairs;
  half2 s[RowsPerThread];
#pragma unroll
  for (int j = 0; j < RowsPerThread; ++j)
    s[j] = input[threadIdx.x + j * ReplayThreads];

  for (int t = 0; t <= cursor; ++t) {
    const auto& delta = deltas[(src * width + t) * WkvHeads + head];
    const half2 v = reinterpret_cast<const half2*>(delta.v)[lane];
    const half2 sa = reinterpret_cast<const half2*>(delta.sa)[lane];
#pragma unroll
    for (int j = 0; j < RowsPerThread; ++j) {
      const int k = first_k + j * RowsPerBlock;
      s[j] = rwkv7_apply_delta(s[j], __half2half2(delta.w[k]), __half2half2(delta.k[k]),
                               v, __half2half2(delta.b[k]), sa);
    }
  }
#pragma unroll
  for (int j = 0; j < RowsPerThread; ++j)
    output[threadIdx.x + j * ReplayThreads] = s[j];

  if (threadIdx.x < HeadSize) {
    const int channel = head * HeadSize + threadIdx.x;
    for (int i = 0; i < 2; ++i) {
      const int plane = 2 * layer + i;
      dst_shifts[(plane * stride + slot) * C + channel] =
          shifts[((plane * batch + row) * width + cursor) * C + channel];
    }
  }
  if (layer == 0 && head == 0 && threadIdx.x == 0)
    positions[slot] = end_positions[row] - width + cursor + 1;
}

// A verification sweep evaluates [sampled token, draft 1, ..., draft K].
// Keep the speculative states private until the regular sampler accepts each token.
class Decoder final : public SpeculativeDecoder {
  const CudaWeights& main;
  std::string sparse;
  Drafter drafter;
  GenerationState work;
  DeviceLogits verified;
  const int batch, depth, draft;
  const float min_confidence;
  const bool stats, ingest, trace;
  std::unique_ptr<CopySource> source;
  TraceStats counters{};
  bool copying = false;
  std::vector<std::vector<int64_t>> drafts;
  std::vector<int> cursor;
  cudaStream_t stream = nullptr;  // Borrow the verification workspace stream after warmup.

  void copy_row(const GenerationState& src, int i, GenerationState& dst, int j) {
    rwkv7_v4_copy_state_slice_launch(stream, Layers, state_row_stride(src), i, state_row_stride(dst), j, 1, C,
                                     C * HeadSize, src.shift.p, dst.shift.p, src.wkv_state.p, dst.wkv_state.p,
                                     nullptr, nullptr, src.elapsed.p, dst.elapsed.p);
    check_cuda(cudaGetLastError(), "copy MTP state");
  }

  void validate(int b, int64_t token, int slot, const GenerationState& pool, const DeviceLogits& logits) {
    if (b < 0 || b >= batch || token < 0 || token >= V || slot < 0 || slot >= state_row_stride(pool) ||
        pool.wkv32 || logits.values.n < (size_t(slot) + 1) * V)
      throw std::invalid_argument("invalid MTP decode row, slot, token or state");
  }

  void publish(int b, int slot, GenerationState& pool, DeviceLogits& logits) {
    const int width = verified.rows / batch;
    const int row = b * width + cursor[b];
    if (width == 1) {
      copy_row(work, b, pool, slot);
    } else {
      const auto& taps = drafter.verification_outputs();
      publish_prefix<<<dim3(WkvHeads, Layers), ReplayThreads, 0, stream>>>(
          batch, width, b, cursor[b], state_row_stride(pool), slot, work.wkv_state.p,
          taps.deltas, taps.shifts, work.elapsed.p, pool.wkv_state.p, pool.shift.p, pool.elapsed.p);
      check_cuda(cudaGetLastError(), "publish MTP prefix");
    }
    check_cuda(cudaMemcpyAsync(logits.values.p + slot * V, verified.values.p + row * V, V * sizeof(float),
                               cudaMemcpyDeviceToDevice, stream), "publish MTP logits");
  }

 public:
  Decoder(const ModelBackend& backend, const CudaWeights& main_, const MtpWeights& weights,
          const std::string& sparse_, int count)
      : main(main_), sparse(sparse_), drafter(main_, weights, count),
        work(backend.create_state(count)),
        batch(count), depth(weights.effective_depth(count)),
        draft(batch_draft_depth(count, weights.draft, weights.min_confidence)),
        min_confidence(weights.min_confidence), stats(weights.stats),
        ingest(env_flag("RWKV_MTP_COPY_INGEST")),
        trace(env_flag("RWKV_MTP_TRACE")),
        drafts(count), cursor(count) {
    if (weights.copy_match && batch == 1) source = std::make_unique<CopySource>(weights.copy_match);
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
    if (tokens.size() != drafts.size() || slots.size() != drafts.size())
      throw std::invalid_argument("invalid MTP batch size");
    for (int b = 0; b < batch; ++b) validate(b, tokens[b], slots[b], pool, logits);
    const double t0 = trace ? TraceStats::now_ms() : 0;
    std::vector<int64_t> copy;
    if (source) source->append(tokens[0]);
    copying = source && source->propose(depth, copy);
    if (counters.sweeps && (!copying || ingest)) {
      drafter.propose(stream, verified.rows / batch, cursor, tokens, drafts,
                      copying ? 1 : draft, min_confidence);
      if (!copying) counters.drafted += int(drafts[0].size());
      if (trace) {
        const int n = int(drafts[0].size());
        ++counters.draft_count[n];
        counters.draft_ms[n] += TraceStats::now_ms() - t0;
      }
    }
    if (copying) {
      drafts[0] = std::move(copy);
      ++counters.copy_sweeps;
      counters.copied += int(drafts[0].size());
    }
    const double t1 = trace ? TraceStats::now_ms() : 0;
    std::vector<std::vector<int64_t>> input(batch);
    for (int b = 0; b < batch; ++b) {
      cursor[b] = 0;
      input[b].push_back(tokens[b]);
      input[b].insert(input[b].end(), drafts[b].begin(), drafts[b].end());
      copy_row(pool, slots[b], work, b);
    }
    if (!counters.sweeps)
      check_cuda(cudaStreamSynchronize(stream), "prepare first MTP verification");
    run_backend_forward(main, input, false, sparse, work, verified, false, nullptr,
                        &drafter.verification_outputs());
    stream = backend_workspace_stream(verified);
    ++counters.sweeps;
    for (int b = 0; b < batch; ++b) publish(b, slots[b], pool, logits);
    check_cuda(cudaStreamSynchronize(stream), "publish MTP batch");
    if (trace) {
      const int width = int(input[0].size());
      ++counters.verify_count[width];
      counters.verify_ms[width] += TraceStats::now_ms() - t1;
    }
  }

  bool accept(int b, int token, int slot, GenerationState& pool, DeviceLogits& logits) override {
    validate(b, token, slot, pool, logits);
    if (cursor[b] >= int(drafts[b].size()) || drafts[b][cursor[b]] != token) return false;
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

std::unique_ptr<SpeculativeDecoder> make_decoder(const ModelBackend& backend, const CudaWeights& main,
                                                 const MtpWeights& m, const std::string& sparse, int batch) {
  if (batch == 1) return acquire_single_row_decoder<Decoder>(backend, main, m, sparse);
  return std::make_unique<Decoder>(backend, main, m, sparse, batch);
}

}  // namespace rwkv7_server::modeling

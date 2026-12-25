#include "drafter.hip.hpp"
#include "rwkv/runtime/mtp_adaptive.hpp"

namespace rwkv7_server::modeling {
namespace {
using namespace mtp;
using rwkv7_server::mtp::CopySource;
using rwkv7_server::mtp::TraceStats;
using rwkv7_server::mtp::acquire_single_row_decoder;
using rwkv7_server::mtp::batch_draft_depth;
using rwkv7_server::mtp::env_flag;

__global__ void prefix_positions(const int* elapsed, int* positions) {
  positions[blockIdx.x * blockDim.x + threadIdx.x] = elapsed[blockIdx.x] + threadIdx.x + 1;
}

// Copy one FP16 state between the active pool and a private verification
// buffer. Each layer has two shift planes and one WKV plane, all slot-major.
constexpr int ShiftWords = C * sizeof(half) / sizeof(uint4);
constexpr int WkvWords = ShiftWords * HeadSize;

struct StateRow {
  uint4* shift;
  uint4* wkv;
  int* elapsed;
  int stride;
};

StateRow state_row(const GenerationState& state, int slot, int stride_override = 0) {
  return {reinterpret_cast<uint4*>(state.shift.p) + slot * ShiftWords,
          reinterpret_cast<uint4*>(state.wkv_state.p) + slot * WkvWords,
          state.elapsed.p + slot, stride_override ? stride_override : state_row_stride(state)};
}

__global__ void copy_prefix(StateRow src, StateRow dst) {
  const int layer = blockIdx.y;
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < WkvWords)
    dst.wkv[layer * dst.stride * WkvWords + i] = src.wkv[layer * src.stride * WkvWords + i];
  if (i < ShiftWords) {
    for (int plane = 2 * layer; plane < 2 * layer + 2; ++plane)
      dst.shift[plane * dst.stride * ShiftWords + i] = src.shift[plane * src.stride * ShiftWords + i];
  }
  if (layer == 0 && i == 0) *dst.elapsed = *src.elapsed;
}

// A verification sweep evaluates [sampled token, draft 1, ..., draft K].
// Keep the speculative states private until the regular sampler accepts each token.
class Decoder final : public SpeculativeDecoder {
  const HipWeights& main;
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
  hipStream_t stream = nullptr;  // Borrow the verification workspace stream after warmup.

  void copy_row(const GenerationState& src, int i, GenerationState& dst, int j, int src_stride = 0) {
    constexpr int threads = 256;
    const dim3 grid((WkvWords + threads - 1) / threads, Layers);
    copy_prefix<<<grid, threads, 0, stream>>>(state_row(src, i, src_stride), state_row(dst, j));
    check_hip(hipGetLastError(), "copy MTP state");
  }

  void validate(int b, int64_t token, int slot, const GenerationState& pool, const DeviceLogits& logits) {
    if (b < 0 || b >= batch || token < 0 || token >= V || slot < 0 || slot >= state_row_stride(pool) ||
        pool.wkv32 || logits.values.n < (size_t(slot) + 1) * V)
      throw std::invalid_argument("invalid MTP decode row, slot, token or state");
  }

  void publish(int b, int slot, GenerationState& pool, DeviceLogits& logits) {
    const int row = b * (verified.rows / batch) + cursor[b];
    const bool use_work = drafts[b].empty();
    copy_row(use_work ? work : prefixes, row, pool, slot, use_work ? 0 : verified.rows);
    check_hip(hipMemcpyAsync(logits.values.p + slot * V, verified.values.p + row * V, V * sizeof(float),
                               hipMemcpyDeviceToDevice, stream), "publish MTP logits");
  }

 public:
  Decoder(const ModelBackend& backend, const HipWeights& main_, const MtpWeights& weights,
          const std::string& sparse_, int count)
      : main(main_), sparse(sparse_), drafter(main_, weights, count),
        work(backend.create_state(count)),
        prefixes(backend.create_state(count * (weights.effective_depth(count) + 1))),
        batch(count), depth(weights.effective_depth(count)),
        draft(batch_draft_depth(count, weights.draft, weights.min_confidence)),
        min_confidence(weights.min_confidence), stats(weights.stats),
        ingest(env_flag("RWKV_MTP_COPY_INGEST")),
        trace(env_flag("RWKV_MTP_TRACE")),
        drafts(count), cursor(count) {
    features.resize(3 * batch * (depth + 1) * C, "MTP features");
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
      drafter.propose(stream, features.p, verified.rows / batch, cursor, tokens, drafts,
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
    const int width = int(input[0].size());
    if (counters.sweeps) {
      prefix_positions<<<batch, width, 0, stream>>>(work.elapsed.p, prefixes.elapsed.p);
      check_hip(hipGetLastError(), "MTP prefix positions");
    } else {
      check_hip(hipStreamSynchronize(stream), "prepare first MTP verification");
    }
    VerifyOutputs taps{features.p, prefixes.shift.p, prefixes.wkv_state.p, depth + 1};
    run_backend_forward(cache, main, input, false, sparse, work, verified, nullptr, false, &taps);
    stream = backend_workspace_stream(verified);
    ++counters.sweeps;
    for (int b = 0; b < batch; ++b) publish(b, slots[b], pool, logits);
    check_hip(hipStreamSynchronize(stream), "publish MTP batch");
    if (trace) {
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
    check_hip(hipStreamSynchronize(stream), "publish MTP state");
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

std::unique_ptr<SpeculativeDecoder> make_decoder(const ModelBackend& backend, const HipWeights& main,
                                                 const MtpWeights& m, const std::string& sparse, int batch) {
  if (batch == 1) return acquire_single_row_decoder<Decoder>(backend, main, m, sparse);
  return std::make_unique<Decoder>(backend, main, m, sparse, batch);
}

}  // namespace rwkv7_server::modeling

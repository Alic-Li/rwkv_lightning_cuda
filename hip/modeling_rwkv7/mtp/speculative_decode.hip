#include "drafter.hip.hpp"
#include <array>
#include <numeric>

namespace rwkv7_server::modeling {
namespace {
using namespace mtp;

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

StateRow state_row(const GenerationState& state, int slot) {
  return {reinterpret_cast<uint4*>(state.shift.p) + slot * ShiftWords,
          reinterpret_cast<uint4*>(state.wkv_state.p) + slot * WkvWords,
          state.elapsed.p + slot, state_row_stride(state)};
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
  const int batch, depth;
  const bool stats;
  std::vector<std::vector<int64_t>> drafts;
  std::vector<int> cursor;
  int sweeps = 0;
  std::array<int, MaxDepth> hits{};
  hipStream_t stream = nullptr;  // Borrow the verification workspace stream after warmup.

  void copy_row(const GenerationState& src, int i, GenerationState& dst, int j) {
    constexpr int threads = 256;
    const dim3 grid((WkvWords + threads - 1) / threads, Layers);
    copy_prefix<<<grid, threads, 0, stream>>>(state_row(src, i), state_row(dst, j));
    check_hip(hipGetLastError(), "copy MTP state");
  }

  void validate(int b, int64_t token, int slot, const GenerationState& pool, const DeviceLogits& logits) {
    if (b < 0 || b >= batch || token < 0 || token >= V || slot < 0 || slot >= state_row_stride(pool) ||
        pool.wkv32 || logits.values.n < (size_t(slot) + 1) * V)
      throw std::invalid_argument("invalid MTP decode row, slot, token or state");
  }

  void publish(int b, int slot, GenerationState& pool, DeviceLogits& logits) {
    const int row = b * (verified.rows / batch) + cursor[b];
    copy_row(drafts[b].empty() ? work : prefixes, row, pool, slot);
    check_hip(hipMemcpyAsync(logits.values.p + slot * V, verified.values.p + row * V, V * sizeof(float),
                               hipMemcpyDeviceToDevice, stream), "publish MTP logits");
  }

 public:
  Decoder(const ModelBackend& backend, const HipWeights& main_, const MtpWeights& weights,
          const std::string& sparse_, int count)
      : main(main_), sparse(sparse_), drafter(main_, weights, count),
        work(backend.create_state(count)), prefixes(backend.create_state(count * (weights.depth + 1))),
        batch(count), depth(weights.depth), stats(weights.stats), drafts(count), cursor(count) {
    features.resize(3 * batch * (depth + 1) * C, "MTP features");
  }

  ~Decoder() override {
    if (!stats) return;
    int accepted = std::accumulate(hits.begin(), hits.end(), 0);
    std::fprintf(stderr, "[mtp] sweeps=%d accepted=%d tokens=%d hits_by_depth=", sweeps, accepted,
                 sweeps * batch + accepted);
    for (int i = 0; i < depth; ++i) std::fprintf(stderr, "%s%d", i ? "," : "", hits[i]);
    std::fprintf(stderr, " batch=%d\n", batch);
  }

  void verify_batch(const std::vector<int64_t>& tokens, const std::vector<int>& slots,
                    GenerationState& pool, DeviceLogits& logits) override {
    if (tokens.size() != drafts.size() || slots.size() != drafts.size())
      throw std::invalid_argument("invalid MTP batch size");
    for (int b = 0; b < batch; ++b) validate(b, tokens[b], slots[b], pool, logits);
    if (sweeps) drafter.propose(stream, features.p, verified.rows / batch, cursor, tokens, drafts);
    std::vector<std::vector<int64_t>> input(batch);
    for (int b = 0; b < batch; ++b) {
      cursor[b] = 0;
      input[b].push_back(tokens[b]);
      input[b].insert(input[b].end(), drafts[b].begin(), drafts[b].end());
      copy_row(pool, slots[b], work, b);
    }
    if (sweeps) {
      prefix_positions<<<batch, depth + 1, 0, stream>>>(work.elapsed.p, prefixes.elapsed.p);
      check_hip(hipGetLastError(), "MTP prefix positions");
    } else {
      check_hip(hipStreamSynchronize(stream), "prepare first MTP verification");
    }
    VerifyOutputs taps{features.p, prefixes.shift.p, prefixes.wkv_state.p};
    run_backend_forward(cache, main, input, false, sparse, work, verified, nullptr, false, &taps);
    stream = backend_workspace_stream(verified);
    ++sweeps;
    for (int b = 0; b < batch; ++b) publish(b, slots[b], pool, logits);
    check_hip(hipStreamSynchronize(stream), "publish MTP batch");
  }

  bool accept(int b, int token, int slot, GenerationState& pool, DeviceLogits& logits) override {
    validate(b, token, slot, pool, logits);
    if (cursor[b] >= int(drafts[b].size()) || drafts[b][cursor[b]] != token) return false;
    ++hits[cursor[b]++];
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
  return std::make_unique<Decoder>(backend, main, m, sparse, batch);
}
}  // namespace rwkv7_server::modeling

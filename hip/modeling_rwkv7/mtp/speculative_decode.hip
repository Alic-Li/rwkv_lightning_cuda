#include "drafter.hip.hpp"
#include <array>
#include <numeric>
#include <string_view>

namespace rwkv7_server::modeling {
namespace {
using namespace mtp;

__global__ void prefix_positions(const int* elapsed, int* positions) {
  positions[threadIdx.x] = *elapsed + threadIdx.x + 1;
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
  std::vector<int64_t> drafts;
  int cursor = 0;
  int sweeps = 0;
  std::array<int, MaxDepth> hits{};
  hipStream_t stream = nullptr;  // Borrow the verification workspace stream after warmup.

  void copy_row(const GenerationState& src, int i, GenerationState& dst, int j) {
    constexpr int threads = 256;
    const dim3 grid((WkvWords + threads - 1) / threads, Layers);
    copy_prefix<<<grid, threads, 0, stream>>>(state_row(src, i), state_row(dst, j));
    check_hip(hipGetLastError(), "copy MTP state");
  }

  void verify(int token, int slot, const GenerationState& pool) {
    // A cold start needs one plain forward to obtain the first set of taps.
    if (sweeps) drafter.propose(stream, features.p, verified.rows, cursor, token, drafts);
    cursor = 0;
    std::vector<int64_t> batch{token};
    batch.insert(batch.end(), drafts.begin(), drafts.end());
    copy_row(pool, slot, work, 0);
    if (sweeps) {
      prefix_positions<<<1, batch.size(), 0, stream>>>(work.elapsed.p, prefixes.elapsed.p);
      check_hip(hipGetLastError(), "MTP prefix positions");
    } else {
      check_hip(hipStreamSynchronize(stream), "prepare first MTP verification");
    }
    VerifyOutputs taps{features.p, prefixes.shift.p, prefixes.wkv_state.p};
    run_backend_forward(cache, main, {batch}, false, sparse, work, verified, nullptr, false, &taps);
    stream = backend_workspace_stream(verified);
    ++sweeps;
  }

 public:
  Decoder(const ModelBackend& backend, const HipWeights& main_, const MtpWeights& weights,
          const std::string& sparse_)
      : main(main_),
        sparse(sparse_),
        drafter(main_, weights),
        work(backend.create_state(1)),
        prefixes(backend.create_state(weights.depth + 1)) {
    features.resize(3 * (weights.depth + 1) * C, "MTP features");
    drafts.reserve(weights.depth);
  }

  ~Decoder() override {
    const char* stats = std::getenv("RWKV_MTP_STATS");
    if (!stats || std::string_view(stats) != "1") return;
    int accepted = std::accumulate(hits.begin(), hits.end(), 0);
    std::fprintf(stderr, "[mtp] sweeps=%d accepted=%d tokens=%d hits_by_depth=", sweeps, accepted,
                 sweeps + accepted);
    for (int i = 0; i < prefixes.batch_size - 1; ++i) std::fprintf(stderr, "%s%d", i ? "," : "", hits[i]);
    std::fprintf(stderr, "\n");
  }

  bool advance(int token, int slot, GenerationState& pool, DeviceLogits& logits) override {
    if (token < 0 || token >= V || slot < 0 || slot >= state_row_stride(pool) || pool.wkv32 ||
        logits.values.n < (size_t(slot) + 1) * V)
      throw std::invalid_argument("invalid MTP decode slot, token or state");
    const bool match = cursor < int(drafts.size()) && drafts[cursor] == token;
    if (match) {
      ++hits[cursor++];
    } else {
      verify(token, slot, pool);
    }
    copy_row(drafts.empty() ? work : prefixes, cursor, pool, slot);
    check_hip(hipMemcpyAsync(logits.values.p + slot * V, verified.values.p + cursor * V, V * sizeof(float),
                               hipMemcpyDeviceToDevice, stream),
               "publish MTP logits");
    check_hip(hipStreamSynchronize(stream), "publish MTP state");
    return match;
  }
};
}  // namespace

std::unique_ptr<SpeculativeDecoder> make_decoder(const ModelBackend& backend, const HipWeights& main,
                                                 const MtpWeights& m, const std::string& sparse) {
  return std::make_unique<Decoder>(backend, main, m, sparse);
}
}  // namespace rwkv7_server::modeling

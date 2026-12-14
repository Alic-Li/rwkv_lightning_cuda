#include "drafter.cuh"
#include "copy_slice.cuh"
#include <array>
#include <numeric>
#include <string_view>

namespace rwkv7_server::modeling {
namespace {
using namespace mtp;

__global__ void prefix_positions(const int* elapsed, int* positions) {
  positions[threadIdx.x] = *elapsed + threadIdx.x + 1;
}

// A verification sweep evaluates [sampled token, draft 1, ..., draft K].
// Keep the speculative states private until the regular sampler accepts each token.
class Decoder final : public SpeculativeDecoder {
  const CudaWeights& main;
  std::string sparse;
  Drafter drafter;
  GenerationState work, prefixes;
  DeviceBuffer<half> features;
  DeviceLogits verified;
  std::vector<int64_t> drafts;
  int cursor = 0;
  int sweeps = 0;
  std::array<int, MaxDepth> hits{};
  cudaStream_t stream = nullptr;  // Borrow the verification workspace stream after warmup.

  void copy_row(const GenerationState& src, int i, GenerationState& dst, int j) {
    rwkv7_v4_copy_state_slice_launch(stream, Layers, state_row_stride(src), i, state_row_stride(dst), j, 1, C,
                                     C * HeadSize, src.shift.p, dst.shift.p, src.wkv_state.p, dst.wkv_state.p,
                                     nullptr, nullptr, src.elapsed.p, dst.elapsed.p);
    check_cuda(cudaGetLastError(), "copy MTP state");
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
      check_cuda(cudaGetLastError(), "MTP prefix positions");
    } else {
      check_cuda(cudaStreamSynchronize(stream), "prepare first MTP verification");
    }
    VerifyOutputs taps{features.p, prefixes.shift.p, prefixes.wkv_state.p};
    run_backend_forward(main, {batch}, false, sparse, work, verified, true, nullptr, &taps);
    stream = backend_workspace_stream(verified);
    ++sweeps;
  }

 public:
  Decoder(const ModelBackend& backend, const CudaWeights& main_, const MtpWeights& weights,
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
    check_cuda(cudaMemcpyAsync(logits.values.p + slot * V, verified.values.p + cursor * V, V * sizeof(float),
                               cudaMemcpyDeviceToDevice, stream),
               "publish MTP logits");
    check_cuda(cudaStreamSynchronize(stream), "publish MTP state");
    return match;
  }
};
}  // namespace

std::unique_ptr<SpeculativeDecoder> make_decoder(const ModelBackend& backend, const CudaWeights& main,
                                                 const MtpWeights& m, const std::string& sparse) {
  return std::make_unique<Decoder>(backend, main, m, sparse);
}
}  // namespace rwkv7_server::modeling

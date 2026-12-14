#include "drafter.cuh"
#include "copy_slice.cuh"
#include <array>
#include <numeric>

namespace rwkv7_server::modeling {
namespace {
using namespace mtp;

__global__ void prefix_positions(const int* elapsed, int* positions) {
  positions[blockIdx.x * blockDim.x + threadIdx.x] = elapsed[blockIdx.x] + threadIdx.x + 1;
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
  const int batch, depth;
  const bool stats;
  std::vector<std::vector<int64_t>> drafts;
  std::vector<int> cursor;
  int sweeps = 0;
  std::array<int, MaxDepth> hits{};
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
    const int row = b * (verified.rows / batch) + cursor[b];
    copy_row(drafts[b].empty() ? work : prefixes, row, pool, slot);
    check_cuda(cudaMemcpyAsync(logits.values.p + slot * V, verified.values.p + row * V, V * sizeof(float),
                               cudaMemcpyDeviceToDevice, stream), "publish MTP logits");
  }

 public:
  Decoder(const ModelBackend& backend, const CudaWeights& main_, const MtpWeights& weights,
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
      check_cuda(cudaGetLastError(), "MTP prefix positions");
    } else {
      check_cuda(cudaStreamSynchronize(stream), "prepare first MTP verification");
    }
    VerifyOutputs taps{features.p, prefixes.shift.p, prefixes.wkv_state.p};
    run_backend_forward(main, input, false, sparse, work, verified, false, nullptr, &taps);
    stream = backend_workspace_stream(verified);
    ++sweeps;
    for (int b = 0; b < batch; ++b) publish(b, slots[b], pool, logits);
    check_cuda(cudaStreamSynchronize(stream), "publish MTP batch");
  }

  bool accept(int b, int token, int slot, GenerationState& pool, DeviceLogits& logits) override {
    validate(b, token, slot, pool, logits);
    if (cursor[b] >= int(drafts[b].size()) || drafts[b][cursor[b]] != token) return false;
    ++hits[cursor[b]++];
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
  return std::make_unique<Decoder>(backend, main, m, sparse, batch);
}
}  // namespace rwkv7_server::modeling

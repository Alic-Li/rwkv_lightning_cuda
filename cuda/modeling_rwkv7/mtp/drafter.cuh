#pragma once

#include "forward.hpp"
#include "mtp_config.hpp"
#include "pinned_host_buffer.hpp"

namespace rwkv7_server::modeling {
struct MtpWeights {
  using Buffer = DeviceBuffer<half>;
  struct Norm {
    Buffer weight, bias;
  };
  int depth = mtp::DefaultDepth;
  bool stats = false;
  Norm hidden, tap0, tap1, embedding, recurrent, output, ln0, ln1, ln2;
  Buffer fusion, projection, depth_bias;
  Buffer q, k, v, gate, out, q_norm, k_norm;
  Buffer mix, key, value, head;
  DeviceBuffer<int32_t> ids;
};

namespace mtp {
class Drafter {
 public:
  Drafter(const CudaWeights& main, const MtpWeights& weights, int batch);
  // The prefix buffers are valid from verification through the last accept,
  // until propose() reuses them. The features survive both phases.
  const VerifyOutputs& verification_outputs() const { return taps; }
  // Replace the previous guesses after consuming the accepted prefix and
  // the new main-model token. Features use the previous verification stride.
  void propose(cudaStream_t stream, int width, const std::vector<int>& accepted,
               const std::vector<int64_t>& input, std::vector<std::vector<int64_t>>& drafts);

 private:
  void block(int width, int depth, const int32_t* input, int32_t* next, const half* features,
             int stride);
  const MtpWeights& m;
  const half* embedding;
  const int batch;
  std::vector<int> positions;
  cudaStream_t stream = nullptr;
  PinnedHostBuffer host;
  HalfArena scratch;
  std::size_t scratch_begin;
  half *keys, *values, *shift, *hidden;
  int32_t* tokens;
  VerifyOutputs taps{};
};
}  // namespace mtp
}  // namespace rwkv7_server::modeling

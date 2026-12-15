// Copied from src/state_tuning; independent BF16 training implementation.
#include "rwkv/bf16_training/training.hpp"

#include "rwkv/bf16_training/runtime.hpp"

#include <stdexcept>

#include "rwkv/bf16_training/ops.hpp"

namespace rwkv_bf16_training {
namespace {

constexpr int kThreads = 256;
constexpr float kLnEps = 1.0e-5f;

__global__ __launch_bounds__(kThreads) void broadcast_state_kernel_v4(
    int B, std::size_t lane4, const float4 *__restrict__ source4,
    float4 *__restrict__ destination4) {
  const std::size_t i4 =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t total4 = static_cast<std::size_t>(B) * lane4;
  if (i4 < total4)
    destination4[i4] = source4[i4 % lane4];
}

__global__ void broadcast_state_kernel(int B, std::size_t lane,
                                       const float *__restrict__ source,
                                       float *__restrict__ destination) {
  const std::size_t i =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t total = static_cast<std::size_t>(B) * lane;
  if (i < total)
    destination[i] = source[i % lane];
}

int blocks(std::size_t n) {
  return static_cast<int>((n + kThreads - 1) / kThreads);
}

void check(hipError_t error) {
  if (error != hipSuccess)
    throw std::runtime_error(hipGetErrorString(error));
}

} // namespace

const bf16 *model_forward_state_tuning_bf16(
    hipStream_t stream, int layers, int B, int T,
    const FrozenBlockWeights *weights, BlockTapeView *tapes, const bf16 *input,
    const float *time_state, bf16 *shifts, const bf16 *ln_out_weight,
    const bf16 *ln_out_bias, const bf16 *head_weight_orig, int vocab,
    bf16 *activation_ping, bf16 *activation_pong, float *state_batch,
    float *state_final, bf16 *block_workspace,
    std::size_t block_workspace_elements, bf16 *final_normalized, bf16 *logits,
    float *carried_states, bool compute_logits, const int *offsets,
    bool record_tape, const std::uint8_t *doc_start,
    const ForwardFeatures *features) {
  if (layers <= 0 || B <= 0 || T <= 0 || vocab <= 0 || !weights || !tapes ||
      !input || !time_state || !shifts || !ln_out_weight || !ln_out_bias ||
      !head_weight_orig || !activation_ping || !activation_pong ||
      !state_batch || !state_final || !block_workspace || !final_normalized ||
      !logits) {
    throw std::invalid_argument("invalid state-tuning model forward arguments");
  }
  const int C = weights[0].channels;
  const int H = weights[0].heads;
  if (H <= 0 || C <= 0 || C % H)
    throw std::invalid_argument("invalid state-tuning model head dimensions");
  const int N = C / H;
  if (N != 64)
    throw std::invalid_argument("state-tuning model requires N=64");
  const int rows = (offsets ? 1 : B) * T;
  const std::size_t row_elements = static_cast<std::size_t>(rows) * C;
  const std::size_t state_lane = static_cast<std::size_t>(H) * N * N;
  if (features) {
    if (features->first_layer < 0 || features->first_layer >= layers ||
        features->second_layer < 0 || features->second_layer >= layers ||
        !features->first || !features->second || !features->normalized ||
        !features->embedding)
      throw std::invalid_argument("invalid forward feature destinations");
    check(hipMemcpyAsync(features->embedding, input, row_elements * sizeof(bf16),
                          hipMemcpyDeviceToDevice, stream));
  }
  if (!carried_states)
    check(hipMemsetAsync(
        shifts, 0, static_cast<std::size_t>(layers) * 2 * B * C * sizeof(bf16),
        stream));
  check(hipMemcpyAsync(activation_ping, input, row_elements * sizeof(bf16),
                        hipMemcpyDeviceToDevice, stream));
  const bf16 *current = activation_ping;
  bf16 *next = activation_pong;
  for (int layer = 0; layer < layers; ++layer) {
    if (weights[layer].channels != C || weights[layer].heads != H) {
      throw std::invalid_argument("all forward blocks must share C and H");
    }
    const std::size_t required =
        block_forward_workspace_bf16_elements(1, rows, weights[layer]);
    if (required > block_workspace_elements) {
      throw std::invalid_argument("model forward block workspace is too small");
    }
    float *initial = state_batch;
    float *final_out = state_final;
    if (carried_states) {
      initial = carried_states + static_cast<std::size_t>(layer) * B * state_lane;
      final_out = initial;
    } else {
      const float *src_state =
          time_state + static_cast<std::size_t>(layer) * state_lane;
      if ((state_lane & 3) == 0 &&
          ((reinterpret_cast<std::uintptr_t>(src_state) |
            reinterpret_cast<std::uintptr_t>(state_batch)) &
           15u) == 0) {
        const std::size_t lane4 = state_lane >> 2;
        broadcast_state_kernel_v4<<<
            blocks(static_cast<std::size_t>(B) * lane4), kThreads, 0, stream>>>(
            B, lane4, reinterpret_cast<const float4 *>(src_state),
            reinterpret_cast<float4 *>(state_batch));
      } else {
        broadcast_state_kernel<<<
            blocks(static_cast<std::size_t>(B) * state_lane), kThreads, 0,
            stream>>>(B, state_lane, src_state, state_batch);
      }
    }
    bf16 *att_shift = shifts + static_cast<std::size_t>(layer) * 2 * B * C;
    bf16 *ffn_shift = att_shift + static_cast<std::size_t>(B) * C;
    block_forward_state_tuning_bf16(
        stream, B, T, current, att_shift, ffn_shift, initial, final_out,
        tapes[0].v_first, next, weights[layer], tapes[layer], block_workspace,
        block_workspace_elements, layer == 0, offsets, record_tape, doc_start);
    if (features) {
      if (layer == features->first_layer)
        check(hipMemcpyAsync(features->first, next, row_elements * sizeof(bf16),
                              hipMemcpyDeviceToDevice, stream));
      if (layer == features->second_layer)
        check(hipMemcpyAsync(features->second, next, row_elements * sizeof(bf16),
                              hipMemcpyDeviceToDevice, stream));
    }
    current = next;
    next = next == activation_ping ? activation_pong : activation_ping;
  }
  if (features)
    rwkv7_v3a_layer_norm_bf16_launch(stream, rows, C, current, ln_out_weight,
                                    ln_out_bias, features->normalized, kLnEps);
  if (compute_logits) {
    rwkv7_v3a_layer_norm_bf16_launch(stream, rows, C, current, ln_out_weight,
                                    ln_out_bias, final_normalized, kLnEps);
    rwkv7_v3a_linear_bf16_orig_launch(stream, rows, C, vocab, final_normalized,
                                     head_weight_orig, logits);
  }
  return current;
}

} // namespace rwkv_bf16_training

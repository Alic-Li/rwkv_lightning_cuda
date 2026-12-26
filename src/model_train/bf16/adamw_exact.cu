// IEEE-754 exact FP32 AdamW update kernel.
// Compiled with --prec-div=true --prec-sqrt=true --ftz=false so subnormals and
// BlinkDL-standard eps=1e-18 are preserved without --use_fast_math flushing.
#include "rwkv/bf16_training/training.hpp"

#include "rwkv/bf16_training/runtime.hpp"

#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace rwkv_bf16_training {
namespace {

constexpr int kThreads = 256;

int blocks(std::size_t n) {
  return static_cast<int>((n + kThreads - 1) / kThreads);
}

__global__ void adam_kernel(float *__restrict__ parameter,
                            float *__restrict__ gradient,
                            float *__restrict__ moment1,
                            float *__restrict__ moment2, std::size_t elements,
                            float lr, float beta1, float beta2, float inv_bias1,
                            float inv_sqrt_bias2, float epsilon,
                            float weight_decay, float grad_scale,
                            bool zero_gradient) {
  const std::size_t i =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= elements)
    return;
  const float g = gradient[i] * grad_scale;
  const float m = beta1 * moment1[i] + (1.0f - beta1) * g;
  const float v = beta2 * moment2[i] + (1.0f - beta2) * g * g;
  moment1[i] = m;
  moment2[i] = v;
  // Decoupled AdamW weight decay (does not pollute first/second moments).
  float p = parameter[i];
  if (weight_decay != 0.0f)
    p *= (1.0f - lr * weight_decay);
  // Matches PyTorch / BlinkDL AdamW: sqrt(v) / sqrt(1 - beta2^t) + eps.
  const float denom = sqrtf(v) * inv_sqrt_bias2 + epsilon;
  parameter[i] = p - lr * (m * inv_bias1) / denom;
  if (zero_gradient)
    gradient[i] = 0.0f;
}

} // namespace

void adam_update_state_f32(cudaStream_t stream, float *time_state,
                           float *gradient, float *moment1, float *moment2,
                           std::size_t elements, std::uint64_t step,
                           const AdamConfig &config, bool zero_gradient) {
  if (!time_state || !gradient || !moment1 || !moment2 || elements == 0 ||
      step == 0 || !std::isfinite(config.learning_rate) ||
      config.learning_rate <= 0.0f || config.beta1 < 0.0f ||
      config.beta1 >= 1.0f || config.beta2 < 0.0f || config.beta2 >= 1.0f ||
      !std::isfinite(config.epsilon) || config.epsilon <= 0.0f ||
      !std::isfinite(config.weight_decay) || config.weight_decay < 0.0f ||
      config.learning_rate * config.weight_decay >= 1.0f ||
      !std::isfinite(config.grad_scale) || config.grad_scale <= 0.0f) {
    throw std::invalid_argument("invalid state Adam arguments");
  }
  const double b1 = static_cast<double>(config.beta1);
  const double b2 = static_cast<double>(config.beta2);
  const double s = static_cast<double>(step);
  const float inv_bias1 =
      static_cast<float>(1.0 / (1.0 - std::pow(b1, s)));
  const float inv_sqrt_bias2 =
      static_cast<float>(1.0 / std::sqrt(1.0 - std::pow(b2, s)));
  adam_kernel<<<blocks(elements), kThreads, 0, stream>>>(
      time_state, gradient, moment1, moment2, elements, config.learning_rate,
      config.beta1, config.beta2, inv_bias1, inv_sqrt_bias2, config.epsilon,
      config.weight_decay, config.grad_scale, zero_gradient);
}

} // namespace rwkv_bf16_training

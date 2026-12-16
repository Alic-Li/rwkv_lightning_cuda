#pragma once
#include "rwkv/bf16_training/training.hpp"
#include <cstdint>
namespace rwkv_bf16_nora {
// Opt-in single-BF16 latent mode (--nora-fast-bf16 / RWKV_NORA_FAST_BF16=1):
// skips [hi|lo] 2x-rank doubling and accumulates dA/dB directly in FP32,
// halving NoRA GEMM FLOPs on 4/6 products and saving forward_twice VRAM.
void set_fast_bf16(bool enabled);
bool fast_bf16_enabled();
// Monotonic per-thread counter incremented whenever thread-local NoRA scratch
// buffers reallocate, so captured CUDA Graphs can invalidate stale pointers.
std::uint64_t scratch_generation();
void forward(cudaStream_t, int, const rwkv_bf16_miss::Linear &, const bf16 *,
             bf16 *, float *);
// dx may be null when only adapter parameter gradients are needed.
void backward(cudaStream_t, int, const rwkv_bf16_miss::Linear &, const bf16 *x,
              const float *latent, const bf16 *dy, bf16 *dx,
              float *latent_gradient);
// Reconstructs inputs from the chunk tape plus its incoming shifts. Only one
// block's scratch is live; no rows*in activation per adapter/layer is retained.
void gate_backward(cudaStream_t, const rwkv_bf16_training::BlockTapeView &,
                   int channels, int rank, const bf16 *mix, const bf16 *first,
                   const bf16 *hidden, const bf16 *dh, const bf16 *dy,
                   bf16 *scratch, float *gradient);
void backward_target(cudaStream_t,
                     const rwkv_bf16_training::FrozenBlockWeights &,
                     const rwkv_bf16_training::BlockTapeView &, int target,
                     const bf16 *dy, bf16 *dx);
void refresh_weight_twice(cudaStream_t, int rows, int cols, bool side,
                          const bf16 *src, bf16 *dst);
} // namespace rwkv_bf16_nora

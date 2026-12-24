// Copied from src/state_tuning; independent BF16 training implementation.
#include "rwkv/bf16_training/training.hpp"

#include "rwkv/bf16_training/runtime.hpp"

#include <algorithm>
#include <cstdint>
#include <stdexcept>

#include "rwkv/bf16_training/ops.hpp"

namespace rwkv_bf16_training {
namespace {

constexpr int kThreads = 256;

__device__ __forceinline__ float warp_sum(float value) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1)
    value += __shfl_down_sync(0xffffffffu, value, offset);
  return value;
}

__device__ __forceinline__ float warp_all_sum(float value) {
#pragma unroll
  for (int mask = 16; mask > 0; mask >>= 1)
    value += __shfl_xor_sync(0xffffffffu, value, mask);
  return value;
}

// One 32-thread warp computes exact GroupNorm backward for one 64-element head
// group (2 elements in registers per thread, 0 shared memory, 0 barriers).
__global__ void group_norm_64_backward_kernel(int group_count,
                                              std::size_t total_groups,
                                              const bf16 *__restrict__ x,
                                              const bf16 *__restrict__ weight,
                                              const bf16 *__restrict__ dy,
                                              bf16 *__restrict__ dx,
                                              float eps) {
  const std::size_t group =
      (static_cast<std::size_t>(blockIdx.x) * (kThreads >> 5)) +
      (threadIdx.x >> 5);
  if (group >= total_groups)
    return;
  const int lane = threadIdx.x & 31;
  const std::size_t offset = group * 64;
  const int w_offset = static_cast<int>(group % group_count) * 64;
  const float x0 = to_float(x[offset + lane]);
  const float x1 = to_float(x[offset + lane + 32]);
  const float sdy0 =
      to_float(dy[offset + lane]) * to_float(weight[w_offset + lane]);
  const float sdy1 =
      to_float(dy[offset + lane + 32]) * to_float(weight[w_offset + lane + 32]);
  constexpr float kInvN = 1.0f / 64.0f;
  const float mean = warp_all_sum(x0 + x1) * kInvN;
  const float d0 = x0 - mean;
  const float d1 = x1 - mean;
  const float rstd = rsqrtf(warp_all_sum(d0 * d0 + d1 * d1) * kInvN + eps);
  const float xhat0 = d0 * rstd;
  const float xhat1 = d1 * rstd;
  const float mean_d = warp_all_sum(sdy0 + sdy1) * kInvN;
  const float mean_dxh = warp_all_sum(sdy0 * xhat0 + sdy1 * xhat1) * kInvN;
  dx[offset + lane] = to_bf16(rstd * (sdy0 - mean_d - xhat0 * mean_dxh));
  dx[offset + lane + 32] = to_bf16(rstd * (sdy1 - mean_d - xhat1 * mean_dxh));
}

__device__ __forceinline__ float block_sum_slot(float value, float *scratch) {
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  value = warp_sum(value);
  if (lane == 0) scratch[warp] = value;
  __syncthreads();
  if (warp == 0) {
    float v = lane < 8 ? scratch[lane] : 0.0f;
    v = warp_sum(v);
    if (lane == 0) scratch[0] = v;
  }
  __syncthreads();
  return scratch[0];
}

__device__ __forceinline__ void block_sum2_slot(
    float a, float b, float *sa, float *sb, float &out_a, float &out_b) {
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  a = warp_sum(a);
  b = warp_sum(b);
  if (lane == 0) {
    sa[warp] = a;
    sb[warp] = b;
  }
  __syncthreads();
  if (warp == 0) {
    float va = lane < 8 ? sa[lane] : 0.0f;
    float vb = lane < 8 ? sb[lane] : 0.0f;
    va = warp_sum(va);
    vb = warp_sum(vb);
    if (lane == 0) {
      sa[0] = va;
      sb[0] = vb;
    }
  }
  __syncthreads();
  out_a = sa[0];
  out_b = sb[0];
}

__global__ void norm_backward_kernel(int group_size, int group_count,
                                     const bf16 *__restrict__ x,
                                     const bf16 *__restrict__ weight,
                                     const bf16 *__restrict__ dy,
                                     bf16 *__restrict__ dx, float eps,
                                     const bf16 *__restrict__ residual_grad) {
  const std::size_t group = static_cast<std::size_t>(blockIdx.x);
  const std::size_t offset = group * static_cast<std::size_t>(group_size);
  const std::size_t weight_offset =
      static_cast<std::size_t>(blockIdx.x % group_count) *
      static_cast<std::size_t>(group_size);
  float local_x = 0.0f;
  for (int i = threadIdx.x; i < group_size; i += blockDim.x) {
    const float value = to_float(x[offset + i]);
    local_x += value;
  }
  __shared__ float s_mean[8], s_var[8], s_d[8], s_dxh[8];
  const float sum_x = block_sum_slot(local_x, s_mean);
  const float mean = sum_x / group_size;
  float local_x2 = 0.0f;
  for (int i = threadIdx.x; i < group_size; i += blockDim.x) {
    const float centered = to_float(x[offset + i]) - mean;
    local_x2 += centered * centered;
  }
  const float variance = block_sum_slot(local_x2, s_var) / group_size;
  const float rstd = rsqrtf(variance + eps);

  float local_d = 0.0f;
  float local_dxhat_xhat = 0.0f;
  for (int i = threadIdx.x; i < group_size; i += blockDim.x) {
    const float xhat = (to_float(x[offset + i]) - mean) * rstd;
    const float scaled_dy =
        to_float(dy[offset + i]) * to_float(weight[weight_offset + i]);
    local_d += scaled_dy;
    local_dxhat_xhat += scaled_dy * xhat;
  }
  float sum_d = 0.0f, sum_d_xhat = 0.0f;
  block_sum2_slot(local_d, local_dxhat_xhat, s_d, s_dxh, sum_d, sum_d_xhat);
  for (int i = threadIdx.x; i < group_size; i += blockDim.x) {
    const float xhat = (to_float(x[offset + i]) - mean) * rstd;
    const float scaled_dy =
        to_float(dy[offset + i]) * to_float(weight[weight_offset + i]);
    const float value = rstd * (scaled_dy - sum_d / group_size -
                                xhat * sum_d_xhat / group_size);
    const bf16 d_norm = to_bf16(value);
    dx[offset + i] = residual_grad
                         ? to_bf16(to_float(residual_grad[offset + i]) +
                                   to_float(d_norm))
                         : d_norm;
  }
}

__global__ void norm_backward_cached_kernel(
    int C, const bf16 *__restrict__ x, const bf16 *__restrict__ weight,
    const bf16 *__restrict__ dy, bf16 *__restrict__ dx, float eps,
    const bf16 *__restrict__ residual_grad) {
  const size_t offset = static_cast<size_t>(blockIdx.x) * C;
  float reg_x[32];
  float reg_sdy[32];
  float local_x = 0.0f;
  int n = 0;
  for (int i = threadIdx.x; i < C; i += kThreads, ++n) {
    const float xv = to_float(x[offset + i]);
    reg_x[n] = xv;
    reg_sdy[n] = to_float(dy[offset + i]) * to_float(weight[i]);
    local_x += xv;
  }
  __shared__ float s_mean[8], s_var[8], s_d[8], s_dxh[8];
  const float mean = block_sum_slot(local_x, s_mean) / C;
  float local_x2 = 0.0f;
  for (int k = 0; k < n; ++k) {
    const float centered = reg_x[k] - mean;
    local_x2 += centered * centered;
  }
  const float rstd = rsqrtf(block_sum_slot(local_x2, s_var) / C + eps);
  float local_d = 0.0f;
  float local_dxhat_xhat = 0.0f;
  for (int k = 0; k < n; ++k) {
    const float xhat = (reg_x[k] - mean) * rstd;
    const float sdy = reg_sdy[k];
    local_d += sdy;
    local_dxhat_xhat += sdy * xhat;
  }
  float sum_d = 0.0f, sum_d_xhat = 0.0f;
  block_sum2_slot(local_d, local_dxhat_xhat, s_d, s_dxh, sum_d, sum_d_xhat);
  n = 0;
  for (int i = threadIdx.x; i < C; i += kThreads, ++n) {
    const float xhat = (reg_x[n] - mean) * rstd;
    const float value =
        rstd * (reg_sdy[n] - sum_d / C - xhat * sum_d_xhat / C);
    const bf16 d_norm = to_bf16(value);
    dx[offset + i] = residual_grad
                         ? to_bf16(to_float(residual_grad[offset + i]) +
                                   to_float(d_norm))
                         : d_norm;
  }
}

struct SixPointers {
  const bf16 *p0;
  const bf16 *p1;
  const bf16 *p2;
  const bf16 *p3;
  const bf16 *p4;
  const bf16 *p5;
};

__device__ __forceinline__ const bf16 *select_ptr(SixPointers p, int i) {
  switch (i) {
  case 0:
    return p.p0;
  case 1:
    return p.p1;
  case 2:
    return p.p2;
  case 3:
    return p.p3;
  case 4:
    return p.p4;
  default:
    return p.p5;
  }
}

inline bool is_aligned16(const void *p) {
  return (reinterpret_cast<std::uintptr_t>(p) & 15u) == 0u;
}
inline bool is_aligned8(const void *p) {
  return (reinterpret_cast<std::uintptr_t>(p) & 7u) == 0u;
}

__global__ void time_mix_backward_row_scalar_kernel(
    int B, int T, int C, const int *__restrict__ offsets,
    const std::uint8_t *__restrict__ doc_start, int branches, SixPointers grads,
    SixPointers mixes, bf16 *__restrict__ dx) {
  const long long row = blockIdx.x;
  __shared__ int s_has_next;
  if (threadIdx.x == 0) {
    const bool last = lane_row(offsets, B, T, row).last;
    s_has_next = (!last && !(doc_start && doc_start[row + 1])) ? 1 : 0;
  }
  __syncthreads();
  const bool has_next = s_has_next != 0;
  const std::size_t row_off = static_cast<std::size_t>(row) * C;
  const std::size_t next_off = row_off + static_cast<std::size_t>(C);
  for (int c = threadIdx.x; c < C; c += blockDim.x) {
    float value = 0.0f;
    for (int branch = 0; branch < branches; ++branch) {
      const bf16 *grad = select_ptr(grads, branch);
      const float mix = to_float(select_ptr(mixes, branch)[c]);
      value += to_float(grad[row_off + c]) * (1.0f - mix);
      if (has_next)
        value += to_float(grad[next_off + c]) * mix;
    }
    dx[row_off + c] = to_bf16(value);
  }
}

template <int FixedBranches>
__global__ void time_mix_backward_row_vec8_kernel(
    int B, int T, int C8, const int *__restrict__ offsets,
    const std::uint8_t *__restrict__ doc_start, int branches, SixPointers grads,
    SixPointers mixes, bf16 *__restrict__ dx) {
  const long long row = blockIdx.x;
  __shared__ int s_has_next;
  if (threadIdx.x == 0) {
    const bool last = lane_row(offsets, B, T, row).last;
    s_has_next = (!last && !(doc_start && doc_start[row + 1])) ? 1 : 0;
  }
  __syncthreads();
  const bool has_next = s_has_next != 0;
  const std::size_t row_off8 = static_cast<std::size_t>(row) * C8;
  const std::size_t next_off8 = row_off8 + static_cast<std::size_t>(C8);
  uint4 *dx4 = reinterpret_cast<uint4 *>(dx) + row_off8;
  const int count = FixedBranches > 0 ? FixedBranches : branches;
  for (int c = threadIdx.x; c < C8; c += blockDim.x) {
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (int branch = 0; branch < count; ++branch) {
      const uint4 *grad4 =
          reinterpret_cast<const uint4 *>(select_ptr(grads, branch));
      const uint4 *mix4 =
          reinterpret_cast<const uint4 *>(select_ptr(mixes, branch));
      const uint4 mu = mix4[c];
      const uint4 gu = grad4[row_off8 + c];
      const uint4 gnu = has_next ? grad4[next_off8 + c] : uint4{};
      const bf16 *mp = reinterpret_cast<const bf16 *>(&mu);
      const bf16 *gp = reinterpret_cast<const bf16 *>(&gu);
      const bf16 *gnp = reinterpret_cast<const bf16 *>(&gnu);
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        const float mix = to_float(mp[k]);
        acc[k] += to_float(gp[k]) * (1.0f - mix);
        if (has_next)
          acc[k] += to_float(gnp[k]) * mix;
      }
    }
    uint4 out_u;
    bf16 *op = reinterpret_cast<bf16 *>(&out_u);
#pragma unroll
    for (int k = 0; k < 8; ++k)
      op[k] = to_bf16(acc[k]);
    dx4[c] = out_u;
  }
}

// An empty packed lane keeps shift unchanged in forward (shift_out = shift_in),
// so exact backward passes final_d_shift straight through (0 if null).
// A doc_start boundary resets shift_in to 0, so its d_shift is always 0.
__global__ void shift_backward_kernel(int B, int T, int C,
                                      const int *__restrict__ offsets,
                                      const std::uint8_t *__restrict__ doc_start,
                                      int branches, SixPointers grads,
                                      SixPointers mixes,
                                      const bf16 *__restrict__ final_d_shift,
                                      bf16 *__restrict__ d_shift) {
  const long long idx =
      static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  const long long elements = static_cast<long long>(B) * C;
  if (idx >= elements)
    return;
  const int c = static_cast<int>(idx % C);
  const int batch = static_cast<int>(idx / C);
  const long long first_row =
      offsets ? offsets[batch] : static_cast<long long>(batch) * T;
  if (offsets && offsets[batch + 1] == offsets[batch]) {
    d_shift[idx] = final_d_shift ? final_d_shift[idx] : to_bf16(0.0f);
    return;
  }
  if (doc_start && doc_start[first_row]) {
    d_shift[idx] = to_bf16(0.0f);
    return;
  }
  const long long first = first_row * C + c;
  float value = 0.0f;
  for (int branch = 0; branch < branches; ++branch) {
    value += to_float(select_ptr(grads, branch)[first]) *
             to_float(select_ptr(mixes, branch)[c]);
  }
  d_shift[idx] = to_bf16(value);
}

enum class ElementOp { ReluSquare, Sigmoid, Tanh, Add, AddInplace };

__global__ void last_shift_kernel(int T, int C, int count, const int *offsets,
                                  bf16 *dx, const bf16 *shift) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  const int b = i / C;
  if (i < count && (!offsets || offsets[b + 1] > offsets[b])) {
    const long long end =
        offsets ? offsets[b + 1] : static_cast<long long>(b) * T + T;
    const long long j = (end - 1) * C + i % C;
    dx[j] = to_bf16(to_float(dx[j]) + to_float(shift[i]));
  }
}

template <ElementOp Op>
__device__ __forceinline__ float apply_element_op(float xv, float yv) {
  if constexpr (Op == ElementOp::ReluSquare) {
    return xv > 0.0f ? 2.0f * xv * yv : 0.0f;
  } else if constexpr (Op == ElementOp::Sigmoid) {
    return xv * (1.0f - xv) * yv;
  } else if constexpr (Op == ElementOp::Tanh) {
    return (1.0f - xv * xv) * yv;
  } else {
    return xv + yv;
  }
}

template <ElementOp Op>
__global__ void element_kernel(const bf16 *x, const bf16 *y, bf16 *out,
                               std::size_t elements) {
  const std::size_t i =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= elements)
    return;
  const float xv = to_float(x[i]);
  const float yv = y ? to_float(y[i]) : 0.0f;
  out[i] = to_bf16(apply_element_op<Op>(xv, yv));
}

template <ElementOp Op>
__global__ void element_vec8_kernel(const bf16 *x, const bf16 *y, bf16 *out,
                                    std::size_t n_vec8, std::size_t elements) {
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < n_vec8) {
    const uint4 xu = reinterpret_cast<const uint4 *>(x)[idx];
    const uint4 yu = y ? reinterpret_cast<const uint4 *>(y)[idx] : uint4{};
    const bf16 *xp = reinterpret_cast<const bf16 *>(&xu);
    const bf16 *yp = reinterpret_cast<const bf16 *>(&yu);
    uint4 ou;
    bf16 *op = reinterpret_cast<bf16 *>(&ou);
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const float xv = to_float(xp[k]);
      const float yv = y ? to_float(yp[k]) : 0.0f;
      op[k] = to_bf16(apply_element_op<Op>(xv, yv));
    }
    reinterpret_cast<uint4 *>(out)[idx] = ou;
  }
  if (idx == 0) {
    for (std::size_t i = n_vec8 * 8; i < elements; ++i) {
      const float xv = to_float(x[i]);
      const float yv = y ? to_float(y[i]) : 0.0f;
      out[i] = to_bf16(apply_element_op<Op>(xv, yv));
    }
  }
}

int blocks_for(std::size_t elements) {
  return static_cast<int>((elements + kThreads - 1) / kThreads);
}

template <ElementOp Op>
void launch_element_op(cudaStream_t stream, const bf16 *x, const bf16 *y,
                       bf16 *out, std::size_t elements) {
  if (elements == 0)
    return;
  if (elements >= 8 && is_aligned16(x) && is_aligned16(out) &&
      (!y || is_aligned16(y))) {
    const std::size_t n8 = elements >> 3;
    element_vec8_kernel<Op><<<blocks_for(n8), kThreads, 0, stream>>>(
        x, y, out, n8, elements);
  } else {
    element_kernel<Op><<<blocks_for(elements), kThreads, 0, stream>>>(
        x, y, out, elements);
  }
}

void require_dims(int rows, int in_features, int out_features) {
  if (rows <= 0 || in_features <= 0 || out_features <= 0) {
    throw std::invalid_argument(
        "state-tuning linear dimensions must be positive");
  }
}

SixPointers pack(const bf16 *const *pointers, int count) {
  SixPointers result{};
  const bf16 **fields[] = {&result.p0, &result.p1, &result.p2,
                           &result.p3, &result.p4, &result.p5};
  for (int i = 0; i < count; ++i) {
    if (!pointers[i])
      throw std::invalid_argument("null time-mix branch pointer");
    *fields[i] = pointers[i];
  }
  return result;
}

} // namespace

void linear_orig_backward_input_bf16(cudaStream_t stream, int rows,
                                     int in_features, int out_features,
                                     const bf16 *dy,
                                     const bf16 *frozen_weight_orig, bf16 *dx) {
  require_dims(rows, in_features, out_features);
  if (!dy || !frozen_weight_orig || !dx)
    throw std::invalid_argument("null linear pointer");
  rwkv7_v3a_linear_bf16_launch(stream, rows, out_features, in_features, dy,
                               frozen_weight_orig, dx);
}

void add_last_shift_gradient(cudaStream_t stream, int batch, int time,
                             int channels, bf16 *dx, const bf16 *dshift,
                             const int *offsets) {
  if (dshift)
    last_shift_kernel<<<blocks_for(batch * channels), kThreads, 0, stream>>>(
        time, channels, batch * channels, offsets, dx, dshift);
}

void linear_runtime_backward_input_bf16(cudaStream_t stream, int rows,
                                        int in_features, int out_features,
                                        const bf16 *dy,
                                        const bf16 *frozen_weight_runtime,
                                        bf16 *dx) {
  require_dims(rows, in_features, out_features);
  if (!dy || !frozen_weight_runtime || !dx)
    throw std::invalid_argument("null linear pointer");
  rwkv7_v3a_linear_bf16_orig_launch(stream, rows, out_features, in_features, dy,
                                    frozen_weight_runtime, dx);
}

void linear_runtime_backward_input_accumulate_bf16(
    cudaStream_t stream, int rows, int in_features, int out_features,
    const bf16 *dy, const bf16 *frozen_weight_runtime, bf16 *dx) {
  require_dims(rows, in_features, out_features);
  if (!dy || !frozen_weight_runtime || !dx)
    throw std::invalid_argument("null linear pointer");
  rwkv7_v3a_linear_bf16_orig_accumulate_launch(
      stream, rows, out_features, in_features, dy, frozen_weight_runtime, dx);
}

void layer_norm_backward_input_bf16(cudaStream_t stream, int rows, int channels,
                                    const bf16 *x, const bf16 *frozen_weight,
                                    const bf16 *dy, bf16 *dx, float eps,
                                    const bf16 *residual_grad) {
  if (rows <= 0 || channels <= 0 || !x || !frozen_weight || !dy || !dx ||
      eps <= 0.0f) {
    throw std::invalid_argument("invalid layer-norm backward arguments");
  }
  if (channels <= 8192) {
    norm_backward_cached_kernel<<<rows, kThreads, 0, stream>>>(
        channels, x, frozen_weight, dy, dx, eps, residual_grad);
  } else {
    norm_backward_kernel<<<rows, kThreads, 0, stream>>>(
        channels, 1, x, frozen_weight, dy, dx, eps, residual_grad);
  }
}

void group_norm_backward_input_bf16(cudaStream_t stream, int rows, int channels,
                                    int groups, const bf16 *x,
                                    const bf16 *frozen_weight, const bf16 *dy,
                                    bf16 *dx, float eps) {
  if (rows <= 0 || channels <= 0 || groups <= 0 || channels % groups != 0 ||
      !x || !frozen_weight || !dy || !dx || eps <= 0.0f) {
    throw std::invalid_argument("invalid group-norm backward arguments");
  }
  const int group_size = channels / groups;
  const std::size_t total_groups = static_cast<std::size_t>(rows) * groups;
  if (group_size == 64) {
    constexpr std::size_t kWarpsPerBlock = kThreads >> 5;
    const int grid =
        static_cast<int>((total_groups + kWarpsPerBlock - 1) / kWarpsPerBlock);
    group_norm_64_backward_kernel<<<grid, kThreads, 0, stream>>>(
        groups, total_groups, x, frozen_weight, dy, dx, eps);
  } else {
    norm_backward_kernel<<<rows * groups, kThreads, 0, stream>>>(
        group_size, groups, x, frozen_weight, dy, dx, eps, nullptr);
  }
}

void time_mix_backward_input_bf16(cudaStream_t stream, int batch, int time,
                                  int channels, int branches,
                                  const bf16 *const *branch_grads,
                                  const bf16 *const *frozen_mixes, bf16 *dx,
                                  bf16 *d_shift, const int *offsets,
                                  const std::uint8_t *doc_start,
                                  const bf16 *final_d_shift) {
  if (batch <= 0 || time <= 0 || channels <= 0 || branches <= 0 ||
      branches > 6 || !branch_grads || !frozen_mixes || !dx) {
    throw std::invalid_argument("invalid time-mix backward arguments");
  }
  const SixPointers grads = pack(branch_grads, branches);
  const SixPointers mixes = pack(frozen_mixes, branches);
  const std::size_t total_rows =
      static_cast<std::size_t>(offsets ? 1 : batch) * time;
  bool vec_ok = (channels & 7) == 0 && is_aligned16(dx);
  for (int b = 0; b < branches && vec_ok; ++b) {
    vec_ok = vec_ok && is_aligned16(branch_grads[b]) &&
             is_aligned16(frozen_mixes[b]) && branch_grads[b] != dx;
  }
  if (vec_ok) {
    const unsigned int grid = static_cast<unsigned int>(total_rows);
    const int C8 = channels >> 3;
    if (branches == 6) {
      time_mix_backward_row_vec8_kernel<6><<<grid, kThreads, 0, stream>>>(
          batch, time, C8, offsets, doc_start, branches, grads, mixes, dx);
    } else if (branches == 1) {
      time_mix_backward_row_vec8_kernel<1><<<grid, kThreads, 0, stream>>>(
          batch, time, C8, offsets, doc_start, branches, grads, mixes, dx);
    } else {
      time_mix_backward_row_vec8_kernel<0><<<grid, kThreads, 0, stream>>>(
          batch, time, C8, offsets, doc_start, branches, grads, mixes, dx);
    }
  } else {
    time_mix_backward_row_scalar_kernel<<<static_cast<unsigned int>(total_rows),
                                          kThreads, 0, stream>>>(
        batch, time, channels, offsets, doc_start, branches, grads, mixes, dx);
  }
  if (d_shift) {
    const std::size_t shift_elements =
        static_cast<std::size_t>(batch) * channels;
    shift_backward_kernel<<<blocks_for(shift_elements), kThreads, 0, stream>>>(
        batch, time, channels, offsets, doc_start, branches, grads, mixes,
        final_d_shift, d_shift);
  }
}

void relu_square_backward_input_bf16(cudaStream_t stream, const bf16 *x,
                                     const bf16 *dy, bf16 *dx,
                                     std::size_t elements) {
  launch_element_op<ElementOp::ReluSquare>(stream, x, dy, dx, elements);
}

void sigmoid_backward_input_bf16(cudaStream_t stream, const bf16 *sigmoid_y,
                                 const bf16 *dy, bf16 *dx,
                                 std::size_t elements) {
  launch_element_op<ElementOp::Sigmoid>(stream, sigmoid_y, dy, dx, elements);
}

void tanh_backward_input_bf16(cudaStream_t stream, const bf16 *tanh_y,
                              const bf16 *dy, bf16 *dx, std::size_t elements) {
  launch_element_op<ElementOp::Tanh>(stream, tanh_y, dy, dx, elements);
}

void add_bf16(cudaStream_t stream, const bf16 *a, const bf16 *b, bf16 *out,
              std::size_t elements) {
  launch_element_op<ElementOp::Add>(stream, a, b, out, elements);
}

void add_inplace_bf16(cudaStream_t stream, bf16 *destination,
                      const bf16 *source, std::size_t elements) {
  launch_element_op<ElementOp::AddInplace>(stream, destination, source,
                                           destination, elements);
}

namespace {
__global__ void cast_f32_to_bf16_kernel(const float *__restrict__ src,
                                        bf16 *__restrict__ dst,
                                        std::size_t elements) {
  const std::size_t i =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < elements)
    dst[i] = to_bf16(src[i]);
}

__global__ void cast_f32_to_bf16_vec4_kernel(const float *__restrict__ src,
                                             bf16 *__restrict__ dst,
                                             std::size_t n_vec4,
                                             std::size_t elements) {
  const std::size_t i =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n_vec4) {
    const float4 v = reinterpret_cast<const float4 *>(src)[i];
    const __nv_bfloat162 lo = __floats2bfloat162_rn(v.x, v.y);
    const __nv_bfloat162 hi = __floats2bfloat162_rn(v.z, v.w);
    uint2 out;
    out.x = *reinterpret_cast<const unsigned int *>(&lo);
    out.y = *reinterpret_cast<const unsigned int *>(&hi);
    reinterpret_cast<uint2 *>(dst)[i] = out;
  }
  if (i == 0) {
    for (std::size_t t = n_vec4 * 4; t < elements; ++t)
      dst[t] = to_bf16(src[t]);
  }
}

__global__ void cast_bf16_to_f32_kernel(const bf16 *__restrict__ src,
                                        float *__restrict__ dst,
                                        std::size_t elements) {
  const std::size_t i =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < elements)
    dst[i] = to_float(src[i]);
}

__global__ void cast_bf16_to_f32_vec4_kernel(const bf16 *__restrict__ src,
                                             float *__restrict__ dst,
                                             std::size_t n_vec4,
                                             std::size_t elements) {
  const std::size_t i =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n_vec4) {
    const uint2 raw = reinterpret_cast<const uint2 *>(src)[i];
    const float2 lo =
        __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&raw.x));
    const float2 hi =
        __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&raw.y));
    reinterpret_cast<float4 *>(dst)[i] = make_float4(lo.x, lo.y, hi.x, hi.y);
  }
  if (i == 0) {
    for (std::size_t t = n_vec4 * 4; t < elements; ++t)
      dst[t] = to_float(src[t]);
  }
}
} // namespace

void cast_f32_to_bf16(cudaStream_t stream, const float *src, bf16 *dst,
                      std::size_t elements) {
  if (!elements)
    return;
  if (elements >= 4 && is_aligned16(src) && is_aligned8(dst)) {
    const std::size_t n4 = elements >> 2;
    cast_f32_to_bf16_vec4_kernel<<<blocks_for(n4), kThreads, 0, stream>>>(
        src, dst, n4, elements);
  } else {
    cast_f32_to_bf16_kernel<<<blocks_for(elements), kThreads, 0, stream>>>(
        src, dst, elements);
  }
}

void cast_bf16_to_f32(cudaStream_t stream, const bf16 *src, float *dst,
                      std::size_t elements) {
  if (!elements)
    return;
  if (elements >= 4 && is_aligned8(src) && is_aligned16(dst)) {
    const std::size_t n4 = elements >> 2;
    cast_bf16_to_f32_vec4_kernel<<<blocks_for(n4), kThreads, 0, stream>>>(
        src, dst, n4, elements);
  } else {
    cast_bf16_to_f32_kernel<<<blocks_for(elements), kThreads, 0, stream>>>(
        src, dst, elements);
  }
}

} // namespace rwkv_bf16_training

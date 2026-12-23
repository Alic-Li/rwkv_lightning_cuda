#include <assert.h>
#include <stdexcept>

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include "wkv.hip.hpp"

namespace {

constexpr int N = 64;
constexpr int WARP_THREADS = 32;
constexpr int VALUE_TILE = 4;
constexpr int KEYS_PER_WARP = WARP_THREADS / VALUE_TILE;
constexpr float W_SCALE_LOG2_E = -0.8750387749145276f;
constexpr float NLOG2_E = -1.4426950408889634f;

#ifdef _IO_FP16_
using io_t = __half;
__device__ __forceinline__ float io_to_float(io_t x) { return __half2float(x); }
__device__ __forceinline__ io_t float_to_io(float x) { return __float2half_rn(x); }
#else
using io_t = float;
__device__ __forceinline__ float io_to_float(float x) { return x; }
__device__ __forceinline__ float float_to_io(float x) { return x; }
#endif

__device__ __forceinline__ float w_eff(float w) {
  return exp2f(W_SCALE_LOG2_E / (1.0f + exp2f(NLOG2_E * w)));
}

__device__ __forceinline__ float load_io(const io_t* ptr, int64_t idx) {
  return io_to_float(__ldg(ptr + idx));
}

// One warp owns four adjacent V columns. Groups of four lanes share a K index,
// preserving coalesced [K,V] state traffic for the latency-sensitive T=1 path.
__global__ __launch_bounds__(WARP_THREADS, 4) void wkv_fp32_kv_tile_kernel(
    int C,
    int H,
    float* __restrict__ state_ptr,
    const io_t* __restrict__ r_ptr,
    const io_t* __restrict__ w_ptr,
    const io_t* __restrict__ k_ptr,
    const io_t* __restrict__ v_ptr,
    const io_t* __restrict__ a_ptr,
    const io_t* __restrict__ b_ptr,
    io_t* __restrict__ y_ptr,
    const int32_t* __restrict__ slot_indices = nullptr) {
  const int h = static_cast<int>(blockIdx.x);
  const int b_id = static_cast<int>(blockIdx.y);
  const int lane = static_cast<int>(threadIdx.x);
  const int value_lane = lane & (VALUE_TILE - 1);
  const int key_lane = lane / VALUE_TILE;
  const int value_index = static_cast<int>(blockIdx.z) * VALUE_TILE + value_lane;
  const int64_t token_base = static_cast<int64_t>(b_id) * C + h * N;
  const int slot = slot_indices ? slot_indices[b_id] : b_id;
  if (slot < 0) {
    if (lane < VALUE_TILE) y_ptr[token_base + value_index] = float_to_io(0.0f);
    return;
  }
  float* state_base = state_ptr +
      (static_cast<int64_t>(slot) * H + h) * N * N;

  float a_state = 0.0f;
#pragma unroll
  for (int key_base = 0; key_base < N; key_base += KEYS_PER_WARP) {
    const int key_index = key_base + key_lane;
    float contribution = state_base[key_index * N + value_index] *
        load_io(a_ptr, token_base + key_index);
#pragma unroll
    for (int offset = WARP_THREADS / 2; offset >= VALUE_TILE; offset >>= 1) {
      contribution += __shfl_down(contribution, offset, WARP_THREADS);
    }
    if (lane < VALUE_TILE) {
      a_state += contribution;
    }
  }
  a_state = __shfl(a_state, value_lane, WARP_THREADS);
  float value = lane < VALUE_TILE
      ? load_io(v_ptr, token_base + value_index)
      : 0.0f;
  value = __shfl(value, value_lane, WARP_THREADS);

  float result = 0.0f;
#pragma unroll
  for (int key_base = 0; key_base < N; key_base += KEYS_PER_WARP) {
    const int key_index = key_base + key_lane;
    const int64_t input_index = token_base + key_index;
    const int state_index = key_index * N + value_index;
    const float updated = state_base[state_index] *
            w_eff(load_io(w_ptr, input_index)) +
        load_io(b_ptr, input_index) * a_state +
        load_io(k_ptr, input_index) * value;
    state_base[state_index] = updated;
    float contribution = load_io(r_ptr, input_index) * updated;
#pragma unroll
    for (int offset = WARP_THREADS / 2; offset >= VALUE_TILE; offset >>= 1) {
      contribution += __shfl_down(contribution, offset, WARP_THREADS);
    }
    if (lane < VALUE_TILE) {
      result += contribution;
    }
  }
  if (lane < VALUE_TILE) {
    y_ptr[token_base + value_index] = float_to_io(result);
  }
}

template <int HeadSize, int MinBlocksPerSm = 2>
__launch_bounds__(HeadSize, MinBlocksPerSm)
__global__ void wkv_fp32_v2_kernel(
    int T_in,
    int C,
    int H,
    float* __restrict__ state_ptr,
    const io_t* __restrict__ r_ptr,
    const io_t* __restrict__ w_ptr,
    const io_t* __restrict__ k_ptr,
    const io_t* __restrict__ v_ptr,
    const io_t* __restrict__ a_ptr,
    const io_t* __restrict__ b_ptr,
    io_t* __restrict__ y_ptr,
    const int32_t* __restrict__ cu_seqlens = nullptr,
    const int32_t* __restrict__ slot_indices = nullptr) {
  const int bh = blockIdx.x;
  const int b_id = bh / H;
  const int h = bh - b_id * H;
  const int i = threadIdx.x;
  const int c_base = h * HeadSize;
  const int start = cu_seqlens ? cu_seqlens[b_id] : (b_id * T_in);
  const int T = cu_seqlens ? (cu_seqlens[b_id + 1] - start) : T_in;
  const int slot = slot_indices ? slot_indices[b_id] : b_id;
  if (T <= 0) return;
  const int64_t bt_base = static_cast<int64_t>(start) * C + c_base;
  if (slot < 0) {
    for (int t = 0; t < T; ++t) {
      y_ptr[bt_base + static_cast<int64_t>(t) * C + i] = float_to_io(0.0f);
    }
    return;
  }
  // Physical state ABI is [B,H,K,V]. Thread i owns one V column so the
  // per-key loads/stores are coalesced across adjacent threads.
  float* state_base = state_ptr +
      (static_cast<int64_t>(slot) * H + h) * HeadSize * HeadSize;

  float state[HeadSize];
#pragma unroll
  for (int j = 0; j < HeadSize; ++j) {
    state[j] = state_base[j * HeadSize + i];
  }

  __shared__ float r[HeadSize];
  __shared__ float w[HeadSize];
  __shared__ float k[HeadSize];
  __shared__ float a[HeadSize];
  __shared__ float b[HeadSize];

  for (int t = 0; t < T; ++t) {
    const int64_t idx = bt_base + static_cast<int64_t>(t) * C + i;
    if (t != 0) {
      __syncthreads();
    }
    r[i] = load_io(r_ptr, idx);
    w[i] = w_eff(load_io(w_ptr, idx));
    k[i] = load_io(k_ptr, idx);
    a[i] = load_io(a_ptr, idx);
    b[i] = load_io(b_ptr, idx);
    __syncthreads();

    float sa = 0.0f;
#pragma unroll
    for (int j = 0; j < HeadSize; ++j) {
      sa += state[j] * a[j];
    }

    const float vi = load_io(v_ptr, idx);
    float y = 0.0f;
#pragma unroll
    for (int j = 0; j < HeadSize; ++j) {
      float s = state[j];
      s = s * w[j] + sa * b[j] + k[j] * vi;
      y += s * r[j];
      state[j] = s;
    }
    y_ptr[idx] = float_to_io(y);
  }

#pragma unroll
  for (int j = 0; j < HeadSize; ++j) {
    state_base[j * HeadSize + i] = state[j];
  }
}

// Albatross faster3a_2607 register-resident [K,V] single-warp token-loop kernel:
// one 32-lane sub-warp owns ValueTile adjacent V columns across all T tokens.
template <int ValueTile>
__global__ __launch_bounds__(WARP_THREADS, 4) void wkv_fp32_kv_tloop_kernel(
    int T,
    int C,
    int H,
    float* __restrict__ state_ptr,
    const io_t* __restrict__ r_ptr,
    const io_t* __restrict__ w_ptr,
    const io_t* __restrict__ k_ptr,
    const io_t* __restrict__ v_ptr,
    const io_t* __restrict__ a_ptr,
    const io_t* __restrict__ b_ptr,
    io_t* __restrict__ y_ptr) {
  static_assert(ValueTile == 4 || ValueTile == 8 || ValueTile == 16);
  constexpr int kKeyLanes = WARP_THREADS / ValueTile;
  constexpr int kStatesPerLane = N / kKeyLanes;

  const int head = static_cast<int>(blockIdx.x);
  const int batch = static_cast<int>(blockIdx.y);
  const int lane = static_cast<int>(threadIdx.x);
  const int value_lane = lane & (ValueTile - 1);
  const int key_lane = lane / ValueTile;
  const int value_index = static_cast<int>(blockIdx.z) * ValueTile + value_lane;
  const int64_t token_base = static_cast<int64_t>(batch) * T * C + head * N;
  float* state_base = state_ptr + (static_cast<int64_t>(batch) * H + head) * N * N;

  float state[kStatesPerLane];
#pragma unroll
  for (int slot = 0; slot < kStatesPerLane; ++slot) {
    const int key_index = slot * kKeyLanes + key_lane;
    state[slot] = state_base[key_index * N + value_index];
  }

  const int source_lane = key_lane * ValueTile;
  for (int token = 0; token < T; ++token) {
    const int64_t input_base = token_base + static_cast<int64_t>(token) * C;
    float a_state = 0.0f;
#pragma unroll
    for (int slot = 0; slot < kStatesPerLane; ++slot) {
      const int key_index = slot * kKeyLanes + key_lane;
      float a_value = value_lane == 0 ? load_io(a_ptr, input_base + key_index) : 0.0f;
      a_value = __shfl(a_value, source_lane, WARP_THREADS);
      a_state += state[slot] * a_value;
    }
#pragma unroll
    for (int offset = WARP_THREADS / 2; offset >= ValueTile; offset >>= 1) {
      a_state += __shfl_down(a_state, offset, WARP_THREADS);
    }
    a_state = __shfl(a_state, value_lane, WARP_THREADS);

    float value = lane < ValueTile ? load_io(v_ptr, input_base + value_index) : 0.0f;
    value = __shfl(value, value_lane, WARP_THREADS);

    float result = 0.0f;
#pragma unroll
    for (int slot = 0; slot < kStatesPerLane; ++slot) {
      const int key_index = slot * kKeyLanes + key_lane;
      float decay = 0.0f;
      float b_value = 0.0f;
      float k_value = 0.0f;
      float r_value = 0.0f;
      if (value_lane == 0) {
        decay = w_eff(load_io(w_ptr, input_base + key_index));
        b_value = load_io(b_ptr, input_base + key_index);
        k_value = load_io(k_ptr, input_base + key_index);
        r_value = load_io(r_ptr, input_base + key_index);
      }
      decay = __shfl(decay, source_lane, WARP_THREADS);
      b_value = __shfl(b_value, source_lane, WARP_THREADS);
      k_value = __shfl(k_value, source_lane, WARP_THREADS);
      r_value = __shfl(r_value, source_lane, WARP_THREADS);

      const float updated = state[slot] * decay + a_state * b_value + k_value * value;
      state[slot] = updated;
      result += updated * r_value;
    }
#pragma unroll
    for (int offset = WARP_THREADS / 2; offset >= ValueTile; offset >>= 1) {
      result += __shfl_down(result, offset, WARP_THREADS);
    }
    if (lane < ValueTile) {
      y_ptr[input_base + value_index] = float_to_io(result);
    }
  }

#pragma unroll
  for (int slot = 0; slot < kStatesPerLane; ++slot) {
    const int key_index = slot * kKeyLanes + key_lane;
    state_base[key_index * N + value_index] = state[slot];
  }
}

// Albatross faster3a_2607 4-subwarp grouped [K,V] token-loop kernel: four
// 32-lane value-tile sub-warps share one CTA and one copy of token vectors in
// LDS (width=32 shuffles keep sub-warps isolated on both Wave32 and Wave64).
template <int ValueTile>
__global__ __launch_bounds__(WARP_THREADS * 4, 2) void wkv_fp32_kv_tloop_group4_kernel(
    int T,
    int C,
    int H,
    float* __restrict__ state_ptr,
    const io_t* __restrict__ r_ptr,
    const io_t* __restrict__ w_ptr,
    const io_t* __restrict__ k_ptr,
    const io_t* __restrict__ v_ptr,
    const io_t* __restrict__ a_ptr,
    const io_t* __restrict__ b_ptr,
    io_t* __restrict__ y_ptr) {
  static_assert(ValueTile == 4 || ValueTile == 8 || ValueTile == 16);
  constexpr int kWarpsPerBlock = 4;
  constexpr int kKeyLanes = WARP_THREADS / ValueTile;
  constexpr int kStatesPerLane = N / kKeyLanes;

  const int head = static_cast<int>(blockIdx.x);
  const int batch = static_cast<int>(blockIdx.y);
  const int thread = static_cast<int>(threadIdx.x);
  const int warp = thread / WARP_THREADS;
  const int lane = thread & (WARP_THREADS - 1);
  const int value_lane = lane & (ValueTile - 1);
  const int key_lane = lane / ValueTile;
  const int value_tile = static_cast<int>(blockIdx.z) * kWarpsPerBlock + warp;
  const int value_index = value_tile * ValueTile + value_lane;
  const int64_t token_base = static_cast<int64_t>(batch) * T * C + head * N;
  float* state_base = state_ptr + (static_cast<int64_t>(batch) * H + head) * N * N;

  float state[kStatesPerLane];
#pragma unroll
  for (int slot = 0; slot < kStatesPerLane; ++slot) {
    const int key_index = slot * kKeyLanes + key_lane;
    state[slot] = state_base[key_index * N + value_index];
  }

  __shared__ float shared_r[N];
  __shared__ float shared_decay[N];
  __shared__ float shared_k[N];
  __shared__ float shared_v[N];
  __shared__ float shared_a[N];
  __shared__ float shared_b[N];

  for (int token = 0; token < T; ++token) {
    const int64_t input_base = token_base + static_cast<int64_t>(token) * C;
    if (token != 0) {
      __syncthreads();
    }
    if (thread < N) {
      const int64_t input_index = input_base + thread;
      shared_r[thread] = load_io(r_ptr, input_index);
      shared_decay[thread] = w_eff(load_io(w_ptr, input_index));
      shared_k[thread] = load_io(k_ptr, input_index);
      shared_v[thread] = load_io(v_ptr, input_index);
      shared_a[thread] = load_io(a_ptr, input_index);
      shared_b[thread] = load_io(b_ptr, input_index);
    }
    __syncthreads();

    float a_state = 0.0f;
#pragma unroll
    for (int slot = 0; slot < kStatesPerLane; ++slot) {
      const int key_index = slot * kKeyLanes + key_lane;
      a_state += state[slot] * shared_a[key_index];
    }
#pragma unroll
    for (int offset = WARP_THREADS / 2; offset >= ValueTile; offset >>= 1) {
      a_state += __shfl_down(a_state, offset, WARP_THREADS);
    }
    a_state = __shfl(a_state, value_lane, WARP_THREADS);

    const float value = shared_v[value_index];
    float result = 0.0f;
#pragma unroll
    for (int slot = 0; slot < kStatesPerLane; ++slot) {
      const int key_index = slot * kKeyLanes + key_lane;
      const float updated = state[slot] * shared_decay[key_index] +
          a_state * shared_b[key_index] + shared_k[key_index] * value;
      state[slot] = updated;
      result += updated * shared_r[key_index];
    }
#pragma unroll
    for (int offset = WARP_THREADS / 2; offset >= ValueTile; offset >>= 1) {
      result += __shfl_down(result, offset, WARP_THREADS);
    }
    if (lane < ValueTile) {
      y_ptr[input_base + value_index] = float_to_io(result);
    }
  }

#pragma unroll
  for (int slot = 0; slot < kStatesPerLane; ++slot) {
    const int key_index = slot * kKeyLanes + key_lane;
    state_base[key_index * N + value_index] = state[slot];
  }
}

}  // namespace

void rwkv7_wkv_fp32io16_launch(
    hipStream_t stream,
    int B,
    int T,
    int C,
    int H,
    int mode,
    float* state,
    const half* r,
    const half* w,
    const half* k,
    const half* v,
    const half* a,
    const half* b,
    half* y) {
  if (B <= 0 || T <= 0 || H <= 0 || C != static_cast<int64_t>(H) * N || B > 65535 || H > 65535 ||
      static_cast<int64_t>(B) * H > 2147483647)
    throw std::invalid_argument("invalid WKV dimensions or grid size");
  const auto* r_io = reinterpret_cast<const io_t*>(r);
  const auto* w_io = reinterpret_cast<const io_t*>(w);
  const auto* k_io = reinterpret_cast<const io_t*>(k);
  const auto* v_io = reinterpret_cast<const io_t*>(v);
  const auto* a_io = reinterpret_cast<const io_t*>(a);
  const auto* b_io = reinterpret_cast<const io_t*>(b);
  auto* y_io = reinterpret_cast<io_t*>(y);

  if ((mode == 2 && T == 1) || (mode == 0 && B == 1 && T == 1)) {
    wkv_fp32_kv_tile_kernel<<<dim3(H, B, N / VALUE_TILE), dim3(WARP_THREADS), 0, stream>>>(
        C, H, state, r_io, w_io, k_io, v_io, a_io, b_io, y_io);
    return;
  }
  if (mode == 0) {
    const int64_t batch_heads = static_cast<int64_t>(B) * H;
    if (T == 5 && batch_heads <= 80) {
      mode = 7;
    } else if (T >= 6 && T <= 9 && batch_heads <= 80) {
      mode = batch_heads <= 40 ? 6 : 7;
    } else if (T >= 10 && batch_heads <= 48) {
      mode = 6;
    }
  }
  if (mode >= 3 && mode <= 5) {
    if (mode == 3) {
      wkv_fp32_kv_tloop_kernel<4><<<dim3(H, B, N / 4), dim3(WARP_THREADS), 0, stream>>>(
          T, C, H, state, r_io, w_io, k_io, v_io, a_io, b_io, y_io);
    } else if (mode == 4) {
      wkv_fp32_kv_tloop_kernel<8><<<dim3(H, B, N / 8), dim3(WARP_THREADS), 0, stream>>>(
          T, C, H, state, r_io, w_io, k_io, v_io, a_io, b_io, y_io);
    } else {
      wkv_fp32_kv_tloop_kernel<16><<<dim3(H, B, N / 16), dim3(WARP_THREADS), 0, stream>>>(
          T, C, H, state, r_io, w_io, k_io, v_io, a_io, b_io, y_io);
    }
    return;
  }
  if (mode >= 6 && mode <= 8) {
    if (mode == 6) {
      wkv_fp32_kv_tloop_group4_kernel<4><<<dim3(H, B, N / (4 * 4)), dim3(WARP_THREADS * 4), 0, stream>>>(
          T, C, H, state, r_io, w_io, k_io, v_io, a_io, b_io, y_io);
    } else if (mode == 7) {
      wkv_fp32_kv_tloop_group4_kernel<8><<<dim3(H, B, N / (8 * 4)), dim3(WARP_THREADS * 4), 0, stream>>>(
          T, C, H, state, r_io, w_io, k_io, v_io, a_io, b_io, y_io);
    } else {
      wkv_fp32_kv_tloop_group4_kernel<16><<<dim3(H, B, N / (16 * 4)), dim3(WARP_THREADS * 4), 0, stream>>>(
          T, C, H, state, r_io, w_io, k_io, v_io, a_io, b_io, y_io);
    }
    return;
  }
  if (mode == 9) {
    wkv_fp32_v2_kernel<N, 8><<<dim3(B * H), dim3(N), 0, stream>>>(
        T, C, H, state, r_io, w_io, k_io, v_io, a_io, b_io, y_io);
  } else {
    wkv_fp32_v2_kernel<N, 2><<<dim3(B * H), dim3(N), 0, stream>>>(
        T, C, H, state, r_io, w_io, k_io, v_io, a_io, b_io, y_io);
  }
}

void rwkv7_wkv_fp32io16_indexed_launch(
    hipStream_t stream,
    int B,
    int C,
    int H,
    float* state,
    const int32_t* slot_indices,
    const half* r,
    const half* w,
    const half* k,
    const half* v,
    const half* a,
    const half* b,
    half* y) {
  if (B <= 0 || H <= 0 || C != static_cast<int64_t>(H) * N || B > 65535 || H > 65535 ||
      static_cast<int64_t>(B) * H > 2147483647)
    throw std::invalid_argument("invalid indexed FP32 WKV dimensions");
  if (B == 1) {
    wkv_fp32_kv_tile_kernel<<<dim3(H, B, N / VALUE_TILE), dim3(WARP_THREADS), 0, stream>>>(
        C, H, state,
        reinterpret_cast<const io_t*>(r), reinterpret_cast<const io_t*>(w),
        reinterpret_cast<const io_t*>(k), reinterpret_cast<const io_t*>(v),
        reinterpret_cast<const io_t*>(a), reinterpret_cast<const io_t*>(b),
        reinterpret_cast<io_t*>(y), slot_indices);
  } else {
    wkv_fp32_v2_kernel<N><<<dim3(B * H), dim3(N), 0, stream>>>(
        1, C, H, state,
        reinterpret_cast<const io_t*>(r), reinterpret_cast<const io_t*>(w),
        reinterpret_cast<const io_t*>(k), reinterpret_cast<const io_t*>(v),
        reinterpret_cast<const io_t*>(a), reinterpret_cast<const io_t*>(b),
        reinterpret_cast<io_t*>(y), nullptr, slot_indices);
  }
}

void rwkv7_wkv_fp32io16_varlen_launch(
    hipStream_t stream,
    int num_seqs,
    int num_decode_seqs,
    int C,
    int H,
    float* state,
    const int32_t* cu_seqlens,
    const int32_t* slot_indices,
    const half* r,
    const half* w,
    const half* k,
    const half* v,
    const half* a,
    const half* b,
    half* y) {
  if (num_seqs <= 0 || H <= 0 || C != static_cast<int64_t>(H) * N ||
      static_cast<int64_t>(num_seqs) * H > 2147483647)
    throw std::invalid_argument("invalid varlen FP32 WKV dimensions");
  (void)num_decode_seqs;
  wkv_fp32_v2_kernel<N><<<dim3(num_seqs * H), dim3(N), 0, stream>>>(
      1, C, H, state,
      reinterpret_cast<const io_t*>(r), reinterpret_cast<const io_t*>(w),
      reinterpret_cast<const io_t*>(k), reinterpret_cast<const io_t*>(v),
      reinterpret_cast<const io_t*>(a), reinterpret_cast<const io_t*>(b),
      reinterpret_cast<io_t*>(y), cu_seqlens, slot_indices);
}

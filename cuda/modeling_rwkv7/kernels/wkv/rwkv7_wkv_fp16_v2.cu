#undef __CUDA_NO_HALF2_OPERATORS__
#undef __CUDA_NO_HALF_CONVERSIONS__
#undef __CUDA_NO_HALF_OPERATORS__

#include <assert.h>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

#include <cuda/pipeline>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

#include "wkv.cuh"

namespace {

constexpr int N = 64;
constexpr int HALF2_N = N / 2;
constexpr int LDG_ELEMS = sizeof(int4) / sizeof(half);
constexpr float TWO_NEG_41 = 4.547473508864641e-13f;
constexpr float NEXP_HALF_LOG2_E = -0.8750387749145276f;
constexpr float NLOG2_E = -1.4426950408889634f;
constexpr uint32_t ROT1 = 2654435769u;
using F = half;
#define CLONE_N 64

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ <= 750)
using rwkv_async_pipeline_t = cuda::pipeline<cuda::thread_scope_thread>;
#define RWKV_ASYNC_PIPE_TAIL_DECL , rwkv_async_pipeline_t& pipe
#define RWKV_ASYNC_PIPE_TAIL_PASS , pipe
#define RWKV_ASYNC_PIPE_DECL rwkv_async_pipeline_t& pipe
#define RWKV_ASYNC_PIPE_PASS pipe
#define RWKV_ASYNC_PIPE_INIT auto pipe = cuda::make_pipeline();
#else
struct rwkv_async_pipeline_t {};
#define RWKV_ASYNC_PIPE_TAIL_DECL
#define RWKV_ASYNC_PIPE_TAIL_PASS
#define RWKV_ASYNC_PIPE_DECL
#define RWKV_ASYNC_PIPE_PASS
#define RWKV_ASYNC_PIPE_INIT
#endif

__device__ __forceinline__ float rotator1(int x) {
  const uint32_t bits = ROT1 * static_cast<uint32_t>(x);
  return TWO_NEG_41 * static_cast<float>(static_cast<int32_t>(bits));
}

__device__ __forceinline__ half w_delta(half w_raw, const half* __restrict__ w0_ptr, int c, int phase) {
  float w = __half2float(w_raw);
  if (w0_ptr) {
    w += __half2float(w0_ptr[c]);
  }
  float d = exp2f(NEXP_HALF_LOG2_E / (1.0f + exp2f(NLOG2_E * w))) - 1.0f + rotator1(phase);
  return __float2half_rn(d);
}

// State is physically [B,H,K,V]. Each thread owns one V column and packs two
// adjacent K entries in a half2 register. Across a warp, each scalar load/store
// is contiguous in V.
__device__ __forceinline__ half2 load_state_kv(
    const half* __restrict__ state_base, int v, int k2) {
  return __halves2half2(
      __ldg(state_base + (2 * k2) * N + v),
      __ldg(state_base + (2 * k2 + 1) * N + v));
}

__device__ __forceinline__ void store_state_kv(
    half* __restrict__ state_base, int v, int k2, half2 value) {
  state_base[(2 * k2) * N + v] = value.x;
  state_base[(2 * k2 + 1) * N + v] = value.y;
}

template <int Bytes>
__device__ __forceinline__ void cp_async(
    void* smem,
    const void* global,
    bool pred
    RWKV_ASYNC_PIPE_TAIL_DECL) {
  static_assert(Bytes == 16 || Bytes == 8 || Bytes == 4);
  #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ <= 750)
  if (pred) {
    cuda::memcpy_async(smem, global, cuda::aligned_size_t<Bytes>(Bytes), pipe);
  } else {
    if constexpr (Bytes == 16) {
      *reinterpret_cast<int4*>(smem) = make_int4(0, 0, 0, 0);
    } else if constexpr (Bytes == 8) {
      *reinterpret_cast<int2*>(smem) = make_int2(0, 0);
    } else {
      *reinterpret_cast<int*>(smem) = 0;
    }
  }
  #else
  int bytes = pred ? Bytes : 0;
  unsigned addr = __cvta_generic_to_shared(smem);
  if constexpr (Bytes == 16) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], %2, %3;" ::"r"(addr), "l"(global), "n"(Bytes), "r"(bytes) : "memory");
  } else {
    asm volatile("cp.async.ca.shared.global [%0], [%1], %2, %3;" ::"r"(addr), "l"(global), "n"(Bytes), "r"(bytes) : "memory");
  }
  #endif
}

__device__ __forceinline__ void cp_commit(RWKV_ASYNC_PIPE_DECL) {
  #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ <= 750)
  pipe.producer_commit();
  #else
  asm volatile("cp.async.commit_group;\n" ::: "memory");
  #endif
}

template <int NWait>
__device__ __forceinline__ void cp_wait(RWKV_ASYNC_PIPE_DECL) {
  #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ <= 750)
  cuda::pipeline_consumer_wait_prior<NWait>(pipe);
  #else
  if constexpr (NWait == 0) {
    asm volatile("cp.async.wait_all;\n" ::: "memory");
  } else {
    asm volatile("cp.async.wait_group %0;\n" ::"n"(NWait) : "memory");
  }
  #endif
}

template <bool Tis1 = false>
__global__ void __launch_bounds__(CLONE_N, 2) wkv_fp16_v1_clone_kernel(
    const int B,
    const int T,
    const int C,
    const int H,
    F* __restrict__ state_ptr,
    const F* __restrict__ r_ptr,
    const F* __restrict__ w_ptr,
    const F* __restrict__ w0_ptr,
    const F* __restrict__ k_ptr,
    const F* __restrict__ v_ptr,
    const F* __restrict__ a_ptr,
    const F* __restrict__ b_ptr,
    F* __restrict__ y_ptr,
    const int* __restrict__ elapsed_t,
    const int32_t* __restrict__ slot_indices = nullptr) {
  if constexpr (Tis1) {
    __builtin_assume(T == 1);
  }
  const int b = blockIdx.x / H;
  const int h = blockIdx.x % H;
  const int i = threadIdx.x;
  const int lane = i % 32;
  const int slot = slot_indices ? slot_indices[b] : b;
  if (slot < 0) {
    for (int tt = 0; tt < T; tt++) {
      y_ptr[(static_cast<int64_t>(b) * T + tt) * C + h * CLONE_N + i] = __float2half_rn(0.0f);
    }
    return;
  }

  RWKV_ASYNC_PIPE_INIT

  state_ptr += static_cast<int64_t>(slot) * C * CLONE_N + h * CLONE_N * CLONE_N;

  half2 state[CLONE_N / 2];
#pragma unroll
  for (int j = 0; j < CLONE_N / 2; j++) {
    state[j] = load_state_kv(state_ptr, i, j);
  }

  __shared__ __align__(128) half2 r[CLONE_N / 2], k[CLONE_N / 2], w[CLONE_N / 2], a[CLONE_N / 2], bvec[CLONE_N / 2];
#pragma unroll
  for (int tt = 0; tt < T; tt++) {
    int64_t t = (static_cast<int64_t>(b) * T + tt) * C + h * CLONE_N;
    __syncthreads();
    cp_async<4>((half2*)(i < 32 ? w : a) + lane, (half2*)((i < 32 ? w_ptr : a_ptr) + t) + lane, true RWKV_ASYNC_PIPE_TAIL_PASS);
    cp_commit(RWKV_ASYNC_PIPE_PASS);
    cp_async<4>((half2*)(i < 32 ? r : k) + lane, (half2*)((i < 32 ? r_ptr : k_ptr) + t) + lane, true RWKV_ASYNC_PIPE_TAIL_PASS);
    if (i < 32) {
      cp_async<4>(bvec + lane, (half2*)(b_ptr + t) + lane, true RWKV_ASYNC_PIPE_TAIL_PASS);
    }
    cp_commit(RWKV_ASYNC_PIPE_PASS);

    half vv = v_ptr[t + i];
    half2 vv2 = {vv, vv};
    half2 y2 = {0.0, 0.0};
    half2 sa2 = {0.0, 0.0};
    cp_wait<1>(RWKV_ASYNC_PIPE_PASS);
    __syncthreads();
#pragma unroll
    for (int j = 0; j < CLONE_N / 2; j++) {
      sa2 = __hfma2(a[j], state[j], sa2);
    }
    half sa = sa2.x + sa2.y;
    sa2 = {sa, sa};
    ((F*)w)[i] = w_delta(((F*)w)[i], w0_ptr, h * CLONE_N + i, elapsed_t[slot] + h * CLONE_N + i + tt);

    cp_wait<0>(RWKV_ASYNC_PIPE_PASS);
    __syncthreads();
#pragma unroll
    for (int j = 0; j < CLONE_N / 2; j++) {
      half2& s = state[j];
      s = __hfma2(s, w[j], __hfma2(k[j], vv2, __hfma2(sa2, bvec[j], s)));
      y2 = __hfma2(s, r[j], y2);
    }
    y_ptr[t + i] = y2.x + y2.y;
  }

#pragma unroll
  for (int j = 0; j < CLONE_N / 2; j++) {
    store_state_kv(state_ptr, i, j, state[j]);
  }
}

__device__ __forceinline__ void prefetch_token(
    int tid,
    int lane,
    int64_t token,
    half2* r,
    half2* w,
    half2* k,
    half2* v,
    half2* a,
    half2* b,
    const half* r_ptr,
    const half* w_ptr,
    const half* k_ptr,
    const half* v_ptr,
    const half* a_ptr,
    const half* b_ptr
    RWKV_ASYNC_PIPE_TAIL_DECL) {
  cp_async<4>((tid < 32 ? w : a) + lane, (const half2*)(tid < 32 ? w_ptr + token : a_ptr + token) + lane, true RWKV_ASYNC_PIPE_TAIL_PASS);
  cp_async<4>((tid < 32 ? r : k) + lane, (const half2*)(tid < 32 ? r_ptr + token : k_ptr + token) + lane, true RWKV_ASYNC_PIPE_TAIL_PASS);
  // Warp 0 prefetches b while Warp 1 prefetches v (eliminating the wasted dummy zero-fill
  // and the uncached global LDG.E.U16 stall on v_ptr).
  cp_async<4>((tid < 32 ? b : v) + lane, (const half2*)(tid < 32 ? b_ptr + token : v_ptr + token) + lane, true RWKV_ASYNC_PIPE_TAIL_PASS);
  cp_commit(RWKV_ASYNC_PIPE_PASS);
}

__global__ __launch_bounds__(N, 2) void wkv_fp16_seq_v2_kernel(
    int T,
    int C,
    int H,
    half* __restrict__ state_ptr,
    const half* __restrict__ r_ptr,
    const half* __restrict__ w_ptr,
    const half* __restrict__ w0_ptr,
    const half* __restrict__ k_ptr,
    const half* __restrict__ v_ptr,
    const half* __restrict__ a_ptr,
    const half* __restrict__ b_ptr,
    half* __restrict__ y_ptr,
    const int* __restrict__ elapsed_t,
    const int32_t* __restrict__ cu_seqlens = nullptr,
    const int32_t* __restrict__ slot_indices = nullptr) {
  const int bh = blockIdx.x;
  const int b_id = bh / H;
  const int h = bh - b_id * H;
  const int i = threadIdx.x;
  const int lane = i & 31;
  const int start = cu_seqlens ? cu_seqlens[b_id] : (b_id * T);
  const int T_seq = cu_seqlens ? (cu_seqlens[b_id + 1] - start) : T;
  const int slot = slot_indices ? slot_indices[b_id] : b_id;
  if (T_seq <= 0 || slot < 0) return;

  RWKV_ASYNC_PIPE_INIT
  state_ptr += static_cast<int64_t>(slot) * C * N + h * N * N;

  half2 state[HALF2_N];
#pragma unroll
  for (int j = 0; j < HALF2_N; ++j) {
    state[j] = load_state_kv(state_ptr, i, j);
  }

  __shared__ __align__(128) half2 r[2][HALF2_N], w[2][HALF2_N], k[2][HALF2_N], v[2][HALF2_N], a[2][HALF2_N], bvec[2][HALF2_N];
  int64_t token = static_cast<int64_t>(start) * C + h * N;
  prefetch_token(i, lane, token, r[0], w[0], k[0], v[0], a[0], bvec[0], r_ptr, w_ptr, k_ptr, v_ptr, a_ptr, b_ptr RWKV_ASYNC_PIPE_TAIL_PASS);

  for (int tt = 0; tt < T_seq; ++tt) {
    const int cur = tt & 1;
    cp_wait<0>(RWKV_ASYNC_PIPE_PASS);
    __syncthreads();

    // Launch next token prefetch into the idle buffer immediately so DMA overlaps
    // both sa2 + w_delta (two exp2f) AND the entire 32-step HFMA2 state update.
    if (tt + 1 < T_seq) {
      int64_t next_token = token + C;
      prefetch_token(i, lane, next_token, r[cur ^ 1], w[cur ^ 1], k[cur ^ 1], v[cur ^ 1], a[cur ^ 1], bvec[cur ^ 1], r_ptr, w_ptr, k_ptr, v_ptr, a_ptr, b_ptr RWKV_ASYNC_PIPE_TAIL_PASS);
    }

    half2 sa2 = {0.0f, 0.0f};
#pragma unroll
    for (int j = 0; j < HALF2_N; ++j) {
      sa2 = __hfma2(a[cur][j], state[j], sa2);
    }
    half sa = sa2.x + sa2.y;
    sa2 = {sa, sa};
    ((half*)w[cur])[i] = w_delta(((half*)w[cur])[i], w0_ptr, h * N + i, elapsed_t[slot] + h * N + i + tt);
    __syncthreads();

    half vv = reinterpret_cast<const half*>(v[cur])[i];
    half2 vv2 = {vv, vv};
    half2 y2 = {0.0f, 0.0f};
#pragma unroll
    for (int j = 0; j < HALF2_N; ++j) {
      half2 s = state[j];
      s = __hfma2(s, w[cur][j], __hfma2(k[cur][j], vv2, __hfma2(sa2, bvec[cur][j], s)));
      state[j] = s;
      y2 = __hfma2(s, r[cur][j], y2);
    }
    y_ptr[token + i] = y2.x + y2.y;
    token += C;
  }

#pragma unroll
  for (int j = 0; j < HALF2_N; ++j) {
    store_state_kv(state_ptr, i, j, state[j]);
  }
}

__global__ __launch_bounds__(N, 10) void wkv_fp16_one_cp_kernel(
    int C,
    int H,
    half* __restrict__ state_ptr,
    const half* __restrict__ r_ptr,
    const half* __restrict__ w_ptr,
    const half* __restrict__ w0_ptr,
    const half* __restrict__ k_ptr,
    const half* __restrict__ v_ptr,
    const half* __restrict__ a_ptr,
    const half* __restrict__ b_ptr,
    half* __restrict__ y_ptr,
    const int* __restrict__ elapsed_t,
    const int32_t* __restrict__ slot_indices = nullptr) {
  const int bh = blockIdx.x;
  const int b_id = bh / H;
  const int h = bh - b_id * H;
  const int i = threadIdx.x;
  const int lane = i & 31;
  const int64_t token = static_cast<int64_t>(b_id) * C + h * N;
  const int slot = slot_indices ? slot_indices[b_id] : b_id;
  if (slot < 0) {
    y_ptr[token + i] = __float2half_rn(0.0f);
    return;
  }

  RWKV_ASYNC_PIPE_INIT
  half* state_base = state_ptr + static_cast<int64_t>(slot) * C * N + h * N * N;

  // Stage [K=64, V=64] state in SMEM (padded stride 72 = 144B, 16B aligned) using 8x 16B
  // cp.async.cg loads and 8x 16B STG.128 stores to eliminate 4-way bank conflicts on
  // 4-row warp uint4 accesses while dropping global load/store instructions by ~8x.
  __shared__ __align__(128) half s_smem[N][N + 8];
  __shared__ __align__(128) half2 r[HALF2_N], w[HALF2_N], k[HALF2_N], v_s[HALF2_N], a[HALF2_N], bvec[HALF2_N];

  // Group 0: token vectors (all 6 including v_ptr)
  prefetch_token(i, lane, token, r, w, k, v_s, a, bvec, r_ptr, w_ptr, k_ptr, v_ptr, a_ptr, b_ptr RWKV_ASYNC_PIPE_TAIL_PASS);

  // Group 1: entire 8 KiB state via 8x 16B cp.async.cg (128B coalesced per 8 threads)
  const int s_row_off = i >> 3;
  const int s_col = (i & 7) * 8;
#pragma unroll
  for (int chunk = 0; chunk < 8; ++chunk) {
    const int row = chunk * 8 + s_row_off;
    cp_async<16>(&s_smem[row][s_col], state_base + row * N + s_col, true RWKV_ASYNC_PIPE_TAIL_PASS);
  }
  cp_commit(RWKV_ASYNC_PIPE_PASS);

  // Overlap w_delta computation with ongoing state cp.async DMA.
  cp_wait<1>(RWKV_ASYNC_PIPE_PASS);
  __syncthreads();
  ((half*)w)[i] = w_delta(((half*)w)[i], w0_ptr, h * N + i, elapsed_t[slot] + h * N + i);

  // Wait for state DMA and publish w_delta across warps in one barrier.
  cp_wait<0>(RWKV_ASYNC_PIPE_PASS);
  __syncthreads();

  half2 sa2 = {0.0f, 0.0f};
#pragma unroll 4
  for (int j = 0; j < HALF2_N; ++j) {
    const half2 sj = __halves2half2(s_smem[2 * j][i], s_smem[2 * j + 1][i]);
    sa2 = __hfma2(a[j], sj, sa2);
  }
  half sa = sa2.x + sa2.y;
  sa2 = {sa, sa};

  const half vv = reinterpret_cast<const half*>(v_s)[i];
  const half2 vv2 = {vv, vv};
  half2 y2 = {0.0f, 0.0f};
#pragma unroll 4
  for (int j = 0; j < HALF2_N; ++j) {
    half2 s = __halves2half2(s_smem[2 * j][i], s_smem[2 * j + 1][i]);
    s = __hfma2(s, w[j], __hfma2(k[j], vv2, __hfma2(sa2, bvec[j], s)));
    s_smem[2 * j][i] = s.x;
    s_smem[2 * j + 1][i] = s.y;
    y2 = __hfma2(s, r[j], y2);
  }
  y_ptr[token + i] = y2.x + y2.y;
  __syncthreads();

#pragma unroll
  for (int chunk = 0; chunk < 8; ++chunk) {
    const int row = chunk * 8 + s_row_off;
    *reinterpret_cast<uint4*>(state_base + row * N + s_col) =
        *reinterpret_cast<const uint4*>(&s_smem[row][s_col]);
  }
}

// Albatross faster3a_2607 one-warp [K,V] pair kernel: each lane owns two
// adjacent V columns so each K row is a single coalesced 128-byte warp request.
// StreamState=true uses evict-first loads/stores at T=1 to avoid thrashing L2 weights.
template <bool StreamState>
__global__ __launch_bounds__(32, 8) void wkv_fp16_kv_warp_pair_kernel(
    int T,
    int C,
    int H,
    half* __restrict__ state_ptr,
    const half* __restrict__ r_ptr,
    const half* __restrict__ w_ptr,
    const half* __restrict__ w0_ptr,
    const half* __restrict__ k_ptr,
    const half* __restrict__ v_ptr,
    const half* __restrict__ a_ptr,
    const half* __restrict__ b_ptr,
    half* __restrict__ y_ptr,
    const int* __restrict__ elapsed_t,
    const int32_t* __restrict__ slot_indices = nullptr) {
  const int head = static_cast<int>(blockIdx.x);
  const int batch = static_cast<int>(blockIdx.y);
  const int lane = threadIdx.x;
  const int slot = slot_indices ? slot_indices[batch] : batch;
  if (slot < 0) {
    for (int tt = 0; tt < T; ++tt) {
      const int64_t token = (static_cast<int64_t>(batch) * T + tt) * C + head * N;
      reinterpret_cast<half2*>(y_ptr)[(token >> 1) + lane] = __float2half2_rn(0.0f);
    }
    return;
  }

  half* const state_base = state_ptr + (static_cast<int64_t>(slot) * H + head) * N * N;
  half2 state[N];
#pragma unroll
  for (int key = 0; key < N; ++key) {
    const half2* const state_row = reinterpret_cast<const half2*>(state_base + key * N) + lane;
    state[key] = StreamState ? __ldcs(state_row) : __ldg(state_row);
  }

  __shared__ __align__(128) half2 r[HALF2_N], w[HALF2_N], k[HALF2_N], a[HALF2_N], bvec[HALF2_N];
  const int el_base = elapsed_t[slot] + head * N + 2 * lane;

  for (int tt = 0; tt < T; ++tt) {
    const int64_t token = (static_cast<int64_t>(batch) * T + tt) * C + head * N;
    const int64_t idx2 = (token >> 1) + lane;
    r[lane] = __ldg(reinterpret_cast<const half2*>(r_ptr) + idx2);
    k[lane] = __ldg(reinterpret_cast<const half2*>(k_ptr) + idx2);
    a[lane] = __ldg(reinterpret_cast<const half2*>(a_ptr) + idx2);
    bvec[lane] = __ldg(reinterpret_cast<const half2*>(b_ptr) + idx2);
    const half2 raw_w = __ldg(reinterpret_cast<const half2*>(w_ptr) + idx2);
    const int phase = el_base + tt;
    w[lane] = __halves2half2(
        w_delta(raw_w.x, w0_ptr, head * N + 2 * lane, phase),
        w_delta(raw_w.y, w0_ptr, head * N + 2 * lane + 1, phase + 1));
    __syncwarp();

    half2 sa_even = __float2half2_rn(0.0f);
    half2 sa_odd = __float2half2_rn(0.0f);
#pragma unroll
    for (int key2 = 0; key2 < HALF2_N; ++key2) {
      const half2 av = a[key2];
      sa_even = __hfma2(state[2 * key2], __halves2half2(av.x, av.x), sa_even);
      sa_odd = __hfma2(state[2 * key2 + 1], __halves2half2(av.y, av.y), sa_odd);
    }
    const half2 sa = __hadd2(sa_even, sa_odd);
    const half2 vv = __ldg(reinterpret_cast<const half2*>(v_ptr) + idx2);
    half2 y_even = __float2half2_rn(0.0f);
    half2 y_odd = __float2half2_rn(0.0f);
#pragma unroll
    for (int key2 = 0; key2 < HALF2_N; ++key2) {
      const half2 rv = r[key2];
      const half2 wv = w[key2];
      const half2 kv = k[key2];
      const half2 bv = bvec[key2];
      half2& even = state[2 * key2];
      half2& odd = state[2 * key2 + 1];
      even = __hfma2(
          even, __halves2half2(wv.x, wv.x),
          __hfma2(__halves2half2(kv.x, kv.x), vv,
                  __hfma2(sa, __halves2half2(bv.x, bv.x), even)));
      odd = __hfma2(
          odd, __halves2half2(wv.y, wv.y),
          __hfma2(__halves2half2(kv.y, kv.y), vv,
                  __hfma2(sa, __halves2half2(bv.y, bv.y), odd)));
      y_even = __hfma2(even, __halves2half2(rv.x, rv.x), y_even);
      y_odd = __hfma2(odd, __halves2half2(rv.y, rv.y), y_odd);
    }
    reinterpret_cast<half2*>(y_ptr)[idx2] = __hadd2(y_even, y_odd);
    __syncwarp();
  }

#pragma unroll
  for (int key = 0; key < N; ++key) {
    half2* const state_row = reinterpret_cast<half2*>(state_base + key * N) + lane;
    if constexpr (StreamState) {
      __stcs(state_row, state[key]);
    } else {
      *state_row = state[key];
    }
  }
}

// Albatross faster3a_2607 vectorized [K,V] kernel for very large T=1 state streams
// (B*H >= 20000): int4 evict-first loads/stores with XOR-swizzled shared transpose.
template <bool StreamState>
__global__ __launch_bounds__(N, 2) void wkv_fp16_kv_vector_kernel(
    int T,
    int C,
    int H,
    half* __restrict__ state_ptr,
    const half* __restrict__ r_ptr,
    const half* __restrict__ w_ptr,
    const half* __restrict__ w0_ptr,
    const half* __restrict__ k_ptr,
    const half* __restrict__ v_ptr,
    const half* __restrict__ a_ptr,
    const half* __restrict__ b_ptr,
    half* __restrict__ y_ptr,
    const int* __restrict__ elapsed_t,
    const int32_t* __restrict__ slot_indices = nullptr) {
  const int bh = static_cast<int>(blockIdx.x);
  const int batch = bh / H;
  const int head = bh - batch * H;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int slot = slot_indices ? slot_indices[batch] : batch;
  if (slot < 0) {
    for (int tt = 0; tt < T; ++tt) {
      const int64_t token = (static_cast<int64_t>(batch) * T + tt) * C + head * N;
      y_ptr[token + tid] = __float2half_rn(0.0f);
    }
    return;
  }

  RWKV_ASYNC_PIPE_INIT
  half* const state_base = state_ptr + (static_cast<int64_t>(slot) * H + head) * N * N;
  __shared__ __align__(256) half2 state_smem[N][HALF2_N];

#pragma unroll
  for (int pair_segment = tid; pair_segment < HALF2_N * (N / LDG_ELEMS); pair_segment += N) {
    const int key2 = pair_segment >> 3;
    const int segment = pair_segment & 7;
    const int4* const lo_ptr = reinterpret_cast<const int4*>(state_base + (2 * key2) * N) + segment;
    const int4* const hi_ptr = reinterpret_cast<const int4*>(state_base + (2 * key2 + 1) * N) + segment;
    const int4 lo = StreamState ? __ldcs(lo_ptr) : __ldg(lo_ptr);
    const int4 hi = StreamState ? __ldcs(hi_ptr) : __ldg(hi_ptr);
    half lo_h[LDG_ELEMS];
    half hi_h[LDG_ELEMS];
    std::memcpy(lo_h, &lo, sizeof(lo_h));
    std::memcpy(hi_h, &hi, sizeof(hi_h));
    const int value0 = segment * LDG_ELEMS;
#pragma unroll
    for (int q = 0; q < LDG_ELEMS; ++q) {
      const int value = value0 + q;
      state_smem[value][(value & 31) ^ key2] = __halves2half2(lo_h[q], hi_h[q]);
    }
  }
  __syncthreads();

  half2 state[HALF2_N];
#pragma unroll
  for (int key2 = 0; key2 < HALF2_N; ++key2) {
    state[key2] = state_smem[tid][lane ^ key2];
  }

  __shared__ __align__(128) half2 r[HALF2_N], w[HALF2_N], k[HALF2_N], v_s[HALF2_N], a[HALF2_N], bvec[HALF2_N];
  const int el_base = elapsed_t[slot] + head * N + tid;

  for (int tt = 0; tt < T; ++tt) {
    const int64_t token = (static_cast<int64_t>(batch) * T + tt) * C + head * N;
    if (tt != 0) {
      __syncthreads();
    }
    cp_async<4>((tid < 32 ? w : a) + lane,
                reinterpret_cast<const half2*>(tid < 32 ? w_ptr + token : a_ptr + token) + lane,
                true RWKV_ASYNC_PIPE_TAIL_PASS);
    cp_commit(RWKV_ASYNC_PIPE_PASS);
    cp_async<4>((tid < 32 ? r : k) + lane,
                reinterpret_cast<const half2*>(tid < 32 ? r_ptr + token : k_ptr + token) + lane,
                true RWKV_ASYNC_PIPE_TAIL_PASS);
    cp_async<4>((tid < 32 ? bvec : v_s) + lane,
                reinterpret_cast<const half2*>(tid < 32 ? b_ptr + token : v_ptr + token) + lane,
                true RWKV_ASYNC_PIPE_TAIL_PASS);
    cp_commit(RWKV_ASYNC_PIPE_PASS);

    half2 sa2 = __float2half2_rn(0.0f);
    cp_wait<1>(RWKV_ASYNC_PIPE_PASS);
    __syncthreads();
#pragma unroll
    for (int key2 = 0; key2 < HALF2_N; ++key2) {
      sa2 = __hfma2(a[key2], state[key2], sa2);
    }
    const half sa = sa2.x + sa2.y;
    sa2 = __halves2half2(sa, sa);
    reinterpret_cast<half*>(w)[tid] = w_delta(
        reinterpret_cast<half*>(w)[tid], w0_ptr, head * N + tid, el_base + tt);

    cp_wait<0>(RWKV_ASYNC_PIPE_PASS);
    __syncthreads();
    const half vv = reinterpret_cast<const half*>(v_s)[tid];
    const half2 vv2 = __halves2half2(vv, vv);
    half2 y2 = __float2half2_rn(0.0f);
#pragma unroll
    for (int key2 = 0; key2 < HALF2_N; ++key2) {
      half2& s = state[key2];
      s = __hfma2(s, w[key2], __hfma2(k[key2], vv2, __hfma2(sa2, bvec[key2], s)));
      y2 = __hfma2(s, r[key2], y2);
    }
    y_ptr[token + tid] = y2.x + y2.y;
  }

#pragma unroll
  for (int key2 = 0; key2 < HALF2_N; ++key2) {
    state_smem[tid][lane ^ key2] = state[key2];
  }
  __syncthreads();
#pragma unroll
  for (int pair_segment = tid; pair_segment < HALF2_N * (N / LDG_ELEMS); pair_segment += N) {
    half lo_h[LDG_ELEMS];
    half hi_h[LDG_ELEMS];
    const int key2 = pair_segment >> 3;
    const int segment = pair_segment & 7;
    const int value0 = segment * LDG_ELEMS;
#pragma unroll
    for (int q = 0; q < LDG_ELEMS; ++q) {
      const int value = value0 + q;
      const half2 packed = state_smem[value][(value & 31) ^ key2];
      lo_h[q] = packed.x;
      hi_h[q] = packed.y;
    }
    int4 lo;
    int4 hi;
    std::memcpy(&lo, lo_h, sizeof(lo));
    std::memcpy(&hi, hi_h, sizeof(hi));
    int4* const lo_ptr = reinterpret_cast<int4*>(state_base + (2 * key2) * N) + segment;
    int4* const hi_ptr = reinterpret_cast<int4*>(state_base + (2 * key2 + 1) * N) + segment;
    if constexpr (StreamState) {
      __stcs(lo_ptr, lo);
      __stcs(hi_ptr, hi);
    } else {
      *lo_ptr = lo;
      *hi_ptr = hi;
    }
  }
}

__device__ __forceinline__ float wkv_warp_sum(float v) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    v += __shfl_down_sync(0xffffffffu, v, offset);
  }
  return v;
}

// 3-in-1 fused T=1 Decode kernel:
//   tmix_kk_a_gate + wkv_fp16_one_cp + tmix_lnx_rkvres_xg
// Overlaps kk_a_gate and rkv dot-product with the 8 KiB state cp.async DMA,
// eliminates 4 global [B, C] intermediate buffers (k2, neg_kk, kka, y) and
// 64 kernel launches per decode step while keeping exact FP16 intermediate rounding.
__device__ __forceinline__ void store_u4_global(uint4* dst, uint4 val, bool stream_store) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  if (stream_store) {
    asm volatile("st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};"
                 :: "l"(dst), "r"(val.x), "r"(val.y), "r"(val.z), "r"(val.w) : "memory");
    return;
  }
#else
  (void)stream_store;
#endif
  *dst = val;
}

template <bool StreamStore>
__global__ __launch_bounds__(N * 2, 8) void wkv_fp16_one_fused_kernel(
    int C,
    int H,
    half* __restrict__ state_ptr,
    const half* __restrict__ r_ptr,
    const half* __restrict__ w12_ptr,
    const half* __restrict__ w0_ptr,
    const half* __restrict__ k_ptr,
    const half* __restrict__ k_k_ptr,
    const half* __restrict__ a0_ptr,
    const half* __restrict__ a12_ptr,
    const half* __restrict__ k_a_ptr,
    const half* __restrict__ v_ptr,
    const half* __restrict__ r_k_ptr,
    const half* __restrict__ ln_x_w_ptr,
    const half* __restrict__ ln_x_b_ptr,
    const half* __restrict__ g_ptr,
    half* __restrict__ y2_ptr,
    const int* __restrict__ elapsed_t,
    const int32_t* __restrict__ slot_indices = nullptr) {
  const int bh = blockIdx.x;
  const int b_id = bh / H;
  const int h = bh - b_id * H;
  const int tid = threadIdx.x;      // 0..127 (4 warps: 2 halves along state rows)
  const int half_j = tid >> 6;      // 0: rows 0..31, 1: rows 32..63
  const int i = tid & 63;           // column 0..63
  const int warp = i >> 5;          // 0..1 within each 64-thread half
  const int lane = tid & 31;
  const int64_t token = static_cast<int64_t>(b_id) * C + h * N;
  const int slot = slot_indices ? slot_indices[b_id] : b_id;
  if (slot < 0) {
    if (half_j == 0) y2_ptr[token + i] = __float2half_rn(0.0f);
    return;
  }

  RWKV_ASYNC_PIPE_INIT
  half* state_base = state_ptr + static_cast<int64_t>(slot) * C * N + h * N * N;

  // 4-warp (128-thread) split-row layout (~9.1 KiB SMEM, ~60 regs -> 8 CTAs/SM = 66.7% occ):
  // - Halves per-thread s_reg from 32 -> 16 half2 regs and halves Stage-2 LDS/STS loop length.
  // - All 128 threads issue 4x cp.async<16> loads and 4x uint4 writebacks.
  // - Uses named 2-warp barrier (bar.sync 1, 64) for half_j==0 in Stages 1 & 3 on SM80+,
  //   cutting full-CTA __syncthreads() to only 3 (fewer than the 2-warp kernel's 4).
  __shared__ __align__(128) half s_smem[N][N];
  __shared__ __align__(128) half r_s[N], w_s[N], k_s[N], a_s[N], b_s[N];
  __shared__ __align__(128) half sa_part[2][N];
  __shared__ __align__(128) half2 y_part[N];
  __shared__ float red0[2];
  __shared__ float red1[2];

  // Kick off 8 KiB state cp.async.cg DMA across all 128 threads immediately.
  const int s_row_off = tid >> 3;   // 0..15
  const int s_col = (tid & 7) * 8;  // 0, 8, ..., 56
#pragma unroll
  for (int chunk = 0; chunk < 4; ++chunk) {
    const int row = chunk * 16 + s_row_off;
    cp_async<16>(&s_smem[row][s_col ^ ((row & 1) << 5)], state_base + row * N + s_col, true RWKV_ASYNC_PIPE_TAIL_PASS);
  }
  cp_commit(RWKV_ASYNC_PIPE_PASS);

  const int c_off = h * N + i;

  auto store_pair_smem = [&](half* dst, half val) {
    const unsigned short u = __half_as_ushort(val);
    const unsigned short p = __shfl_xor_sync(0xffffffffu, u, 1);
    if ((i & 1) == 0) {
      *reinterpret_cast<half2*>(dst + i) = __halves2half2(val, __ushort_as_half(p));
    }
  };

  // Stage 1: half_j==0 runs kk_a_gate + rkv independently (via bar.sync 1, 64 on SM80+),
  // while half_j==1 computes r & w_delta in parallel — both fully overlapped with state DMA.
  const half v_h = __ldg(v_ptr + token + i);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  if (half_j == 0) {
    const float kv = __half2float(__ldg(k_ptr + token + i));
    const float kk_scale = __half2float(__ldg(k_k_ptr + c_off));
    const float u = kv * kk_scale;
    const float w_ss = wkv_warp_sum(u * u);
    if (lane == 0) red0[warp] = w_ss;
    asm volatile("bar.sync 1, 64;" ::: "memory");

    const float inv_d = 1.0f / fmaxf(sqrtf(red0[0] + red0[1]), 1.0e-12f);
    const float kk = u * inv_d;

    const float a0v = __half2float(__ldg(a0_ptr + c_off));
    const float a12v = __half2float(__ldg(a12_ptr + token + i));
    const float av = 1.0f / (1.0f + expf(-(a0v + a12v)));
    const float ka = __half2float(__ldg(k_a_ptr + c_off));

    const half k2_h = __float2half_rn(kv * fmaf(av, ka, 1.0f - ka));
    const half neg_kk_h = __float2half_rn(-kk);
    const half kka_h = __float2half_rn(kk * av);
    store_pair_smem(k_s, k2_h);
    store_pair_smem(a_s, neg_kk_h);
    store_pair_smem(b_s, kka_h);

    const half r_h = __ldg(r_ptr + token + i);
    const float rkv_w = wkv_warp_sum(
        __half2float(r_h) * __half2float(k2_h) * __half2float(__ldg(r_k_ptr + c_off)));
    if (lane == 0) red1[warp] = rkv_w;
  } else {
    const half r_h = __ldg(r_ptr + token + i);
    const half w_h = w_delta(__ldg(w12_ptr + token + i), w0_ptr, c_off, elapsed_t[slot] + c_off);
    store_pair_smem(r_s, r_h);
    store_pair_smem(w_s, w_h);
  }
#else
  float kv = 0.0f;
  float u = 0.0f;
  if (half_j == 0) {
    kv = __half2float(__ldg(k_ptr + token + i));
    const float kk_scale = __half2float(__ldg(k_k_ptr + c_off));
    u = kv * kk_scale;
    const float w_ss = wkv_warp_sum(u * u);
    if (lane == 0) red0[warp] = w_ss;
  } else {
    const half r_h = __ldg(r_ptr + token + i);
    const half w_h = w_delta(__ldg(w12_ptr + token + i), w0_ptr, c_off, elapsed_t[slot] + c_off);
    store_pair_smem(r_s, r_h);
    store_pair_smem(w_s, w_h);
  }
  __syncthreads();
  if (half_j == 0) {
    const float inv_d = 1.0f / fmaxf(sqrtf(red0[0] + red0[1]), 1.0e-12f);
    const float kk = u * inv_d;
    const float a0v = __half2float(__ldg(a0_ptr + c_off));
    const float a12v = __half2float(__ldg(a12_ptr + token + i));
    const float av = 1.0f / (1.0f + expf(-(a0v + a12v)));
    const float ka = __half2float(__ldg(k_a_ptr + c_off));
    const half k2_h = __float2half_rn(kv * fmaf(av, ka, 1.0f - ka));
    const half neg_kk_h = __float2half_rn(-kk);
    const half kka_h = __float2half_rn(kk * av);
    store_pair_smem(k_s, k2_h);
    store_pair_smem(a_s, neg_kk_h);
    store_pair_smem(b_s, kka_h);
    const half r_h = r_s[i];
    const float rkv_w = wkv_warp_sum(
        __half2float(r_h) * __half2float(k2_h) * __half2float(__ldg(r_k_ptr + c_off)));
    if (lane == 0) red1[warp] = rkv_w;
  }
#endif

  // Barrier #1: publishes state DMA, SMEM vectors, and rkv reduction together.
  cp_wait<0>(RWKV_ASYNC_PIPE_PASS);
  __syncthreads();
  const float rkv = red1[0] + red1[1];

  const half2* r2 = reinterpret_cast<const half2*>(r_s);
  const half2* w2 = reinterpret_cast<const half2*>(w_s);
  const half2* k2 = reinterpret_cast<const half2*>(k_s);
  const half2* a2 = reinterpret_cast<const half2*>(a_s);
  const half2* b2 = reinterpret_cast<const half2*>(b_s);

  // Stage 2: Each half owns 16 half2 rows (32 rows) of column i via 0-BC 32-bit LDS + lane^1 shuffle.
  constexpr int HALF_J = HALF2_N / 2;  // 16
  const int j_base = half_j * HALF_J;
  const int odd = i & 1;
  const int smem_col_pair = (i & ~1) ^ (odd << 5);
  half2 s_reg[HALF_J];
  half2 sa2 = {0.0f, 0.0f};
#pragma unroll
  for (int j = 0; j < HALF_J; ++j) {
    const int jj = j_base + j;
    const half2 raw = *reinterpret_cast<const half2*>(&s_smem[2 * jj + odd][smem_col_pair]);
    const uint32_t partner_u32 = __shfl_xor_sync(0xffffffffu, *reinterpret_cast<const uint32_t*>(&raw), 1);
    const half2 partner = *reinterpret_cast<const half2*>(&partner_u32);
    const half2 sj = odd ? __halves2half2(partner.y, raw.y) : __halves2half2(raw.x, partner.x);
    s_reg[j] = sj;
    sa2 = __hfma2(a2[jj], sj, sa2);
  }
  sa_part[half_j][i] = sa2.x + sa2.y;
  // Barrier #2: combine half-row sa across half_j = 0,1.
  __syncthreads();
  const half sa = sa_part[0][i] + sa_part[1][i];
  sa2 = {sa, sa};

  const half2 vv2 = {v_h, v_h};
  half2 y2_acc = {0.0f, 0.0f};
#pragma unroll
  for (int j = 0; j < HALF_J; ++j) {
    const int jj = j_base + j;
    half2 s = s_reg[j];
    s = __hfma2(s, w2[jj], __hfma2(k2[jj], vv2, __hfma2(sa2, b2[jj], s)));
    y2_acc = __hfma2(s, r2[jj], y2_acc);
    const uint32_t partner_u32 = __shfl_xor_sync(0xffffffffu, *reinterpret_cast<const uint32_t*>(&s), 1);
    const half2 partner = *reinterpret_cast<const half2*>(&partner_u32);
    const half2 out_pair = odd ? __halves2half2(partner.y, s.y) : __halves2half2(s.x, partner.x);
    *reinterpret_cast<half2*>(&s_smem[2 * jj + odd][smem_col_pair]) = out_pair;
  }
  if (half_j == 1) y_part[i] = y2_acc;
  // Barrier #3: publishes updated s_smem and half_j==1 partial y.
  __syncthreads();

  // Issue coalesced 16B state writeback immediately across all 128 threads so DRAM/L2 writes
  // drain in the background while half_j==0 finishes Stage-3 GroupNorm.
#pragma unroll
  for (int chunk = 0; chunk < 4; ++chunk) {
    const int row = chunk * 16 + s_row_off;
    const uint4 val = *reinterpret_cast<const uint4*>(&s_smem[row][s_col ^ ((row & 1) << 5)]);
    store_u4_global(reinterpret_cast<uint4*>(state_base + row * N + s_col), val, StreamStore);
  }

  // Stage 3: tmix_lnx_rkvres_xg (exact GroupNorm eps=64e-5f + rkv*v + g)
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  if (half_j != 0) return;
  const half2 y_sum = __hadd2(y2_acc, y_part[i]);
  const half y_h = y_sum.x + y_sum.y;
  const float xv = __half2float(y_h);
  const float m_w = wkv_warp_sum(xv);
  if (lane == 0) red0[warp] = m_w;
  asm volatile("bar.sync 1, 64;" ::: "memory");
  const float mean = (red0[0] + red0[1]) * (1.0f / 64.0f);
  const float d = xv - mean;
  const float v_w = wkv_warp_sum(d * d);
  if (lane == 0) red1[warp] = v_w;
  asm volatile("bar.sync 1, 64;" ::: "memory");
  const float rstd = rsqrtf((red1[0] + red1[1]) * (1.0f / 64.0f) + 64.0e-5f);
  const float ln_w = __half2float(__ldg(ln_x_w_ptr + c_off));
  const float ln_b = __half2float(__ldg(ln_x_b_ptr + c_off));
  const float gv = __half2float(__ldg(g_ptr + token + i));
  y2_ptr[token + i] = __float2half_rn((d * rstd * ln_w + ln_b + rkv * __half2float(v_h)) * gv);
#else
  float xv = 0.0f;
  if (half_j == 0) {
    const half2 y_sum = __hadd2(y2_acc, y_part[i]);
    const half y_h = y_sum.x + y_sum.y;
    xv = __half2float(y_h);
    const float m_w = wkv_warp_sum(xv);
    if (lane == 0) red0[warp] = m_w;
  }
  __syncthreads();
  float d = 0.0f;
  if (half_j == 0) {
    const float mean = (red0[0] + red0[1]) * (1.0f / 64.0f);
    d = xv - mean;
    const float v_w = wkv_warp_sum(d * d);
    if (lane == 0) red1[warp] = v_w;
  }
  __syncthreads();
  if (half_j == 0) {
    const float rstd = rsqrtf((red1[0] + red1[1]) * (1.0f / 64.0f) + 64.0e-5f);
    const float ln_w = __half2float(__ldg(ln_x_w_ptr + c_off));
    const float ln_b = __half2float(__ldg(ln_x_b_ptr + c_off));
    const float gv = __half2float(__ldg(g_ptr + token + i));
    y2_ptr[token + i] = __float2half_rn((d * rstd * ln_w + ln_b + rkv * __half2float(v_h)) * gv);
  }
#endif
}

// 4-in-1 fused sequence WKV-7 kernel for short T (2 <= T < 32 or sm < 80):
//   tmix_kk_a_gate + w0_add + wkv_fp16_seq + tmix_lnx_rkvres_xg
// Keeps state in registers across T, eliminates 5 [B, T, C] global intermediate buffers,
// and preserves exact FP16 intermediate rounding.
template<bool SaveDeltas>
__global__ __launch_bounds__(N, 8) void wkv_fp16_seq_v2_fused_kernel(
    int T,
    int C,
    int H,
    half* __restrict__ state_ptr,
    const half* __restrict__ r_ptr,
    const half* __restrict__ w12_ptr,
    const half* __restrict__ w0_ptr,
    const half* __restrict__ k_ptr,
    const half* __restrict__ k_k_ptr,
    const half* __restrict__ a0_ptr,
    const half* __restrict__ a12_ptr,
    const half* __restrict__ k_a_ptr,
    const half* __restrict__ v_ptr,
    const half* __restrict__ r_k_ptr,
    const half* __restrict__ ln_x_w_ptr,
    const half* __restrict__ ln_x_b_ptr,
    const half* __restrict__ g_ptr,
    half* __restrict__ y2_ptr,
    const int* __restrict__ elapsed_t, Rwkv7WkvDelta* __restrict__ deltas) {
  const int bh = blockIdx.x;
  const int b_id = bh / H;
  const int h = bh - b_id * H;
  const int i = threadIdx.x;
  const int warp = i >> 5;
  const int lane = i & 31;

  half* state_base = state_ptr + static_cast<int64_t>(b_id) * C * N + h * N * N;
  const int64_t base_bh = static_cast<int64_t>(b_id) * T * C + h * N;
  const int c_off = h * N + i;
  const int base_phase = elapsed_t[b_id] + c_off;

  const float kk_scale = __half2float(__ldg(k_k_ptr + c_off));
  const float a0v = __half2float(__ldg(a0_ptr + c_off));
  const float ka = __half2float(__ldg(k_a_ptr + c_off));
  const float rk = __half2float(__ldg(r_k_ptr + c_off));
  const float ln_w = __half2float(__ldg(ln_x_w_ptr + c_off));
  const float ln_b = __half2float(__ldg(ln_x_b_ptr + c_off));

  half2 s_reg[HALF2_N];
#pragma unroll
  for (int j = 0; j < HALF2_N; ++j) {
    s_reg[j] = load_state_kv(state_base, i, j);
  }

  __shared__ __align__(128) half r_s[N], w_s[N], k_s[N], a_s[N], b_s[N];
  __shared__ float red0[2];
  __shared__ float red1[2];

  const half2* r2 = reinterpret_cast<const half2*>(r_s);
  const half2* w2 = reinterpret_cast<const half2*>(w_s);
  const half2* k2 = reinterpret_cast<const half2*>(k_s);
  const half2* a2 = reinterpret_cast<const half2*>(a_s);
  const half2* b2 = reinterpret_cast<const half2*>(b_s);

  for (int t = 0; t < T; ++t) {
    const int64_t tok = base_bh + static_cast<int64_t>(t) * C + i;
    const float kv = __half2float(__ldg(k_ptr + tok));
    const float u = kv * kk_scale;
    const float w_ss = wkv_warp_sum(u * u);
    if (lane == 0) red0[warp] = w_ss;
    __syncthreads();
    const float inv_d = 1.0f / fmaxf(sqrtf(red0[0] + red0[1]), 1.0e-12f);
    const float kk = u * inv_d;

    const float a12v = __half2float(__ldg(a12_ptr + tok));
    const float av = 1.0f / (1.0f + expf(-(a0v + a12v)));
    const half k2_h = __float2half_rn(kv * fmaf(av, ka, 1.0f - ka));
    const half neg_kk_h = __float2half_rn(-kk);
    const half kka_h = __float2half_rn(kk * av);
    const half r_h = __ldg(r_ptr + tok);
    const half w_h = w_delta(__ldg(w12_ptr + tok), w0_ptr, c_off, base_phase + t);
    const half v_h = __ldg(v_ptr + tok);

    r_s[i] = r_h;
    w_s[i] = w_h;
    k_s[i] = k2_h;
    a_s[i] = neg_kk_h;
    b_s[i] = kka_h;

    const float rkv_w = wkv_warp_sum(__half2float(r_h) * __half2float(k2_h) * rk);
    if (lane == 0) red1[warp] = rkv_w;
    __syncthreads();
    const float rkv = red1[0] + red1[1];

    half2 sa2 = {0.0f, 0.0f};
#pragma unroll 4
    for (int j = 0; j < HALF2_N; ++j) {
      sa2 = __hfma2(a2[j], s_reg[j], sa2);
    }
    const half sa = sa2.x + sa2.y;
    sa2 = {sa, sa};

    const half2 vv2 = {v_h, v_h};
    half2 y2_acc = {0.0f, 0.0f};
#pragma unroll 4
    for (int j = 0; j < HALF2_N; ++j) {
      half2 s = s_reg[j];
      s = rwkv7_apply_delta(s, w2[j], k2[j], vv2, b2[j], sa2);
      s_reg[j] = s;
      y2_acc = __hfma2(s, r2[j], y2_acc);
    }
    if constexpr (SaveDeltas) {
      static_assert(N == Rwkv7WkvDelta::Width);
      auto& delta = deltas[(b_id * T + t) * H + h];
      delta.w[i] = w_h;
      delta.k[i] = k2_h;
      delta.v[i] = v_h;
      delta.b[i] = kka_h;
      delta.sa[i] = sa;
    }
    const half y_h = y2_acc.x + y2_acc.y;

    const float xv = __half2float(y_h);
    const float m_w = wkv_warp_sum(xv);
    if (lane == 0) red0[warp] = m_w;
    __syncthreads();
    const float mean = (red0[0] + red0[1]) * (1.0f / 64.0f);

    const float d = xv - mean;
    const float v_w = wkv_warp_sum(d * d);
    if (lane == 0) red1[warp] = v_w;
    __syncthreads();
    const float rstd = rsqrtf((red1[0] + red1[1]) * (1.0f / 64.0f) + 64.0e-5f);

    const float gv = __half2float(__ldg(g_ptr + tok));
    y2_ptr[tok] = __float2half_rn((d * rstd * ln_w + ln_b + rkv * __half2float(v_h)) * gv);
  }

  // Verification keeps the input matrix as the anchor for every prefix.
  if constexpr (!SaveDeltas) {
#pragma unroll
    for (int j = 0; j < HALF2_N; ++j) {
      store_state_kv(state_base, i, j, s_reg[j]);
    }
  }
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ uint32_t dplr_f32_to_tf32(float x) {
  uint32_t bits;
  asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(bits) : "f"(x));
  return bits;
}

__device__ __forceinline__ void dplr_mma_m16n8k8_tf32(
    float& c0, float& c1, float& c2, float& c3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};"
      : "=f"(c0), "=f"(c1), "=f"(c2), "=f"(c3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
        "f"(c0), "f"(c1), "f"(c2), "f"(c3));
}

__device__ __forceinline__ void dplr_mma_m16n8k16_f16(
    float& c0, float& c1, float& c2, float& c3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};"
      : "=f"(c0), "=f"(c1), "=f"(c2), "=f"(c3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
        "f"(c0), "f"(c1), "f"(c2), "f"(c3));
}

__device__ __forceinline__ void dplr_ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* ptr) {
  uint32_t addr = __cvta_generic_to_shared(ptr);
  asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}

__device__ __forceinline__ void dplr_ldmatrix_x4_trans(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* ptr) {
  uint32_t addr = __cvta_generic_to_shared(ptr);
  asm volatile("ldmatrix.sync.aligned.x4.trans.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}

__device__ __forceinline__ void dplr_ldmatrix_x2_trans(
    uint32_t& r0, uint32_t& r1, const void* ptr) {
  uint32_t addr = __cvta_generic_to_shared(ptr);
  asm volatile("ldmatrix.sync.aligned.x2.trans.m8n8.shared.b16 {%0,%1}, [%2];"
               : "=r"(r0), "=r"(r1) : "r"(addr));
}

constexpr int kMatStride = 20;  // 20 floats/row -> 0% BC on A loads in m16n8k8 TF32

// Compute one 16x8 column half (nb in {0,1}) of D = (A + add_id_a*I) * (B + add_id_b*I)
// using 1 warp (2 TF32 MMAs, half the latency & half the accumulator registers of mm16x16).
__device__ __forceinline__ void dplr_tf32_mm16x8(
    const float* A, bool add_id_a,
    const float* B, bool add_id_b,
    float (&c)[4],
    int nb, int g, int tl) {
  c[0] = 0.0f; c[1] = 0.0f; c[2] = 0.0f; c[3] = 0.0f;
  const int n = nb * 8 + g;
#pragma unroll
  for (int kb = 0; kb < 2; ++kb) {
    const int k0 = kb * 8 + tl;
    const int k1 = k0 + 4;
    const float fa0 = A[g * kMatStride + k0]       + (add_id_a && (g == k0)     ? 1.0f : 0.0f);
    const float fa1 = A[(g + 8) * kMatStride + k0] + (add_id_a && (g + 8 == k0) ? 1.0f : 0.0f);
    const float fa2 = A[g * kMatStride + k1]       + (add_id_a && (g == k1)     ? 1.0f : 0.0f);
    const float fa3 = A[(g + 8) * kMatStride + k1] + (add_id_a && (g + 8 == k1) ? 1.0f : 0.0f);
    const float fb0 = B[k0 * kMatStride + n]       + (add_id_b && (k0 == n)     ? 1.0f : 0.0f);
    const float fb1 = B[k1 * kMatStride + n]       + (add_id_b && (k1 == n)     ? 1.0f : 0.0f);
    dplr_mma_m16n8k8_tf32(
        c[0], c[1], c[2], c[3],
        dplr_f32_to_tf32(fa0), dplr_f32_to_tf32(fa1),
        dplr_f32_to_tf32(fa2), dplr_f32_to_tf32(fa3),
        dplr_f32_to_tf32(fb0), dplr_f32_to_tf32(fb1));
  }
}

__device__ __forceinline__ void dplr_tf32_mm16x8_store(
    const float (&c)[4], float* D, int nb, int g, int tl) {
  const int n0 = nb * 8 + 2 * tl;
  D[g * kMatStride + n0]           = c[0];
  D[g * kMatStride + n0 + 1]       = c[1];
  D[(g + 8) * kMatStride + n0]     = c[2];
  D[(g + 8) * kMatStride + n0 + 1] = c[3];
}

// Compute D[16][20] = (A + add_id_a*I) * (B + add_id_b*I) using 1 warp (4 TF32 MMAs).
// A, B, D use row stride kMatStride = 20 floats; D must not alias A or B.
__device__ __forceinline__ void dplr_tf32_mm16x16(
    const float* A, bool add_id_a,
    const float* B, bool add_id_b,
    float* D,
    int g, int tl) {
  float c[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
#pragma unroll
  for (int kb = 0; kb < 2; ++kb) {
    const int k0 = kb * 8 + tl;
    const int k1 = k0 + 4;
    const float fa0 = A[g * kMatStride + k0]       + (add_id_a && (g == k0)     ? 1.0f : 0.0f);
    const float fa1 = A[(g + 8) * kMatStride + k0] + (add_id_a && (g + 8 == k0) ? 1.0f : 0.0f);
    const float fa2 = A[g * kMatStride + k1]       + (add_id_a && (g == k1)     ? 1.0f : 0.0f);
    const float fa3 = A[(g + 8) * kMatStride + k1] + (add_id_a && (g + 8 == k1) ? 1.0f : 0.0f);
    const uint32_t a0 = dplr_f32_to_tf32(fa0);
    const uint32_t a1 = dplr_f32_to_tf32(fa1);
    const uint32_t a2 = dplr_f32_to_tf32(fa2);
    const uint32_t a3 = dplr_f32_to_tf32(fa3);
#pragma unroll
    for (int nb = 0; nb < 2; ++nb) {
      const int n = nb * 8 + g;
      const float fb0 = B[k0 * kMatStride + n] + (add_id_b && (k0 == n) ? 1.0f : 0.0f);
      const float fb1 = B[k1 * kMatStride + n] + (add_id_b && (k1 == n) ? 1.0f : 0.0f);
      dplr_mma_m16n8k8_tf32(
          c[nb][0], c[nb][1], c[nb][2], c[nb][3],
          a0, a1, a2, a3, dplr_f32_to_tf32(fb0), dplr_f32_to_tf32(fb1));
    }
  }
#pragma unroll
  for (int nb = 0; nb < 2; ++nb) {
    const int n0 = nb * 8 + 2 * tl;
    D[g * kMatStride + n0]           = c[nb][0];
    D[g * kMatStride + n0 + 1]       = c[nb][1];
    D[(g + 8) * kMatStride + n0]     = c[nb][2];
    D[(g + 8) * kMatStride + n0 + 1] = c[nb][3];
  }
}

// Zero-bank-conflict 16B-chunk XOR swizzles (zero extra SMEM bytes):
// 1) [16][64] float: 64 floats/row; XOR bits 2..4 of col with (row & 7)
__device__ __forceinline__ int swz_f32_16x64(int r, int c) {
  return r * 64 + (c ^ ((r & 7) << 2));
}
// 2) [R][64] half (8 chunks of 8 halfs = 16B per row): chunk_sw = chunk ^ (row & 7)
__device__ __forceinline__ int swz_f16_rx64(int r, int c) {
  return r * 64 + (c ^ ((r & 7) << 3));
}
__device__ __forceinline__ int swz_h2_rx32(int r, int c2) {
  return r * 32 + (c2 ^ ((r & 7) << 2));
}
// 3) [16][16] half (2 chunks of 8 halfs = 16B per row): chunk_sw = chunk ^ ((row >> 2) & 1)
__device__ __forceinline__ int swz_f16_16x16(int r, int c) {
  return r * 16 + (c ^ (((r >> 2) & 1) << 3));
}
__device__ __forceinline__ int swz_h2_16x8(int r, int c2) {
  return r * 8 + (c2 ^ (((r >> 2) & 1) << 2));
}

struct __align__(128) ChunkDplrSmem {
  // Double-buffered 45.0 KiB total SMEM (< 48 KiB default static limit, 2 CTAs/SM on 100 KiB SMEM):
  // [0..24575]    24 KiB: raw[2][6][16][64] half (16B-chunk swizzled: 0=V, 1=R->R~, 2=K->K~, 3=A->A~, 4=B->B~, 5=W_raw->Inv/Q/Pb/Pk)
  // [24576..40959] 16 KiB: Phase A sc_buf[4][16][64] -> Phase B S_f16(8K) + W_f16(2K) + U_f16(2K) + inv_tmp[3][16][20](3840B) + D_C(256B)
  // [40960..46079]  5 KiB: mat_f32[4][16][20] (M->Inv, L, Pb, Pk, stride 20 -> 0% BC on A)
  alignas(128) uint8_t buf[46080];
};

__device__ __forceinline__ void prefetch_chunk16_swz(
    int tid,
    int64_t base_bh,
    int c_start,
    int T,
    int C,
    half* raw_base,
    const half* __restrict__ r_ptr,
    const half* __restrict__ w_ptr,
    const half* __restrict__ k_ptr,
    const half* __restrict__ v_ptr,
    const half* __restrict__ a_ptr,
    const half* __restrict__ b_ptr
    RWKV_ASYNC_PIPE_TAIL_DECL) {
  const int row_t = tid >> 3;        // 0..15
  const int c4 = tid & 7;            // 0..7 (16B chunk index)
  const int col_src = c4 * 8;
  const int col_dst = (c4 ^ (row_t & 7)) * 8;
  const int tt = c_start + row_t;
  const bool valid = (tt < T);
  // Clamp out-of-bounds tail rows to an in-bounds 16B-aligned address even when
  // cp.async src-size=0, avoiding illegal-memory-access traps on SM89/CUDA 13.
  const int safe_tt = valid ? tt : (T - 1);
  const int64_t off = base_bh + static_cast<int64_t>(safe_tt) * C + col_src;
  const int dst = row_t * 64 + col_dst;
  // Slots: 0=v, 1=r, 2=k, 3=a, 4=b, 5=w
  cp_async<16>(raw_base + 0 * 1024 + dst, v_ptr + off, valid RWKV_ASYNC_PIPE_TAIL_PASS);
  cp_async<16>(raw_base + 1 * 1024 + dst, r_ptr + off, valid RWKV_ASYNC_PIPE_TAIL_PASS);
  cp_async<16>(raw_base + 2 * 1024 + dst, k_ptr + off, valid RWKV_ASYNC_PIPE_TAIL_PASS);
  cp_async<16>(raw_base + 3 * 1024 + dst, a_ptr + off, valid RWKV_ASYNC_PIPE_TAIL_PASS);
  cp_async<16>(raw_base + 4 * 1024 + dst, b_ptr + off, valid RWKV_ASYNC_PIPE_TAIL_PASS);
  cp_async<16>(raw_base + 5 * 1024 + dst, w_ptr + off, valid RWKV_ASYNC_PIPE_TAIL_PASS);
  cp_commit(RWKV_ASYNC_PIPE_PASS);
}
__device__ __forceinline__ void prefetch_chunk16_fused_swz_256(
    int tid,
    int64_t base_bh,
    int c_start,
    int T,
    int C,
    half* raw_base,
    const half* __restrict__ r_ptr,
    const half* __restrict__ w12_ptr,
    const half* __restrict__ k_ptr,
    const half* __restrict__ a12_ptr,
    const half* __restrict__ v_ptr
    RWKV_ASYNC_PIPE_TAIL_DECL) {
  const int ltid = tid & 127;
  const int row_t = ltid >> 3;        // 0..15
  const int c4 = ltid & 7;            // 0..7 (16B chunk index)
  const int col_src = c4 * 8;
  const int col_dst = (c4 ^ (row_t & 7)) * 8;
  const int tt = c_start + row_t;
  const bool valid = (tt < T);
  const int safe_tt = valid ? tt : (T - 1);
  const int64_t off = base_bh + static_cast<int64_t>(safe_tt) * C + col_src;
  const int dst = row_t * 64 + col_dst;
  // Slots: 0=v, 1=r, 2=k (raw -> k2 -> K~), 3=a12 (raw -> -kk -> A~), 4=B (computed -> B~), 5=w12
  // Split 5 tensors across warps 0..3 (v,r,k) and warps 4..7 (a12,w12) for 256-thread parallel issue.
  if (tid < 128) {
    cp_async<16>(raw_base + 0 * 1024 + dst, v_ptr + off, valid RWKV_ASYNC_PIPE_TAIL_PASS);
    cp_async<16>(raw_base + 1 * 1024 + dst, r_ptr + off, valid RWKV_ASYNC_PIPE_TAIL_PASS);
    cp_async<16>(raw_base + 2 * 1024 + dst, k_ptr + off, valid RWKV_ASYNC_PIPE_TAIL_PASS);
  } else {
    cp_async<16>(raw_base + 3 * 1024 + dst, a12_ptr + off, valid RWKV_ASYNC_PIPE_TAIL_PASS);
    cp_async<16>(raw_base + 5 * 1024 + dst, w12_ptr + off, valid RWKV_ASYNC_PIPE_TAIL_PASS);
  }
  cp_commit(RWKV_ASYNC_PIPE_PASS);
}
#endif

// 4-in-1 fused Chunkwise DPLR Tensor Core WKV-7 kernel (8-warp / 256-thread edition):
//   tmix_kk_a_gate + w0_add + wkv_fp16_chunk_dplr + tmix_lnx_rkvres_xg
// - Each of 8 warps owns 1 column group (8 cols) -> halves S_reg/U_acc/Y_acc registers
//   (dropping R from ~239 -> <=128, enabling 2 CTAs/SM = 16 warps/SM within 45.0 KiB SMEM).
// - 2x parallelism across Phase A0 (2 steps/warp), A1 (4-quarter prefix sum), A2 (8 half-matrices),
//   A4, B1, B2 GroupNorm epilogue, and B3 state update.
// - Coalesced uint4 initial/final state staging through S_f16 eliminates 100% of uncoalesced
//   global state sectors.
__global__ __launch_bounds__(256, 2) void wkv_fp16_chunk_dplr_fused_kernel(
    int T_in,
    int C,
    int H,
    half* __restrict__ state_ptr,
    const half* __restrict__ r_ptr,
    const half* __restrict__ w12_ptr,
    const half* __restrict__ w0_ptr,
    const half* __restrict__ k_ptr,
    const half* __restrict__ k_k_ptr,
    const half* __restrict__ a0_ptr,
    const half* __restrict__ a12_ptr,
    const half* __restrict__ k_a_ptr,
    const half* __restrict__ v_ptr,
    const half* __restrict__ r_k_ptr,
    const half* __restrict__ ln_x_w_ptr,
    const half* __restrict__ ln_x_b_ptr,
    const half* __restrict__ g_ptr,
    half* __restrict__ y2_ptr,
    const int32_t* __restrict__ cu_seqlens = nullptr,
    const int32_t* __restrict__ slot_indices = nullptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  constexpr int C_CHUNK = 16;
  constexpr int kMatElems = 16 * kMatStride;
  const int bh = blockIdx.x;
  const int b_id = bh / H;
  const int h = bh - b_id * H;
  const int start = cu_seqlens ? cu_seqlens[b_id] : (b_id * T_in);
  const int T = cu_seqlens ? (cu_seqlens[b_id + 1] - start) : T_in;
  const int slot = slot_indices ? slot_indices[b_id] : b_id;
  if (T <= 0 || slot < 0) return;
  const int tid = threadIdx.x;    // 0..255
  const int warp_id = tid >> 5;   // 0..7 (each warp owns 1 column group of 8 cols)
  const int lane = tid & 31;
  const int g = lane >> 2;        // 0..7
  const int tl = lane & 3;        // 0..3
  const int v_base = warp_id * 8;
  const int q_id = tid >> 6;      // 0..3 (4 quarters of 64 threads for Phase A1)
  const int j_tid = tid & 63;

  RWKV_ASYNC_PIPE_INIT
  half* state_base = state_ptr + static_cast<int64_t>(slot) * C * N + h * N * N;
  const int64_t base_bh = static_cast<int64_t>(start) * C + h * N;

  __shared__ ChunkDplrSmem smem;

  float* const sc_buf   = reinterpret_cast<float*>(smem.buf + 24576);
  half*  const S_f16    = reinterpret_cast<half*>(smem.buf + 24576);
  half*  const W_f16    = reinterpret_cast<half*>(smem.buf + 32768);
  half*  const U_f16    = reinterpret_cast<half*>(smem.buf + 34816);
  float* const inv_tmp  = reinterpret_cast<float*>(smem.buf + 36864);
  float* const D_C      = reinterpret_cast<float*>(smem.buf + 40704);
  float* const mat_f32  = reinterpret_cast<float*>(smem.buf + 40960);

  // Kick off chunk 0 DMA immediately so it overlaps with coalesced state staging & const loads.
  const int num_chunks = (T + C_CHUNK - 1) / C_CHUNK;
  prefetch_chunk16_fused_swz_256(
      tid, base_bh, 0, T, C, reinterpret_cast<half*>(smem.buf + 0),
      r_ptr, w12_ptr, k_ptr, a12_ptr, v_ptr RWKV_ASYNC_PIPE_TAIL_PASS);

  // Coalesced 16B initial state load into S_f16 (0 excess global sectors) -> per-warp S_reg[4][4].
#pragma unroll
  for (int step = 0; step < 2; ++step) {
    const int idx = tid + step * 256;
    const int row = idx >> 3;
    const int c4 = idx & 7;
    *reinterpret_cast<uint4*>(S_f16 + swz_f16_rx64(row, c4 * 8)) =
        *reinterpret_cast<const uint4*>(state_base + row * N + c4 * 8);
  }

  // Cache per-head constant vectors once before the chunk loop.
  const int c_off2 = h * N + lane * 2;
  const float2 kk_s2 = __half22float2(__ldg(reinterpret_cast<const half2*>(k_k_ptr + c_off2)));
  const float2 a0_2  = __half22float2(__ldg(reinterpret_cast<const half2*>(a0_ptr + c_off2)));
  const float2 ka_2  = __half22float2(__ldg(reinterpret_cast<const half2*>(k_a_ptr + c_off2)));
  const float2 rk_2  = __half22float2(__ldg(reinterpret_cast<const half2*>(r_k_ptr + c_off2)));
  const float2 lnw_2 = __half22float2(__ldg(reinterpret_cast<const half2*>(ln_x_w_ptr + c_off2)));
  const float2 lnb_2 = __half22float2(__ldg(reinterpret_cast<const half2*>(ln_x_b_ptr + c_off2)));
  const float w0_reg = w0_ptr ? __half2float(__ldg(w0_ptr + h * N + j_tid)) : 0.0f;

  __syncthreads();
  float S_reg[4][4];
  {
    const half2* const S_h2_init = reinterpret_cast<const half2*>(S_f16);
    const int v2 = (v_base >> 1) + tl;
#pragma unroll
    for (int kb = 0; kb < 4; ++kb) {
      const int k0 = kb * 16 + g;
      const int k1 = k0 + 8;
      const half2 h01 = S_h2_init[swz_h2_rx32(k0, v2)];
      const half2 h23 = S_h2_init[swz_h2_rx32(k1, v2)];
      S_reg[kb][0] = __low2float(h01);
      S_reg[kb][1] = __high2float(h01);
      S_reg[kb][2] = __low2float(h23);
      S_reg[kb][3] = __high2float(h23);
    }
  }

  for (int c = 0; c < num_chunks; ++c) {
    const int cur = c & 1;
    const int c_start = c * C_CHUNK;

    cp_wait<0>(RWKV_ASYNC_PIPE_PASS);
    __syncthreads();

    if (c + 1 < num_chunks) {
      prefetch_chunk16_fused_swz_256(
          tid, base_bh, c_start + C_CHUNK, T, C,
          reinterpret_cast<half*>(smem.buf + (cur ^ 1) * 12288),
          r_ptr, w12_ptr, k_ptr, a12_ptr, v_ptr RWKV_ASYNC_PIPE_TAIL_PASS);
    }

    half* const raw_cur = reinterpret_cast<half*>(smem.buf + cur * 12288);
    half* const V_f16   = raw_cur + 0 * 1024;
    half* const R_f16   = raw_cur + 1 * 1024;
    half* const K_f16   = raw_cur + 2 * 1024;
    half* const A_f16   = raw_cur + 3 * 1024;
    half* const B_f16   = raw_cur + 4 * 1024;
    half* const W_raw   = raw_cur + 5 * 1024;

    half* const Inv_f16 = W_raw + 0 * 256;
    half* const Q_f16   = W_raw + 1 * 256;
    half* const Pb_f16  = W_raw + 2 * 256;
    half* const Pk_f16  = W_raw + 3 * 256;

    // Phase A0: Fused tmix_kk_a_gate + rkv dot-product (8 warps x 2 timesteps/warp).
    float rkv_loc[2];
    {
      half2* const R_h2 = reinterpret_cast<half2*>(R_f16);
      half2* const K_h2 = reinterpret_cast<half2*>(K_f16);
      half2* const A_h2 = reinterpret_cast<half2*>(A_f16);
      half2* const B_h2 = reinterpret_cast<half2*>(B_f16);
      const half2 zero2 = __floats2half2_rn(0.0f, 0.0f);
#pragma unroll
      for (int dt = 0; dt < 2; ++dt) {
        const int t = warp_id * 2 + dt;
        const int h2_idx = swz_h2_rx32(t, lane);
        if (c_start + t < T) {
          const float2 kv = __half22float2(K_h2[h2_idx]);
          const float2 a12v = __half22float2(A_h2[h2_idx]);
          const float2 rv = __half22float2(R_h2[h2_idx]);
          const float u0 = kv.x * kk_s2.x;
          const float u1 = kv.y * kk_s2.y;
          const float sum_sq = __shfl_sync(0xffffffffu, wkv_warp_sum(u0 * u0 + u1 * u1), 0);
          const float inv_d = 1.0f / fmaxf(sqrtf(sum_sq), 1.0e-12f);
          const float kk0 = u0 * inv_d;
          const float kk1 = u1 * inv_d;
          const float av0 = 1.0f / (1.0f + expf(-(a0_2.x + a12v.x)));
          const float av1 = 1.0f / (1.0f + expf(-(a0_2.y + a12v.y)));
          const half2 k2_h2 = __floats2half2_rn(
              kv.x * fmaf(av0, ka_2.x, 1.0f - ka_2.x),
              kv.y * fmaf(av1, ka_2.y, 1.0f - ka_2.y));
          K_h2[h2_idx] = k2_h2;
          A_h2[h2_idx] = __floats2half2_rn(-kk0, -kk1);
          B_h2[h2_idx] = __floats2half2_rn(kk0 * av0, kk1 * av1);
          const float2 k2f = __half22float2(k2_h2);
          rkv_loc[dt] = __shfl_sync(
              0xffffffffu,
              wkv_warp_sum(rv.x * k2f.x * rk_2.x + rv.y * k2f.y * rk_2.y), 0);
        } else {
          K_h2[h2_idx] = zero2;
          A_h2[h2_idx] = zero2;
          B_h2[h2_idx] = zero2;
          rkv_loc[dt] = 0.0f;
        }
      }
    }
    __syncthreads();

    // Phase A1: 256-thread 4-quarter parallel decay prefix sum & rescaling (only 4 steps/thread).
    float d_c_reg = 0.0f;
    {
      const int t_base = q_id * 4;
      float g_loc[4];
      float acc = 0.0f;
#pragma unroll
      for (int dt = 0; dt < 4; ++dt) {
        const int t = t_base + dt;
        const float w_val = __half2float(W_raw[swz_f16_rx64(t, j_tid)]) + w0_reg;
        const float ld = (c_start + t < T)
                             ? (NEXP_HALF_LOG2_E / (1.0f + exp2f(NLOG2_E * w_val)))
                             : 0.0f;
        acc += ld;
        g_loc[dt] = acc;
      }
      mat_f32[q_id * 64 + j_tid] = g_loc[3];
      __syncthreads();

      const float s0 = mat_f32[0 * 64 + j_tid];
      const float s1 = mat_f32[1 * 64 + j_tid];
      const float s2 = mat_f32[2 * 64 + j_tid];
      const float s3 = mat_f32[3 * 64 + j_tid];
      const float gm = s0 + s1;
      const float end_m = s2 + s3;
      const float e_gm = exp2f(gm);
      const float e_end_m = exp2f(end_m);
      if (q_id == 0) {
        d_c_reg = e_gm * e_end_m;
      }

      float* const a_sc = sc_buf + 0 * 1024;
      float* const r_sc = sc_buf + 1 * 1024;
      float* const b_sc = sc_buf + 2 * 1024;
      float* const k_sc = sc_buf + 3 * 1024;

      const float q_off = (q_id == 0) ? (-gm) : ((q_id == 1) ? (-s1) : ((q_id == 2) ? 0.0f : s2));
      float e_prev = (q_id == 0) ? __frcp_rn(e_gm)
                                 : ((q_id == 1) ? exp2f(-s1)
                                                : ((q_id == 2) ? 1.0f : exp2f(s2)));
#pragma unroll
      for (int dt = 0; dt < 4; ++dt) {
        const int t = t_base + dt;
        const float e_cur = exp2f(g_loc[dt] + q_off);
        const float e_inv = __frcp_rn(e_cur);

        const int s_idx = swz_f16_rx64(t, j_tid);
        const float rv = __half2float(R_f16[s_idx]);
        const float kv = __half2float(K_f16[s_idx]);
        const float av = __half2float(A_f16[s_idx]);
        const float bv = __half2float(B_f16[s_idx]);

        const int sc_idx = swz_f32_16x64(t, j_tid);
        a_sc[sc_idx] = av * e_prev;
        r_sc[sc_idx] = rv * e_cur;
        b_sc[sc_idx] = bv * e_inv;
        k_sc[sc_idx] = kv * e_inv;

        A_f16[s_idx] = __float2half(av * (e_prev * e_gm));
        R_f16[s_idx] = __float2half(rv * (e_cur * e_gm));
        B_f16[s_idx] = __float2half(bv * (e_end_m * e_inv));
        K_f16[s_idx] = __float2half(kv * (e_end_m * e_inv));

        e_prev = e_cur;
      }
    }
    __syncthreads();

    // Phase A2: M, L, Pb, Pk via TF32 mma.m16n8k8 (8 warps = 4 matrices x 2 col halves).
    {
      const int mat_id = warp_id >> 1;
      const int nb = warp_id & 1;
      const float* const lhs = sc_buf + ((mat_id >> 1) * 1024);
      const float* const rhs = sc_buf + ((2 + (mat_id & 1)) * 1024);
      const bool inclusive = (mat_id >= 2);
      float* const out_m = mat_f32 + mat_id * kMatElems;

      float c_tile[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      const int n_row = nb * 8 + g;
#pragma unroll
      for (int kb = 0; kb < 8; ++kb) {
        const int k_off = kb * 8;
        const uint32_t a0 = dplr_f32_to_tf32(lhs[swz_f32_16x64(g,     k_off + tl)]);
        const uint32_t a1 = dplr_f32_to_tf32(lhs[swz_f32_16x64(g + 8, k_off + tl)]);
        const uint32_t a2 = dplr_f32_to_tf32(lhs[swz_f32_16x64(g,     k_off + tl + 4)]);
        const uint32_t a3 = dplr_f32_to_tf32(lhs[swz_f32_16x64(g + 8, k_off + tl + 4)]);
        const uint32_t b0 = dplr_f32_to_tf32(rhs[swz_f32_16x64(n_row, k_off + tl)]);
        const uint32_t b1 = dplr_f32_to_tf32(rhs[swz_f32_16x64(n_row, k_off + tl + 4)]);
        dplr_mma_m16n8k8_tf32(
            c_tile[0], c_tile[1], c_tile[2], c_tile[3],
            a0, a1, a2, a3, b0, b1);
      }
      const int r0 = g;
      const int r1 = g + 8;
      const int s0 = nb * 8 + 2 * tl;
      const int s1 = s0 + 1;
      out_m[r0 * kMatStride + s0] = (inclusive ? (r0 >= s0) : (r0 > s0)) ? c_tile[0] : 0.0f;
      out_m[r0 * kMatStride + s1] = (inclusive ? (r0 >= s1) : (r0 > s1)) ? c_tile[1] : 0.0f;
      out_m[r1 * kMatStride + s0] = (inclusive ? (r1 >= s0) : (r1 > s0)) ? c_tile[2] : 0.0f;
      out_m[r1 * kMatStride + s1] = (inclusive ? (r1 >= s1) : (r1 > s1)) ? c_tile[3] : 0.0f;
    }
    __syncthreads();
    if (tid < 64) {
      D_C[tid] = d_c_reg;
    }

    // Phase A3: Stage S_f16 (8 warps x 1 col group) + parallel doubling Inv/Q/Pb/Pk.
    {
      half2* const S_h2 = reinterpret_cast<half2*>(S_f16);
      const int v2 = (v_base >> 1) + tl;
#pragma unroll
      for (int kb = 0; kb < 4; ++kb) {
        const int k0 = kb * 16 + g;
        const int k1 = k0 + 8;
        S_h2[swz_h2_rx32(k0, v2)] = __floats2half2_rn(S_reg[kb][0], S_reg[kb][1]);
        S_h2[swz_h2_rx32(k1, v2)] = __floats2half2_rn(S_reg[kb][2], S_reg[kb][3]);
      }
    }

    // 4-warp column-split Neumann doubling (warps 0-1 = nb 0/1 of mat A, warps 2-3 = nb 0/1 of mat B):
    // halves serial latency of all 5 16x16 TF32 matmuls, writes Inv_f16 & Q_f16 directly from
    // registers (eliminating SMEM write+read round-trips), while warps 4-5 convert Pb_f16 & Pk_f16.
    if (warp_id < 4) {
      float* const M_f32 = mat_f32 + 0 * kMatElems;
      float* const L_f32 = mat_f32 + 1 * kMatElems;
      float* const t0    = inv_tmp + 0 * kMatElems;
      float* const t1    = inv_tmp + 1 * kMatElems;
      float* const t2    = inv_tmp + 2 * kMatElems;
      const int nb = warp_id & 1;
      const int s2 = nb * 4 + tl;
      const int s0 = s2 * 2;
      float c[4];

      if (warp_id < 2) {
        dplr_tf32_mm16x8(M_f32, false, M_f32, false, c, nb, g, tl);
        dplr_tf32_mm16x8_store(c, t0, nb, g, tl);
      }
      asm volatile("bar.sync 1, 128;" ::: "memory");

      if (warp_id < 2) {
        dplr_tf32_mm16x8(M_f32, true, t0, true, c, nb, g, tl);
        dplr_tf32_mm16x8_store(c, t1, nb, g, tl);
      } else {
        dplr_tf32_mm16x8(t0, false, t0, false, c, nb, g, tl);
        dplr_tf32_mm16x8_store(c, t2, nb, g, tl);
      }
      asm volatile("bar.sync 1, 128;" ::: "memory");

      if (warp_id < 2) {
        dplr_tf32_mm16x8(t1, false, t2, true, c, nb, g, tl);
        dplr_tf32_mm16x8_store(c, t0, nb, g, tl);
      } else {
        dplr_tf32_mm16x8(t2, false, t2, false, c, nb, g, tl);
        dplr_tf32_mm16x8_store(c, M_f32, nb, g, tl);
      }
      asm volatile("bar.sync 1, 128;" ::: "memory");

      if (warp_id < 2) {
        dplr_tf32_mm16x8(t0, false, M_f32, true, c, nb, g, tl);
        dplr_tf32_mm16x8_store(c, t1, nb, g, tl);
        half2* const Inv_h2 = reinterpret_cast<half2*>(Inv_f16);
        const float v00 = (g     >= s0)     ? c[0] : 0.0f;
        const float v01 = (g     >= s0 + 1) ? c[1] : 0.0f;
        const float v10 = (g + 8 >= s0)     ? c[2] : 0.0f;
        const float v11 = (g + 8 >= s0 + 1) ? c[3] : 0.0f;
        Inv_h2[swz_h2_16x8(g,     s2)] = __floats2half2_rn(v00, v01);
        Inv_h2[swz_h2_16x8(g + 8, s2)] = __floats2half2_rn(v10, v11);
      }
      asm volatile("bar.sync 1, 128;" ::: "memory");

      if (warp_id >= 2) {
        dplr_tf32_mm16x8(t1, false, L_f32, false, c, nb, g, tl);
        half2* const Q_h2 = reinterpret_cast<half2*>(Q_f16);
        const float q00 = (g     > s0)     ? c[0] : 0.0f;
        const float q01 = (g     > s0 + 1) ? c[1] : 0.0f;
        const float q10 = (g + 8 > s0)     ? c[2] : 0.0f;
        const float q11 = (g + 8 > s0 + 1) ? c[3] : 0.0f;
        Q_h2[swz_h2_16x8(g,     s2)] = __floats2half2_rn(q00, q01);
        Q_h2[swz_h2_16x8(g + 8, s2)] = __floats2half2_rn(q10, q11);
      }
    } else if (warp_id == 4) {
      const float* const Pb_f32 = mat_f32 + 2 * kMatElems;
      half2* const Pb_h2 = reinterpret_cast<half2*>(Pb_f16);
#pragma unroll
      for (int nb = 0; nb < 2; ++nb) {
        const int s2 = nb * 4 + tl;
        const int s0 = s2 * 2;
        Pb_h2[swz_h2_16x8(g,     s2)] = __floats2half2_rn(Pb_f32[g * kMatStride + s0],       Pb_f32[g * kMatStride + s0 + 1]);
        Pb_h2[swz_h2_16x8(g + 8, s2)] = __floats2half2_rn(Pb_f32[(g + 8) * kMatStride + s0], Pb_f32[(g + 8) * kMatStride + s0 + 1]);
      }
    } else if (warp_id == 5) {
      const float* const Pk_f32 = mat_f32 + 3 * kMatElems;
      half2* const Pk_h2 = reinterpret_cast<half2*>(Pk_f16);
#pragma unroll
      for (int nb = 0; nb < 2; ++nb) {
        const int s2 = nb * 4 + tl;
        const int s0 = s2 * 2;
        Pk_h2[swz_h2_16x8(g,     s2)] = __floats2half2_rn(Pk_f32[g * kMatStride + s0],       Pk_f32[g * kMatStride + s0 + 1]);
        Pk_h2[swz_h2_16x8(g + 8, s2)] = __floats2half2_rn(Pk_f32[(g + 8) * kMatStride + s0], Pk_f32[(g + 8) * kMatStride + s0 + 1]);
      }
    }
    __syncthreads();

    // Phase A4: W_f16 = Inv_f16 * A_f16 (8 warps x 1 col group).
    const int lm_r16 = lane & 15;
    const int lm_c4_off = lane >> 4;
    const int lm_tr_row = ((lane >> 4) * 8) + (lane & 7);
    const int lm_tr_c4  = (lane >> 3) & 1;
    const int c4 = warp_id;
    const int v2 = (v_base >> 1) + tl;

    {
      uint32_t ia0, ia1, ia2, ia3, ab0, ab1;
      dplr_ldmatrix_x4(ia0, ia1, ia2, ia3, Inv_f16 + swz_f16_16x16(lm_r16, lm_c4_off * 8));
      dplr_ldmatrix_x2_trans(ab0, ab1, A_f16 + swz_f16_rx64(lm_r16, c4 * 8));
      float w_tile[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      dplr_mma_m16n8k16_f16(
          w_tile[0], w_tile[1], w_tile[2], w_tile[3],
          ia0, ia1, ia2, ia3, ab0, ab1);
      half2* const W_h2 = reinterpret_cast<half2*>(W_f16);
      W_h2[swz_h2_rx32(g,     v2)] = __floats2half2_rn(w_tile[0], w_tile[1]);
      W_h2[swz_h2_rx32(g + 8, v2)] = __floats2half2_rn(w_tile[2], w_tile[3]);
    }
    __syncthreads();

    // Phase B: 8-warp column-partitioned Tensor Core MMAs (1 col group/warp).
    uint32_t vb0, vb1;
    dplr_ldmatrix_x2_trans(vb0, vb1, V_f16 + swz_f16_rx64(lm_r16, c4 * 8));

    // Step B1: U = Q * V + W * S_in
    uint32_t ub0, ub1;
    {
      float U_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      uint32_t qa0, qa1, qa2, qa3;
      dplr_ldmatrix_x4(qa0, qa1, qa2, qa3, Q_f16 + swz_f16_16x16(lm_r16, lm_c4_off * 8));
      dplr_mma_m16n8k16_f16(
          U_acc[0], U_acc[1], U_acc[2], U_acc[3],
          qa0, qa1, qa2, qa3, vb0, vb1);
#pragma unroll
      for (int kb = 0; kb < 4; ++kb) {
        uint32_t wa0, wa1, wa2, wa3, sb0, sb1;
        dplr_ldmatrix_x4(wa0, wa1, wa2, wa3, W_f16 + swz_f16_rx64(lm_r16, (kb * 2 + lm_c4_off) * 8));
        dplr_ldmatrix_x2_trans(sb0, sb1, S_f16 + swz_f16_rx64(kb * 16 + lm_r16, c4 * 8));
        dplr_mma_m16n8k16_f16(
            U_acc[0], U_acc[1], U_acc[2], U_acc[3],
            wa0, wa1, wa2, wa3, sb0, sb1);
      }
      half2* const U_h2 = reinterpret_cast<half2*>(U_f16);
      U_h2[swz_h2_rx32(g,     v2)] = __floats2half2_rn(U_acc[0], U_acc[1]);
      U_h2[swz_h2_rx32(g + 8, v2)] = __floats2half2_rn(U_acc[2], U_acc[3]);
      __syncwarp();
      dplr_ldmatrix_x2_trans(ub0, ub1, U_f16 + swz_f16_rx64(lm_r16, c4 * 8));
    }

    // Step B2: Y = R_tilde * S_in + Pb * U + Pk * V -> stage into dead W_f16,
    // then run fused GroupNorm + rkv*v + *g directly to y2_ptr (8 warps x 2 rows/warp).
    {
      float Y_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
      for (int kb = 0; kb < 4; ++kb) {
        uint32_t ra0, ra1, ra2, ra3, sb0, sb1;
        dplr_ldmatrix_x4(ra0, ra1, ra2, ra3, R_f16 + swz_f16_rx64(lm_r16, (kb * 2 + lm_c4_off) * 8));
        dplr_ldmatrix_x2_trans(sb0, sb1, S_f16 + swz_f16_rx64(kb * 16 + lm_r16, c4 * 8));
        dplr_mma_m16n8k16_f16(
            Y_acc[0], Y_acc[1], Y_acc[2], Y_acc[3],
            ra0, ra1, ra2, ra3, sb0, sb1);
      }
      uint32_t pba0, pba1, pba2, pba3, pka0, pka1, pka2, pka3;
      dplr_ldmatrix_x4(pba0, pba1, pba2, pba3, Pb_f16 + swz_f16_16x16(lm_r16, lm_c4_off * 8));
      dplr_ldmatrix_x4(pka0, pka1, pka2, pka3, Pk_f16 + swz_f16_16x16(lm_r16, lm_c4_off * 8));
      dplr_mma_m16n8k16_f16(
          Y_acc[0], Y_acc[1], Y_acc[2], Y_acc[3],
          pba0, pba1, pba2, pba3, ub0, ub1);
      dplr_mma_m16n8k16_f16(
          Y_acc[0], Y_acc[1], Y_acc[2], Y_acc[3],
          pka0, pka1, pka2, pka3, vb0, vb1);

      // Ensure all warps have finished reading W_f16 in Step B1 before reusing it for Y_f16.
      __syncthreads();
      half2* const Y_h2 = reinterpret_cast<half2*>(W_f16);
      Y_h2[swz_h2_rx32(g,     v2)] = __floats2half2_rn(Y_acc[0], Y_acc[1]);
      Y_h2[swz_h2_rx32(g + 8, v2)] = __floats2half2_rn(Y_acc[2], Y_acc[3]);
      __syncthreads();

      const half2* const V_h2_r = reinterpret_cast<const half2*>(V_f16);
#pragma unroll
      for (int dt = 0; dt < 2; ++dt) {
        const int t = warp_id * 2 + dt;
        const int tt = c_start + t;
        if (tt < T) {
          const int h2_idx = swz_h2_rx32(t, lane);
          const float2 yv = __half22float2(Y_h2[h2_idx]);
          const float mean = __shfl_sync(0xffffffffu, wkv_warp_sum(yv.x + yv.y), 0) * (1.0f / 64.0f);
          const float d0 = yv.x - mean;
          const float d1 = yv.y - mean;
          const float var = __shfl_sync(0xffffffffu, wkv_warp_sum(d0 * d0 + d1 * d1), 0) * (1.0f / 64.0f);
          const float rstd = rsqrtf(var + 64.0e-5f);
          const float2 vv = __half22float2(V_h2_r[h2_idx]);
          const int64_t out_off = base_bh + static_cast<int64_t>(tt) * C + lane * 2;
          const float2 gv = __half22float2(__ldg(reinterpret_cast<const half2*>(g_ptr + out_off)));
          const float rkv = rkv_loc[dt];
          *reinterpret_cast<half2*>(y2_ptr + out_off) = __floats2half2_rn(
              (d0 * rstd * lnw_2.x + lnb_2.x + rkv * vv.x) * gv.x,
              (d1 * rstd * lnw_2.y + lnb_2.y + rkv * vv.y) * gv.y);
        }
      }
    }

    // Step B3: S_reg = diag(D_C) * S_reg + B_tilde^T * U + K_tilde^T * V.
#pragma unroll
    for (int kb = 0; kb < 4; ++kb) {
      const float d0 = D_C[kb * 16 + g];
      const float d1 = D_C[kb * 16 + g + 8];
      uint32_t ba0, ba1, ba2, ba3, ka0, ka1, ka2, ka3;
      const int c4_tr = kb * 2 + lm_tr_c4;
      dplr_ldmatrix_x4_trans(ba0, ba1, ba2, ba3, B_f16 + swz_f16_rx64(lm_tr_row, c4_tr * 8));
      dplr_ldmatrix_x4_trans(ka0, ka1, ka2, ka3, K_f16 + swz_f16_rx64(lm_tr_row, c4_tr * 8));
      S_reg[kb][0] *= d0;
      S_reg[kb][1] *= d0;
      S_reg[kb][2] *= d1;
      S_reg[kb][3] *= d1;
      dplr_mma_m16n8k16_f16(
          S_reg[kb][0], S_reg[kb][1], S_reg[kb][2], S_reg[kb][3],
          ba0, ba1, ba2, ba3, ub0, ub1);
      dplr_mma_m16n8k16_f16(
          S_reg[kb][0], S_reg[kb][1], S_reg[kb][2], S_reg[kb][3],
          ka0, ka1, ka2, ka3, vb0, vb1);
    }

    if (c + 1 < num_chunks) {
      __syncthreads();
    }
  }

  // Stage final [K=64, V=64] state into S_f16 and write back via coalesced 16B uint4 stores
  // (eliminating 100% of uncoalesced global state sectors).
  __syncthreads();
  {
    half2* const S_h2_out = reinterpret_cast<half2*>(S_f16);
    const int v2 = (v_base >> 1) + tl;
#pragma unroll
    for (int kb = 0; kb < 4; ++kb) {
      const int k0 = kb * 16 + g;
      const int k1 = k0 + 8;
      S_h2_out[swz_h2_rx32(k0, v2)] = __floats2half2_rn(S_reg[kb][0], S_reg[kb][1]);
      S_h2_out[swz_h2_rx32(k1, v2)] = __floats2half2_rn(S_reg[kb][2], S_reg[kb][3]);
    }
  }
  __syncthreads();
#pragma unroll
  for (int step = 0; step < 2; ++step) {
    const int idx = tid + step * 256;
    const int row = idx >> 3;
    const int c4 = idx & 7;
    *reinterpret_cast<uint4*>(state_base + row * N + c4 * 8) =
        *reinterpret_cast<const uint4*>(S_f16 + swz_f16_rx64(row, c4 * 8));
  }
#endif
}

// Single-kernel persistent-state Chunkwise DPLR Tensor Core WKV-7 kernel (v3):
// - Double-buffered 12 KiB cp.async input pipeline (45.0 KiB static SMEM, 2 CTAs/SM)
// - 128-thread parallel split-half Phase A1 (only 8+8 exp2f/thread, 0 idle warps)
// - 2-warp parallel 4-step doubling Inv via bar.sync 1, 64 + padded stride-20 mat_f32
// - FP16 ldmatrix.x4 / ldmatrix.x2.trans / ldmatrix.x4.trans for W, Q, U, Y, S (0 stack, ~0 BC)
__global__ __launch_bounds__(128, 2) void wkv_fp16_chunk_dplr_kernel(
    int T_in,
    int C,
    int H,
    half* __restrict__ state_ptr,
    const half* __restrict__ r_ptr,
    const half* __restrict__ w_ptr,
    const half* __restrict__ w0_ptr,
    const half* __restrict__ k_ptr,
    const half* __restrict__ v_ptr,
    const half* __restrict__ a_ptr,
    const half* __restrict__ b_ptr,
    half* __restrict__ y_ptr,
    const int32_t* __restrict__ cu_seqlens = nullptr,
    const int32_t* __restrict__ slot_indices = nullptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  constexpr int C_CHUNK = 16;
  constexpr int kMatElems = 16 * kMatStride;  // 320 floats = 1,280 B
  const int bh = blockIdx.x;
  const int b_id = bh / H;
  const int h = bh - b_id * H;
  const int start = cu_seqlens ? cu_seqlens[b_id] : (b_id * T_in);
  const int T = cu_seqlens ? (cu_seqlens[b_id + 1] - start) : T_in;
  const int slot = slot_indices ? slot_indices[b_id] : b_id;
  if (T <= 0 || slot < 0) return;
  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;   // 0..3
  const int lane = tid & 31;
  const int g = lane >> 2;        // 0..7
  const int tl = lane & 3;        // 0..3
  const int v_base = warp_id * 16;
  const int j_tid = tid & 63;

  RWKV_ASYNC_PIPE_INIT
  half* state_base = state_ptr + static_cast<int64_t>(slot) * C * N + h * N * N;
  const int64_t base_bh = static_cast<int64_t>(start) * C + h * N;

  __shared__ ChunkDplrSmem smem;

  // Cache optional per-channel w0 for j_tid = tid & 63 in 1 register.
  const float w0_reg = w0_ptr ? __half2float(__ldg(w0_ptr + h * N + j_tid)) : 0.0f;

  // Load initial [K=64, V=64] state into per-warp [K=64, V=16] FP32 MMA accumulators.
  float S_reg[4][2][4];
#pragma unroll
  for (int kb = 0; kb < 4; ++kb) {
    const int k0 = kb * 16 + g;
    const int k1 = k0 + 8;
#pragma unroll
    for (int nb = 0; nb < 2; ++nb) {
      const int v0 = v_base + nb * 8 + 2 * tl;
      const half2 h01 = *reinterpret_cast<const half2*>(state_base + k0 * N + v0);
      const half2 h23 = *reinterpret_cast<const half2*>(state_base + k1 * N + v0);
      S_reg[kb][nb][0] = __low2float(h01);
      S_reg[kb][nb][1] = __high2float(h01);
      S_reg[kb][nb][2] = __low2float(h23);
      S_reg[kb][nb][3] = __high2float(h23);
    }
  }

  // Persistent scratch pointers inside smem.buf[24576..46079]:
  float* const sc_buf   = reinterpret_cast<float*>(smem.buf + 24576);  // Phase A: [4][16][64] = 16,384 B
  // Phase A3/B (reuses sc_buf):
  half*  const S_f16    = reinterpret_cast<half*>(smem.buf + 24576);   // [64][64] = 8,192 B
  half*  const W_f16    = reinterpret_cast<half*>(smem.buf + 32768);   // [16][64] = 2,048 B
  half*  const U_f16    = reinterpret_cast<half*>(smem.buf + 34816);   // [16][64] = 2,048 B
  float* const inv_tmp  = reinterpret_cast<float*>(smem.buf + 36864);  // [3][16][20] = 3,840 B
  float* const D_C      = reinterpret_cast<float*>(smem.buf + 40704);  // [64] = 256 B
  // Top 5 KiB:
  float* const mat_f32  = reinterpret_cast<float*>(smem.buf + 40960);  // [4][16][20] = 5,120 B

  const int num_chunks = (T + C_CHUNK - 1) / C_CHUNK;
  prefetch_chunk16_swz(tid, base_bh, 0, T, C, reinterpret_cast<half*>(smem.buf + 0),
                       r_ptr, w_ptr, k_ptr, v_ptr, a_ptr, b_ptr RWKV_ASYNC_PIPE_TAIL_PASS);

  for (int c = 0; c < num_chunks; ++c) {
    const int cur = c & 1;
    const int c_start = c * C_CHUNK;

    cp_wait<0>(RWKV_ASYNC_PIPE_PASS);
    __syncthreads();

    // Immediately launch next chunk's 12 KiB DMA into idle buffer raw[cur ^ 1].
    if (c + 1 < num_chunks) {
      prefetch_chunk16_swz(
          tid, base_bh, c_start + C_CHUNK, T, C,
          reinterpret_cast<half*>(smem.buf + (cur ^ 1) * 12288),
          r_ptr, w_ptr, k_ptr, v_ptr, a_ptr, b_ptr RWKV_ASYNC_PIPE_TAIL_PASS);
    }

    half* const raw_cur = reinterpret_cast<half*>(smem.buf + cur * 12288);
    half* const V_f16   = raw_cur + 0 * 1024;
    half* const R_f16   = raw_cur + 1 * 1024;
    half* const K_f16   = raw_cur + 2 * 1024;
    half* const A_f16   = raw_cur + 3 * 1024;
    half* const B_f16   = raw_cur + 4 * 1024;
    half* const W_raw   = raw_cur + 5 * 1024;  // 2,048 B -> dead after 8-step ld loop!

    // Reuse W_raw [0..2047] after all 128 threads finish reading W_raw:
    half* const Inv_f16 = W_raw + 0 * 256;     // [16][16] = 512 B
    half* const Q_f16   = W_raw + 1 * 256;     // [16][16] = 512 B
    half* const Pb_f16  = W_raw + 2 * 256;     // [16][16] = 512 B
    half* const Pk_f16  = W_raw + 3 * 256;     // [16][16] = 512 B

    // =========================================================================
    // Phase A1 (128-thread parallel split-half prefix sum, 0 idle warps, 0 stack!):
    //   Half 0 (tid < 64):  t = 0..7, computes g_lo[0..7] -> gm = g_lo[7], e_gm = exp2f(gm)
    //   Half 1 (tid >= 64): t = 8..15, computes g_hi[0..7] = g[8+dt] - gm directly!
    // =========================================================================
    float d_c_reg = 0.0f;
    {
      const int half_id = tid >> 6;  // 0 or 1
      const int t_base = half_id * 8;
      float g_loc[8];
      float acc = 0.0f;
#pragma unroll
      for (int dt = 0; dt < 8; ++dt) {
        const int t = t_base + dt;
        const float w_val = __half2float(W_raw[swz_f16_rx64(t, j_tid)]) + w0_reg;
        const float ld = (c_start + t < T)
                             ? (NEXP_HALF_LOG2_E / (1.0f + exp2f(NLOG2_E * w_val)))
                             : 0.0f;
        acc += ld;
        g_loc[dt] = acc;
      }
      // Publish e_gm and e_end_m into dead mat_f32[0..127] (only 512 B) after W_raw reads complete.
      float* const e_gm_s    = mat_f32 + 0;
      float* const e_end_m_s = mat_f32 + 64;
      if (half_id == 0) {
        e_gm_s[j_tid] = exp2f(g_loc[7]);
      } else {
        e_end_m_s[j_tid] = exp2f(g_loc[7]);
      }
      __syncthreads();

      const float e_gm = e_gm_s[j_tid];
      const float e_end_m = e_end_m_s[j_tid];
      if (half_id == 0) {
        d_c_reg = e_gm * e_end_m;
      }

      float* const a_sc = sc_buf + 0 * 1024;
      float* const r_sc = sc_buf + 1 * 1024;
      float* const b_sc = sc_buf + 2 * 1024;
      float* const k_sc = sc_buf + 3 * 1024;

      const float gm_offset = (half_id == 0) ? g_loc[7] : 0.0f;
      // For half_id==0, t=0 has g_prev=0 -> exp2f(0 - gm) = 1/e_gm.
      // For half_id==1, t=8 has g_prev=gm -> exp2f(gm - gm) = 1.0f!
      float e_prev = (half_id == 0) ? __frcp_rn(e_gm) : 1.0f;
#pragma unroll
      for (int dt = 0; dt < 8; ++dt) {
        const int t = t_base + dt;
        const float e_cur = exp2f(g_loc[dt] - gm_offset);
        const float e_inv = __frcp_rn(e_cur);

        const int s_idx = swz_f16_rx64(t, j_tid);
        const float rv = __half2float(R_f16[s_idx]);
        const float kv = __half2float(K_f16[s_idx]);
        const float av = __half2float(A_f16[s_idx]);
        const float bv = __half2float(B_f16[s_idx]);

        const int sc_idx = swz_f32_16x64(t, j_tid);
        a_sc[sc_idx] = av * e_prev;
        r_sc[sc_idx] = rv * e_cur;
        b_sc[sc_idx] = bv * e_inv;
        k_sc[sc_idx] = kv * e_inv;

        // In-place overwrite at the exact same swizzled slot!
        A_f16[s_idx] = __float2half(av * (e_prev * e_gm));
        R_f16[s_idx] = __float2half(rv * (e_cur * e_gm));
        B_f16[s_idx] = __float2half(bv * (e_end_m * e_inv));
        K_f16[s_idx] = __float2half(kv * (e_end_m * e_inv));

        e_prev = e_cur;
      }
    }
    __syncthreads();

    // =========================================================================
    // Phase A2: 4 warps compute M, L (strict lower), Pb, Pk (inclusive lower)
    //           in parallel via TF32 mma.m16n8k8 -> stride-20 mat_f32.
    // =========================================================================
    {
      const float* const lhs = sc_buf + ((warp_id >> 1) * 1024);
      const float* const rhs = sc_buf + ((2 + (warp_id & 1)) * 1024);
      const bool inclusive = (warp_id >= 2);
      float* const out_m = mat_f32 + warp_id * kMatElems;

      float c_tile[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
#pragma unroll
      for (int kb = 0; kb < 8; ++kb) {
        const int k_off = kb * 8;
        const uint32_t a0 = dplr_f32_to_tf32(lhs[swz_f32_16x64(g,     k_off + tl)]);
        const uint32_t a1 = dplr_f32_to_tf32(lhs[swz_f32_16x64(g + 8, k_off + tl)]);
        const uint32_t a2 = dplr_f32_to_tf32(lhs[swz_f32_16x64(g,     k_off + tl + 4)]);
        const uint32_t a3 = dplr_f32_to_tf32(lhs[swz_f32_16x64(g + 8, k_off + tl + 4)]);
#pragma unroll
        for (int nb = 0; nb < 2; ++nb) {
          const int n_row = nb * 8 + g;
          const uint32_t b0 = dplr_f32_to_tf32(rhs[swz_f32_16x64(n_row, k_off + tl)]);
          const uint32_t b1 = dplr_f32_to_tf32(rhs[swz_f32_16x64(n_row, k_off + tl + 4)]);
          dplr_mma_m16n8k8_tf32(
              c_tile[nb][0], c_tile[nb][1], c_tile[nb][2], c_tile[nb][3],
              a0, a1, a2, a3, b0, b1);
        }
      }
#pragma unroll
      for (int nb = 0; nb < 2; ++nb) {
        const int r0 = g;
        const int r1 = g + 8;
        const int s0 = nb * 8 + 2 * tl;
        const int s1 = s0 + 1;
        out_m[r0 * kMatStride + s0] = (inclusive ? (r0 >= s0) : (r0 > s0)) ? c_tile[nb][0] : 0.0f;
        out_m[r0 * kMatStride + s1] = (inclusive ? (r0 >= s1) : (r0 > s1)) ? c_tile[nb][1] : 0.0f;
        out_m[r1 * kMatStride + s0] = (inclusive ? (r1 >= s0) : (r1 > s0)) ? c_tile[nb][2] : 0.0f;
        out_m[r1 * kMatStride + s1] = (inclusive ? (r1 >= s1) : (r1 > s1)) ? c_tile[nb][3] : 0.0f;
      }
    }
    __syncthreads();
    // sc_buf [24576..40959] is now 100% dead -> safe to write D_C at [40704..40959]!
    if (tid < 64) {
      D_C[tid] = d_c_reg;
    }

    // =========================================================================
    // Phase A3 (parallelized across warps):
    //   - All 4 warps stage FP32 S_reg -> 16B-swizzled S_f16[64][64] (STS.32, 0% BC!)
    //   - Warps 0 & 1 cooperate via bar.sync 1, 64 on 4-step critical-path Inv & Q:
    //       step 1: Warp 0 -> M2
    //       step 2: Warp 0 -> P1=(I+M)(I+M2)  ||  Warp 1 -> M4=M2*M2
    //       step 3: Warp 0 -> P2=P1*(I+M4)    ||  Warp 1 -> M8=M4*M4
    //       step 4: Warp 0 -> Inv=P2*(I+M8) -> Inv_f16;  then Warp 1 -> Q=Inv*L -> Q_f16
    //   - Warp 2: pack Pb_f16;  Warp 3: pack Pk_f16
    // =========================================================================
    {
      half2* const S_h2 = reinterpret_cast<half2*>(S_f16);
#pragma unroll
      for (int kb = 0; kb < 4; ++kb) {
        const int k0 = kb * 16 + g;
        const int k1 = k0 + 8;
#pragma unroll
        for (int nb = 0; nb < 2; ++nb) {
          const int v2 = (v_base >> 1) + nb * 4 + tl;
          S_h2[swz_h2_rx32(k0, v2)] = __floats2half2_rn(S_reg[kb][nb][0], S_reg[kb][nb][1]);
          S_h2[swz_h2_rx32(k1, v2)] = __floats2half2_rn(S_reg[kb][nb][2], S_reg[kb][nb][3]);
        }
      }
    }

    if (warp_id < 2) {
      float* const M_f32 = mat_f32 + 0 * kMatElems;
      float* const L_f32 = mat_f32 + 1 * kMatElems;
      float* const t0    = inv_tmp + 0 * kMatElems;
      float* const t1    = inv_tmp + 1 * kMatElems;
      float* const t2    = inv_tmp + 2 * kMatElems;

      // Step 1: t0 = M^2
      if (warp_id == 0) {
        dplr_tf32_mm16x16(M_f32, false, M_f32, false, t0, g, tl);
      }
      asm volatile("bar.sync 1, 64;" ::: "memory");

      // Step 2: Warp 0 -> t1 = (I+M)(I+M^2)  ||  Warp 1 -> t2 = M^4
      if (warp_id == 0) {
        dplr_tf32_mm16x16(M_f32, true, t0, true, t1, g, tl);
      } else {
        dplr_tf32_mm16x16(t0, false, t0, false, t2, g, tl);
      }
      asm volatile("bar.sync 1, 64;" ::: "memory");

      // Step 3: Warp 0 -> t0 = P1*(I+M^4)    ||  Warp 1 -> M_f32 = M^8 (M is dead!)
      if (warp_id == 0) {
        dplr_tf32_mm16x16(t1, false, t2, true, t0, g, tl);
      } else {
        dplr_tf32_mm16x16(t2, false, t2, false, M_f32, g, tl);
      }
      asm volatile("bar.sync 1, 64;" ::: "memory");

      // Step 4: Warp 0 -> t1 = Inv = P2*(I+M^8)
      if (warp_id == 0) {
        dplr_tf32_mm16x16(t0, false, M_f32, true, t1, g, tl);
      }
      asm volatile("bar.sync 1, 64;" ::: "memory");

      // Step 5: Warp 0 -> pack Inv_f16  ||  Warp 1 -> t2 = Inv * L -> pack Q_f16
      if (warp_id == 0) {
        half2* const Inv_h2 = reinterpret_cast<half2*>(Inv_f16);
#pragma unroll
        for (int nb = 0; nb < 2; ++nb) {
          const int s2 = nb * 4 + tl;
          const int s0 = s2 * 2;
          const float v00 = (g     >= s0)     ? t1[g * kMatStride + s0]           : 0.0f;
          const float v01 = (g     >= s0 + 1) ? t1[g * kMatStride + s0 + 1]       : 0.0f;
          const float v10 = (g + 8 >= s0)     ? t1[(g + 8) * kMatStride + s0]     : 0.0f;
          const float v11 = (g + 8 >= s0 + 1) ? t1[(g + 8) * kMatStride + s0 + 1] : 0.0f;
          Inv_h2[swz_h2_16x8(g,     s2)] = __floats2half2_rn(v00, v01);
          Inv_h2[swz_h2_16x8(g + 8, s2)] = __floats2half2_rn(v10, v11);
        }
      } else {
        dplr_tf32_mm16x16(t1, false, L_f32, false, t2, g, tl);
        __syncwarp();
        half2* const Q_h2 = reinterpret_cast<half2*>(Q_f16);
#pragma unroll
        for (int nb = 0; nb < 2; ++nb) {
          const int s2 = nb * 4 + tl;
          const int s0 = s2 * 2;
          const float q00 = (g     > s0)     ? t2[g * kMatStride + s0]           : 0.0f;
          const float q01 = (g     > s0 + 1) ? t2[g * kMatStride + s0 + 1]       : 0.0f;
          const float q10 = (g + 8 > s0)     ? t2[(g + 8) * kMatStride + s0]     : 0.0f;
          const float q11 = (g + 8 > s0 + 1) ? t2[(g + 8) * kMatStride + s0 + 1] : 0.0f;
          Q_h2[swz_h2_16x8(g,     s2)] = __floats2half2_rn(q00, q01);
          Q_h2[swz_h2_16x8(g + 8, s2)] = __floats2half2_rn(q10, q11);
        }
      }
    } else if (warp_id == 2) {
      const float* const Pb_f32 = mat_f32 + 2 * kMatElems;
      half2* const Pb_h2 = reinterpret_cast<half2*>(Pb_f16);
#pragma unroll
      for (int nb = 0; nb < 2; ++nb) {
        const int s2 = nb * 4 + tl;
        const int s0 = s2 * 2;
        Pb_h2[swz_h2_16x8(g,     s2)] = __floats2half2_rn(Pb_f32[g * kMatStride + s0],       Pb_f32[g * kMatStride + s0 + 1]);
        Pb_h2[swz_h2_16x8(g + 8, s2)] = __floats2half2_rn(Pb_f32[(g + 8) * kMatStride + s0], Pb_f32[(g + 8) * kMatStride + s0 + 1]);
      }
    } else {
      const float* const Pk_f32 = mat_f32 + 3 * kMatElems;
      half2* const Pk_h2 = reinterpret_cast<half2*>(Pk_f16);
#pragma unroll
      for (int nb = 0; nb < 2; ++nb) {
        const int s2 = nb * 4 + tl;
        const int s0 = s2 * 2;
        Pk_h2[swz_h2_16x8(g,     s2)] = __floats2half2_rn(Pk_f32[g * kMatStride + s0],       Pk_f32[g * kMatStride + s0 + 1]);
        Pk_h2[swz_h2_16x8(g + 8, s2)] = __floats2half2_rn(Pk_f32[(g + 8) * kMatStride + s0], Pk_f32[(g + 8) * kMatStride + s0 + 1]);
      }
    }
    __syncthreads();

    // =========================================================================
    // Phase A4: All 4 warps compute W_f16 = Inv_f16 * A_f16 ([16x16] x [16x64])
    //           via FP16 ldmatrix + ONLY 2 mma.m16n8k16/warp (0% BC, ~12 cycles!)
    // =========================================================================
    const int lm_r16 = lane & 15;
    const int lm_c4_off = lane >> 4;
    const int lm_tr_row = ((lane >> 4) * 8) + (lane & 7);
    const int lm_tr_c4  = (lane >> 3) & 1;

    {
      uint32_t ia0, ia1, ia2, ia3;
      dplr_ldmatrix_x4(ia0, ia1, ia2, ia3, Inv_f16 + swz_f16_16x16(lm_r16, lm_c4_off * 8));
      float w_tile[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
#pragma unroll
      for (int nb = 0; nb < 2; ++nb) {
        uint32_t ab0, ab1;
        const int c4 = warp_id * 2 + nb;
        dplr_ldmatrix_x2_trans(ab0, ab1, A_f16 + swz_f16_rx64(lm_r16, c4 * 8));
        dplr_mma_m16n8k16_f16(
            w_tile[nb][0], w_tile[nb][1], w_tile[nb][2], w_tile[nb][3],
            ia0, ia1, ia2, ia3, ab0, ab1);
      }
      half2* const W_h2 = reinterpret_cast<half2*>(W_f16);
#pragma unroll
      for (int nb = 0; nb < 2; ++nb) {
        const int c2 = (v_base >> 1) + nb * 4 + tl;
        W_h2[swz_h2_rx32(g,     c2)] = __floats2half2_rn(w_tile[nb][0], w_tile[nb][1]);
        W_h2[swz_h2_rx32(g + 8, c2)] = __floats2half2_rn(w_tile[nb][2], w_tile[nb][3]);
      }
    }
    __syncthreads();

    // =========================================================================
    // Phase B: 4-Warp Column-Partitioned Tensor Core MMAs via ldmatrix (0% BC, 0 cross-warp sync!)
    // =========================================================================
    uint32_t vb0[2], vb1[2];
#pragma unroll
    for (int nb = 0; nb < 2; ++nb) {
      const int c4 = warp_id * 2 + nb;
      dplr_ldmatrix_x2_trans(vb0[nb], vb1[nb], V_f16 + swz_f16_rx64(lm_r16, c4 * 8));
    }

    // Step B1: U^(w) = Q * V^(w) + W * S_in^(w)  (10 mma.m16n8k16)
    uint32_t ub0[2], ub1[2];
    {
      float U_acc[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
      uint32_t qa0, qa1, qa2, qa3;
      dplr_ldmatrix_x4(qa0, qa1, qa2, qa3, Q_f16 + swz_f16_16x16(lm_r16, lm_c4_off * 8));
#pragma unroll
      for (int nb = 0; nb < 2; ++nb) {
        dplr_mma_m16n8k16_f16(
            U_acc[nb][0], U_acc[nb][1], U_acc[nb][2], U_acc[nb][3],
            qa0, qa1, qa2, qa3, vb0[nb], vb1[nb]);
      }
#pragma unroll
      for (int kb = 0; kb < 4; ++kb) {
        uint32_t wa0, wa1, wa2, wa3;
        dplr_ldmatrix_x4(wa0, wa1, wa2, wa3, W_f16 + swz_f16_rx64(lm_r16, (kb * 2 + lm_c4_off) * 8));
#pragma unroll
        for (int nb = 0; nb < 2; ++nb) {
          uint32_t sb0, sb1;
          const int c4 = warp_id * 2 + nb;
          dplr_ldmatrix_x2_trans(sb0, sb1, S_f16 + swz_f16_rx64(kb * 16 + lm_r16, c4 * 8));
          dplr_mma_m16n8k16_f16(
              U_acc[nb][0], U_acc[nb][1], U_acc[nb][2], U_acc[nb][3],
              wa0, wa1, wa2, wa3, sb0, sb1);
        }
      }
      half2* const U_h2 = reinterpret_cast<half2*>(U_f16);
#pragma unroll
      for (int nb = 0; nb < 2; ++nb) {
        const int v2 = (v_base >> 1) + nb * 4 + tl;
        U_h2[swz_h2_rx32(g,     v2)] = __floats2half2_rn(U_acc[nb][0], U_acc[nb][1]);
        U_h2[swz_h2_rx32(g + 8, v2)] = __floats2half2_rn(U_acc[nb][2], U_acc[nb][3]);
      }
      __syncwarp();
#pragma unroll
      for (int nb = 0; nb < 2; ++nb) {
        const int c4 = warp_id * 2 + nb;
        dplr_ldmatrix_x2_trans(ub0[nb], ub1[nb], U_f16 + swz_f16_rx64(lm_r16, c4 * 8));
      }
    }

    // Step B2: Y^(w) = R_tilde * S_in^(w) + Pb * U^(w) + Pk * V^(w)  (12 mma.m16n8k16)
    {
      float Y_acc[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
#pragma unroll
      for (int kb = 0; kb < 4; ++kb) {
        uint32_t ra0, ra1, ra2, ra3;
        dplr_ldmatrix_x4(ra0, ra1, ra2, ra3, R_f16 + swz_f16_rx64(lm_r16, (kb * 2 + lm_c4_off) * 8));
#pragma unroll
        for (int nb = 0; nb < 2; ++nb) {
          uint32_t sb0, sb1;
          const int c4 = warp_id * 2 + nb;
          dplr_ldmatrix_x2_trans(sb0, sb1, S_f16 + swz_f16_rx64(kb * 16 + lm_r16, c4 * 8));
          dplr_mma_m16n8k16_f16(
              Y_acc[nb][0], Y_acc[nb][1], Y_acc[nb][2], Y_acc[nb][3],
              ra0, ra1, ra2, ra3, sb0, sb1);
        }
      }
      uint32_t pba0, pba1, pba2, pba3, pka0, pka1, pka2, pka3;
      dplr_ldmatrix_x4(pba0, pba1, pba2, pba3, Pb_f16 + swz_f16_16x16(lm_r16, lm_c4_off * 8));
      dplr_ldmatrix_x4(pka0, pka1, pka2, pka3, Pk_f16 + swz_f16_16x16(lm_r16, lm_c4_off * 8));
#pragma unroll
      for (int nb = 0; nb < 2; ++nb) {
        dplr_mma_m16n8k16_f16(
            Y_acc[nb][0], Y_acc[nb][1], Y_acc[nb][2], Y_acc[nb][3],
            pba0, pba1, pba2, pba3, ub0[nb], ub1[nb]);
        dplr_mma_m16n8k16_f16(
            Y_acc[nb][0], Y_acc[nb][1], Y_acc[nb][2], Y_acc[nb][3],
            pka0, pka1, pka2, pka3, vb0[nb], vb1[nb]);
      }

      const int tt0 = c_start + g;
      const int tt1 = c_start + g + 8;
#pragma unroll
      for (int nb = 0; nb < 2; ++nb) {
        const int col = v_base + nb * 8 + 2 * tl;
        if (tt0 < T) {
          *reinterpret_cast<half2*>(y_ptr + base_bh + static_cast<int64_t>(tt0) * C + col) =
              __floats2half2_rn(Y_acc[nb][0], Y_acc[nb][1]);
        }
        if (tt1 < T) {
          *reinterpret_cast<half2*>(y_ptr + base_bh + static_cast<int64_t>(tt1) * C + col) =
              __floats2half2_rn(Y_acc[nb][2], Y_acc[nb][3]);
        }
      }
    }

    // Step B3: S_reg = diag(D_C) * S_reg + B_tilde^T * U^(w) + K_tilde^T * V^(w)  (16 mma.m16n8k16)
#pragma unroll
    for (int kb = 0; kb < 4; ++kb) {
      const float d0 = D_C[kb * 16 + g];
      const float d1 = D_C[kb * 16 + g + 8];
      uint32_t ba0, ba1, ba2, ba3, ka0, ka1, ka2, ka3;
      const int c4_tr = kb * 2 + lm_tr_c4;
      dplr_ldmatrix_x4_trans(ba0, ba1, ba2, ba3, B_f16 + swz_f16_rx64(lm_tr_row, c4_tr * 8));
      dplr_ldmatrix_x4_trans(ka0, ka1, ka2, ka3, K_f16 + swz_f16_rx64(lm_tr_row, c4_tr * 8));
#pragma unroll
      for (int nb = 0; nb < 2; ++nb) {
        S_reg[kb][nb][0] *= d0;
        S_reg[kb][nb][1] *= d0;
        S_reg[kb][nb][2] *= d1;
        S_reg[kb][nb][3] *= d1;
        dplr_mma_m16n8k16_f16(
            S_reg[kb][nb][0], S_reg[kb][nb][1], S_reg[kb][nb][2], S_reg[kb][nb][3],
            ba0, ba1, ba2, ba3, ub0[nb], ub1[nb]);
        dplr_mma_m16n8k16_f16(
            S_reg[kb][nb][0], S_reg[kb][nb][1], S_reg[kb][nb][2], S_reg[kb][nb][3],
            ka0, ka1, ka2, ka3, vb0[nb], vb1[nb]);
      }
    }

    if (c + 1 < num_chunks) {
      __syncthreads();
    }
  }

  // Write final [K=64, V=64] state back via coalesced half2 stores.
#pragma unroll
  for (int kb = 0; kb < 4; ++kb) {
    const int k0 = kb * 16 + g;
    const int k1 = k0 + 8;
#pragma unroll
    for (int nb = 0; nb < 2; ++nb) {
      const int v0 = v_base + nb * 8 + 2 * tl;
      *reinterpret_cast<half2*>(state_base + k0 * N + v0) =
          __floats2half2_rn(S_reg[kb][nb][0], S_reg[kb][nb][1]);
      *reinterpret_cast<half2*>(state_base + k1 * N + v0) =
          __floats2half2_rn(S_reg[kb][nb][2], S_reg[kb][nb][3]);
    }
  }
#endif
}

struct ChunkDplrDevice {
  bool supported = false;
  int sm_count = 0;
};

const ChunkDplrDevice& get_chunk_dplr_device() {
  static const ChunkDplrDevice dev_info = []() {
    ChunkDplrDevice d;
    int dev = 0;
    int major = 0;
    if (cudaGetDevice(&dev) == cudaSuccess &&
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
        major >= 8) {
      d.supported = true;
      int sms = 0;
      if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess) {
        d.sm_count = sms;
      }
    }
    return d;
  }();
  return dev_info;
}

bool use_chunk_dplr(int B, int T, int H) {
  if (T < 16) return false;
  // Default to SM-normalized "auto" on SM80+ for T >= 32 (fused Tensor Core DPLR).
  // Override with RWKV_WKV_DPLR=0 (serial FP16 rotator1 recurrence) or RWKV_WKV_DPLR=1 (always).
  const char* env = std::getenv("RWKV_WKV_DPLR");
  if (env && std::strcmp(env, "0") == 0) return false;
  const auto& dev = get_chunk_dplr_device();
  if (!dev.supported) return false;
  if (env && std::strcmp(env, "1") == 0) return true;
  if (env && std::strcmp(env, "auto") != 0) return false;

  if (T < 32) return false;
  const int padded_T = ((T + 15) / 16) * 16;
  const int64_t blocks = static_cast<int64_t>(B) * H;
  const int64_t sm = (dev.sm_count > 0) ? dev.sm_count : 46;
  if (blocks <= sm) {
    return T * 100 >= padded_T * 85;
  }
  if (blocks <= sm * 6) {
    return T >= 48 && T * 100 >= padded_T * 89;
  }
  return T >= 64 && T * 100 >= padded_T * 94;
}

bool use_kv_vector_auto(int B, int T, int H) {
  return T == 1 && static_cast<int64_t>(B) * H >= 20000;
}

bool use_kv_warp_auto(int B, int T, int H) {
  if (T == 1) {
    return static_cast<int64_t>(B) * H >= 15000;
  }
  return static_cast<int64_t>(B) * H >= 1280;
}

void wkv_fp16_one_impl(
    cudaStream_t stream,
    int B,
    int C,
    int H,
    half* state,
    const int32_t* slot_indices,
    const half* r,
    const half* w,
    const half* w0,
    const half* k,
    const half* v,
    const half* a,
    const half* b,
    half* y,
    const int* elapsed_t) {
  if (B <= 0 || H <= 0 || C != static_cast<int64_t>(H) * N || static_cast<int64_t>(B) * H > 2147483647)
    throw std::invalid_argument(slot_indices ? "invalid indexed WKV dimensions or grid size"
                                             : "invalid WKV dimensions or grid size");
  if (use_kv_vector_auto(B, 1, H)) {
    wkv_fp16_kv_vector_kernel<true><<<dim3(B * H), dim3(N), 0, stream>>>(
        1, C, H, state, r, w, w0, k, v, a, b, y, elapsed_t, slot_indices);
  } else if (use_kv_warp_auto(B, 1, H) && B <= 65535 && H <= 65535) {
    wkv_fp16_kv_warp_pair_kernel<true><<<dim3(H, B), dim3(32), 0, stream>>>(
        1, C, H, state, r, w, w0, k, v, a, b, y, elapsed_t, slot_indices);
  } else if (B <= 2) {
    wkv_fp16_v1_clone_kernel<true><<<dim3(B * H), dim3(N), 0, stream>>>(
        B, 1, C, H, state, r, w, w0, k, v, a, b, y, elapsed_t, slot_indices);
  } else {
    wkv_fp16_one_cp_kernel<<<dim3(B * H), dim3(N), 0, stream>>>(
        C, H, state, r, w, w0, k, v, a, b, y, elapsed_t, slot_indices);
  }
}

void wkv_fp16_seq_impl(
    cudaStream_t stream,
    int B,
    int T,
    int C,
    int H,
    half* state,
    const half* r,
    const half* w,
    const half* w0,
    const half* k,
    const half* v,
    const half* a,
    const half* b,
    half* y,
    const int* elapsed_t) {
  if (B <= 0 || T <= 0 || H <= 0 || C != static_cast<int64_t>(H) * N || static_cast<int64_t>(B) * H > 2147483647)
    throw std::invalid_argument("invalid WKV dimensions or grid size");
  if (T == 1) {
    wkv_fp16_one_impl(stream, B, C, H, state, nullptr, r, w, w0, k, v, a, b, y, elapsed_t);
    return;
  }
  if (use_chunk_dplr(B, T, H)) {
    wkv_fp16_chunk_dplr_kernel<<<dim3(B * H), dim3(128), 0, stream>>>(
        T, C, H, state, r, w, w0, k, v, a, b, y);
  } else if (use_kv_warp_auto(B, T, H) && B <= 65535 && H <= 65535) {
    wkv_fp16_kv_warp_pair_kernel<false><<<dim3(H, B), dim3(32), 0, stream>>>(
        T, C, H, state, r, w, w0, k, v, a, b, y, elapsed_t);
  } else {
    wkv_fp16_seq_v2_kernel<<<dim3(B * H), dim3(N), 0, stream>>>(
        T, C, H, state, r, w, w0, k, v, a, b, y, elapsed_t);
  }
}

}  // namespace

bool rwkv7_wkv_fp16_uses_chunk_dplr(int B, int T, int H) {
  return use_chunk_dplr(B, T, H);
}

void rwkv7_wkv_fp16_seq_launch(
    cudaStream_t stream, int B, int T, int C, int H, half* state,
    const half* r, const half* w, const half* k, const half* v,
    const half* a, const half* b, half* y, const int* elapsed_t) {
  wkv_fp16_seq_impl(stream, B, T, C, H, state, r, w, nullptr, k, v, a, b, y, elapsed_t);
}

void rwkv7_wkv_fp16_seq_w0_launch(
    cudaStream_t stream, int B, int T, int C, int H, half* state,
    const half* r, const half* w, const half* w0, const half* k, const half* v,
    const half* a, const half* b, half* y, const int* elapsed_t) {
  wkv_fp16_seq_impl(stream, B, T, C, H, state, r, w, w0, k, v, a, b, y, elapsed_t);
}

void rwkv7_wkv_fp16_one_launch(
    cudaStream_t stream, int B, int C, int H, half* state,
    const half* r, const half* w, const half* k, const half* v,
    const half* a, const half* b, half* y, const int* elapsed_t) {
  wkv_fp16_one_impl(stream, B, C, H, state, nullptr, r, w, nullptr, k, v, a, b, y, elapsed_t);
}

void rwkv7_wkv_fp16_one_w0_launch(
    cudaStream_t stream, int B, int C, int H, half* state,
    const half* r, const half* w, const half* w0, const half* k, const half* v,
    const half* a, const half* b, half* y, const int* elapsed_t) {
  wkv_fp16_one_impl(stream, B, C, H, state, nullptr, r, w, w0, k, v, a, b, y, elapsed_t);
}

void rwkv7_wkv_fp16_one_w0_indexed_launch(
    cudaStream_t stream, int B, int C, int H, half* state, const int32_t* slot_indices,
    const half* r, const half* w, const half* w0, const half* k, const half* v,
    const half* a, const half* b, half* y, const int* elapsed_t) {
  wkv_fp16_one_impl(stream, B, C, H, state, slot_indices, r, w, w0, k, v, a, b, y, elapsed_t);
}

void rwkv7_wkv_fp16_varlen_w0_launch(
    cudaStream_t stream,
    int num_seqs,
    int num_decode_seqs,
    int max_prefill_len,
    int C,
    int H,
    half* state,
    const int32_t* cu_seqlens,
    const int32_t* slot_indices,
    const half* r,
    const half* w,
    const half* w0,
    const half* k,
    const half* v,
    const half* a,
    const half* b,
    half* y,
    const int* elapsed_t) {
  if (num_seqs <= 0 || H <= 0 || C != static_cast<int64_t>(H) * N ||
      num_decode_seqs < 0 || num_decode_seqs > num_seqs)
    throw std::invalid_argument("invalid varlen WKV dimensions");
  if (num_decode_seqs > 0) {
    rwkv7_wkv_fp16_one_w0_indexed_launch(
        stream, num_decode_seqs, C, H, state, slot_indices,
        r, w, w0, k, v, a, b, y, elapsed_t);
  }
  const int num_prefill = num_seqs - num_decode_seqs;
  if (num_prefill <= 0) return;
  const int32_t* prefill_cu = cu_seqlens + num_decode_seqs;
  const int32_t* prefill_slots = slot_indices + num_decode_seqs;
  if (max_prefill_len >= 32 && use_chunk_dplr(num_prefill, max_prefill_len, H)) {
    wkv_fp16_chunk_dplr_kernel<<<dim3(num_prefill * H), dim3(128), 0, stream>>>(
        max_prefill_len, C, H, state, r, w, w0, k, v, a, b, y, prefill_cu, prefill_slots);
  } else {
    wkv_fp16_seq_v2_kernel<<<dim3(num_prefill * H), dim3(N), 0, stream>>>(
        max_prefill_len, C, H, state, r, w, w0, k, v, a, b, y, elapsed_t, prefill_cu, prefill_slots);
  }
}

void rwkv7_wkv_fp16_one_fused_launch(
    cudaStream_t stream,
    int B,
    int C,
    int H,
    half* state,
    const half* r,
    const half* w12,
    const half* w0,
    const half* k,
    const half* k_k,
    const half* a0,
    const half* a12,
    const half* k_a,
    const half* v,
    const half* r_k,
    const half* ln_x_w,
    const half* ln_x_b,
    const half* g,
    half* y2,
    const int* elapsed_t,
    const int32_t* slot_indices) {
  if (B <= 0 || H <= 0 || C != static_cast<int64_t>(H) * N || static_cast<int64_t>(B) * H > 2147483647)
    throw std::invalid_argument("invalid WKV dimensions or grid size");
  // Query L2 cache size once per device; stream-store state when 4 layers of state
  // already exceed L2 capacity so large-batch state writes do not evict cached weights.
  static const int64_t l2_bytes = []() -> int64_t {
    int dev = 0;
    int l2 = 0;
    if (cudaGetDevice(&dev) == cudaSuccess &&
        cudaDeviceGetAttribute(&l2, cudaDevAttrL2CacheSize, dev) == cudaSuccess && l2 > 0) {
      return static_cast<int64_t>(l2);
    }
    return 32ll << 20;
  }();
  const int64_t layer_state_bytes = static_cast<int64_t>(B) * C * N * static_cast<int64_t>(sizeof(half));
  if (layer_state_bytes * 2 > l2_bytes) {
    wkv_fp16_one_fused_kernel<true><<<dim3(B * H), dim3(N * 2), 0, stream>>>(
        C, H, state, r, w12, w0, k, k_k, a0, a12, k_a, v, r_k, ln_x_w, ln_x_b, g, y2, elapsed_t, slot_indices);
  } else {
    wkv_fp16_one_fused_kernel<false><<<dim3(B * H), dim3(N * 2), 0, stream>>>(
        C, H, state, r, w12, w0, k, k_k, a0, a12, k_a, v, r_k, ln_x_w, ln_x_b, g, y2, elapsed_t, slot_indices);
  }
}

void rwkv7_wkv_fp16_seq_fused_launch(
    cudaStream_t stream,
    int B,
    int T,
    int C,
    int H,
    half* state,
    const half* r,
    const half* w12,
    const half* w0,
    const half* k,
    const half* k_k,
    const half* a0,
    const half* a12,
    const half* k_a,
    const half* v,
    const half* r_k,
    const half* ln_x_w,
    const half* ln_x_b,
    const half* g,
    half* y2,
    const int* elapsed_t, Rwkv7WkvDelta* deltas) {
  if (B <= 0 || T <= 0 || H <= 0 || C != static_cast<int64_t>(H) * N || static_cast<int64_t>(B) * H > 2147483647)
    throw std::invalid_argument("invalid WKV dimensions or grid size");
  if (T == 1) {
    rwkv7_wkv_fp16_one_fused_launch(
        stream, B, C, H, state, r, w12, w0, k, k_k, a0, a12, k_a, v, r_k, ln_x_w, ln_x_b, g, y2, elapsed_t);
    return;
  }
  if (deltas) {
    wkv_fp16_seq_v2_fused_kernel<true><<<dim3(B * H), dim3(N), 0, stream>>>(
        T, C, H, state, r, w12, w0, k, k_k, a0, a12, k_a, v, r_k, ln_x_w, ln_x_b, g, y2, elapsed_t, deltas);
    return;
  }
  if (use_chunk_dplr(B, T, H)) {
    wkv_fp16_chunk_dplr_fused_kernel<<<dim3(B * H), dim3(256), 0, stream>>>(
        T, C, H, state, r, w12, w0, k, k_k, a0, a12, k_a, v, r_k, ln_x_w, ln_x_b, g, y2);
    return;
  }
  wkv_fp16_seq_v2_fused_kernel<false><<<dim3(B * H), dim3(N), 0, stream>>>(
      T, C, H, state, r, w12, w0, k, k_k, a0, a12, k_a, v, r_k, ln_x_w, ln_x_b, g, y2, elapsed_t, nullptr);
}

void rwkv7_wkv_fp16_varlen_fused_launch(
    cudaStream_t stream,
    int num_seqs,
    int num_decode_seqs,
    int max_prefill_len,
    int C,
    int H,
    half* state,
    const int32_t* cu_seqlens,
    const int32_t* slot_indices,
    const half* r,
    const half* w12,
    const half* w0,
    const half* k,
    const half* k_k,
    const half* a0,
    const half* a12,
    const half* k_a,
    const half* v,
    const half* r_k,
    const half* ln_x_w,
    const half* ln_x_b,
    const half* g,
    half* y2,
    const int* elapsed_t) {
  if (num_seqs <= 0 || H <= 0 || C != static_cast<int64_t>(H) * N ||
      num_decode_seqs < 0 || num_decode_seqs > num_seqs)
    throw std::invalid_argument("invalid varlen fused WKV dimensions");
  if (num_decode_seqs > 0) {
    rwkv7_wkv_fp16_one_fused_launch(
        stream, num_decode_seqs, C, H, state,
        r, w12, w0, k, k_k, a0, a12, k_a, v, r_k, ln_x_w, ln_x_b, g, y2, elapsed_t, slot_indices);
  }
  const int num_prefill = num_seqs - num_decode_seqs;
  if (num_prefill <= 0) return;
  const int32_t* prefill_cu = cu_seqlens + num_decode_seqs;
  const int32_t* prefill_slots = slot_indices + num_decode_seqs;
  wkv_fp16_chunk_dplr_fused_kernel<<<dim3(num_prefill * H), dim3(256), 0, stream>>>(
      max_prefill_len, C, H, state,
      r, w12, w0, k, k_k, a0, a12, k_a, v, r_k, ln_x_w, ln_x_b, g, y2,
      prefill_cu, prefill_slots);
}

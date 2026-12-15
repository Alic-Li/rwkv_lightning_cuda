#include "mtp.hpp"
#include "rwkv/bf16_training/ops.hpp"
#include <algorithm>
#include <cmath>
#include <cub/block/block_reduce.cuh>
#include <cublas_v2.h>
#include <functional>
#include <math_constants.h>

namespace mtp_train {
using namespace rwkv_bf16_training;
namespace {
constexpr int T = 256;
int grid(int n) { return (n + T - 1) / T; }

void blas(cublasStatus_t status) {
  if (status != CUBLAS_STATUS_SUCCESS)
    throw std::runtime_error("MTP cuBLAS error " + std::to_string(int(status)));
}

template <int Threads, bool Maximum = false> __device__ float reduce(float x) {
  using R = cub::BlockReduce<float, Threads>;
  __shared__ typename R::TempStorage scratch;
  __shared__ float result;
  __syncthreads();
  if constexpr (Maximum)
    x = R(scratch).Reduce(x, [](float a, float b) { return fmaxf(a, b); });
  else
    x = R(scratch).Sum(x);
  if (!threadIdx.x)
    result = x;
  __syncthreads();
  float value = result;
  __syncthreads();
  return value;
}

__global__ void ln_backward(Tensor x, Tensor w, Tensor b, Tensor y) {
  int base = blockIdx.x * C;
  float mu = 0, var = 0, a = 0, dot = 0;
  for (int j = threadIdx.x; j < C; j += T)
    mu += to_float(x.x[base + j]);
  mu = reduce<T>(mu) / C;
  for (int j = threadIdx.x; j < C; j += T) {
    float z = to_float(x.x[base + j]) - mu;
    var += z * z;
  }
  float inv = rsqrtf(reduce<T>(var) / C + 1.e-5f);
  for (int j = threadIdx.x; j < C; j += T) {
    float z = (to_float(x.x[base + j]) - mu) * inv;
    float g = y.g[base + j];
    atomicAdd(w.g + j, g * z);
    atomicAdd(b.g + j, g);
    float h = g * to_float(w.x[j]);
    a += h;
    dot += h * z;
  }
  if (!x.g)
    return;
  a = reduce<T>(a) / C;
  dot = reduce<T>(dot) / C;
  for (int j = threadIdx.x; j < C; j += T) {
    float z = (to_float(x.x[base + j]) - mu) * inv;
    x.g[base + j] += inv * (to_float(w.x[j]) * y.g[base + j] - a - z * dot);
  }
}

// RMSNorm is per head. The first 32 channels rotate in pairs (j,j+16).
template <bool Backward>
__global__ void rms_rope(Tensor x, Tensor w, Tensor y, int heads,
                         int position) {
  int c = threadIdx.x, i = blockIdx.x * D + c;
  float v = to_float(x.x[i]);
  float inv = rsqrtf(reduce<D>(v * v) / D + 1e-6f);
  float scale = to_float(w.x[c]);
  float u = Backward ? y.g[i] : v * inv * scale;
  if (c < 32) {
    float angle =
        (position + int(blockIdx.x) / heads) * powf(1e6f, -float(c % 16) / 16);
    float s, co;
    sincosf(angle, &s, &co);
    float other = __shfl_xor_sync(0xffffffff, u, 16);
    u = u * co + other * s * ((c < 16) != Backward ? -1.f : 1.f);
  }
  if constexpr (Backward) {
    atomicAdd(w.g + c, u * v * inv);
    float g = u * scale;
    float dot = reduce<D>(g * v) / D;
    x.g[i] += inv * (g - v * inv * inv * dot);
  } else
    y.x[i] = to_bf16(u);
}

__global__ void add_grad(int n, float *dst, const float *src) {
  int i = blockDim.x * blockIdx.x + threadIdx.x;
  if (i < n)
    dst[i] += src[i];
}
__global__ void sum_bias(int n, const float *src, float *dst) {
  int i = blockDim.x * blockIdx.x + threadIdx.x;
  if (i < n)
    atomicAdd(dst + i % C, src[i]);
}
__global__ void relu_grad(int n, Tensor x, Tensor y) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n)
    x.g[i] += 2 * fmaxf(0.f, to_float(x.x[i])) * y.g[i];
}
template <bool Backward>
__global__ void mix(int n, Tensor x, Tensor prev, Tensor w, Tensor y) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n)
    return;
  // At depth 0, previous is the preceding committed row. Later
  // depths see the preceding draft at the same anchor.
  int j = prev.x ? i : i - C;
  Tensor p = prev.x ? prev : x;
  float a = to_float(x.x[i]), b = j < 0 ? 0 : to_float(p.x[j]),
        k = to_float(w.x[i % C]);
  if constexpr (Backward) {
    float g = y.g[i];
    atomicAdd(w.g + i % C, g * (b - a));
    atomicAdd(x.g + i, g * (1 - k));
    if (j >= 0)
      atomicAdd(p.g + j, g * k);
  } else
    y.x[i] = to_bf16(a + (b - a) * k);
}

// One block per target. Inputs are full-vocabulary logits at temperature 1.
// Reuse the draft buffer for d_logits after both softmax reductions.
__global__ void teacher_kl(const bf16 *teacher, bf16 *draft,
                           const float *weight, float scale, float *loss) {
  int base = blockIdx.x * V;
  float a = -CUDART_INF_F, b = -CUDART_INF_F;
  for (int j = threadIdx.x; j < V; j += T) {
    a = fmaxf(a, to_float(teacher[base + j]));
    b = fmaxf(b, to_float(draft[base + j]));
  }
  a = reduce<T, true>(a);
  b = reduce<T, true>(b);
  float pa = 0, pb = 0;
  for (int j = threadIdx.x; j < V; j += T) {
    pa += expf(to_float(teacher[base + j]) - a);
    pb += expf(to_float(draft[base + j]) - b);
  }
  float lpa = logf(reduce<T>(pa)), lpb = logf(reduce<T>(pb));
  float kl = 0, s = weight[blockIdx.x] * scale;
  for (int j = threadIdx.x; j < V; j += T) {
    int i = base + j;
    float p = to_float(teacher[i]) - a - lpa, q = to_float(draft[i]) - b - lpb;
    float prob = expf(p);
    kl += prob * (p - q);
    draft[i] = to_bf16((expf(q) - prob) * s);
  }
  kl = reduce<T>(kl);
  if (!threadIdx.x)
    atomicAdd(loss, s * kl);
}

// Reuse the high-water allocation for every tile. Device addresses must
// remain valid through the reverse sweep, even when the vector grows.
template <typename U> struct Pool {
  std::vector<DeviceBuffer<U>> slots;
  size_t cursor = 0;
  U *take(size_t n) {
    if (cursor == slots.size())
      slots.emplace_back();
    auto &buf = slots[cursor++];
    if (buf.n < n)
      buf.resize(n, "MTP tape");
    return buf.p;
  }
};
} // namespace

struct Drafter::Impl {
  Weights &params;
  const bf16 *head;
  cublasHandle_t handle;
  Pool<bf16> act;
  Pool<float> adj;
  DeviceBuffer<bf16> teacher, draft, dy;
  DeviceBuffer<float> loss;
  std::vector<std::function<void()>> tape;
  static constexpr int tile = 128;
  int rows = 0;

  Impl(Weights &w, const bf16 *head) : params(w), head(head) {
    teacher.resize(tile * V, "teacher logits");
    draft.resize(tile * V, "drafter logits");
    loss.resize(K, "MTP losses");
    blas(cublasCreate(&handle));
  }
  ~Impl() { cublasDestroy(handle); }
  Tensor tensor(int width) {
    int n = rows * width;
    Tensor a{act.take(n), adj.take(n)};
    gpu_check(cudaMemsetAsync(a.g, 0, n * sizeof(float)), "clear MTP adjoint");
    return a;
  }

  Tensor linear(Tensor x, const std::string &name) {
    const auto &shape = params.entries.at(name + ".weight").shape;
    auto w = params[name + ".weight"];
    int m = rows, in = shape[1], out = shape[0];
    auto y = tensor(out);
    rwkv7_v3a_linear_bf16_orig_launch(nullptr, m, in, out, x.x, w.x, y.x);
    tape.emplace_back([=] {
      if (dy.n < size_t(m) * out)
        dy.resize(size_t(m) * out, "MTP GEMM gradient");
      cast_f32_to_bf16(nullptr, y.g, dy.p, m * out);
      // Column-major views: dW^T = X^T dY and dX^T = W^T dY^T.
      const float one = 1.f;
      blas(cublasGemmEx(handle, CUBLAS_OP_N, CUBLAS_OP_T, in, out, m, &one, x.x,
                        CUDA_R_16BF, in, dy.p, CUDA_R_16BF, out, &one, w.g,
                        CUDA_R_32F, in, CUBLAS_COMPUTE_32F,
                        CUBLAS_GEMM_DEFAULT));
      blas(cublasGemmEx(handle, CUBLAS_OP_N, CUBLAS_OP_N, in, m, out, &one, w.x,
                        CUDA_R_16BF, in, dy.p, CUDA_R_16BF, out, &one, x.g,
                        CUDA_R_32F, in, CUBLAS_COMPUTE_32F,
                        CUBLAS_GEMM_DEFAULT));
    });
    return y;
  }

  Tensor norm(Tensor x, const std::string &name) {
    int m = rows;
    auto w = params[name + ".weight"], b = params[name + ".bias"],
         y = tensor(C);
    rwkv7_v3a_layer_norm_bf16_launch(nullptr, m, C, x.x, w.x, b.x, y.x, 1.e-5f);
    tape.emplace_back([=] { ln_backward<<<m, T>>>(x, w, b, y); });
    return y;
  }
  Tensor rope(Tensor x, const std::string &name, int heads, int pos) {
    int m = rows * heads;
    auto y = tensor(heads * D), w = params[name + ".weight"];
    rms_rope<false><<<m, D>>>(x, w, y, heads, pos);
    tape.emplace_back([=] { rms_rope<true><<<m, D>>>(x, w, y, heads, pos); });
    return y;
  }
  Tensor concat(std::initializer_list<Tensor> inputs) {
    int width = int(inputs.size()) * C, m = rows;
    auto y = tensor(width);
    int col = 0;
    for (auto x : inputs) {
      gpu_check(cudaMemcpy2DAsync(y.x + col, width * 2, x.x, C * 2, C * 2, m,
                                  cudaMemcpyDeviceToDevice),
                "concat");
      // Each concat input has exactly one consumer in this block.
      tape.emplace_back([=] {
        gpu_check(cudaMemcpy2DAsync(x.g, C * 4, y.g + col, width * 4, C * 4, m,
                                    cudaMemcpyDeviceToDevice),
                  "split");
      });
      col += C;
    }
    return y;
  }
  Tensor residual(Tensor a, Tensor b) {
    int n = rows * C;
    auto y = tensor(C);
    rwkv7_v3a_add_bf16_launch(nullptr, a.x, b.x, y.x, n);
    tape.emplace_back([=] {
      add_grad<<<grid(n), T>>>(n, a.g, y.g);
      add_grad<<<grid(n), T>>>(n, b.g, y.g);
    });
    return y;
  }
  Tensor block(Tensor u, Tensor emb, int d, int position, Branch &branch,
               Tensor &prev) {
    int m = rows, n = m * C;
    auto proj = linear(concat({u, norm(emb, "le")}), "proj");
    auto bias = params["dep"];
    rwkv7_add_vec_launch(nullptr, C, proj.x, bias.x + d * C, proj.x, n);
    tape.emplace_back(
        [=] { sum_bias<<<grid(n), T>>>(n, proj.g, bias.g + d * C); });
    auto x = norm(proj, "blk.ln0"), z = norm(x, "blk.ln1");
    auto q = rope(linear(z, "attn.q"), "attn.q_norm", H, position);
    branch.key[d] = rope(linear(z, "attn.k"), "attn.k_norm", KV, position);
    branch.value[d] = linear(z, "attn.v");
    auto g = linear(z, "attn.g"), y = tensor(H * D);
    float *probs = adj.take(m * H * Window);
    attend(false, m, d, branch, q, g, y, probs);
    tape.emplace_back([=] { attend(true, m, d, branch, q, g, y, probs); });
    auto r = residual(x, linear(y, "attn.o"));
    auto b = norm(r, "blk.ln2"), w = params["blk.ffn.x_k"], mixed = tensor(C);
    mix<false><<<grid(n), T>>>(n, b, prev, w, mixed);
    tape.emplace_back([=] { mix<true><<<grid(n), T>>>(n, b, prev, w, mixed); });
    prev = b;
    auto key = linear(mixed, "blk.ffn.key"), ff = tensor(4 * C);
    rwkv7_relu_square_launch(nullptr, key.x, ff.x, 4 * n);
    tape.emplace_back([=] { relu_grad<<<grid(4 * n), T>>>(4 * n, key, ff); });
    return norm(residual(r, linear(ff, "blk.ffn.value")), "lo");
  }

  void kl(Tensor o, const bf16 *h, int skip, int d, const float *weights,
          size_t count) {
    for (int t = skip; t < rows; t += tile) {
      int n = std::min(tile, rows - t);
      rwkv7_v3a_linear_bf16_orig_launch(nullptr, n, C, V, h + t * C, head,
                                        teacher.p);
      rwkv7_v3a_linear_bf16_orig_launch(nullptr, n, C, V, o.x + t * C, head,
                                        draft.p);
      teacher_kl<<<n, T>>>(teacher.p, draft.p, weights + t, 1.f / (K * count),
                           loss.p + d);
      linear_orig_backward_input_bf16(nullptr, n, C, V, draft.p, head,
                                      teacher.p);
      cast_bf16_to_f32(nullptr, teacher.p, o.g + t * C, n * C);
    }
  }
};

Drafter::Drafter(Weights &w, const bf16 *head)
    : impl(std::make_unique<Impl>(w, head)) {}
Drafter::~Drafter() = default;
void Drafter::reset() { impl->loss.zero("reset MTP losses"); }
std::array<float, K> Drafter::losses() {
  std::array<float, K> out;
  gpu_check(cudaMemcpy(out.data(), impl->loss.p, K * 4, cudaMemcpyDeviceToHost),
            "download KL");
  for (auto &x : out)
    x *= K;
  return out;
}

void Drafter::train(ForwardFeatures f, int rows, int skip, int available,
                    const float *weights, Counts counts, int position) {
  if (skip < 0 || rows <= skip || rows > Window * 2 || available < rows + 2 ||
      position < 0 || !weights)
    throw std::invalid_argument("invalid MTP tile");
  auto &g = *impl;
  g.act.cursor = g.adj.cursor = 0;
  g.tape.clear();
  g.rows = rows;
  auto u = g.linear(g.concat({g.norm({f.normalized, nullptr}, "lh"),
                              g.norm({f.first, nullptr}, "lf.0"),
                              g.norm({f.second, nullptr}, "lf.1")}),
                    "fproj");
  Branch branch{};
  Tensor prev{}, o{};
  for (int d = 0; d < K; ++d) {
    g.rows = std::min(rows, available - 2 - d);
    if (g.rows <= skip)
      break;
    if (!counts[d])
      throw std::invalid_argument("missing MTP normalizer");
    if (d)
      u = g.norm(o, "lhd");
    o = g.block(u, {f.embedding + (d + 1) * C, nullptr}, d, position + d,
                branch, prev);
    g.kl(o, f.normalized + (d + 1) * C, skip, d, weights + d + 2, counts[d]);
  }
  for (auto it = g.tape.rbegin(); it != g.tape.rend(); ++it)
    (*it)();
  gpu_check(cudaGetLastError(), "MTP backward");
}
} // namespace mtp_train

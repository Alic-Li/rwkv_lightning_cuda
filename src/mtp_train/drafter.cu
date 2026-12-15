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
                         int position, const PackedRow *layout) {
  int c = threadIdx.x, i = blockIdx.x * D + c;
  float v = to_float(x.x[i]);
  float inv = rsqrtf(reduce<D>(v * v) / D + 1e-6f);
  float scale = to_float(w.x[c]);
  float u = Backward ? y.g[i] : v * inv * scale;
  if (c < 32) {
    const int row = int(blockIdx.x) / heads;
    const int pos = layout ? layout[row].position : row;
    float angle = (position + pos) * powf(1e6f, -float(c % 16) / 16);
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
__global__ void mix(int n, Tensor x, Tensor prev, Tensor w, Tensor y,
                    const PackedRow *layout) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n)
    return;
  // At depth 0, previous is the preceding committed row. Later
  // depths see the preceding draft at the same anchor.
  const bool first = layout && layout[i / C].begin == i / C;
  int j = prev.x ? i : (first ? -1 : i - C);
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
  Pool<bf16> act, inputs;
  Pool<float> adj;
  DeviceBuffer<bf16> teacher, draft, dy;
  DeviceBuffer<float> loss;
  DeviceBuffer<PackedRow> packed_rows;
  const PackedRow *layout = nullptr;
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
      if (consistent_forward_enabled())
        linear_backward_input_accumulate_pinned(nullptr, m, in, out, dy.p, w.x,
                                                x.g);
      else
        blas(cublasGemmEx(handle, CUBLAS_OP_N, CUBLAS_OP_N, in, m, out, &one,
                          w.x, CUDA_R_16BF, in, dy.p, CUDA_R_16BF, out, &one,
                          x.g, CUDA_R_32F, in, CUBLAS_COMPUTE_32F,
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
    rms_rope<false><<<m, D>>>(x, w, y, heads, pos, layout);
    tape.emplace_back(
        [=] { rms_rope<true><<<m, D>>>(x, w, y, heads, pos, layout); });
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
    attend(false, m, d, branch, q, g, y, probs, layout);
    tape.emplace_back(
        [=] { attend(true, m, d, branch, q, g, y, probs, layout); });
    auto r = residual(x, linear(y, "attn.o"));
    auto b = norm(r, "blk.ln2"), w = params["blk.ffn.x_k"], mixed = tensor(C);
    mix<false><<<grid(n), T>>>(n, b, prev, w, mixed, layout);
    tape.emplace_back(
        [=] { mix<true><<<grid(n), T>>>(n, b, prev, w, mixed, layout); });
    prev = b;
    auto key = linear(mixed, "blk.ffn.key"), ff = tensor(4 * C);
    rwkv7_relu_square_launch(nullptr, key.x, ff.x, 4 * n);
    tape.emplace_back([=] { relu_grad<<<grid(4 * n), T>>>(4 * n, key, ff); });
    return norm(residual(r, linear(ff, "blk.ffn.value")), "lo");
  }

  // Keep the same anchor indices through all depths so temporary keys and
  // FFN predecessors stay aligned. A lane can lose up to two trailing targets.
  // Never read past the lane while gathering its shifted embeddings.
  Tensor gather(const std::vector<DraftTile> &tiles,
                bf16 *ForwardFeatures::*field, int shift = 0) {
    if (tiles.size() == 1)
      return {tiles.front().features.*field + shift * C, nullptr};
    bf16 *out = inputs.take(size_t(rows) * C);
    int base = 0;
    for (const auto &t : tiles) {
      const int valid = shift ? t.valid_rows(shift - 1) : t.rows;
      if (valid)
        gpu_check(cudaMemcpyAsync(out + base * C, t.features.*field + shift * C,
                                  size_t(valid) * C * sizeof(bf16),
                                  cudaMemcpyDeviceToDevice),
                  "pack MTP inputs");
      if (valid < t.rows)
        gpu_check(cudaMemsetAsync(out + (base + valid) * C, 0,
                                  size_t(t.rows - valid) * C * sizeof(bf16)),
                  "clear unused MTP inputs");
      base += t.rows;
    }
    return {out, nullptr};
  }

  void kl(Tensor o, const bf16 *h, int skip, int end, int d,
          const float *weights, size_t count) {
    for (int t = skip; t < end; t += tile) {
      int n = std::min(tile, end - t);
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

void Drafter::train(const std::vector<DraftTile> &tiles, Counts counts) {
  if (tiles.empty())
    throw std::invalid_argument("empty MTP tile batch");
  // A replay window may be wider than a teacher chunk. Split oversized
  // groups at lane boundaries while retaining the optimizer normalizers.
  if (tiles.size() > 65535 / (2 * Window)) {
    const auto middle = tiles.begin() + tiles.size() / 2;
    train({tiles.begin(), middle}, counts);
    train({middle, tiles.end()}, counts);
    return;
  }
  auto &g = *impl;
  g.inputs.cursor = g.act.cursor = g.adj.cursor = 0;
  g.tape.clear();
  g.rows = 0;
  g.layout = nullptr;
  std::vector<PackedRow> layout;
  for (const auto &t : tiles) {
    if (t.skip < 0 || t.rows <= t.skip || t.rows > Window * 2 ||
        t.available < t.rows + 2 || t.position < 0 || !t.weights ||
        g.rows + t.rows > 65535)
      throw std::invalid_argument("invalid MTP tile batch");
    if (tiles.size() > 1)
      for (int i = 0; i < t.rows; ++i)
        layout.push_back({g.rows, t.position + i});
    g.rows += t.rows;
  }
  if (!layout.empty()) {
    if (g.packed_rows.n < layout.size())
      g.packed_rows.resize(layout.size(), "MTP row layout");
    gpu_check(cudaMemcpyAsync(g.packed_rows.p, layout.data(),
                              layout.size() * sizeof(PackedRow),
                              cudaMemcpyHostToDevice),
              "upload MTP row layout");
    g.layout = g.packed_rows.p;
  }
  auto u = g.linear(
      g.concat({g.norm(g.gather(tiles, &ForwardFeatures::normalized), "lh"),
                g.norm(g.gather(tiles, &ForwardFeatures::first), "lf.0"),
                g.norm(g.gather(tiles, &ForwardFeatures::second), "lf.1")}),
      "fproj");
  Branch branch{};
  Tensor prev{}, o{};
  for (int d = 0; d < K; ++d) {
    if (std::none_of(tiles.begin(), tiles.end(), [d](const DraftTile &t) {
          return t.valid_rows(d) > t.skip;
        }))
      break;
    if (!counts[d])
      throw std::invalid_argument("missing MTP normalizer");
    if (!g.layout)
      g.rows = tiles.front().valid_rows(d);
    if (d)
      u = g.norm(o, "lhd");
    const int position = g.layout ? d : tiles.front().position + d;
    o = g.block(u, g.gather(tiles, &ForwardFeatures::embedding, d + 1), d,
                position, branch, prev);
    int base = 0;
    for (const auto &t : tiles) {
      if (t.valid_rows(d) > t.skip)
        g.kl({o.x + base * C, o.g + base * C},
             t.features.normalized + (d + 1) * C, t.skip, t.valid_rows(d), d,
             t.weights + d + 2, counts[d]);
      base += t.rows;
    }
  }
  for (auto it = g.tape.rbegin(); it != g.tape.rend(); ++it)
    (*it)();
  gpu_check(cudaGetLastError(), "MTP backward");
}
} // namespace mtp_train

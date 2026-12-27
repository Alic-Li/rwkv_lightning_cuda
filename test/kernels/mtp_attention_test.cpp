#ifdef RWKV_USE_VULKAN
#include "mtp_attention.vk.hpp"
#elif defined(RWKV_USE_HIP)
#include "mtp_attention.hip.hpp"
#else
#include "mtp_attention.cuh"
#endif
#include <algorithm>
#include <cmath>
#include <iostream>
#include <random>
#include <vector>

using namespace rwkv7_fast_v4;
using namespace rwkv7_server::modeling::mtp;

namespace {
struct Matrix {
  std::vector<half> host;
  DeviceBuffer<half> device;
  explicit Matrix(int size) : host(size) { device.resize(size, "attention test"); }
  void fill(std::mt19937& rng) {
    std::uniform_real_distribution<float> dist(-1, 1);
    for (auto& h : host) h = __float2half(dist(rng));
    check_cuda(cudaMemcpy(device.p, host.data(), host.size() * sizeof(half), cudaMemcpyHostToDevice),
               "upload");
  }
};

void rotate(const half* x, const Matrix& w, int pos, float* out) {
  double sum = 0;
  for (int i = 0; i < D; ++i) sum += std::pow(__half2float(x[i]), 2);
  for (int i = 0; i < D; ++i)
    out[i] = __half2float(x[i]) * __half2float(w.host[i]) / std::sqrt(sum / D + 1e-6);
  for (int i = 0; i < 16; ++i) {
    double angle = pos * std::pow(1.e6, -i / 16.);
    double a = out[i], b = out[i + 16];
    out[i] = a * std::cos(angle) - b * std::sin(angle);
    out[i + 16] = a * std::sin(angle) + b * std::cos(angle);
  }
}
}  // namespace

int main() {
  int devices = 0;
  if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices) return 77;
  std::mt19937 rng(42);
  Matrix q(MaxVerifyRows * H * D), k(MaxVerifyRows * KV * D), v(MaxVerifyRows * KV * D),
      gate(MaxVerifyRows * H * D), qw(D), kw(D), y(MaxVerifyRows * H * D);
  Matrix keys(CacheSize), values(CacheSize);
  qw.fill(rng);
  kw.fill(rng);
  keys.fill(rng);
  values.fill(rng);  // Nonzero past and uncommitted slots.
  HalfArena scratch;
  scratch.allocate(MaxVerifyRows * ScratchPerRow);
  double worst = 0;
  // Include a short prefix, wraparound, and overwriting a rejected suffix.
  for (auto [pos, n] : std::vector<std::pair<int, int>>{
           {0, 4}, {2, 1}, {Ring - 2, 7}, {Ring - 1, MaxVerifyRows}, {32768, 1}}) {
    q.fill(rng);
    k.fill(rng);
    v.fill(rng);
    gate.fill(rng);
    scratch.off = 0;
    attention(nullptr, n, pos, q.device.p, k.device.p, v.device.p, qw.device.p, kw.device.p, gate.device.p,
              keys.device.p, values.device.p, y.device.p, scratch);
    check_cuda(cudaMemcpy(y.host.data(), y.device.p, n * H * D * sizeof(half), cudaMemcpyDeviceToHost),
               "download");
    for (int t = 0; t < n; ++t) {
      int p = pos + t;
      for (int h = 0; h < KV; ++h) {
        float key[D];
        int src = (t * KV + h) * D, dst = (h * Ring + p % Ring) * D;
        rotate(k.host.data() + src, kw, p, key);
        for (int i = 0; i < D; ++i) {
          keys.host[dst + i] = __float2half(key[i]);
          values.host[dst + i] = v.host[src + i];
        }
      }
      for (int h = 0; h < H; ++h) {
        int base = (t * H + h) * D;
        float query[D];
        rotate(q.host.data() + base, qw, p, query);
        double total = 0, sum[D] = {};
        for (int j = std::max(0, p - Window + 1); j <= p; ++j) {
          int idx = (h / Group * Ring + j % Ring) * D;
          double dot = 0;
          for (int i = 0; i < D; ++i) dot += query[i] * __half2float(keys.host[idx + i]);
          double a = std::exp(dot / std::sqrt(D));
          total += a;
          for (int i = 0; i < D; ++i) sum[i] += a * __half2float(values.host[idx + i]);
        }
        for (int i = 0; i < D; ++i) {
          double expected = sum[i] / total / (1 + std::exp(-__half2float(gate.host[base + i])));
          double err = std::abs(__half2float(y.host[base + i]) - expected);
          if (!(err < 0.002))
            throw std::runtime_error("MTP attention mismatch at position " + std::to_string(p));
          worst = std::max(worst, err);
        }
      }
    }
  }
  std::cout << "MTP attention max absolute error " << worst << "\n";
}

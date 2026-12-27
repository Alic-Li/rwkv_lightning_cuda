#pragma once

#include <stdexcept>
#include <vector>

#include "rwkv/vulkan/runtime_compat.hpp"

namespace {
void ok(cudaError_t e) {
  if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}
template <class T>
struct Buffer {
  T* p;
  std::vector<T> v;
  explicit Buffer(int n) : v(n) { ok(cudaMalloc(&p, n * sizeof(T))); }
  Buffer(const Buffer&) = delete;
  Buffer& operator=(const Buffer&) = delete;
  ~Buffer() { cudaFree(p); }
  void send() { ok(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice)); }
  void receive() { ok(cudaMemcpy(v.data(), p, v.size() * sizeof(T), cudaMemcpyDeviceToHost)); }
};
}  // namespace

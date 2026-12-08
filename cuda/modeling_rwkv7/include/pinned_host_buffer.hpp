#pragma once

#include "rwkv/runtime/rwkv7_fast_v4_common.hpp"

namespace rwkv7_server::modeling {

using rwkv7_fast_v4::check_cuda;

struct PinnedHostBuffer {
  std::uint8_t* p = nullptr;
  std::size_t n = 0;

  PinnedHostBuffer() = default;
  PinnedHostBuffer(const PinnedHostBuffer&) = delete;
  PinnedHostBuffer& operator=(const PinnedHostBuffer&) = delete;
  ~PinnedHostBuffer() {
    release();
  }

  void release() {
    if (p) cudaFreeHost(p);
    p = nullptr;
    n = 0;
  }

  void resize(std::size_t bytes) {
    if (bytes <= n) return;
    if (p) check_cuda(cudaFreeHost(p), "free chunk-load host buffer");
    check_cuda(cudaHostAlloc(reinterpret_cast<void**>(&p), bytes, cudaHostAllocPortable),
               "alloc chunk-load host buffer");
    n = bytes;
  }
};

}  // namespace rwkv7_server::modeling

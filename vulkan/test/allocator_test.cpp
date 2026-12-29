#include <iostream>
#include <stdexcept>

#include "rwkv/vulkan/vk_dispatch.hpp"

namespace {
void check(cudaError_t err) {
  if (err != cudaSuccess) throw std::runtime_error(cudaGetErrorString(err));
}
}  // namespace

int main() {
  try {
    using rwkv::vk::allocator_stats;
    const auto initial = allocator_stats();
    std::size_t slots = 0;
    for (int pass = 0; pass < 8; ++pass) {
      // Free both neighbors of a live suballocation, then the middle.
      // Keep a dedicated allocation live while reusing the first slab slot.
      void *left, *middle, *right, *large;
      check(cudaMalloc(&left, 1024));
      check(cudaMalloc(&middle, 1024));
      check(cudaMalloc(&right, 1024));
      const auto pooled = allocator_stats();
      check(cudaMalloc(&large, 33u << 20));
      const auto both = allocator_stats();
      if (pass == 0) slots = both.slab_slots;
      if (both.slab_slots != slots || pooled.backing_bytes <= initial.backing_bytes)
        throw std::runtime_error("unexpected slab table growth or missing pooled slab");
      check(cudaMemsetAsync(middle, 0x5a, 1024));
      check(cudaFree(left));
      check(cudaFree(right));
      std::uint32_t word = 0;
      check(cudaMemcpy(&word, middle, sizeof(word), cudaMemcpyDeviceToHost));
      if (word != 0x5a5a5a5a || allocator_stats().backing_bytes != both.backing_bytes)
        throw std::runtime_error("live slab released or corrupted");
      check(cudaFree(middle));
      if (allocator_stats().backing_bytes != both.backing_bytes - pooled.backing_bytes + initial.backing_bytes)
        throw std::runtime_error("empty slab retained");
      check(cudaMalloc(&left, 1024));
      check(cudaFree(large));
      check(cudaFree(left));
      const auto end = allocator_stats();
      if (end.allocated_bytes != initial.allocated_bytes || end.backing_bytes != initial.backing_bytes ||
          end.slab_slots != slots)
        throw std::runtime_error("allocator did not return to baseline");
    }
    std::cout << "Vulkan allocator test passed\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}

#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "rwkv/vulkan/memory_policy.hpp"

namespace {

constexpr VkDeviceSize mib(std::uint64_t n) { return n << 20; }
constexpr VkDeviceSize gib(std::uint64_t n) { return n << 30; }

void require(bool cond, const std::string& msg) {
  if (!cond) throw std::runtime_error("memory_policy_test failed: " + msg);
}

void test_env_resolution() {
  using rwkv::vk::resolve_allow_shared_mem;
  require(!resolve_allow_shared_mem(/*discrete=*/true, nullptr), "discrete default must be false");
  require(resolve_allow_shared_mem(/*discrete=*/false, nullptr), "integrated default must be true");
  require(!resolve_allow_shared_mem(/*discrete=*/true, ""), "discrete empty env must be false");
  require(resolve_allow_shared_mem(/*discrete=*/false, "auto"), "integrated auto must be true");
  require(resolve_allow_shared_mem(/*discrete=*/true, "1"), "discrete override=1");
  require(resolve_allow_shared_mem(/*discrete=*/true, " TRUE "), "discrete override=TRUE");
  require(resolve_allow_shared_mem(/*discrete=*/true, "on"), "discrete override=on");
  require(!resolve_allow_shared_mem(/*discrete=*/false, "0"), "integrated override=0");
  require(!resolve_allow_shared_mem(/*discrete=*/false, "false"), "integrated override=false");
  require(!resolve_allow_shared_mem(/*discrete=*/false, "OFF"), "integrated override=OFF");

  using rwkv::vk::resolve_pth_chunk_load;
  require(!resolve_pth_chunk_load(/*cli=*/false, /*discrete=*/true, nullptr), "discrete pth default false");
  require(resolve_pth_chunk_load(/*cli=*/false, /*discrete=*/false, nullptr), "integrated pth default true");
  require(resolve_pth_chunk_load(/*cli=*/false, /*discrete=*/true, "1"), "discrete pth env=1");
  require(!resolve_pth_chunk_load(/*cli=*/false, /*discrete=*/false, "0"), "integrated pth env=0");
  require(resolve_pth_chunk_load(/*cli=*/true, /*discrete=*/false, "0"), "cli --chunk-load wins over env=0");
}

// Simulates Windows 11 WDDM on AMD Radeon 780M (gfx1103, e.g. Ryzen 7 H 255 / Lecoo N155A):
// - Heap 0: 2 GiB (or 512 MiB) BIOS UMA carveout (DEVICE_LOCAL)
// - Heap 1: 16 GiB Windows Shared GPU Memory pool (no DEVICE_LOCAL flag)
// - Heap 2: 256 MiB secondary BAR aperture (DEVICE_LOCAL)
void test_windows_amd_igpu_spillover_and_budget() {
  VkPhysicalDeviceMemoryProperties mp{};
  mp.memoryHeapCount = 3;
  mp.memoryHeaps[0] = {gib(2), VK_MEMORY_HEAP_DEVICE_LOCAL_BIT};
  mp.memoryHeaps[1] = {gib(16), 0};
  mp.memoryHeaps[2] = {mib(256), VK_MEMORY_HEAP_DEVICE_LOCAL_BIT};

  mp.memoryTypeCount = 7;
  // Intentionally place the 256 MiB BAR type at index 0 to ensure heap-size ranking wins.
  mp.memoryTypes[0] = {VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT |
                           VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                           VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                       2};
  // Shared RAM cached (GART_CACHEABLE) listed before uncached USWC to verify USWC preference.
  mp.memoryTypes[1] = {VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                           VK_MEMORY_PROPERTY_HOST_COHERENT_BIT |
                           VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
                       1};
  // Primary 2 GiB UMA carveout.
  mp.memoryTypes[2] = {VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0};
  // Shared RAM uncached write-combined (GART_USWC).
  mp.memoryTypes[3] = {VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                           VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                       1};
  // Protected memory type on Heap 0 (must always be excluded).
  mp.memoryTypes[4] = {VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT |
                           VK_MEMORY_PROPERTY_PROTECTED_BIT,
                       0};
  // VK_AMD_device_coherent_memory uncached types exposed by Windows AMD WDDM drivers
  // (must be excluded so spillover never hits unenabled / GPU-L2-uncached memory).
  mp.memoryTypes[5] = {VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT |
                           VK_MEMORY_PROPERTY_DEVICE_COHERENT_BIT_AMD |
                           VK_MEMORY_PROPERTY_DEVICE_UNCACHED_BIT_AMD,
                       0};
  mp.memoryTypes[6] = {VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                           VK_MEMORY_PROPERTY_HOST_COHERENT_BIT |
                           VK_MEMORY_PROPERTY_DEVICE_COHERENT_BIT_AMD |
                           VK_MEMORY_PROPERTY_DEVICE_UNCACHED_BIT_AMD,
                       1};

  const std::uint32_t all_types = (1u << mp.memoryTypeCount) - 1u;
  const auto ranked = rwkv::vk::rank_memory_types(
      mp, all_types, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0, /*allow_shared_fallback=*/true);

  // Expected order:
  //   1. Type 2 (Heap 0, 2 GiB DEVICE_LOCAL)
  //   2. Type 0 (Heap 2, 256 MiB BAR DEVICE_LOCAL)
  //   3. Type 3 (Heap 1, 16 GiB shared USWC !HOST_CACHED)
  //   4. Type 1 (Heap 1, 16 GiB shared HOST_CACHED)
  // Type 4 (PROTECTED) must be excluded.
  const std::vector<std::uint32_t> expected = {2u, 0u, 3u, 1u};
  require(ranked == expected, "unexpected iGPU memory type ranking");

  // Staging buffer ranking must prioritize HOST_CACHED coherent RAM (Type 1) over
  // uncached USWC (Type 3) and tiny 256 MiB BAR (Type 0) for fast CPU D2H readbacks.
  const auto staging_ranked = rwkv::vk::rank_memory_types(
      mp, all_types,
      VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
      VK_MEMORY_PROPERTY_HOST_CACHED_BIT);
  const std::vector<std::uint32_t> expected_staging = {1u, 3u, 0u};
  require(staging_ranked == expected_staging, "staging must prefer HOST_CACHED coherent RAM");

  // With VK_EXT_memory_budget: combines primary DEVICE_LOCAL (Heap 0) + primary shared (Heap 1),
  // without double-counting the 256 MiB BAR (Heap 2).
  VkPhysicalDeviceMemoryBudgetPropertiesEXT budget{};
  budget.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT;
  budget.heapBudget[0] = gib(2);
  budget.heapUsage[0] = mib(512);   // 1.5 GiB free in UMA carveout
  budget.heapBudget[1] = gib(15);
  budget.heapUsage[1] = gib(3);     // 12 GiB free in shared GPU memory
  budget.heapBudget[2] = mib(256);
  budget.heapUsage[2] = 0;

  std::size_t free_b = 0, total_b = 0;
  rwkv::vk::compute_device_memory_info(mp, &budget, nullptr, /*allow_shared_mem=*/true,
                                       &free_b, &total_b);
  require(total_b == gib(18), "expected 2 GiB + 16 GiB = 18 GiB total on AMD iGPU");
  require(free_b == mib(1536) + gib(12), "expected 13.5 GiB combined free budget on AMD iGPU");

  // Without VK_EXT_memory_budget: tracks per-heap slab bytes across Heap 0 and Heap 1.
  std::uint64_t slabs[VK_MAX_MEMORY_HEAPS]{};
  slabs[0] = gib(2);  // Heap 0 completely filled by first 2 GiB of model weights
  slabs[1] = gib(5);  // Next 5 GiB spilled into Heap 1 shared RAM
  rwkv::vk::compute_device_memory_info(mp, nullptr, slabs, /*allow_shared_mem=*/true,
                                       &free_b, &total_b);
  require(total_b == gib(18), "expected 18 GiB total without budget ext");
  require(free_b == gib(11), "expected 11 GiB free in Heap 1 after 2+5 GiB allocated");
}

// Simulates Intel Arc / Iris Xe or Apple Silicon unified single-heap DEVICE_LOCAL topology.
void test_single_unified_heap_no_double_count() {
  VkPhysicalDeviceMemoryProperties mp{};
  mp.memoryHeapCount = 1;
  mp.memoryHeaps[0] = {gib(16), VK_MEMORY_HEAP_DEVICE_LOCAL_BIT};
  mp.memoryTypeCount = 1;
  mp.memoryTypes[0] = {VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT |
                           VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                           VK_MEMORY_PROPERTY_HOST_COHERENT_BIT |
                           VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
                       0};

  const auto ranked = rwkv::vk::rank_memory_types(
      mp, 0x1u, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0, /*allow_shared_fallback=*/true);
  require(ranked == std::vector<std::uint32_t>{0u}, "single unified heap type expected");

  VkPhysicalDeviceMemoryBudgetPropertiesEXT budget{};
  budget.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT;
  budget.heapBudget[0] = gib(14);
  budget.heapUsage[0] = gib(2);

  std::size_t free_b = 0, total_b = 0;
  rwkv::vk::compute_device_memory_info(mp, &budget, nullptr, /*allow_shared_mem=*/true,
                                       &free_b, &total_b);
  require(total_b == gib(16), "single unified heap total must not double count");
  require(free_b == gib(12), "single unified heap free must match budget");
}

// Simulates discrete GPU with 256 MiB BAR + 24 GiB VRAM + 32 GiB PCIe host RAM.
void test_discrete_gpu_isolation_and_param_fallback() {
  VkPhysicalDeviceMemoryProperties mp{};
  mp.memoryHeapCount = 3;
  mp.memoryHeaps[0] = {mib(256), VK_MEMORY_HEAP_DEVICE_LOCAL_BIT};
  mp.memoryHeaps[1] = {gib(24), VK_MEMORY_HEAP_DEVICE_LOCAL_BIT};
  mp.memoryHeaps[2] = {gib(32), 0};

  mp.memoryTypeCount = 4;
  mp.memoryTypes[0] = {VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT |
                           VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                           VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                       0};
  mp.memoryTypes[1] = {VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 1};
  mp.memoryTypes[2] = {VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                           VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                       2};
  mp.memoryTypes[3] = {VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                           VK_MEMORY_PROPERTY_HOST_COHERENT_BIT |
                           VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
                       2};

  const std::uint32_t all_types = 0xFu;
  // Device slabs on discrete GPUs must pick 24 GiB VRAM ahead of 256 MiB BAR and
  // exclude non-DEVICE_LOCAL host RAM when allow_shared_fallback is false.
  const auto dev_ranked = rwkv::vk::rank_memory_types(
      mp, all_types, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0, /*allow_shared_fallback=*/false);
  const std::vector<std::uint32_t> expected_dev = {1u, 0u};
  require(dev_ranked == expected_dev, "discrete GPU must prioritize 24 GiB VRAM and exclude host RAM");

  // Param buffers (HOST_VISIBLE|HOST_COHERENT, preferring DEVICE_LOCAL) must try BAR first
  // and cleanly fall back to host RAM if BAR is exhausted.
  const auto param_ranked = rwkv::vk::rank_memory_types(
      mp, all_types,
      VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
      VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
      /*allow_shared_fallback=*/false);
  const std::vector<std::uint32_t> expected_param = {0u, 2u, 3u};
  require(param_ranked == expected_param, "param ring must prefer BAR then fall back to host RAM");

  // Staging buffer on discrete GPUs must prefer 32 GiB HOST_CACHED RAM (Type 3) ahead of
  // uncached host RAM (Type 2) and avoid consuming the 256 MiB BAR (Type 0).
  const auto staging_ranked = rwkv::vk::rank_memory_types(
      mp, all_types,
      VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
      VK_MEMORY_PROPERTY_HOST_CACHED_BIT);
  const std::vector<std::uint32_t> expected_staging = {3u, 2u, 0u};
  require(staging_ranked == expected_staging, "discrete staging must prefer HOST_CACHED host RAM");

  std::uint64_t slabs[VK_MAX_MEMORY_HEAPS]{};
  slabs[1] = gib(8);
  slabs[2] = gib(4);
  std::size_t free_b = 0, total_b = 0;
  rwkv::vk::compute_device_memory_info(mp, nullptr, slabs, /*allow_shared_mem=*/false,
                                       &free_b, &total_b);
  require(total_b == gib(24), "discrete GPU total must reflect 24 GiB VRAM only");
  require(free_b == gib(16), "discrete GPU free must reflect 24 - 8 = 16 GiB VRAM");
}

}  // namespace

int main() {
  try {
    test_env_resolution();
    test_windows_amd_igpu_spillover_and_budget();
    test_single_unified_heap_no_double_count();
    test_discrete_gpu_isolation_and_param_fallback();
    std::cout << "Vulkan memory policy test passed\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}

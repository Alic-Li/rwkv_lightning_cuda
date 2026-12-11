#pragma once
#include <mutex>

namespace rwkv7_server {
// Legacy-stream copies and allocations from other workers cannot overlap a
// HIP stream capture. Recursive locking permits zero() inside guarded paths.
class HipCaptureGuard {
#ifdef RWKV_USE_HIP
  static std::recursive_mutex& mutex() {
    // Immortal: static caches (e.g., AdapterCache) release GPU buffers during
    // teardown and lock this guard after other function-local statics run dtors.
    static auto& instance = *new std::recursive_mutex();
    return instance;
  }
  std::lock_guard<std::recursive_mutex> lock_{mutex()};
#endif
};
} // namespace rwkv7_server

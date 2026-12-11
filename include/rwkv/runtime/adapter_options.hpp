#pragma once

#include <cstdlib>
#include <cstring>

namespace rwkv_adapter {
// Per-feature overrides take precedence over the validated HIP decode profile.
inline bool enabled(const char *name) {
  const char *value = std::getenv(name);
  if (!value) value = std::getenv("RWKV_HIP_ADAPTER_OPT");
  return value && std::strcmp(value, "1") == 0;
}
}  // namespace rwkv_adapter

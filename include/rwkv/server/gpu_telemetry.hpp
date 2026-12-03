#pragma once

#include <cstdint>
#include <optional>
#include <string>

namespace rwkv7_server {

struct GpuTelemetrySnapshot {
  bool available = false;
  std::string pci_bus_id;
  std::string board_serial;
  std::uint64_t vram_used_bytes = 0;
  std::uint64_t vram_total_bytes = 0;
  std::optional<double> utilization_pct;
  std::optional<double> temp_c;
  std::optional<double> junction_temp_c;
  std::optional<double> mem_temp_c;
  std::optional<double> power_watts;
  std::optional<double> power_cap_watts;
  // "board" (MI250 primary GCD reporting whole-board power),
  // "shared" (MI250 secondary GCD sharing board_serial; power_watts is null),
  // or "device" (single-GPU / NVML per-device power).
  std::string power_scope;
};

// Returns cached physical GPU telemetry for the process's active GPU device.
// Refreshes at most once every 500ms; never forks subprocesses and fails gracefully.
GpuTelemetrySnapshot query_gpu_telemetry();

}  // namespace rwkv7_server

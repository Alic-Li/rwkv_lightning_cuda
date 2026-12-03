#include "rwkv/server/gpu_telemetry.hpp"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <string>

#include "rwkv/runtime/rwkv_gpu_runtime.hpp"

#if defined(__linux__) && !defined(RWKV_USE_HIP)
#include <dlfcn.h>
#endif

namespace rwkv7_server {
namespace {

std::string trim_copy(std::string s) {
  while (!s.empty() && std::isspace(static_cast<unsigned char>(s.back()))) {
    s.pop_back();
  }
  size_t start = 0;
  while (start < s.size() && std::isspace(static_cast<unsigned char>(s[start]))) {
    ++start;
  }
  return start == 0 ? s : s.substr(start);
}

std::string to_lower_copy(std::string s) {
  std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) {
    return static_cast<char>(std::tolower(c));
  });
  return s;
}

std::optional<std::string> read_text_file(const std::filesystem::path& path) {
  std::ifstream in(path);
  if (!in.is_open()) {
    return std::nullopt;
  }
  std::string line;
  if (!std::getline(in, line)) {
    return std::nullopt;
  }
  return trim_copy(std::move(line));
}

std::optional<std::int64_t> read_int64_file(const std::filesystem::path& path) {
  auto text = read_text_file(path);
  if (!text.has_value() || text->empty()) {
    return std::nullopt;
  }
  try {
    size_t idx = 0;
    const long long val = std::stoll(*text, &idx, 10);
    if (idx == 0) {
      return std::nullopt;
    }
    return static_cast<std::int64_t>(val);
  } catch (...) {
    return std::nullopt;
  }
}

std::optional<std::uint64_t> read_uint64_file(const std::filesystem::path& path) {
  auto text = read_text_file(path);
  if (!text.has_value() || text->empty()) {
    return std::nullopt;
  }
  try {
    size_t idx = 0;
    const unsigned long long val = std::stoull(*text, &idx, 10);
    if (idx == 0) {
      return std::nullopt;
    }
    return static_cast<std::uint64_t>(val);
  } catch (...) {
    return std::nullopt;
  }
}

std::string query_active_pci_bus_id() {
  int dev = 0;
  char buf[64] = {0};
#ifdef RWKV_USE_HIP
  if (hipGetDevice(&dev) != hipSuccess) {
    return {};
  }
  if (hipDeviceGetPCIBusId(buf, static_cast<int>(sizeof(buf)), dev) != hipSuccess) {
    return {};
  }
#else
  if (cudaGetDevice(&dev) != cudaSuccess) {
    return {};
  }
  if (cudaDeviceGetPCIBusId(buf, static_cast<int>(sizeof(buf)), dev) != cudaSuccess) {
    return {};
  }
#endif
  return to_lower_copy(trim_copy(std::string(buf)));
}

#if defined(__linux__) && defined(RWKV_USE_HIP)

struct SysfsDevicePaths {
  bool initialized = false;
  std::string pci_bus_id;
  std::string board_serial;
  std::filesystem::path dev_dir;
  std::filesystem::path hwmon_dir;
  bool has_power_avg = false;
};

SysfsDevicePaths resolve_rocm_sysfs_paths() {
  SysfsDevicePaths out;
  out.initialized = true;
  out.pci_bus_id = query_active_pci_bus_id();
  if (out.pci_bus_id.empty()) {
    return out;
  }
  out.dev_dir = std::filesystem::path("/sys/bus/pci/devices") / out.pci_bus_id;
  std::error_code ec;
  if (!std::filesystem::is_directory(out.dev_dir, ec)) {
    out.dev_dir.clear();
    return out;
  }
  if (auto serial = read_text_file(out.dev_dir / "serial_number"); serial.has_value()) {
    out.board_serial = *serial;
  }
  const auto hwmon_root = out.dev_dir / "hwmon";
  if (std::filesystem::is_directory(hwmon_root, ec)) {
    for (const auto& entry : std::filesystem::directory_iterator(hwmon_root, ec)) {
      if (entry.is_directory(ec)) {
        out.hwmon_dir = entry.path();
        break;
      }
    }
  }
  if (!out.hwmon_dir.empty()) {
    out.has_power_avg = std::filesystem::is_regular_file(out.hwmon_dir / "power1_average", ec);
  }
  return out;
}

GpuTelemetrySnapshot sample_rocm_sysfs(SysfsDevicePaths& paths) {
  if (!paths.initialized) {
    paths = resolve_rocm_sysfs_paths();
  }
  GpuTelemetrySnapshot snap;
  if (paths.dev_dir.empty()) {
    return snap;
  }
  snap.available = true;
  snap.pci_bus_id = paths.pci_bus_id;
  snap.board_serial = paths.board_serial;

  if (auto used = read_uint64_file(paths.dev_dir / "mem_info_vram_used"); used.has_value()) {
    snap.vram_used_bytes = *used;
  }
  if (auto total = read_uint64_file(paths.dev_dir / "mem_info_vram_total"); total.has_value()) {
    snap.vram_total_bytes = *total;
  }
  if (auto busy = read_int64_file(paths.dev_dir / "gpu_busy_percent"); busy.has_value()) {
    snap.utilization_pct = static_cast<double>(*busy);
  }

  if (!paths.hwmon_dir.empty()) {
    if (auto t1 = read_int64_file(paths.hwmon_dir / "temp1_input"); t1.has_value()) {
      snap.temp_c = static_cast<double>(*t1) / 1000.0;
    }
    if (auto t2 = read_int64_file(paths.hwmon_dir / "temp2_input"); t2.has_value()) {
      snap.junction_temp_c = static_cast<double>(*t2) / 1000.0;
    }
    if (auto t3 = read_int64_file(paths.hwmon_dir / "temp3_input"); t3.has_value()) {
      snap.mem_temp_c = static_cast<double>(*t3) / 1000.0;
    }
    if (paths.has_power_avg) {
      if (auto p_uw = read_int64_file(paths.hwmon_dir / "power1_average"); p_uw.has_value() && *p_uw >= 0) {
        snap.power_watts = static_cast<double>(*p_uw) / 1e6;
      }
      if (auto cap_uw = read_int64_file(paths.hwmon_dir / "power1_cap"); cap_uw.has_value() && *cap_uw > 0) {
        snap.power_cap_watts = static_cast<double>(*cap_uw) / 1e6;
      }
      snap.power_scope = "board";
    } else {
      // Secondary MI250 GCD: omit power_watts/power_cap_watts to prevent 2x double counting.
      snap.power_scope = "shared";
    }
  }
  return snap;
}

#elif defined(__linux__) && !defined(RWKV_USE_HIP)

struct NvmlApi {
  using NvmlDevice = void*;
  struct NvmlUtilization {
    unsigned int gpu;
    unsigned int memory;
  };
  struct NvmlMemory {
    unsigned long long total;
    unsigned long long free;
    unsigned long long used;
  };

  using InitFn = int (*)();
  using HandleByPciFn = int (*)(const char*, NvmlDevice*);
  using UtilFn = int (*)(NvmlDevice, NvmlUtilization*);
  using TempFn = int (*)(NvmlDevice, unsigned int, unsigned int*);
  using PowerFn = int (*)(NvmlDevice, unsigned int*);
  using PowerLimitFn = int (*)(NvmlDevice, unsigned int*);
  using MemFn = int (*)(NvmlDevice, NvmlMemory*);
  using SerialFn = int (*)(NvmlDevice, char*, unsigned int);

  bool initialized = false;
  bool ready = false;
  void* lib = nullptr;
  NvmlDevice device = nullptr;
  std::string pci_bus_id;
  std::string board_serial;
  UtilFn get_util = nullptr;
  TempFn get_temp = nullptr;
  PowerFn get_power = nullptr;
  PowerLimitFn get_power_limit = nullptr;
  MemFn get_mem = nullptr;

  void init_once() {
    if (initialized) {
      return;
    }
    initialized = true;
    pci_bus_id = query_active_pci_bus_id();
    if (pci_bus_id.empty()) {
      return;
    }
    lib = dlopen("libnvidia-ml.so.1", RTLD_LAZY | RTLD_LOCAL);
    if (!lib) {
      return;
    }
    auto init_fn = reinterpret_cast<InitFn>(dlsym(lib, "nvmlInit_v2"));
    if (!init_fn) {
      init_fn = reinterpret_cast<InitFn>(dlsym(lib, "nvmlInit"));
    }
    auto by_pci = reinterpret_cast<HandleByPciFn>(dlsym(lib, "nvmlDeviceGetHandleByPciBusId_v2"));
    if (!by_pci) {
      by_pci = reinterpret_cast<HandleByPciFn>(dlsym(lib, "nvmlDeviceGetHandleByPciBusId"));
    }
    if (!init_fn || !by_pci || init_fn() != 0) {
      return;
    }
    if (by_pci(pci_bus_id.c_str(), &device) != 0 || !device) {
      return;
    }
    get_util = reinterpret_cast<UtilFn>(dlsym(lib, "nvmlDeviceGetUtilizationRates"));
    get_temp = reinterpret_cast<TempFn>(dlsym(lib, "nvmlDeviceGetTemperature"));
    get_power = reinterpret_cast<PowerFn>(dlsym(lib, "nvmlDeviceGetPowerUsage"));
    get_power_limit = reinterpret_cast<PowerLimitFn>(dlsym(lib, "nvmlDeviceGetPowerManagementLimit"));
    get_mem = reinterpret_cast<MemFn>(dlsym(lib, "nvmlDeviceGetMemoryInfo"));
    auto get_serial = reinterpret_cast<SerialFn>(dlsym(lib, "nvmlDeviceGetSerial"));
    if (get_serial) {
      char sbuf[96] = {0};
      if (get_serial(device, sbuf, static_cast<unsigned int>(sizeof(sbuf))) == 0) {
        board_serial = trim_copy(std::string(sbuf));
      }
    }
    ready = true;
  }
};

GpuTelemetrySnapshot sample_nvml(NvmlApi& api) {
  api.init_once();
  GpuTelemetrySnapshot snap;
  if (!api.ready) {
    return snap;
  }
  snap.available = true;
  snap.pci_bus_id = api.pci_bus_id;
  snap.board_serial = api.board_serial;
  snap.power_scope = "device";

  if (api.get_mem) {
    NvmlApi::NvmlMemory mem{};
    if (api.get_mem(api.device, &mem) == 0) {
      snap.vram_used_bytes = static_cast<std::uint64_t>(mem.used);
      snap.vram_total_bytes = static_cast<std::uint64_t>(mem.total);
    }
  }
  if (api.get_util) {
    NvmlApi::NvmlUtilization util{};
    if (api.get_util(api.device, &util) == 0) {
      snap.utilization_pct = static_cast<double>(util.gpu);
    }
  }
  if (api.get_temp) {
    unsigned int temp = 0;
    // NVML_TEMPERATURE_GPU == 0
    if (api.get_temp(api.device, 0, &temp) == 0) {
      snap.temp_c = static_cast<double>(temp);
    }
  }
  if (api.get_power) {
    unsigned int mw = 0;
    if (api.get_power(api.device, &mw) == 0) {
      snap.power_watts = static_cast<double>(mw) / 1000.0;
    }
  }
  if (api.get_power_limit) {
    unsigned int cap_mw = 0;
    if (api.get_power_limit(api.device, &cap_mw) == 0 && cap_mw > 0) {
      snap.power_cap_watts = static_cast<double>(cap_mw) / 1000.0;
    }
  }
  return snap;
}

#endif

}  // namespace

GpuTelemetrySnapshot query_gpu_telemetry() {
  static std::mutex mu;
  static std::chrono::steady_clock::time_point last_sample{};
  static bool has_cached = false;
  static GpuTelemetrySnapshot cached;
#if defined(__linux__) && defined(RWKV_USE_HIP)
  static SysfsDevicePaths rocm_paths;
#elif defined(__linux__) && !defined(RWKV_USE_HIP)
  static NvmlApi nvml_api;
#endif

  std::lock_guard<std::mutex> lock(mu);
  const auto now = std::chrono::steady_clock::now();
  if (has_cached && (now - last_sample) < std::chrono::milliseconds(500)) {
    return cached;
  }

#if defined(__linux__) && defined(RWKV_USE_HIP)
  cached = sample_rocm_sysfs(rocm_paths);
#elif defined(__linux__) && !defined(RWKV_USE_HIP)
  cached = sample_nvml(nvml_api);
#else
  cached = GpuTelemetrySnapshot{};
#endif
  last_sample = now;
  has_cached = true;
  return cached;
}

}  // namespace rwkv7_server

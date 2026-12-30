#include "rwkv/vulkan/vk_api.h"

#include <mutex>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#endif

#if defined(__APPLE__)
#include <climits>
#include <cstdlib>
#include <mach-o/dyld.h>
#include <sys/stat.h>
#include <vector>
#endif

#define MI_VK_DEFINE(name) PFN_##name name = nullptr;
MI_VK_FUNCTIONS(MI_VK_DEFINE)
#undef MI_VK_DEFINE

namespace mi::vk {
namespace {

#if defined(__APPLE__)
std::string apple_executable_dir() {
  std::uint32_t size = 0;
  _NSGetExecutablePath(nullptr, &size);
  if (size == 0) return {};
  std::vector<char> buf(size);
  if (_NSGetExecutablePath(buf.data(), &size) != 0) return {};
  char resolved[PATH_MAX];
  const char* path = realpath(buf.data(), resolved) ? resolved : buf.data();
  std::string s(path);
  const auto slash = s.find_last_of('/');
  return slash == std::string::npos ? std::string() : s.substr(0, slash);
}

bool apple_file_exists(const std::string& p) {
  struct stat st{};
  return !p.empty() && stat(p.c_str(), &st) == 0;
}

void apple_configure_default_icd(const std::string& exe_dir) {
  const char* df = std::getenv("VK_DRIVER_FILES");
  const char* icd = std::getenv("VK_ICD_FILENAMES");
  if ((df && df[0]) || (icd && icd[0])) return;
  const std::string candidates[] = {
      exe_dir.empty() ? std::string() : exe_dir + "/share/vulkan/icd.d/libkosmickrisp_icd.json",
      "/usr/local/share/vulkan/icd.d/libkosmickrisp_icd.json",
      "/opt/homebrew/share/vulkan/icd.d/libkosmickrisp_icd.json",
  };
  for (const auto& c : candidates) {
    if (apple_file_exists(c)) {
      setenv("VK_DRIVER_FILES", c.c_str(), 0);
      return;
    }
  }
}
#endif

void* open_loader() {
#if defined(_WIN32)
  // From the system directory only, as the Vulkan loader's documentation asks.
  return reinterpret_cast<void*>(LoadLibraryExW(L"vulkan-1.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32));
#elif defined(__APPLE__)
  const std::string exe_dir = apple_executable_dir();
  apple_configure_default_icd(exe_dir);
  std::vector<std::string> candidates;
  if (!exe_dir.empty()) {
    candidates.push_back(exe_dir + "/lib/libvulkan.1.dylib");
    candidates.push_back(exe_dir + "/libvulkan.1.dylib");
  }
  candidates.push_back("libvulkan.1.dylib");
  candidates.push_back("/usr/local/lib/libvulkan.1.dylib");
  candidates.push_back("/opt/homebrew/lib/libvulkan.1.dylib");
  if (const char* sdk = std::getenv("VULKAN_SDK"); sdk && sdk[0]) {
    candidates.push_back(std::string(sdk) + "/lib/libvulkan.1.dylib");
  }
  for (const auto& path : candidates) {
    if (void* h = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL)) return h;
  }
  return nullptr;
#else
  void* h = dlopen("libvulkan.so.1", RTLD_NOW | RTLD_LOCAL);
  return h != nullptr ? h : dlopen("libvulkan.so", RTLD_NOW | RTLD_LOCAL);
#endif
}

void* symbol(void* library, const char* name) {
#if defined(_WIN32)
  return reinterpret_cast<void*>(GetProcAddress(static_cast<HMODULE>(library), name));
#else
  return dlsym(library, name);
#endif
}

}  // namespace

bool load_vulkan(std::string* error) {
  static std::once_flag once;
  static std::string failure;
  std::call_once(once, [] {
    void* library = open_loader();
    if (library == nullptr) {
#if defined(__APPLE__)
      failure = "no libvulkan.1.dylib found: install the Vulkan loader and KosmicKrisp";
#else
      failure = "no Vulkan loader found (libvulkan.so.1 / vulkan-1.dll): install the GPU's Vulkan driver";
#endif
      return;
    }
    std::string missing;
#define MI_VK_LOAD(name)                                                   \
  name = reinterpret_cast<PFN_##name>(symbol(library, #name));             \
  if (name == nullptr) missing += std::string(missing.empty() ? "" : ", ") + #name;
    MI_VK_FUNCTIONS(MI_VK_LOAD)
#undef MI_VK_LOAD
    if (!missing.empty()) failure = "the Vulkan loader lacks " + missing + " (it is older than Vulkan 1.2)";
  });
  if (!failure.empty() && error != nullptr) *error = failure;
  return failure.empty();
}

}  // namespace mi::vk

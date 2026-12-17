cmake_minimum_required(VERSION 3.24)

option(RWKV_PEFT_MERGE_ONLY "Build only the CPU MiSS/NoRA weight merger (no GPU SDK)" OFF)
option(RWKV_CPU_TOOLS_ONLY "Build only the CPU tools (rwkv_peft_weight_merge + rwkv_quantize, no GPU SDK)" OFF)
option(RWKV_BUILD_PEFT_MERGE "Build the CPU MiSS/NoRA weight merger in the full project" ON)
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/RwkvPeftMerge.cmake)
if(RWKV_PEFT_MERGE_ONLY)
  project(rwkv_peft_weight_merge LANGUAGES CXX)
  include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/RwkvVersion.cmake)
  rwkv_add_peft_merge()
  rwkv_add_weight_patch()
  return()
endif()
if(RWKV_CPU_TOOLS_ONLY)
  project(rwkv_cpu_tools LANGUAGES CXX)
  option(RWKV7_FAST_BUILD_TESTS "Build unit tests" ON)
  include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/RwkvVersion.cmake)
  rwkv_add_peft_merge()
  rwkv_add_weight_patch()
  rwkv_add_quantize_cpu()
  if(RWKV7_FAST_BUILD_TESTS)
    enable_testing()
    rwkv_add_quantize_peft_merge_test()
  endif()
  return()
endif()

set(RWKV_GPU_BACKEND "CUDA" CACHE STRING "GPU backend (CUDA or HIP)")
set_property(CACHE RWKV_GPU_BACKEND PROPERTY STRINGS CUDA HIP)
string(TOUPPER "${RWKV_GPU_BACKEND}" RWKV_GPU_BACKEND)

if(RWKV_GPU_BACKEND STREQUAL "HIP")
  project(rwkv7_fast_v4 LANGUAGES CXX HIP)
elseif(RWKV_GPU_BACKEND STREQUAL "CUDA")
  project(rwkv7_fast_v4 LANGUAGES CXX CUDA)
else()
  message(FATAL_ERROR "RWKV_GPU_BACKEND must be CUDA or HIP")
endif()

# Clang >= 15 (including the ROCm toolchain used for the HIP backend) enables
# PIE by default on Linux. The host C++ objects are compiled without -fPIC and
# several dependencies come from prebuilt non-PIC static archives
# (e.g. libdrogon.a / libtrantor.a), so a PIE link makes ld.lld fail with
# "relocation R_X86_64_32S cannot be used against local symbol; recompile with
# -fPIC". Link the HIP executables as traditional position-dependent programs.
if(RWKV_GPU_BACKEND STREQUAL "HIP" AND CMAKE_SYSTEM_NAME STREQUAL "Linux")
  add_link_options(-no-pie)
endif()

list(APPEND CMAKE_MODULE_PATH "${PROJECT_SOURCE_DIR}/cmake")

include(RwkvOptions)
include(RwkvDependencies)
include(RwkvCompilerOptions)
include(RwkvPackaging)
include(RwkvVersion)

string(TOLOWER "${RWKV_GPU_BACKEND}" rwkv_backend_folder)
set(RWKV_MODELING_DIR "${PROJECT_SOURCE_DIR}/${rwkv_backend_folder}/modeling_rwkv7")
if(RWKV_GPU_BACKEND STREQUAL "HIP")
  set(RWKV_QUANT_KERNEL_DIR "${PROJECT_SOURCE_DIR}/hip/quant")
  set(RWKV_SAMPLING_DIR "${PROJECT_SOURCE_DIR}/hip")
else()
  set(RWKV_QUANT_KERNEL_DIR "${PROJECT_SOURCE_DIR}/quant/gemmv")
  set(RWKV_SAMPLING_DIR "${PROJECT_SOURCE_DIR}/src/utils")
endif()

add_subdirectory(src)
add_subdirectory(tools)

if(RWKV7_FAST_BUILD_TESTS)
  enable_testing()
  add_subdirectory(test)
endif()

get_property(RWKV_BUNDLE_TARGETS GLOBAL PROPERTY RWKV_BUNDLE_TARGETS)
if(RWKV_BUNDLE_TARGETS)
  add_custom_target(bundle_all DEPENDS ${RWKV_BUNDLE_TARGETS})
endif()

cmake_minimum_required(VERSION 3.20)
project(rwkv_vulkan LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release)
endif()

# Vulkan headers and glslc (preferring $VULKAN_SDK). Runtime loads libvulkan dynamically via vk_api.cpp.
find_path(RWKV_VULKAN_INCLUDE_DIR vulkan/vulkan_core.h
          HINTS "$ENV{VULKAN_SDK}/include" "$ENV{VULKAN_SDK}/Include" REQUIRED)
find_program(GLSL_COMPILER NAMES glslc HINTS "$ENV{VULKAN_SDK}/Bin" "$ENV{VULKAN_SDK}/bin" REQUIRED)

add_library(rwkv_vulkan_headers INTERFACE)
target_include_directories(rwkv_vulkan_headers SYSTEM INTERFACE ${RWKV_VULKAN_INCLUDE_DIR})

set(_shader_inc_dir ${CMAKE_CURRENT_SOURCE_DIR}/modeling_rwkv7/kernels/tensor/shaders)
set(_spirv_dir ${CMAKE_CURRENT_BINARY_DIR}/spirv)
file(MAKE_DIRECTORY ${_spirv_dir})
set(_spirv_files "")

function(_rwkv_vk_add_shader_as source_rel output target_env)
  set(_source ${CMAKE_CURRENT_SOURCE_DIR}/${source_rel})
  set(_output ${_spirv_dir}/${output}.spv.inc)
  add_custom_command(
    OUTPUT ${_output}
    COMMAND ${GLSL_COMPILER} --target-env=${target_env} -fshader-stage=comp -O -mfmt=num ${ARGN}
            -I${_shader_inc_dir} ${_source} -o ${_output}
    DEPENDS ${_source} ${_shader_inc_dir}/common.glsl ${_shader_inc_dir}/te_common.glsl
    COMMENT "glslc ${source_rel} -> ${output}")
  set(_spirv_files ${_spirv_files} ${_output} PARENT_SCOPE)
endfunction()

function(_rwkv_vk_add_shader source_rel target_env)
  get_filename_component(_name ${source_rel} NAME_WE)
  _rwkv_vk_add_shader_as(${source_rel} ${_name} ${target_env})
  set(_spirv_files ${_spirv_files} PARENT_SCOPE)
endfunction()

# Standalone GEMM (Vulkan 1.3 cooperative matrix + Vulkan 1.2 plain fallback)
_rwkv_vk_add_shader(modeling_rwkv7/kernels/linear/shaders/gemm_coop.comp vulkan1.3)
_rwkv_vk_add_shader(modeling_rwkv7/kernels/linear/shaders/gemm_plain.comp vulkan1.2)

# Normalization
foreach(s IN ITEMS norm_modulate te_rms_norm vae_gn_stats vae_gn_finalize vae_gn_apply)
  _rwkv_vk_add_shader(modeling_rwkv7/kernels/normalization/shaders/${s}.comp vulkan1.2)
endforeach()

# Tensor / Elementwise
_rwkv_vk_add_shader(modeling_rwkv7/kernels/tensor/shaders/elementwise.comp vulkan1.2)

# WKV / State-space reference shaders
_rwkv_vk_add_shader(modeling_rwkv7/kernels/wkv/shaders/te_attention_coop.comp vulkan1.3)
_rwkv_vk_add_shader_as(modeling_rwkv7/kernels/wkv/shaders/te_attention_coop.comp te_attention_f16_coop vulkan1.3 -DF16)
foreach(s IN ITEMS te_attention te_conv_silu te_gate_mul te_gates te_gdn_chunk te_gdn_qk te_gdn_solve te_gdn_state)
  _rwkv_vk_add_shader(modeling_rwkv7/kernels/wkv/shaders/${s}.comp vulkan1.2)
endforeach()

add_library(rwkv_vulkan_core STATIC
  modeling_rwkv7/backend/vk_api.cpp
  modeling_rwkv7/backend/runtime.cpp
  modeling_rwkv7/kernels/linear/gemm.cpp
  ${_spirv_files}
)
target_include_directories(rwkv_vulkan_core
  PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include
  PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/modeling_rwkv7/include ${_spirv_dir}
)
set_target_properties(rwkv_vulkan_core PROPERTIES CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON)
find_package(Threads REQUIRED)
target_link_libraries(rwkv_vulkan_core PUBLIC rwkv_vulkan_headers Threads::Threads ${CMAKE_DL_LIBS})

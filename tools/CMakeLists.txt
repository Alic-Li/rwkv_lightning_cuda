set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}")

function(rwkv_add_tool target_name source_file)
  add_executable(${target_name} ${source_file})
  target_include_directories(${target_name} PRIVATE
    ${RWKV_MODELING_DIR}/include
    ${PROJECT_SOURCE_DIR}/src
    ${PROJECT_SOURCE_DIR}/quant/modeling
    ${RWKV_QUANT_KERNEL_DIR}
  )
  target_link_libraries(${target_name} PRIVATE rwkv::backend)
  rwkv_optimize_target(${target_name})
endfunction()

find_package(OpenMP QUIET COMPONENTS CXX)
add_executable(rwkv_quantize
  ${PROJECT_SOURCE_DIR}/quant/modeling/rwkv_quantize.cpp
  ${PROJECT_SOURCE_DIR}/src/io/peft_merge.cpp
  ${PROJECT_SOURCE_DIR}/src/io/pth_archive.cpp
  ${PROJECT_SOURCE_DIR}/src/io/pth_tensor.cpp
  ${PROJECT_SOURCE_DIR}/src/io/fingerprint.cpp
  ${PROJECT_SOURCE_DIR}/quant/modeling/rwkv_quantized.cpp
)
target_include_directories(rwkv_quantize PRIVATE
  ${PROJECT_SOURCE_DIR}/include
  ${PROJECT_SOURCE_DIR}/quant/modeling
)
target_link_libraries(rwkv_quantize PRIVATE ${RWKV_JSON_TARGET} OpenSSL::Crypto rwkv::version)
if(OpenMP_CXX_FOUND)
  target_link_libraries(rwkv_quantize PRIVATE OpenMP::OpenMP_CXX)
endif()
rwkv_optimize_target(rwkv_quantize)
rwkv_configure_runtime_bundle(rwkv_quantize)

rwkv_add_tool(rwkv_quantized_smoke quantized_smoke.cpp)
rwkv_add_tool(rwkv_quantized_validate validate_quantized.cpp)
rwkv_add_tool(rwkv_dequantize_reference dequantize_reference.cpp)
if(RWKV_GPU_BACKEND STREQUAL "HIP")
  rwkv_add_tool(rwkv_quantized_hip_bench ${PROJECT_SOURCE_DIR}/hip/quant/bench_quantized_hip.cpp)
endif()
if(RWKV_GPU_BACKEND STREQUAL "CUDA" OR RWKV_GPU_BACKEND STREQUAL "VULKAN")
  rwkv_add_tool(rwkv_prefill_bench calibration/prefill_bench.cpp)
  rwkv_add_tool(rwkv_model_bench bench_model.cpp)
endif()
if(RWKV_GPU_BACKEND STREQUAL "CUDA")
  rwkv_add_tool(rwkv_w8a16_bench bench_w8a16.cpp)
  rwkv_add_tool(rwkv_cmix_stats calibration/cmix_stats.cpp)
  rwkv_add_tool(rwkv_profile_model calibration/profile_model.cpp)
  rwkv_add_tool(rwkv_logit_mse_curve calibration/logit_mse_curve.cpp)

  add_executable(rwkv_calibration_bandwidth calibration/bandwidth.cu)
  target_link_libraries(rwkv_calibration_bandwidth PRIVATE CUDA::cudart)
  set_property(TARGET rwkv_calibration_bandwidth PROPERTY CUDA_RUNTIME_LIBRARY Shared)
  rwkv_optimize_target(rwkv_calibration_bandwidth)
endif()

rwkv_add_tool(rwkv_miss_bench bench_miss.cpp)

if(RWKV_GPU_BACKEND STREQUAL "CUDA")
  rwkv_add_tool(rwkv_quantized_kernel_bench bench_quantized.cpp)
endif()

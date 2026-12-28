set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}")

if(RWKV_BUILD_PEFT_MERGE)
  rwkv_add_peft_merge()
  rwkv_configure_runtime_bundle(rwkv_peft_weight_merge)
  rwkv_add_weight_patch()
  rwkv_configure_runtime_bundle(rwkv_weight_patch)
endif()

set(RWKV_CORE_HOST_SOURCES
  io/pth_archive.cpp
  io/pth_tensor.cpp
  io/pth_writer.cpp
  io/fingerprint.cpp
  miss/adapter.cpp
  ${PROJECT_SOURCE_DIR}/quant/modeling/rwkv_quantized.cpp
  inference/rwkv_tokenizer.cpp
  inference/json_schema_constraint.cpp
  utils/tokenizer.cpp
  inference/rwkv_sampler.cpp
  inference/rwkv_inference_engine.cpp
  inference/engine_modules/decode.cpp
  inference/engine_modules/generation.cpp
  inference/engine_modules/hybrid.cpp
  inference/engine_modules/prefill.cpp
  inference/engine_modules/prompt.cpp
  inference/engine_modules/prompt_cache.cpp
  inference/engine_modules/request.cpp
  inference/engine_modules/scheduler.cpp
  inference/engine_modules/slots.cpp
  server/rwkv_prefill_admission.cpp
  server/rwkv_state_cache.cpp
  server/rwkv_uploaded_state_store.cpp
)

if(RWKV_GPU_BACKEND STREQUAL "HIP")
  set(RWKV_CORE_GPU_SOURCES
    ${PROJECT_SOURCE_DIR}/hip/rwkv7_fast_v4.hip
    ${PROJECT_SOURCE_DIR}/hip/quant/rwkv_quantized.hip
    ${PROJECT_SOURCE_DIR}/hip/quant/rwkv_asym_a16.hip
    ${PROJECT_SOURCE_DIR}/hip/sampling.hip
  )
elseif(RWKV_GPU_BACKEND STREQUAL "VULKAN")
  set(RWKV_CORE_GPU_SOURCES
    ${PROJECT_SOURCE_DIR}/vulkan/rwkv7_fast_v4.cpp
    ${PROJECT_SOURCE_DIR}/vulkan/quant/rwkv_quantized.cpp
    ${PROJECT_SOURCE_DIR}/vulkan/quant/rwkv_asym_a16.cpp
    ${PROJECT_SOURCE_DIR}/vulkan/sampling.cpp
  )
else()
  set(RWKV_CORE_GPU_SOURCES
    ${PROJECT_SOURCE_DIR}/cuda/rwkv7_fast_v4.cu
    utils/sampling.cu
    miss/kernels.cu
    nora/kernels.cu
    ${PROJECT_SOURCE_DIR}/quant/gemmv/rwkv_w8a16.cu
    ${PROJECT_SOURCE_DIR}/quant/gemmv/rwkv_asym_a16.cu
  )
endif()

add_library(rwkv7_fast_backend_core STATIC
  ${RWKV_CORE_HOST_SOURCES}
  ${RWKV_CORE_GPU_SOURCES}
)
add_subdirectory("${RWKV_MODELING_DIR}" modeling_rwkv7)
add_library(rwkv::backend ALIAS rwkv7_fast_backend_core)
target_link_libraries(rwkv7_fast_backend_core PUBLIC ${RWKV_JSON_TARGET} OpenSSL::Crypto)

target_include_directories(rwkv7_fast_backend_core
  PUBLIC ${PROJECT_SOURCE_DIR}/include
  PRIVATE
    ${PROJECT_SOURCE_DIR}/src
    ${RWKV_SAMPLING_DIR}
    ${PROJECT_SOURCE_DIR}/quant/modeling
    ${RWKV_QUANT_KERNEL_DIR}
)
target_compile_definitions(rwkv7_fast_backend_core PRIVATE
  _IO_FP16_
)

if(RWKV_GPU_BACKEND STREQUAL "HIP")
  target_include_directories(rwkv7_fast_backend_core PUBLIC ${PROJECT_SOURCE_DIR}/hip/include)
  target_compile_definitions(rwkv7_fast_backend_core PUBLIC RWKV_USE_HIP)
  target_link_libraries(rwkv7_fast_backend_core PUBLIC
    hip::host roc::hipblas roc::hipblaslt hip::hiprand ${RWKV_SQLITE_TARGET}
  )
elseif(RWKV_GPU_BACKEND STREQUAL "VULKAN")
  target_include_directories(rwkv7_fast_backend_core PUBLIC ${PROJECT_SOURCE_DIR}/vulkan/include)
  target_compile_definitions(rwkv7_fast_backend_core PUBLIC RWKV_USE_VULKAN)
  target_link_libraries(rwkv7_fast_backend_core PUBLIC
    rwkv_vulkan_headers Threads::Threads ${CMAKE_DL_LIBS} ${RWKV_SQLITE_TARGET}
  )
else()
  target_link_libraries(rwkv7_fast_backend_core PUBLIC
    CUDA::cublas CUDA::cublasLt ${RWKV_SQLITE_TARGET}
  )
  set_property(TARGET rwkv7_fast_backend_core PROPERTY CUDA_RUNTIME_LIBRARY Shared)
endif()
rwkv_optimize_backend_target(rwkv7_fast_backend_core)

if(RWKV7_STATE_TUNING)
  add_subdirectory(training)
  add_subdirectory(app)
  if(RWKV_GPU_BACKEND STREQUAL "CUDA")
    add_subdirectory(mtp_train)
  endif()
endif()

if(Drogon_FOUND)
  add_executable(rwkv_lighting_cuda
    app/rwkv_fast_server.cpp
    server/rwkv_api_service.cpp
    server/router/adapter_routes.cpp
    server/router/batch_routes.cpp
    server/router/chat_routes.cpp
    server/router/dynamic_routes.cpp
    server/router/generation_helpers.cpp
    server/router/responses.cpp
    server/router/http_helpers.cpp
    server/router/legacy_routes.cpp
    server/router/model_routes.cpp
    server/router/server_routes.cpp
    server/router/session_routes.cpp
    server/router/token_routes.cpp
    server/router/translation_routes.cpp
    server/router/uploaded_state_routes.cpp
    server/gpu_telemetry.cpp
    server/rwkv_model_router.cpp
  )
  target_link_libraries(rwkv_lighting_cuda PRIVATE rwkv::backend Drogon::Drogon rwkv::version)
  if(UNIX AND NOT APPLE)
    target_link_libraries(rwkv_lighting_cuda PRIVATE ${CMAKE_DL_LIBS})
  endif()
  rwkv_optimize_target(rwkv_lighting_cuda)
  rwkv_strip_release_binary(rwkv_lighting_cuda)
  set(server_assets "")
  if(RWKV_GPU_BACKEND STREQUAL "VULKAN")
    list(APPEND server_assets
      ${PROJECT_SOURCE_DIR}/LICENSE
      ${PROJECT_SOURCE_DIR}/vulkan/NOTICE
      ${PROJECT_SOURCE_DIR}/vulkan/package/README.txt)
    if(WIN32)
      list(APPEND server_assets ${PROJECT_SOURCE_DIR}/vulkan/package/start.cmd)
      if(MSVC)
        set(CMAKE_INSTALL_SYSTEM_RUNTIME_LIBS_SKIP TRUE)
        include(InstallRequiredSystemLibraries)
        list(APPEND server_assets ${CMAKE_INSTALL_SYSTEM_RUNTIME_LIBS})
      endif()
    elseif(CMAKE_SYSTEM_NAME STREQUAL "Linux")
      list(APPEND server_assets ${PROJECT_SOURCE_DIR}/vulkan/package/start.sh)
    endif()
  endif()
  rwkv_configure_runtime_bundle(rwkv_lighting_cuda
    ASSETS ${PROJECT_SOURCE_DIR}/assets/rwkv_vocab_v20230424.txt
           ${server_assets}
  )
else()
  message(WARNING "Drogon not found. 'rwkv_lighting_cuda' target will not be built.")
endif()

if(RWKV7_STATE_TUNING AND (Drogon_FOUND OR CMAKE_SYSTEM_NAME STREQUAL "Linux"))
  set(RWKV_ONLINE_RL_SOURCES
    online_rl/server.cpp
    online_rl/server_modules/options.cpp
    online_rl/server_modules/runtime.cpp
    online_rl/server_modules/actor.cpp
    online_rl/server_modules/learner.cpp
    online_rl/server_modules/policy.cpp
    online_rl/server_modules/weight_sync.cpp
    online_rl/server_modules/prefix_cache.cpp
    online_rl/server_modules/continuous_batching.cpp
    online_rl/server_modules/worker.cpp
    online_rl/server_modules/http.cpp
  )
  add_library(rwkv_online_rl STATIC ${RWKV_ONLINE_RL_SOURCES})
  target_link_libraries(rwkv_online_rl PUBLIC rwkv_bf16_training rwkv::backend)
  target_link_libraries(rwkv_online_rl PRIVATE rwkv::version)
  target_compile_definitions(rwkv_online_rl PRIVATE
    RWKV_STATE_TUNE_DEFAULT_VOCAB="${PROJECT_SOURCE_DIR}/assets/rwkv_vocab_v20230424.txt")
  if(Drogon_FOUND)
    target_link_libraries(rwkv_online_rl PUBLIC Drogon::Drogon)
  else()
    target_compile_definitions(rwkv_online_rl PRIVATE RWKV_ONLINE_RL_POSIX_HTTP)
  endif()
  rwkv_optimize_target(rwkv_online_rl)
  if(TARGET rwkv_nccl_dp)
    add_library(rwkv_online_rl_dp STATIC ${RWKV_ONLINE_RL_SOURCES})
    target_link_libraries(rwkv_online_rl_dp PUBLIC rwkv_bf16_training rwkv_nccl_dp rwkv::backend)
    target_link_libraries(rwkv_online_rl_dp PRIVATE rwkv::version)
    target_compile_definitions(rwkv_online_rl_dp PRIVATE
      RWKV_NCCL_DP
      RWKV_ONLINE_RL_POSIX_HTTP
      RWKV_STATE_TUNE_DEFAULT_VOCAB="${PROJECT_SOURCE_DIR}/assets/rwkv_vocab_v20230424.txt")
    rwkv_optimize_target(rwkv_online_rl_dp)
  endif()
  add_subdirectory(miss_tune_server)
  add_subdirectory(nora_tune_server)
  add_subdirectory(state_tune_server)
endif()

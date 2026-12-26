include("${PROJECT_SOURCE_DIR}/cmake/RwkvNoraConfig.cmake")

# Data preparation is identical for all methods and both launch modes.
add_library(rwkv_tune_data STATIC
  tune_modules/batch.cpp
  tune_modules/micro_batches.cpp
  ${PROJECT_SOURCE_DIR}/src/state_tuning/dataset.cpp
)
target_include_directories(rwkv_tune_data PUBLIC ${PROJECT_SOURCE_DIR}/src/state_tuning)
target_link_libraries(rwkv_tune_data PUBLIC rwkv::training)
rwkv_optimize_target(rwkv_tune_data)

set(RWKV_TUNE_SOURCES
  rwkv_tune.cpp
  tune_modules/options.cpp
  tune_modules/session.cpp
  tune_modules/step.cpp
  tune_modules/checkpoint.cpp
  tune_modules/metrics.cpp
)

function(rwkv_add_tune_cli target_name mode)
  add_executable(${target_name} ${RWKV_TUNE_SOURCES})
  target_link_libraries(${target_name} PRIVATE rwkv_tune_data rwkv::version)
  target_compile_definitions(${target_name} PRIVATE
    RWKV_STATE_TUNE_DEFAULT_VOCAB="${PROJECT_SOURCE_DIR}/assets/rwkv_vocab_v20230424.txt"
  )
  if(mode STREQUAL "miss")
    target_compile_definitions(${target_name} PRIVATE RWKV_MISS_TUNE)
  elseif(mode STREQUAL "nora")
    rwkv_configure_nora_cli(${target_name})
  elseif(mode STREQUAL "full")
    target_compile_definitions(${target_name} PRIVATE RWKV_FULL_TUNE)
  endif()
  rwkv_optimize_target(${target_name})
  rwkv_configure_runtime_bundle(${target_name}
    ASSETS ${PROJECT_SOURCE_DIR}/assets/rwkv_vocab_v20230424.txt
  )
endfunction()

set(RWKV_TUNE_MODES state miss nora)
if(RWKV_GPU_BACKEND STREQUAL "CUDA")
  list(APPEND RWKV_TUNE_MODES full)
endif()

foreach(mode IN LISTS RWKV_TUNE_MODES)
  rwkv_add_tune_cli(rwkv_${mode}_tune ${mode})
endforeach()

set(RWKV_NCCL_DP "AUTO" CACHE STRING "Build NCCL (CUDA) or RCCL (HIP) training targets: AUTO, ON, OFF")
set_property(CACHE RWKV_NCCL_DP PROPERTY STRINGS AUTO ON OFF)
if(NOT RWKV_NCCL_DP MATCHES "^(AUTO|ON|OFF)$")
  message(FATAL_ERROR "RWKV_NCCL_DP must be AUTO, ON or OFF")
endif()
if(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND NOT RWKV_NCCL_DP STREQUAL "OFF")
  if(RWKV_GPU_BACKEND STREQUAL "HIP")
    find_package(rccl CONFIG QUIET HINTS "${hip_DIR}/../rccl")
    if(TARGET roc::rccl)
      set(dp_library roc::rccl)
    endif()
    set(dp_dependency "RCCL (set rccl_DIR to the directory containing rccl-config.cmake)")
  else()
    find_path(NCCL_INCLUDE_DIR nccl.h HINTS ${NCCL_ROOT} ENV NCCL_ROOT PATH_SUFFIXES include)
    find_library(NCCL_LIBRARY NAMES nccl libnccl.so.2 HINTS ${NCCL_ROOT} ENV NCCL_ROOT PATH_SUFFIXES lib lib64)
    if(NCCL_INCLUDE_DIR AND NCCL_LIBRARY)
      set(dp_library ${NCCL_LIBRARY})
    endif()
    set(dp_dependency "NCCL (set NCCL_ROOT or NCCL_INCLUDE_DIR/NCCL_LIBRARY)")
  endif()

  if(dp_library)
    message(STATUS "Building multi-GPU training targets with ${dp_library}")
    add_library(rwkv_nccl_dp STATIC ../training/nccl_dp.cpp)
    target_include_directories(rwkv_nccl_dp PUBLIC ../training)
    if(RWKV_GPU_BACKEND STREQUAL "CUDA")
      target_include_directories(rwkv_nccl_dp PUBLIC ${NCCL_INCLUDE_DIR})
    endif()
    target_link_libraries(rwkv_nccl_dp PUBLIC rwkv::training ${dp_library})
    foreach(mode IN LISTS RWKV_TUNE_MODES)
      set(target_name rwkv_${mode}_tune_dp)
      rwkv_add_tune_cli(${target_name} ${mode})
      target_sources(${target_name} PRIVATE tune_modules/distributed.cpp)
      target_link_libraries(${target_name} PRIVATE rwkv_nccl_dp)
      target_compile_definitions(${target_name} PRIVATE RWKV_NCCL_DP)
    endforeach()
  elseif(RWKV_NCCL_DP STREQUAL "ON")
    message(FATAL_ERROR "Multi-GPU training requires ${dp_dependency}")
  else()
    message(STATUS "Skipping multi-GPU training targets: missing ${dp_dependency}")
  endif()
elseif(RWKV_NCCL_DP STREQUAL "ON")
  message(FATAL_ERROR "Multi-GPU training requires Linux")
endif()

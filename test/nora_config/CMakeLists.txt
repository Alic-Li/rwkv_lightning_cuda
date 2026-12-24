cmake_minimum_required(VERSION 3.24)
project(rwkv_nora_config_tests LANGUAGES CXX)

# A standalone CPU project, using the same sources and dependencies as training.
get_filename_component(root "${CMAKE_CURRENT_SOURCE_DIR}/../.." ABSOLUTE)
include("${root}/cmake/RwkvPeftMerge.cmake")
rwkv_find_cpu_json_target(RWKV_JSON_TARGET)
include("${root}/cmake/RwkvNoraConfig.cmake")
file(STRINGS "${root}/VERSION" RWKV_LIGHTNING_VERSION LIMIT_COUNT 1)
configure_file("${root}/cmake/templates/version.hpp.in"
               "${CMAKE_CURRENT_BINARY_DIR}/generated/rwkv/version.hpp" @ONLY)
enable_testing()
find_package(Python3 REQUIRED COMPONENTS Interpreter)
foreach(target IN ITEMS nora_config nora_config_dp)
  add_executable(${target} driver.cpp "${root}/src/app/tune_modules/options.cpp")
  rwkv_configure_nora_cli(${target})
  target_include_directories(${target} PRIVATE "${root}/src/app" "${root}/include"
                             "${CMAKE_CURRENT_BINARY_DIR}/generated")
  target_compile_features(${target} PRIVATE cxx_std_17)
  target_compile_definitions(${target} PRIVATE RWKV_STATE_TUNE_DEFAULT_VOCAB="${root}/assets/rwkv_vocab_v20230424.txt")
  add_test(NAME ${target} COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/verify.py" "$<TARGET_FILE:${target}>")
endforeach()
target_compile_definitions(nora_config_dp PRIVATE RWKV_NCCL_DP)

function(rwkv_find_cpu_json_target out_var)
  if(TARGET JsonCpp::JsonCpp)
    set(${out_var} JsonCpp::JsonCpp PARENT_SCOPE)
    return()
  elseif(TARGET jsoncpp_lib)
    set(${out_var} jsoncpp_lib PARENT_SCOPE)
    return()
  elseif(TARGET PkgConfig::MERGE_JSON)
    set(${out_var} PkgConfig::MERGE_JSON PARENT_SCOPE)
    return()
  endif()
  find_package(jsoncpp CONFIG QUIET)
  if(TARGET JsonCpp::JsonCpp)
    set(${out_var} JsonCpp::JsonCpp PARENT_SCOPE)
  elseif(TARGET jsoncpp_lib)
    set(${out_var} jsoncpp_lib PARENT_SCOPE)
  else()
    find_package(PkgConfig REQUIRED)
    pkg_check_modules(MERGE_JSON REQUIRED IMPORTED_TARGET jsoncpp)
    set(${out_var} PkgConfig::MERGE_JSON PARENT_SCOPE)
  endif()
endfunction()

function(rwkv_add_peft_merge)
  find_package(OpenSSL REQUIRED COMPONENTS Crypto)
  find_package(ZLIB REQUIRED)
  rwkv_find_cpu_json_target(merge_json)
  find_package(OpenMP QUIET COMPONENTS CXX)
  add_executable(rwkv_peft_weight_merge
    ${PROJECT_SOURCE_DIR}/src/rwkv_peft_weight_merge.cpp
    ${PROJECT_SOURCE_DIR}/src/io/peft_merge.cpp
    ${PROJECT_SOURCE_DIR}/src/io/pth_archive.cpp
    ${PROJECT_SOURCE_DIR}/src/io/pth_tensor.cpp
    ${PROJECT_SOURCE_DIR}/src/io/fingerprint.cpp
  )
  target_compile_features(rwkv_peft_weight_merge PRIVATE cxx_std_17)
  target_include_directories(rwkv_peft_weight_merge PRIVATE ${PROJECT_SOURCE_DIR}/include)
  target_link_libraries(rwkv_peft_weight_merge PRIVATE ${merge_json} OpenSSL::Crypto ZLIB::ZLIB rwkv::version)
  if(OpenMP_CXX_FOUND)
    target_link_libraries(rwkv_peft_weight_merge PRIVATE OpenMP::OpenMP_CXX)
  endif()
  if(MSVC)
    target_compile_options(rwkv_peft_weight_merge PRIVATE /utf-8 /EHsc)
    target_compile_definitions(rwkv_peft_weight_merge PRIVATE NOMINMAX)
  endif()
  set_target_properties(rwkv_peft_weight_merge PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}")
endfunction()

function(rwkv_add_weight_patch)
  find_package(OpenSSL REQUIRED COMPONENTS Crypto)
  find_package(ZLIB REQUIRED)
  rwkv_find_cpu_json_target(patch_json)
  add_executable(rwkv_weight_patch
    ${PROJECT_SOURCE_DIR}/src/rwkv_weight_patch.cpp
    ${PROJECT_SOURCE_DIR}/src/io/peft_merge.cpp
    ${PROJECT_SOURCE_DIR}/src/io/pth_archive.cpp
    ${PROJECT_SOURCE_DIR}/src/io/pth_tensor.cpp
    ${PROJECT_SOURCE_DIR}/src/io/fingerprint.cpp
  )
  target_compile_features(rwkv_weight_patch PRIVATE cxx_std_17)
  target_include_directories(rwkv_weight_patch PRIVATE ${PROJECT_SOURCE_DIR}/include)
  target_link_libraries(rwkv_weight_patch PRIVATE ${patch_json} OpenSSL::Crypto ZLIB::ZLIB rwkv::version)
  if(MSVC)
    target_compile_options(rwkv_weight_patch PRIVATE /utf-8 /EHsc)
    target_compile_definitions(rwkv_weight_patch PRIVATE NOMINMAX)
  endif()
  set_target_properties(rwkv_weight_patch PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}")
endfunction()

function(rwkv_add_quantize_cpu)
  find_package(OpenSSL REQUIRED COMPONENTS Crypto)
  rwkv_find_cpu_json_target(quantize_json)
  find_package(OpenMP QUIET COMPONENTS CXX)
  add_executable(rwkv_quantize
    ${PROJECT_SOURCE_DIR}/quant/modeling/rwkv_quantize.cpp
    ${PROJECT_SOURCE_DIR}/quant/modeling/rwkv_quantized.cpp
    ${PROJECT_SOURCE_DIR}/src/io/peft_merge.cpp
    ${PROJECT_SOURCE_DIR}/src/io/pth_archive.cpp
    ${PROJECT_SOURCE_DIR}/src/io/pth_tensor.cpp
    ${PROJECT_SOURCE_DIR}/src/io/fingerprint.cpp
  )
  target_compile_features(rwkv_quantize PRIVATE cxx_std_17)
  target_include_directories(rwkv_quantize PRIVATE
    ${PROJECT_SOURCE_DIR}/include
    ${PROJECT_SOURCE_DIR}/quant/modeling
  )
  target_link_libraries(rwkv_quantize PRIVATE ${quantize_json} OpenSSL::Crypto rwkv::version)
  if(OpenMP_CXX_FOUND)
    target_link_libraries(rwkv_quantize PRIVATE OpenMP::OpenMP_CXX)
  endif()
  if(MSVC)
    target_compile_options(rwkv_quantize PRIVATE /utf-8 /EHsc)
    target_compile_definitions(rwkv_quantize PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN _CRT_SECURE_NO_WARNINGS)
  endif()
  set_target_properties(rwkv_quantize PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}")
endfunction()

function(rwkv_add_quantize_peft_merge_test)
  find_package(OpenSSL REQUIRED COMPONENTS Crypto)
  rwkv_find_cpu_json_target(test_json)
  find_package(OpenMP QUIET COMPONENTS CXX)
  add_executable(rwkv_quantize_peft_merge_test
    ${PROJECT_SOURCE_DIR}/test/kernels/quantize_peft_merge_test.cpp
    ${PROJECT_SOURCE_DIR}/quant/modeling/rwkv_quantized.cpp
    ${PROJECT_SOURCE_DIR}/src/io/peft_merge.cpp
    ${PROJECT_SOURCE_DIR}/src/io/pth_archive.cpp
    ${PROJECT_SOURCE_DIR}/src/io/pth_tensor.cpp
    ${PROJECT_SOURCE_DIR}/src/io/pth_writer.cpp
    ${PROJECT_SOURCE_DIR}/src/io/fingerprint.cpp
  )
  target_compile_features(rwkv_quantize_peft_merge_test PRIVATE cxx_std_17)
  target_include_directories(rwkv_quantize_peft_merge_test PRIVATE
    ${PROJECT_SOURCE_DIR}/include
    ${PROJECT_SOURCE_DIR}/quant/modeling
    ${PROJECT_SOURCE_DIR}/test
  )
  target_link_libraries(rwkv_quantize_peft_merge_test PRIVATE ${test_json} OpenSSL::Crypto)
  if(OpenMP_CXX_FOUND)
    target_compile_definitions(rwkv_quantize_peft_merge_test PRIVATE RWKV_TEST_HAS_OPENMP=1)
  endif()
  if(MSVC)
    target_compile_options(rwkv_quantize_peft_merge_test PRIVATE /O2 /utf-8 /EHsc)
    target_compile_definitions(rwkv_quantize_peft_merge_test PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN _CRT_SECURE_NO_WARNINGS)
  else()
    target_compile_options(rwkv_quantize_peft_merge_test PRIVATE -O2)
  endif()
  set_target_properties(rwkv_quantize_peft_merge_test PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}")
  add_test(NAME rwkv_quantize_peft_merge_test
    COMMAND rwkv_quantize_peft_merge_test
      $<TARGET_FILE:rwkv_quantize>
      $<TARGET_FILE:rwkv_peft_weight_merge>
  )
endfunction()

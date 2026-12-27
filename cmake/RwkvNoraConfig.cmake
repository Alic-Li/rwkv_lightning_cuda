include_guard(GLOBAL)

# Use vendored single-header CLI11 and toml++ from third_party/ (no configure-time downloads).
function(rwkv_nora_vendored_headers target dep include_dir header)
  if(NOT TARGET ${target})
    if(NOT EXISTS "${include_dir}/${header}")
      message(FATAL_ERROR "Missing vendored ${target} header at ${include_dir}/${header}")
    endif()
    add_library(${dep}_headers INTERFACE)
    target_include_directories(${dep}_headers SYSTEM INTERFACE "${include_dir}")
    add_library(${target} ALIAS ${dep}_headers)
  endif()
endfunction()

set(_rwkv_third_party_dir "${CMAKE_CURRENT_LIST_DIR}/../third_party")
rwkv_nora_vendored_headers(CLI11::CLI11 rwkv_cli11
  "${_rwkv_third_party_dir}/cli11" "CLI11.hpp")
rwkv_nora_vendored_headers(tomlplusplus::tomlplusplus rwkv_tomlplusplus
  "${_rwkv_third_party_dir}/tomlplusplus" "toml.hpp")
unset(_rwkv_third_party_dir)

function(rwkv_configure_nora_cli target)
  target_sources(${target} PRIVATE "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/../src/app/tune_modules/nora_config.cpp")
  target_compile_definitions(${target} PRIVATE RWKV_NORA_TUNE)
  target_link_libraries(${target} PRIVATE CLI11::CLI11 tomlplusplus::tomlplusplus ${RWKV_JSON_TARGET})
endfunction()

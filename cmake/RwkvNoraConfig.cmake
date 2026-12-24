include_guard(GLOBAL)

# Prefer packaged targets. Otherwise fetch only pinned header trees. Offline
# builds can point FETCHCONTENT_SOURCE_DIR_RWKV_{CLI11,TOMLPLUSPLUS} at them.
include(FetchContent)
function(rwkv_nora_headers package version target dep url sha)
  if(NOT TARGET ${target})
    find_package(${package} ${version} CONFIG QUIET)
  endif()
  if(NOT TARGET ${target})
    FetchContent_Declare(${dep} URL "${url}" URL_HASH "SHA256=${sha}"
      SOURCE_SUBDIR rwkv_headers_only)
    FetchContent_MakeAvailable(${dep})
    add_library(${dep}_headers INTERFACE)
    target_include_directories(${dep}_headers SYSTEM INTERFACE "${${dep}_SOURCE_DIR}/include")
    add_library(${target} ALIAS ${dep}_headers)
  endif()
endfunction()

rwkv_nora_headers(CLI11 2.7.2 CLI11::CLI11 rwkv_cli11
  https://codeload.github.com/CLIUtils/CLI11/tar.gz/refs/tags/v2.7.2
  46eef3101da70852ec7af026e09d485ccee81813331c8c6052d39344443b83da)
rwkv_nora_headers(tomlplusplus 3.4.0 tomlplusplus::tomlplusplus rwkv_tomlplusplus
  https://codeload.github.com/marzer/tomlplusplus/tar.gz/refs/tags/v3.4.0
  8517f65938a4faae9ccf8ebb36631a38c1cadfb5efa85d9a72e15b9e97d25155)

function(rwkv_configure_nora_cli target)
  target_sources(${target} PRIVATE "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/../src/app/tune_modules/nora_config.cpp")
  target_compile_definitions(${target} PRIVATE RWKV_NORA_TUNE)
  target_link_libraries(${target} PRIVATE CLI11::CLI11 tomlplusplus::tomlplusplus ${RWKV_JSON_TARGET})
endfunction()

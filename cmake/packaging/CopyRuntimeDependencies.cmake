cmake_minimum_required(VERSION 3.24)

if(NOT DEFINED INPUT_FILE OR INPUT_FILE STREQUAL "")
  message(FATAL_ERROR "INPUT_FILE is required")
endif()
if(NOT DEFINED OUTPUT_DIR OR OUTPUT_DIR STREQUAL "")
  message(FATAL_ERROR "OUTPUT_DIR is required")
endif()
if(NOT DEFINED LIB_OUTPUT_DIR OR LIB_OUTPUT_DIR STREQUAL "")
  set(LIB_OUTPUT_DIR "${OUTPUT_DIR}")
endif()

set(COPY_BINARY "${COPY_BINARY}")
if(COPY_BINARY STREQUAL "")
  set(COPY_BINARY OFF)
endif()

get_filename_component(INPUT_FILE "${INPUT_FILE}" ABSOLUTE)
get_filename_component(OUTPUT_DIR "${OUTPUT_DIR}" ABSOLUTE)
get_filename_component(LIB_OUTPUT_DIR "${LIB_OUTPUT_DIR}" ABSOLUTE)

# Bundle targets share binaries, assets and libraries. Serialize copies when
# bundle_all is built in parallel; keep the lock outside the shipped directory.
if(DEFINED LOCK_FILE AND NOT LOCK_FILE STREQUAL "")
  file(LOCK "${LOCK_FILE}" GUARD PROCESS)
endif()

file(MAKE_DIRECTORY "${OUTPUT_DIR}")
file(MAKE_DIRECTORY "${LIB_OUTPUT_DIR}")

if(COPY_BINARY)
  # Migrate the previous bundle/<target>/<binary> + lib layout in place.
  get_filename_component(binary_name "${INPUT_FILE}" NAME)
  get_filename_component(target_name "${INPUT_FILE}" NAME_WE)
  set(legacy_dir "${OUTPUT_DIR}/${target_name}")
  if(IS_DIRECTORY "${legacy_dir}" AND
     EXISTS "${legacy_dir}/${binary_name}" AND
     IS_DIRECTORY "${legacy_dir}/lib")
    file(REMOVE_RECURSE "${legacy_dir}")
  endif()
  file(COPY "${INPUT_FILE}" DESTINATION "${OUTPUT_DIR}")
endif()

if(DEFINED ASSET_FILES AND NOT ASSET_FILES STREQUAL "")
  string(REPLACE "|" ";" ASSET_FILES "${ASSET_FILES}")
  foreach(asset IN LISTS ASSET_FILES)
    if(NOT EXISTS "${asset}")
      message(FATAL_ERROR "Bundle asset does not exist: ${asset}")
    endif()
    file(COPY "${asset}" DESTINATION "${OUTPUT_DIR}")
  endforeach()
endif()

file(GET_RUNTIME_DEPENDENCIES
  EXECUTABLES "${INPUT_FILE}"
  RESOLVED_DEPENDENCIES_VAR resolved_deps
  UNRESOLVED_DEPENDENCIES_VAR unresolved_deps
  DIRECTORIES ${DEPENDENCY_DIRS}
  PRE_EXCLUDE_REGEXES
    # Windows API-set contracts are resolved by the OS, not shipped as DLLs.
    "^api-ms-"
    "^ext-ms-"
)

function(should_skip_dep dep out_var)
  set(skip FALSE)
  if(WIN32)
    # Windows paths are case-insensitive and the OS directory can be relocated.
    file(TO_CMAKE_PATH "$ENV{SystemRoot}" system_root)
    file(TO_CMAKE_PATH "${dep}" dep_path)
    string(TOLOWER "${system_root}" system_root)
    string(TOLOWER "${dep_path}" dep_path)
    foreach(subdir IN ITEMS system32 syswow64)
      set(system_dir "${system_root}/${subdir}")
      cmake_path(IS_PREFIX system_dir "${dep_path}" NORMALIZE is_system)
      if(is_system)
        set(skip TRUE)
        break()
      endif()
    endforeach()
  elseif(UNIX)
    if(dep MATCHES "^/lib.*/ld-linux[^/]*\\.so(\\.[^/]+)*$")
      set(skip TRUE)
    elseif(dep MATCHES "^/usr/lib.*/ld-linux[^/]*\\.so(\\.[^/]+)*$")
      set(skip TRUE)
    elseif(dep MATCHES "^/lib.*/lib(c|m|pthread|dl|rt|util|resolv|nsl|anl)\\.so(\\.[^/]+)*$")
      set(skip TRUE)
    elseif(dep MATCHES "^/usr/lib.*/lib(c|m|pthread|dl|rt|util|resolv|nsl|anl)\\.so(\\.[^/]+)*$")
      set(skip TRUE)
    endif()
  endif()
  set(${out_var} "${skip}" PARENT_SCOPE)
endfunction()

function(copy_dep_with_symlinks dep destination_dir)
  get_filename_component(dep_name "${dep}" NAME)
  file(REAL_PATH "${dep}" dep_real)
  file(COPY_FILE "${dep_real}" "${destination_dir}/${dep_name}" ONLY_IF_DIFFERENT)
endfunction()

if(VULKAN_LOADER)
  copy_dep_with_symlinks("${VULKAN_LOADER}" "${LIB_OUTPUT_DIR}")
endif()

foreach(dep IN LISTS resolved_deps)
  should_skip_dep("${dep}" skip_dep)
  if(skip_dep)
    continue()
  endif()
  copy_dep_with_symlinks("${dep}" "${LIB_OUTPUT_DIR}")
endforeach()

file(GLOB copied_loader_files
  "${LIB_OUTPUT_DIR}/ld-linux*.so"
  "${LIB_OUTPUT_DIR}/ld-linux*.so.*"
  "${LIB_OUTPUT_DIR}/ld-*.so"
  "${LIB_OUTPUT_DIR}/ld-*.so.*"
)
if(copied_loader_files)
  file(REMOVE ${copied_loader_files})
endif()
file(REMOVE
  "${LIB_OUTPUT_DIR}/ld-linux-x86-64.so.2"
  "${LIB_OUTPUT_DIR}/ld-linux.so.2"
)

if(unresolved_deps)
  list(JOIN unresolved_deps ", " unresolved_text)
  if(STRICT_RUNTIME_DEPS)
    message(FATAL_ERROR "Unresolved runtime dependencies for ${INPUT_FILE}: ${unresolved_text}")
  endif()
  message(WARNING "Unresolved runtime dependencies for ${INPUT_FILE}: ${unresolved_text}")
endif()

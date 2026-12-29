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
  elseif(APPLE)
    if(dep MATCHES "^/usr/lib/" OR dep MATCHES "^/System/Library/")
      set(skip TRUE)
    endif()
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
if(VULKAN_ICD_LIB)
  copy_dep_with_symlinks("${VULKAN_ICD_LIB}" "${LIB_OUTPUT_DIR}")
  get_filename_component(icd_lib_name "${VULKAN_ICD_LIB}" NAME)
  if(APPLE AND icd_lib_name MATCHES "kosmickrisp")
    set(icd_dir "${OUTPUT_DIR}/share/vulkan/icd.d")
    file(MAKE_DIRECTORY "${icd_dir}")
    file(WRITE "${icd_dir}/libkosmickrisp_icd.json"
"{\n    \"file_format_version\": \"1.0.1\",\n    \"ICD\": {\n        \"library_path\": \"../../../lib/${icd_lib_name}\",\n        \"api_version\": \"1.4.0\"\n    }\n}\n")
  endif()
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

if(APPLE AND COPY_BINARY)
  get_filename_component(bundle_bin_name "${INPUT_FILE}" NAME)
  set(bundle_bin "${OUTPUT_DIR}/${bundle_bin_name}")
  find_program(INSTALL_NAME_TOOL install_name_tool)
  find_program(OTOOL_EXE otool)
  find_program(CODESIGN_EXE codesign)
  if(INSTALL_NAME_TOOL AND OTOOL_EXE)
    function(rewrite_macos_deps target_file prefix)
      execute_process(
        COMMAND "${OTOOL_EXE}" -L "${target_file}"
        OUTPUT_VARIABLE otool_out
        RESULT_VARIABLE otool_rc)
      if(NOT otool_rc EQUAL 0)
        return()
      endif()
      string(REPLACE "\n" ";" otool_lines "${otool_out}")
      set(is_first TRUE)
      foreach(line IN LISTS otool_lines)
        if(is_first)
          set(is_first FALSE)
          continue()
        endif()
        if(line MATCHES "^[ \t]+([^ \t]+)")
          set(dep_path "${CMAKE_MATCH_1}")
          if(dep_path MATCHES "^/usr/lib/" OR dep_path MATCHES "^/System/Library/" OR
             dep_path MATCHES "^@loader_path/" OR dep_path MATCHES "^@executable_path/")
            continue()
          endif()
          get_filename_component(dep_base "${dep_path}" NAME)
          if(EXISTS "${LIB_OUTPUT_DIR}/${dep_base}")
            execute_process(
              COMMAND "${INSTALL_NAME_TOOL}" -change "${dep_path}" "${prefix}/${dep_base}" "${target_file}")
          endif()
        endif()
      endforeach()
    endfunction()

    file(GLOB bundle_dylibs "${LIB_OUTPUT_DIR}/*.dylib")
    foreach(dylib IN LISTS bundle_dylibs)
      file(CHMOD "${dylib}" PERMISSIONS OWNER_READ OWNER_WRITE OWNER_EXECUTE GROUP_READ GROUP_EXECUTE WORLD_READ WORLD_EXECUTE)
      get_filename_component(dylib_base "${dylib}" NAME)
      execute_process(COMMAND "${INSTALL_NAME_TOOL}" -id "@loader_path/${dylib_base}" "${dylib}")
      rewrite_macos_deps("${dylib}" "@loader_path")
      if(CODESIGN_EXE)
        execute_process(COMMAND "${CODESIGN_EXE}" --force --sign - "${dylib}" OUTPUT_QUIET ERROR_QUIET)
      endif()
    endforeach()
    file(CHMOD "${bundle_bin}" PERMISSIONS OWNER_READ OWNER_WRITE OWNER_EXECUTE GROUP_READ GROUP_EXECUTE WORLD_READ WORLD_EXECUTE)
    rewrite_macos_deps("${bundle_bin}" "@loader_path/lib")
    if(CODESIGN_EXE)
      execute_process(COMMAND "${CODESIGN_EXE}" --force --sign - "${bundle_bin}" OUTPUT_QUIET ERROR_QUIET)
    endif()
  endif()
endif()

if(unresolved_deps)
  list(JOIN unresolved_deps ", " unresolved_text)
  if(STRICT_RUNTIME_DEPS)
    message(FATAL_ERROR "Unresolved runtime dependencies for ${INPUT_FILE}: ${unresolved_text}")
  endif()
  message(WARNING "Unresolved runtime dependencies for ${INPUT_FILE}: ${unresolved_text}")
endif()

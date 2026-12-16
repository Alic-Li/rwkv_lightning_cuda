add_library(rwkv_mtp_training STATIC weights.cpp drafter.cu attention.cu progress.cpp)
target_include_directories(rwkv_mtp_training PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}
  ${PROJECT_SOURCE_DIR}/cuda/modeling_rwkv7/include)
target_link_libraries(rwkv_mtp_training PUBLIC rwkv::training)
rwkv_optimize_target(rwkv_mtp_training)

function(rwkv_add_mtp_train target)
  add_executable(${target} main.cpp)
  target_include_directories(${target} PRIVATE ${PROJECT_SOURCE_DIR}/src/app/tune_modules)
  target_link_libraries(${target} PRIVATE rwkv_mtp_training rwkv_tune_data rwkv::version)
  target_compile_definitions(${target} PRIVATE
    RWKV_MTP_DEFAULT_VOCAB="${PROJECT_SOURCE_DIR}/assets/rwkv_vocab_v20230424.txt")
  rwkv_optimize_target(${target})
  rwkv_configure_runtime_bundle(${target}
    ASSETS ${PROJECT_SOURCE_DIR}/assets/rwkv_vocab_v20230424.txt)
endfunction()

rwkv_add_mtp_train(rwkv_mtp_train)
if(TARGET rwkv_nccl_dp)
  rwkv_add_mtp_train(rwkv_mtp_train_dp)
  target_link_libraries(rwkv_mtp_train_dp PRIVATE rwkv_nccl_dp)
  target_compile_definitions(rwkv_mtp_train_dp PRIVATE RWKV_NCCL_DP)
endif()

add_library(rwkv_mtp_training STATIC weights.cpp drafter.cu attention.cu progress.cpp)
target_include_directories(rwkv_mtp_training PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}
  ${PROJECT_SOURCE_DIR}/cuda/modeling_rwkv7/include)
target_link_libraries(rwkv_mtp_training PUBLIC rwkv::training)
rwkv_optimize_target(rwkv_mtp_training)

add_executable(rwkv_mtp_train main.cpp)
target_include_directories(rwkv_mtp_train PRIVATE ${PROJECT_SOURCE_DIR}/src/app/tune_modules)
target_link_libraries(rwkv_mtp_train PRIVATE rwkv_mtp_training rwkv_tune_data rwkv::version)
target_compile_definitions(rwkv_mtp_train PRIVATE
  RWKV_MTP_DEFAULT_VOCAB="${PROJECT_SOURCE_DIR}/assets/rwkv_vocab_v20230424.txt")
rwkv_optimize_target(rwkv_mtp_train)
rwkv_configure_runtime_bundle(rwkv_mtp_train
  ASSETS ${PROJECT_SOURCE_DIR}/assets/rwkv_vocab_v20230424.txt)

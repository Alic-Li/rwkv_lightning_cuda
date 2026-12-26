# BF16 training is independent of the FP16/quantized inference backend.
set(RWKV_TRAINING_SOURCE_ROOT "${PROJECT_SOURCE_DIR}/src")
if(RWKV_GPU_BACKEND STREQUAL "HIP")
  set(RWKV_MODEL_TRAIN_DIR "${PROJECT_SOURCE_DIR}/hip/model_train/bf16")
  set(RWKV_KERNEL_DIR "${PROJECT_SOURCE_DIR}/hip/bf16")
  set(RWKV_TRAINING_GPU_SOURCES
    ${RWKV_KERNEL_DIR}/ops.hip
    ${RWKV_KERNEL_DIR}/backward_kernels.hip
    ${RWKV_KERNEL_DIR}/training_kernels.hip
    ${RWKV_MODEL_TRAIN_DIR}/block_forward.hip
    ${RWKV_MODEL_TRAIN_DIR}/block_backward.hip
    ${RWKV_MODEL_TRAIN_DIR}/model_forward.hip
    ${RWKV_KERNEL_DIR}/miss/training_kernels.hip
    ${RWKV_KERNEL_DIR}/nora/training_kernels.hip
    ${RWKV_KERNEL_DIR}/rwkv7_statepassing_clampw.hip
  )
else()
  set(RWKV_MODEL_TRAIN_DIR "${RWKV_TRAINING_SOURCE_ROOT}/model_train/bf16")
  set(RWKV_TRAINING_GPU_SOURCES
    ${RWKV_MODEL_TRAIN_DIR}/ops.cu
    ${RWKV_MODEL_TRAIN_DIR}/backward_kernels.cu
    ${RWKV_MODEL_TRAIN_DIR}/training_kernels.cu
    ${RWKV_MODEL_TRAIN_DIR}/adamw_exact.cu
    ${RWKV_MODEL_TRAIN_DIR}/full_kernels.cu
    ${RWKV_MODEL_TRAIN_DIR}/block_forward.cu
    ${RWKV_MODEL_TRAIN_DIR}/block_backward.cu
    ${RWKV_MODEL_TRAIN_DIR}/model_forward.cu
    ${RWKV_TRAINING_SOURCE_ROOT}/miss/training_kernels.cu
    ${RWKV_TRAINING_SOURCE_ROOT}/nora/training_kernels.cu
    ${PROJECT_SOURCE_DIR}/cuda/modeling_rwkv7/training/wkv/rwkv7_statepassing_clampw.cu
  )
  set_source_files_properties(
    ${RWKV_MODEL_TRAIN_DIR}/adamw_exact.cu
    PROPERTIES COMPILE_OPTIONS "$<$<COMPILE_LANGUAGE:CUDA>:--prec-div=true;--prec-sqrt=true;--ftz=false>"
  )
endif()

add_library(rwkv_bf16_training STATIC
  ${RWKV_TRAINING_GPU_SOURCES}
  executor.cpp
  executor_modules/activation_cache.cpp
  executor_modules/batch_decoder.cpp
  executor_modules/chunk_plan.cpp
  executor_modules/forward.cpp
  executor_modules/output_head.cpp
  executor_modules/prefix_tree.cpp
  executor_modules/profile.cpp
  executor_modules/tape.cpp
  executor_modules/window_backward.cpp
  executor_modules/workspace.cpp
  adapter_trainer.cpp
  adapter_checkpoint.cpp
  $<$<STREQUAL:${RWKV_GPU_BACKEND},CUDA>:full_trainer.cpp>
  ${RWKV_MODEL_TRAIN_DIR}/model_backward.cpp
  ${RWKV_TRAINING_SOURCE_ROOT}/io/bf16_model_loader.cpp
  ${RWKV_TRAINING_SOURCE_ROOT}/io/bf16_state.cpp
  ${RWKV_TRAINING_SOURCE_ROOT}/io/bf16_adapter_writer.cpp
  ${RWKV_TRAINING_SOURCE_ROOT}/io/pth_archive.cpp
  ${RWKV_TRAINING_SOURCE_ROOT}/io/pth_tensor.cpp
  ${RWKV_TRAINING_SOURCE_ROOT}/io/pth_writer.cpp
  ${RWKV_TRAINING_SOURCE_ROOT}/io/fingerprint.cpp
  ${RWKV_TRAINING_SOURCE_ROOT}/inference/rwkv_tokenizer.cpp
  ${RWKV_TRAINING_SOURCE_ROOT}/utils/tokenizer.cpp
  ${RWKV_MODEL_TRAIN_DIR}/rwkv7_statepassing_clampw.cpp
)
add_library(rwkv::training ALIAS rwkv_bf16_training)
target_include_directories(rwkv_bf16_training
  PUBLIC ${PROJECT_SOURCE_DIR}/include
  PRIVATE ${RWKV_TRAINING_SOURCE_ROOT} ${RWKV_TRAINING_SOURCE_ROOT}/utils
)
target_link_libraries(rwkv_bf16_training PUBLIC ${RWKV_JSON_TARGET} OpenSSL::Crypto)
if(RWKV_GPU_BACKEND STREQUAL "HIP")
  target_include_directories(rwkv_bf16_training PUBLIC ${PROJECT_SOURCE_DIR}/hip/include)
  target_compile_definitions(rwkv_bf16_training PUBLIC RWKV_USE_HIP)
  target_link_libraries(rwkv_bf16_training PUBLIC hip::host roc::hipblas roc::hipblaslt)
else()
  target_link_libraries(rwkv_bf16_training PUBLIC CUDA::cublas CUDA::cublasLt CUDA::cudart)
  set_property(TARGET rwkv_bf16_training PROPERTY CUDA_RUNTIME_LIBRARY Shared)
endif()
rwkv_optimize_backend_target(rwkv_bf16_training)

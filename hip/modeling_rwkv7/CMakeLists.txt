target_sources(rwkv7_fast_backend_core PRIVATE
  adapters/miss/miss_kernels.hip
  adapters/nora/nora_kernels.hip
  adapters/table.hip
  backend/lifecycle.hip
  forward/forward.hip
  kernels/linear/projection.hip
  kernels/mixing/sparse_ffn.hip
  kernels/mixing/time_channel_mix.hip
  kernels/normalization/layer_norm.hip
  kernels/tensor/elementwise.hip
  kernels/tensor/transform.hip
  kernels/wkv/rwkv7_wkv_fp16_v2.hip
  kernels/wkv/rwkv7_wkv_fp32_v2.hip
  linear/dispatch.hip
  mtp/attention.hip
  mtp/drafter.hip
  mtp/kernels.hip
  mtp/speculative_decode.hip
  mtp/weights.hip
  state/generation_state.hip
  weights/load.hip
)
target_include_directories(rwkv7_fast_backend_core PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include")

target_sources(rwkv7_fast_backend_core PRIVATE
  adapters/table.cu
  backend/lifecycle.cu
  forward/forward.cu
  mtp/attention.cu
  mtp/drafter.cu
  mtp/kernels.cu
  mtp/speculative_decode.cu
  mtp/weights.cu
  kernels/linear/projection.cu
  kernels/mixing/sparse_ffn.cu
  kernels/mixing/time_channel_mix.cu
  kernels/normalization/layer_norm.cu
  kernels/tensor/elementwise.cu
  kernels/tensor/transform.cu
  kernels/wkv/rwkv7_wkv_fp16_v2.cu
  kernels/wkv/rwkv7_wkv_fp32_v2.cu
  linear/dispatch.cu
  quantization/i8_pack.cu
  quantization/tuning.cu
  state/copy_slice.cu
  state/generation_state.cu
  weights/load.cu
)
target_include_directories(rwkv7_fast_backend_core PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include")

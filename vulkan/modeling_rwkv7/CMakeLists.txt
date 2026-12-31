set(_vk_root "${PROJECT_SOURCE_DIR}/vulkan")
set(_vk_spirv_dir "${CMAKE_CURRENT_BINARY_DIR}/spirv")
file(MAKE_DIRECTORY "${_vk_spirv_dir}")
set(_vk_spirv_outputs "")

function(_rwkv_vk_shader source_abs out_name target_env)
  set(_out "${_vk_spirv_dir}/${out_name}.spv.inc")
  set(_extra_deps "")
  if(out_name MATCHES "^asym_(linear|coop|sums|gemv|tiled)")
    list(APPEND _extra_deps "${_vk_root}/quant/shaders/asym_common.glsl")
  endif()
  if(out_name MATCHES "^(pack_gemm_f16|gemm_f16_nk_packed)$")
    list(APPEND _extra_deps "${CMAKE_CURRENT_SOURCE_DIR}/kernels/linear/shaders/fragment_offset.glsl")
  endif()
  if(out_name MATCHES "^gem[vm]_f16_nk_packed")
    list(APPEND _extra_deps "${CMAKE_CURRENT_SOURCE_DIR}/kernels/linear/shaders/packed_decode.glsl")
  endif()
  if(out_name MATCHES "^gemm_f16_cm2")
    list(APPEND _extra_deps "${CMAKE_CURRENT_SOURCE_DIR}/kernels/linear/shaders/cm2_product.glsl")
  endif()
  if(out_name MATCHES "^linear_wagv_rank_out_")
    list(APPEND _extra_deps "${CMAKE_CURRENT_SOURCE_DIR}/kernels/linear/shaders/rank_out_params.glsl")
  endif()
  if(out_name MATCHES "^add_layer_norm_")
    list(APPEND _extra_deps "${CMAKE_CURRENT_SOURCE_DIR}/kernels/normalization/shaders/residual.glsl")
  endif()
  add_custom_command(
    OUTPUT "${_out}"
    COMMAND "${GLSL_COMPILER}" --target-env=${target_env} -fshader-stage=comp -O -mfmt=num ${ARGN}
            "${source_abs}" -o "${_out}"
    DEPENDS "${source_abs}" ${_extra_deps}
    COMMENT "glslc ${out_name}"
  )
  list(APPEND _vk_spirv_outputs "${_out}")
  set(_vk_spirv_outputs "${_vk_spirv_outputs}" PARENT_SCOPE)
endfunction()

# Tensor / transform / elementwise / byte_fill
foreach(_s IN ITEMS
    byte_fill
    bf16_to_f16
    bf16_to_f16_transpose_rows
    f16_transpose
    emb_ln0_bf16_to_f16
    advance_i32
    advance_i32_indexed
    advance_i32_varlen
    gather_emb_f16
    rwkv7_elementwise
    f16_to_f32
    f16_to_f32_indexed)
  _rwkv_vk_shader("${CMAKE_CURRENT_SOURCE_DIR}/kernels/tensor/shaders/${_s}.comp" "${_s}" vulkan1.2)
endforeach()

# Normalization
foreach(_s IN ITEMS
    layer_norm_f16
    add_layer_norm_f16
    add_last_layer_norm_f16
    add_layer_norm_cmix_mix_f16
    add_layer_norm_tmix_mix6_f16)
  _rwkv_vk_shader("${CMAKE_CURRENT_SOURCE_DIR}/kernels/normalization/shaders/${_s}.comp" "${_s}" vulkan1.2)
endforeach()

_rwkv_vk_shader("${CMAKE_CURRENT_SOURCE_DIR}/kernels/normalization/shaders/add_layer_norm_cmix_mix_f16.comp"
    add_layer_norm_cmix_mix_f16_dense vulkan1.2 -DDENSE_ROWS)
_rwkv_vk_shader("${CMAKE_CURRENT_SOURCE_DIR}/kernels/normalization/shaders/add_layer_norm_cmix_mix_f16.comp"
    add_layer_norm_cmix_mix_f16_indexed vulkan1.2 -DDENSE_ROWS -DINDEXED)
_rwkv_vk_shader("${CMAKE_CURRENT_SOURCE_DIR}/kernels/normalization/shaders/add_layer_norm_tmix_mix6_f16.comp"
    add_layer_norm_tmix_mix6_f16_dense vulkan1.2 -DDENSE_ROWS)

_rwkv_vk_shader("${CMAKE_CURRENT_SOURCE_DIR}/kernels/normalization/shaders/add_layer_norm_tmix_mix6_f16.comp"
    add_layer_norm_tmix_mix6_f16_prefetch vulkan1.2 -DDENSE_ROWS -DPREFETCH_4096)

# Keep sequential W8 decode reductions separate from ordinary FP16 shaders.
foreach(_s IN ITEMS add_layer_norm_cmix_mix_f16 add_layer_norm_tmix_mix6_f16)
  _rwkv_vk_shader("${CMAKE_CURRENT_SOURCE_DIR}/kernels/normalization/shaders/${_s}.comp"
                  "${_s}_w8" vulkan1.2 -DW8_DECODE_RESIDUAL)
endforeach()

# Mixing & sparse FFN
foreach(_s IN ITEMS
    tmix_mix6
    tmix_kk_a_gate
    tmix_lnx_rkvres_xg
    tmix_vres_gate
    cmix_mix
    tmix_mix6_indexed
    tmix_mix6_varlen
    cmix_mix_varlen
    update_shift_state_varlen
    cmix_sparse_down
    cmix_sparse_down_t512
    cmix_sparse_down_partials
    cmix_sparse_sum_w8
    cmix_sparse_w8_rows
    cmix_sparse_sum_tiles
    cmix_sparse_sum64
    cmix_sparse_adapter)
  _rwkv_vk_shader("${CMAKE_CURRENT_SOURCE_DIR}/kernels/mixing/shaders/${_s}.comp" "${_s}" vulkan1.2)
endforeach()

_rwkv_vk_shader("${CMAKE_CURRENT_SOURCE_DIR}/kernels/mixing/shaders/cmix_sparse_down_partials.comp"
                cmix_sparse_down_w8 vulkan1.2 -DW8A16)
_rwkv_vk_shader("${CMAKE_CURRENT_SOURCE_DIR}/kernels/mixing/shaders/cmix_sparse_down_partials.comp"
                cmix_sparse_down_w8_wide vulkan1.2 -DW8A16 -DWIDE)
_rwkv_vk_shader("${CMAKE_CURRENT_SOURCE_DIR}/kernels/linear/shaders/gemv_f16_kn_compact.comp"
                cmix_sparse_down_compact vulkan1.2 -DSPARSE_PREACT)

# WKV7 FP16 v2 & FP32 v2
foreach(_s IN ITEMS rwkv7_wkv_fp16_v2 rwkv7_wkv_fp16_one_fused rwkv7_wkv_fp32_v2)
  _rwkv_vk_shader("${CMAKE_CURRENT_SOURCE_DIR}/kernels/wkv/shaders/${_s}.comp" "${_s}" vulkan1.2)
endforeach()

_rwkv_vk_shader("${CMAKE_CURRENT_SOURCE_DIR}/kernels/wkv/shaders/rwkv7_wkv_fp16_one_fused.comp"
                rwkv7_wkv_fp16_one_fused_push vulkan1.2 -DDIRECT_PARAMS)
_rwkv_vk_shader("${CMAKE_CURRENT_SOURCE_DIR}/kernels/wkv/shaders/rwkv7_wkv_fp16_one_fused.comp"
                rwkv7_wkv_fp16_one_fused_packed vulkan1.2 -DDIRECT_PARAMS -DPACKED_COEFFS)
_rwkv_vk_shader("${CMAKE_CURRENT_SOURCE_DIR}/kernels/wkv/shaders/rwkv7_wkv_fp16_one_fused.comp"
                rwkv7_wkv_fp16_one_fused_column vulkan1.2 -DDIRECT_PARAMS -DCOLUMN_STATE)
_rwkv_vk_shader("${CMAKE_CURRENT_SOURCE_DIR}/kernels/wkv/shaders/rwkv7_wkv_fp16_one_fused.comp"
                rwkv7_wkv_fp16_one_fused_pair vulkan1.2 -DDIRECT_PARAMS -DPAIR_STATE)
_rwkv_vk_shader("${CMAKE_CURRENT_SOURCE_DIR}/kernels/wkv/shaders/rwkv7_wkv_fp16_one_fused.comp"
                rwkv7_wkv_fp16_one_fused_pair8 vulkan1.2 -DDIRECT_PARAMS -DPAIR_STATE -DHEADS_PER_WG=8)
_rwkv_vk_shader("${CMAKE_CURRENT_SOURCE_DIR}/kernels/wkv/shaders/rwkv7_wkv_fp16_one_fused.comp"
                rwkv7_wkv_fp16_one_fused_column4 vulkan1.2 -DDIRECT_PARAMS -DCOLUMN_STATE -DHEADS_PER_WG=4)

# Linear / GEMM / GEMV
_rwkv_vk_shader("${CMAKE_CURRENT_SOURCE_DIR}/kernels/linear/shaders/linear_wagv_rank_out_rows.comp"
                linear_wagv_rank_out_rows vulkan1.2 -DDIRECT_PARAMS)
_rwkv_vk_shader("${CMAKE_CURRENT_SOURCE_DIR}/kernels/linear/shaders/linear_wagv_tiled.comp"
                linear_wagv_rank_in_tiled vulkan1.2)
_rwkv_vk_shader("${CMAKE_CURRENT_SOURCE_DIR}/kernels/linear/shaders/linear_wagv_tiled.comp"
                linear_wagv_rank_out_tiled vulkan1.2 -DRANK_OUT)
_rwkv_vk_shader("${CMAKE_CURRENT_SOURCE_DIR}/kernels/linear/shaders/linear_wagv_rank_out_f16.comp"
                linear_wagv_rank_out_f16_push vulkan1.2 -DDIRECT_PARAMS)
_rwkv_vk_shader("${CMAKE_CURRENT_SOURCE_DIR}/kernels/linear/shaders/linear_wagv_rank_out_f16.comp"
                linear_wagv_rank_out_wide vulkan1.2 -DDIRECT_PARAMS -DWIDE_COLUMNS)
_rwkv_vk_shader("${CMAKE_CURRENT_SOURCE_DIR}/kernels/linear/shaders/linear_wagv_rank_out_f16.comp"
                linear_wagv_rank_out_b8 vulkan1.2 -DDIRECT_PARAMS -DWIDE_COLUMNS -DBATCH8)
_rwkv_vk_shader("${CMAKE_CURRENT_SOURCE_DIR}/kernels/linear/shaders/linear_wagv_rank_in_f16.comp"
                linear_wagv_rank_in_b8 vulkan1.2 -DBATCH8)
# Aligned NK, one or three projections. Two 16-column fragments per wave.
foreach(_rows IN ITEMS 16 32 64)
  if(_rows EQUAL 16)
    set(_threads 64)
  else()
    set(_threads 128)
  endif()
  _rwkv_vk_shader("${CMAKE_CURRENT_SOURCE_DIR}/kernels/linear/shaders/gemm_f16_coop_staged.comp"
                  gemm_f16_coop_staged_${_rows}x64 vulkan1.2 -DRKV -DBM=${_rows} -DBN=64 -DWG=${_threads})
endforeach()
# Tier 2 uses SPIR-V 1.5 so Vulkan 1.2 devices with subgroup size control
# can run the same cooperative shaders. CM2 stays on SPIR-V 1.6.
foreach(_s IN ITEMS
    gemm_f16_coop_staged
    gemm_f16_coop_nt
    gemm_f16_coop_nn
    gemm_f16_coop_nn_offsets
    gemm_f16_coop_nt_64x128
    gemm_f16_coop_nn_64x128
    gemm_f16_coop_nt_128
    gemm_f16_coop_nn_128
    linear_wagv_rank_in_coop
    linear_wagv_rank_out_coop
    gemm_f16_coop_nt_3way)
  _rwkv_vk_shader("${CMAKE_CURRENT_SOURCE_DIR}/kernels/linear/shaders/${_s}.comp" "${_s}" vulkan1.2)
endforeach()
_rwkv_vk_shader("${CMAKE_CURRENT_SOURCE_DIR}/kernels/linear/shaders/pack_gemv_f16.comp"
                pack_gemm_f16 vulkan1.3 -DCOOP_PACK)
_rwkv_vk_shader("${CMAKE_CURRENT_SOURCE_DIR}/kernels/linear/shaders/gemm_f16_nk_packed.comp"
                gemm_f16_nk_packed vulkan1.3)
_rwkv_vk_shader("${CMAKE_CURRENT_SOURCE_DIR}/kernels/linear/shaders/gemm_f16_coop_nn_offsets.comp"
                gemm_f16_coop_nn_offsets_32 vulkan1.2 -DTWO_ROW_TILES)
_rwkv_vk_shader("${CMAKE_CURRENT_SOURCE_DIR}/kernels/linear/shaders/ffn_value_offsets.comp"
                ffn_value_offsets_32 vulkan1.2 -DTWO_ROW_TILES)

# Every aligned kernel loads whole weight tiles. CLIP_ROWS also permits
# a partial row tile. The host preserves 64-wide logical K partitions.
macro(_rwkv_aligned_cm2 name bm bn bk)
  if("${name}" MATCHES "^3way_")
    set(_cm2_source gemm_f16_cm2_3way.comp)
  else()
    set(_cm2_source gemm_f16_cm2.comp)
  endif()
  _rwkv_vk_shader("${CMAKE_CURRENT_SOURCE_DIR}/kernels/linear/shaders/${_cm2_source}"
                  gemm_f16_cm2_aligned_${name} vulkan1.3 -DBM=${bm} -DBN=${bn} -DBK=${bk}
                  -DWG=256 -DLOCAL_K_TILES -DALIGNED_TILES ${ARGN})
endmacro()
_rwkv_aligned_cm2(3way_32x64 32 64 128 -DCLIP_ROWS)
_rwkv_aligned_cm2(3way_64x64_t 64 64 128 -DCLIP_ROWS -DTRANSPOSE_PRODUCT)
_rwkv_aligned_cm2(64x64_bk64 64 64 64 -DCLIP_ROWS)
_rwkv_aligned_cm2(128x128 128 128 64)
_rwkv_aligned_cm2(128x128_t 128 128 64 -DCLIP_ROWS -DTRANSPOSE_PRODUCT)
_rwkv_aligned_cm2(128x192 128 192 64)
_rwkv_aligned_cm2(128x192_t 128 192 64 -DCLIP_ROWS -DTRANSPOSE_PRODUCT)
_rwkv_aligned_cm2(128x96_clip 128 96 64 -DCLIP_ROWS -DHEAD_COLUMN_BAND)
_rwkv_aligned_cm2(64x96 64 96 128 -DCLIP_ROWS)
_rwkv_aligned_cm2(32x64 32 64 128 -DCLIP_ROWS)
_rwkv_aligned_cm2(64x64_t 64 64 128 -DCLIP_ROWS -DTRANSPOSE_PRODUCT)
_rwkv_aligned_cm2(128x96 128 96 64)
_rwkv_aligned_cm2(64x128_bk128 64 128 128)
_rwkv_aligned_cm2(64x64 64 64 128)
_rwkv_aligned_cm2(96x128_t 96 128 64 -DCLIP_ROWS -DTRANSPOSE_PRODUCT)
_rwkv_aligned_cm2(3way_128x128_t 128 128 64 -DCLIP_ROWS -DTRANSPOSE_PRODUCT)
_rwkv_aligned_cm2(3way_128x96 128 96 64)
_rwkv_aligned_cm2(3way_96x128_t 96 128 64 -DCLIP_ROWS -DTRANSPOSE_PRODUCT)

_rwkv_vk_shader("${CMAKE_CURRENT_SOURCE_DIR}/kernels/linear/shaders/gemm_f16_cm2.comp" gemm_f16_cm2_32x64 vulkan1.3 -DBM=32 -DBN=64 -DBK=64 -DWG=128)
_rwkv_vk_shader("${CMAKE_CURRENT_SOURCE_DIR}/kernels/linear/shaders/gemm_f16_cm2.comp" gemm_f16_cm2_32x96_bk128 vulkan1.3 -DBM=32 -DBN=96 -DBK=128 -DWG=256 -DLOCAL_K_TILES)
_rwkv_vk_shader("${CMAKE_CURRENT_SOURCE_DIR}/kernels/linear/shaders/gemm_f16_cm2.comp" gemm_f16_cm2_32x128 vulkan1.3 -DBM=32 -DBN=128 -DBK=64 -DWG=256)
_rwkv_vk_shader("${CMAKE_CURRENT_SOURCE_DIR}/kernels/linear/shaders/gemm_f16_cm2.comp" gemm_f16_cm2_64x64 vulkan1.3 -DBM=64 -DBN=64 -DBK=64 -DWG=128)
_rwkv_vk_shader("${CMAKE_CURRENT_SOURCE_DIR}/kernels/linear/shaders/gemm_f16_cm2.comp" gemm_f16_cm2_64x128 vulkan1.3 -DBM=64 -DBN=128 -DBK=64 -DWG=256)
_rwkv_vk_shader("${CMAKE_CURRENT_SOURCE_DIR}/kernels/linear/shaders/gemm_f16_cm2.comp" gemm_f16_cm2_128x64 vulkan1.3 -DBM=128 -DBN=64 -DBK=64 -DWG=256)
_rwkv_vk_shader("${CMAKE_CURRENT_SOURCE_DIR}/kernels/linear/shaders/gemm_f16_cm2.comp" gemm_f16_cm2_64x64_bk128 vulkan1.3 -DBM=64 -DBN=64 -DBK=128 -DWG=256 -DLOCAL_K_TILES)
_rwkv_vk_shader("${CMAKE_CURRENT_SOURCE_DIR}/kernels/linear/shaders/gemm_f16_cm2.comp" gemm_f16_cm2_64x96_bk128 vulkan1.3 -DBM=64 -DBN=96 -DBK=128 -DWG=256 -DLOCAL_K_TILES)
_rwkv_vk_shader("${CMAKE_CURRENT_SOURCE_DIR}/kernels/linear/shaders/gemm_f16_cm2.comp" gemm_f16_cm2_64x96_value_t vulkan1.3 -DBM=64 -DBN=96 -DBK=128 -DWG=256 -DLOCAL_K_TILES -DFIXED_FFN_VALUE_SPLITS=1 -DSHIFT_VALUE_TAIL -DTRANSPOSE_PRODUCT)
_rwkv_vk_shader("${CMAKE_CURRENT_SOURCE_DIR}/kernels/linear/shaders/gemm_f16_cm2.comp" gemm_f16_cm2_64x96_value_split_t vulkan1.3 -DBM=64 -DBN=96 -DBK=128 -DWG=256 -DLOCAL_K_TILES -DFIXED_FFN_VALUE_SPLITS=2 -DSHIFT_VALUE_TAIL -DTRANSPOSE_PRODUCT)
_rwkv_vk_shader("${CMAKE_CURRENT_SOURCE_DIR}/kernels/linear/shaders/gemm_f16_cm2.comp" gemm_f16_cm2_96x64_bk128 vulkan1.3 -DBM=96 -DBN=64 -DBK=128 -DWG=256 -DLOCAL_K_TILES)
_rwkv_vk_shader("${CMAKE_CURRENT_SOURCE_DIR}/kernels/linear/shaders/gemm_f16_cm2.comp" gemm_f16_cm2_96x64_value vulkan1.3 -DBM=96 -DBN=64 -DBK=128 -DWG=256 -DLOCAL_K_TILES -DSLICE_VALUE_WEIGHT)
_rwkv_vk_shader("${CMAKE_CURRENT_SOURCE_DIR}/kernels/linear/shaders/gemm_f16_cm2.comp" gemm_f16_cm2_96x64_value_full vulkan1.3 -DBM=96 -DBN=64 -DBK=128 -DWG=256 -DLOCAL_K_TILES -DSLICE_VALUE_WEIGHT -DFIXED_FFN_VALUE_SPLITS=1 -DFULL_VALUE_WEIGHT)
_rwkv_vk_shader("${CMAKE_CURRENT_SOURCE_DIR}/kernels/linear/shaders/gemm_f16_cm2.comp" gemm_f16_cm2_96x64_value_split_t vulkan1.3 -DBM=96 -DBN=64 -DBK=128 -DWG=256 -DLOCAL_K_TILES -DFIXED_FFN_VALUE_SPLITS=2 -DFULL_VALUE_WEIGHT -DTRANSPOSE_PRODUCT)
_rwkv_vk_shader("${CMAKE_CURRENT_SOURCE_DIR}/kernels/linear/shaders/gemm_f16_cm2.comp" gemm_f16_cm2_96x96 vulkan1.3 -DBM=96 -DBN=96 -DBK=64 -DWG=256 -DLOCAL_K_TILES)
_rwkv_vk_shader("${CMAKE_CURRENT_SOURCE_DIR}/kernels/linear/shaders/gemm_f16_cm2.comp" gemm_f16_cm2_128x96 vulkan1.3 -DBM=128 -DBN=96 -DBK=64 -DWG=256 -DLOCAL_K_TILES)
_rwkv_vk_shader("${CMAKE_CURRENT_SOURCE_DIR}/kernels/linear/shaders/gemm_f16_cm2.comp" gemm_f16_cm2_160x96 vulkan1.3 -DBM=160 -DBN=96 -DBK=64 -DWG=256 -DLOCAL_K_TILES)
_rwkv_vk_shader("${CMAKE_CURRENT_SOURCE_DIR}/kernels/linear/shaders/gemm_f16_cm2.comp" gemm_f16_cm2_32x128_bk128 vulkan1.3 -DBM=32 -DBN=128 -DBK=128 -DWG=256 -DLOCAL_K_TILES)
_rwkv_vk_shader("${CMAKE_CURRENT_SOURCE_DIR}/kernels/linear/shaders/gemm_f16_cm2.comp" gemm_f16_cm2_32x128_value vulkan1.3 -DBM=32 -DBN=128 -DBK=128 -DWG=256 -DLOCAL_K_TILES -DSLICE_VALUE_WEIGHT -DFIXED_FFN_VALUE_SPLITS=1 -DFULL_VALUE_WEIGHT)
_rwkv_vk_shader("${CMAKE_CURRENT_SOURCE_DIR}/kernels/linear/shaders/gemm_f16_cm2.comp" gemm_f16_cm2_96x128_head vulkan1.3 -DBM=96 -DBN=128 -DBK=64 -DWG=256 -DLOCAL_K_TILES -DHEAD_COLUMN_BAND)
_rwkv_vk_shader("${CMAKE_CURRENT_SOURCE_DIR}/kernels/linear/shaders/gemm_f16_cm2.comp" gemm_f16_cm2_128x96_value_split_t vulkan1.3 -DBM=128 -DBN=96 -DBK=64 -DWG=256 -DLOCAL_K_TILES -DFIXED_FFN_VALUE_SPLITS=2 -DTRANSPOSE_PRODUCT)
_rwkv_vk_shader("${CMAKE_CURRENT_SOURCE_DIR}/kernels/linear/shaders/gemm_f16_cm2.comp" gemm_f16_cm2_192x96_key vulkan1.3 -DBM=192 -DBN=96 -DBK=64 -DWG=256 -DLOCAL_K_TILES -DFIXED_FFN_KEY)
_rwkv_vk_shader("${CMAKE_CURRENT_SOURCE_DIR}/kernels/linear/shaders/gemm_f16_cm2.comp" gemm_f16_cm2_224x96_key vulkan1.3 -DBM=224 -DBN=96 -DBK=64 -DWG=256 -DFIXED_FFN_KEY)
_rwkv_vk_shader("${CMAKE_CURRENT_SOURCE_DIR}/kernels/linear/shaders/gemm_f16_cm2.comp" gemm_f16_cm2_128x192_key vulkan1.3 -DBM=128 -DBN=192 -DBK=64 -DWG=256 -DLOCAL_K_TILES -DFIXED_FFN_KEY)
_rwkv_vk_shader("${CMAKE_CURRENT_SOURCE_DIR}/kernels/linear/shaders/gemm_f16_cm2.comp" gemm_f16_cm2_128x128 vulkan1.3 -DBM=128 -DBN=128 -DBK=64 -DWG=256)
_rwkv_vk_shader("${CMAKE_CURRENT_SOURCE_DIR}/kernels/linear/shaders/gemm_f16_cm2.comp" gemm_f16_cm2_128x128_bk32 vulkan1.3 -DBM=128 -DBN=128 -DBK=32 -DWG=128)
_rwkv_vk_shader("${CMAKE_CURRENT_SOURCE_DIR}/kernels/linear/shaders/gemm_f16_cm2_3way.comp" gemm_f16_cm2_3way_32x64 vulkan1.3 -DBM=32 -DBN=64 -DBK=64 -DWG=128)
_rwkv_vk_shader("${CMAKE_CURRENT_SOURCE_DIR}/kernels/linear/shaders/gemm_f16_cm2_3way.comp" gemm_f16_cm2_3way_32x96_bk128 vulkan1.3 -DBM=32 -DBN=96 -DBK=128 -DWG=256 -DLOCAL_K_TILES)
_rwkv_vk_shader("${CMAKE_CURRENT_SOURCE_DIR}/kernels/linear/shaders/gemm_f16_cm2_3way.comp" gemm_f16_cm2_3way_32x128 vulkan1.3 -DBM=32 -DBN=128 -DBK=64 -DWG=256)
_rwkv_vk_shader("${CMAKE_CURRENT_SOURCE_DIR}/kernels/linear/shaders/gemm_f16_cm2_3way.comp" gemm_f16_cm2_3way_64x64 vulkan1.3 -DBM=64 -DBN=64 -DBK=64 -DWG=128)
_rwkv_vk_shader("${CMAKE_CURRENT_SOURCE_DIR}/kernels/linear/shaders/gemm_f16_cm2_3way.comp" gemm_f16_cm2_3way_64x128 vulkan1.3 -DBM=64 -DBN=128 -DBK=64 -DWG=256)
_rwkv_vk_shader("${CMAKE_CURRENT_SOURCE_DIR}/kernels/linear/shaders/gemm_f16_cm2_3way.comp" gemm_f16_cm2_3way_64x96 vulkan1.3 -DBM=64 -DBN=96 -DBK=128 -DWG=256 -DLOCAL_K_TILES)
_rwkv_vk_shader("${CMAKE_CURRENT_SOURCE_DIR}/kernels/linear/shaders/gemm_f16_cm2_3way.comp" gemm_f16_cm2_3way_96x96 vulkan1.3 -DBM=96 -DBN=96 -DBK=64 -DWG=256 -DLOCAL_K_TILES)
_rwkv_vk_shader("${CMAKE_CURRENT_SOURCE_DIR}/kernels/linear/shaders/gemm_f16_cm2_3way.comp" gemm_f16_cm2_3way_128x96 vulkan1.3 -DBM=128 -DBN=96 -DBK=64 -DWG=256 -DLOCAL_K_TILES)
_rwkv_vk_shader("${CMAKE_CURRENT_SOURCE_DIR}/kernels/linear/shaders/gemm_f16_cm2_3way.comp" gemm_f16_cm2_3way_96x160 vulkan1.3 -DBM=96 -DBN=160 -DBK=64 -DWG=256 -DLOCAL_K_TILES)
_rwkv_vk_shader("${CMAKE_CURRENT_SOURCE_DIR}/kernels/linear/shaders/gemm_f16_cm2_3way.comp" gemm_f16_cm2_3way_160x96 vulkan1.3 -DBM=160 -DBN=96 -DBK=64 -DWG=256 -DLOCAL_K_TILES -DTRANSPOSE_PRODUCT)
_rwkv_vk_shader("${CMAKE_CURRENT_SOURCE_DIR}/kernels/linear/shaders/gemm_f16_cm2_3way.comp" gemm_f16_cm2_3way_128x160 vulkan1.3 -DBM=128 -DBN=160 -DBK=64 -DWG=256 -DLOCAL_K_TILES -DFIXED_RKV_4096 -DTRANSPOSE_PRODUCT)
_rwkv_vk_shader("${CMAKE_CURRENT_SOURCE_DIR}/kernels/linear/shaders/gemm_f16_cm2_3way.comp" gemm_f16_cm2_3way_128x128 vulkan1.3 -DBM=128 -DBN=128 -DBK=64 -DWG=256)
_rwkv_vk_shader("${CMAKE_CURRENT_SOURCE_DIR}/kernels/linear/shaders/linear_wagv_rank_in_cm2.comp" linear_wagv_rank_in_cm2 vulkan1.3 -DBM=32 -DBN=32 -DBK=64 -DWG=128)
_rwkv_vk_shader("${CMAKE_CURRENT_SOURCE_DIR}/kernels/linear/shaders/linear_wagv_rank_in_cm2.comp" linear_wagv_rank_in_cm2_bk128 vulkan1.3 -DBM=32 -DBN=64 -DBK=128 -DWG=256 -DFIXED_INNER=4096)
_rwkv_vk_shader("${CMAKE_CURRENT_SOURCE_DIR}/kernels/linear/shaders/linear_wagv_rank_in_cm2.comp"
                linear_wagv_rank_in_cm2_wide vulkan1.3 -DBM=32 -DBN=64 -DBK=128 -DWG=256)
_rwkv_vk_shader("${CMAKE_CURRENT_SOURCE_DIR}/kernels/linear/shaders/linear_wagv_rank_in_cm2.comp"
                linear_wagv_rank_in_cm2_tall vulkan1.3 -DBM=64 -DBN=32 -DBK=64 -DWG=128)
_rwkv_vk_shader("${CMAKE_CURRENT_SOURCE_DIR}/kernels/linear/shaders/linear_wagv_rank_in_split.comp"
                linear_wagv_rank_in_split vulkan1.2)
_rwkv_vk_shader("${CMAKE_CURRENT_SOURCE_DIR}/kernels/linear/shaders/linear_wagv_rank_out_small.comp"
                linear_wagv_rank_out_small vulkan1.2)
_rwkv_vk_shader("${CMAKE_CURRENT_SOURCE_DIR}/kernels/linear/shaders/linear_wagv_rank_out_small.comp"
                linear_wagv_rank_out_small_fixed vulkan1.2 -DFIXED_RANKS)
_rwkv_vk_shader("${CMAKE_CURRENT_SOURCE_DIR}/kernels/linear/shaders/linear_wagv_rank_out_cm2.comp" linear_wagv_rank_out_cm2_32x64 vulkan1.3 -DBM=32 -DBN=64 -DBK=32 -DWG=128)
_rwkv_vk_shader("${CMAKE_CURRENT_SOURCE_DIR}/kernels/linear/shaders/linear_wagv_rank_out_cm2.comp" linear_wagv_rank_out_cm2_32x64_push vulkan1.3 -DBM=32 -DBN=64 -DBK=32 -DWG=128 -DDIRECT_PARAMS)
_rwkv_vk_shader("${CMAKE_CURRENT_SOURCE_DIR}/kernels/linear/shaders/linear_wagv_rank_out_cm2.comp" linear_wagv_rank_out_cm2_32x64_gate480 vulkan1.3 -DBM=32 -DBN=64 -DBK=128 -DWG=128 -DDIRECT_PARAMS -DGATE_480)
_rwkv_vk_shader("${CMAKE_CURRENT_SOURCE_DIR}/kernels/linear/shaders/linear_wagv_rank_out_coop.comp"
                linear_wagv_rank_out_coop_push vulkan1.2 -DDIRECT_PARAMS)
foreach(_s IN ITEMS
    pack_gemv_f16
    gemv_f16_nk_packed
    gemv_f16_nk
    gemv_f16_nk_3way
    gemv_f16_kn
    gemv_f16_kn_compact
    ffn_value_offsets
    gemv_f16_reduce
    gemv_f16_reduce_3way
    gemm_f16_tiled
    linear_t_act_f16
    linear_wagv_rank_in_f16
    linear_wagv_rank_out_f16
    linear_wagv_rank_in_reduce
    act_f16)
  _rwkv_vk_shader("${CMAKE_CURRENT_SOURCE_DIR}/kernels/linear/shaders/${_s}.comp" "${_s}" vulkan1.2)
endforeach()
_rwkv_vk_shader("${CMAKE_CURRENT_SOURCE_DIR}/kernels/linear/shaders/gemm_f16_tiled.comp"
                gemm_f16_tiled_16x64 vulkan1.2 -DBM=16)
_rwkv_vk_shader("${CMAKE_CURRENT_SOURCE_DIR}/kernels/linear/shaders/gemm_f16_tiled.comp"
                gemm_f16_tiled_32x64 vulkan1.2 -DBM=32)

# State device copy
_rwkv_vk_shader("${CMAKE_CURRENT_SOURCE_DIR}/state/shaders/device_copies.comp" device_copies vulkan1.2)

# Quantization (W8A16 + SB6 W4/W6)
foreach(_s IN ITEMS
    w8a16_gemv
    w8a16_gemv_3way
    w8a16_gemm
    w8a16_dequant_nk
    w8a16_scale_f32_to_f16
    quant_reduce
    asym_gather_rows
    asym_sums
    asym_gemv
    asym_linear)
  _rwkv_vk_shader("${_vk_root}/quant/shaders/${_s}.comp" "${_s}" vulkan1.2)
endforeach()
_rwkv_vk_shader("${_vk_root}/quant/shaders/asym_linear.comp" asym_linear_soft vulkan1.2 -DSOFTWARE)
_rwkv_vk_shader("${_vk_root}/quant/shaders/quant_reduce.comp" asym_reduce vulkan1.2 -DRKV -DSB6)
foreach(_rows IN ITEMS 16 32 64)
  _rwkv_vk_shader("${_vk_root}/quant/shaders/asym_tiled.comp" asym_tiled${_rows} vulkan1.2 -DBM=${_rows})
endforeach()
set(_asym_coop "${_vk_root}/quant/shaders/asym_gemm_coop.comp")
_rwkv_vk_shader("${_asym_coop}" asym_coop16 vulkan1.2 -DBM=16 -DBN=64 -DWG=128 -DDEPTH=4)
_rwkv_vk_shader("${_asym_coop}" asym_coop32 vulkan1.2 -DBM=32 -DBN=64 -DWG=128 -DDEPTH=4)
_rwkv_vk_shader("${_asym_coop}" asym_coop64 vulkan1.2 -DBM=64 -DBN=64 -DWG=256 -DDEPTH=4)
_rwkv_vk_shader("${_asym_coop}" asym_coop128 vulkan1.2 -DBM=128 -DBN=128 -DWG=256 -DDEPTH=2)
_rwkv_vk_shader("${_vk_root}/quant/shaders/w8a16_gemv.comp" w8a16_gemv_four_cols vulkan1.2 -DCOLS=4)
_rwkv_vk_shader("${_vk_root}/quant/shaders/w8a16_gemm.comp" w8a16_gemm_16x64 vulkan1.2 -DBM=16)
_rwkv_vk_shader("${_vk_root}/quant/shaders/w8a16_gemm.comp" w8a16_gemm_32x64 vulkan1.2 -DBM=32)
_rwkv_vk_shader("${_vk_root}/quant/shaders/quant_reduce.comp" quant_reduce_rkv vulkan1.2 -DRKV)
_rwkv_vk_shader("${_vk_root}/quant/shaders/w8a16_blocked.comp" w8a16_blocked_8 vulkan1.2 -DGEMV)
_rwkv_vk_shader("${_vk_root}/quant/shaders/w8a16_blocked.comp" w8a16_blocked_12 vulkan1.2 -DBM=12 -DTM=6 -DTN=2 -DBK=8)
_rwkv_vk_shader("${_vk_root}/quant/shaders/w8a16_blocked.comp" w8a16_blocked_16 vulkan1.2 -DBM=16 -DTM=4 -DTN=4 -DBK=16)
_rwkv_vk_shader("${_vk_root}/quant/shaders/w8a16_blocked.comp" w8a16_blocked_24 vulkan1.2 -DBM=24 -DTM=6 -DTN=4 -DBK=8)
_rwkv_vk_shader("${_vk_root}/quant/shaders/w8a16_blocked.comp" w8a16_blocked_32 vulkan1.2 -DBM=32 -DTM=8 -DTN=4 -DBK=8)
_rwkv_vk_shader("${_vk_root}/quant/shaders/w8a16_blocked.comp" w8a16_blocked_40 vulkan1.2 -DBM=40 -DTM=5 -DTN=4 -DBK=16)
_rwkv_vk_shader("${_vk_root}/quant/shaders/w8a16_blocked.comp" w8a16_blocked_48 vulkan1.2 -DBM=48 -DTM=6 -DTN=4 -DBK=8)
set(_blocked64 "${_vk_root}/quant/shaders/w8a16_blocked.comp")
set(_tile64 -DBM=64 -DTM=8 -DTN=4 -DBK=8)
_rwkv_vk_shader("${_blocked64}" w8a16_blocked_64 vulkan1.2 ${_tile64})

# Keep source builds usable with older Vulkan SDKs. Probe the actual
# target and GLSL extension, including when cross-compiling.
file(WRITE "${_vk_spirv_dir}/probe14.comp"
     "#version 460\n#extension GL_EXT_expect_assume : require\nlayout(local_size_x=1) in; void main(){assumeEXT(gl_WorkGroupID.x < 65536);}")
execute_process(COMMAND "${GLSL_COMPILER}" --target-env=vulkan1.4 -O
                "${_vk_spirv_dir}/probe14.comp" -o "${_vk_spirv_dir}/probe14.spv"
                RESULT_VARIABLE _vk14_result ERROR_QUIET)
if(_vk14_result EQUAL 0)
  _rwkv_vk_shader("${_blocked64}" w8a16_blocked_64_vk14 vulkan1.4 ${_tile64} -DFULL_TILE)
  target_compile_definitions(rwkv7_fast_backend_core PRIVATE RWKV_VK14_SHADERS)
else()
  message(STATUS "glslc lacks Vulkan 1.4 shader support, using Vulkan 1.2 Tier 3 shaders")
endif()
foreach(_s IN ITEMS
    w8a16_gemm_coop
    w8a16_gemm_coop_small
    w8a16_gemm_coop_narrow
    w8a16_gemm_coop_64x64
    w8a16_gemm_coop_3way)
  _rwkv_vk_shader("${_vk_root}/quant/shaders/${_s}.comp" "${_s}" vulkan1.2)
endforeach()
set(_w8_wide "${_vk_root}/quant/shaders/w8a16_gemm_coop_wide.comp")
_rwkv_vk_shader("${_w8_wide}" w8a16_wide16 vulkan1.2 -DBM=16 -DBN=64 -DWG=64)
_rwkv_vk_shader("${_w8_wide}" w8a16_wide32 vulkan1.2 -DBM=32 -DBN=64 -DWG=128)
_rwkv_vk_shader("${_w8_wide}" w8a16_square64 vulkan1.2 -DBM=64 -DBN=64 -DWG=128 -DPREFETCH_DEPTH=6)
_rwkv_vk_shader("${_w8_wide}" w8a16_wide64 vulkan1.2 -DBM=64 -DBN=128 -DWG=256)
_rwkv_vk_shader("${_w8_wide}" w8a16_wide128 vulkan1.2 -DBM=128 -DBN=128 -DWG=256)
_rwkv_vk_shader("${_w8_wide}" w8a16_wide96 vulkan1.2 -DBM=96 -DBN=64 -DWG=128)
_rwkv_vk_shader("${_vk_root}/quant/shaders/w8a16_gemm_coop_narrow.comp" w8a16_gemm_coop_bands vulkan1.2 -DDOUBLE_ROWS)
_rwkv_vk_shader("${_vk_root}/quant/shaders/w8a16_gemm_coop_narrow.comp" w8a16_gemm_coop_bands_3way vulkan1.2 -DDOUBLE_ROWS -DRKV)
_rwkv_vk_shader("${_vk_root}/quant/shaders/w8a16_gemm_coop_narrow.comp" w8a16_gemm_coop_16x32 vulkan1.2 -DTWO_SUBGROUPS)
_rwkv_vk_shader("${_vk_root}/quant/shaders/w8a16_gemm_coop_narrow.comp" w8a16_gemm_coop_16x32_3way vulkan1.2 -DTWO_SUBGROUPS -DRKV)
_rwkv_vk_shader("${_vk_root}/quant/shaders/w8a16_gemm_coop_narrow.comp" w8a16_gemm_coop_narrow_3way vulkan1.2 -DRKV)
_rwkv_vk_shader("${_vk_root}/quant/shaders/w8a16_gemm_coop_narrow.comp" w8a16_gemm_coop_16x32_3way_tail vulkan1.2 -DTWO_SUBGROUPS -DRKV -DTAIL_ROWS)
# Compile bounds checks out of full row tiles before SPIR-V generation.
_rwkv_vk_shader("${_vk_root}/quant/shaders/w8a16_gemv.comp" w8a16_gemv_tail vulkan1.2 -DTAIL_ROWS)
_rwkv_vk_shader("${_vk_root}/quant/shaders/w8a16_gemv.comp" w8a16_gemv_four_cols_tail vulkan1.2 -DTAIL_ROWS -DCOLS=4)
_rwkv_vk_shader("${_vk_root}/quant/shaders/w8a16_gemm_coop_narrow.comp" w8a16_gemm_coop_16x32_tail vulkan1.2 -DTAIL_ROWS -DTWO_SUBGROUPS)
_rwkv_vk_shader("${_vk_root}/quant/shaders/w8a16_gemm_coop_narrow.comp" w8a16_gemm_coop_narrow_tail vulkan1.2 -DTAIL_ROWS)
_rwkv_vk_shader("${_vk_root}/quant/shaders/w8a16_gemm_coop_narrow.comp" w8a16_gemm_coop_narrow_3way_tail vulkan1.2 -DTAIL_ROWS -DRKV)
_rwkv_vk_shader("${_vk_root}/quant/shaders/w8a16_gemm_coop_narrow.comp" w8a16_gemm_coop_bands_tail vulkan1.2 -DTAIL_ROWS -DDOUBLE_ROWS)
_rwkv_vk_shader("${_vk_root}/quant/shaders/w8a16_gemm_coop_narrow.comp" w8a16_gemm_coop_bands_3way_tail vulkan1.2 -DTAIL_ROWS -DDOUBLE_ROWS -DRKV)
_rwkv_vk_shader("${_vk_root}/quant/shaders/w8a16_gemm_coop_narrow.comp" w8a16_gemm_coop_tall96 vulkan1.2 -DTAIL_ROWS -DTALL96)
_rwkv_vk_shader("${_vk_root}/quant/shaders/w8a16_gemm_coop_narrow.comp" w8a16_gemm_coop_tall96_3way vulkan1.2 -DTAIL_ROWS -DTALL96 -DRKV)
_rwkv_vk_shader("${_vk_root}/quant/shaders/w8a16_gemm_coop_narrow.comp" w8a16_gemm_coop_single64 vulkan1.2 -DDOUBLE_ROWS -DSINGLE_TILE)
_rwkv_vk_shader("${_vk_root}/quant/shaders/w8a16_gemm_coop_narrow.comp" w8a16_gemm_coop_single64_3way vulkan1.2 -DDOUBLE_ROWS -DSINGLE_TILE -DRKV)
_rwkv_vk_shader("${_vk_root}/quant/shaders/w8a16_gemm_coop_narrow.comp" w8a16_gemm_coop_single64_tail vulkan1.2 -DTAIL_ROWS -DDOUBLE_ROWS -DSINGLE_TILE)
_rwkv_vk_shader("${_vk_root}/quant/shaders/w8a16_gemm_coop_narrow.comp" w8a16_gemm_coop_single64_3way_tail vulkan1.2 -DTAIL_ROWS -DDOUBLE_ROWS -DSINGLE_TILE -DRKV)
_rwkv_vk_shader("${_vk_root}/quant/shaders/w8a16_gemm_coop_narrow.comp" w8a16_gemm_coop_48x32_tail vulkan1.2 -DTAIL_ROWS -DTHREE_BANDS)
_rwkv_vk_shader("${_vk_root}/quant/shaders/w8a16_gemm_coop_narrow.comp" w8a16_gemm_coop_48x32_3way_tail vulkan1.2 -DTAIL_ROWS -DTHREE_BANDS -DRKV)
_rwkv_vk_shader("${_vk_root}/quant/shaders/w8a16_gemm_cm2.comp" w8a16_gemm_cm2_32x64 vulkan1.3 -DBM=32 -DBN=64 -DBK=64 -DWG=128)
_rwkv_vk_shader("${_vk_root}/quant/shaders/w8a16_gemm_cm2.comp" w8a16_gemm_cm2_64x64 vulkan1.3 -DBM=64 -DBN=64 -DBK=64 -DWG=128)
_rwkv_vk_shader("${_vk_root}/quant/shaders/w8a16_gemm_cm2.comp" w8a16_gemm_cm2_64x128 vulkan1.3 -DBM=64 -DBN=128 -DBK=64 -DWG=128)
_rwkv_vk_shader("${_vk_root}/quant/shaders/w8a16_gemm_cm2.comp" w8a16_gemm_cm2_128x128 vulkan1.3 -DBM=128 -DBN=128 -DBK=64 -DWG=256)
_rwkv_vk_shader("${_vk_root}/quant/shaders/w8a16_gemm_cm2_3way.comp" w8a16_gemm_cm2_3way_32x64 vulkan1.3 -DBM=32 -DBN=64 -DBK=64 -DWG=128)
_rwkv_vk_shader("${_vk_root}/quant/shaders/w8a16_gemm_cm2_3way.comp" w8a16_gemm_cm2_3way_64x64 vulkan1.3 -DBM=64 -DBN=64 -DBK=64 -DWG=128)
_rwkv_vk_shader("${_vk_root}/quant/shaders/w8a16_gemm_cm2_3way.comp" w8a16_gemm_cm2_3way_64x128 vulkan1.3 -DBM=64 -DBN=128 -DBK=64 -DWG=128)

# Sampling (note sampling_*.spv.inc prefix!)
foreach(_s IN ITEMS setup_rand score_rows sample_rows)
  _rwkv_vk_shader("${_vk_root}/shaders/sampling/${_s}.comp" "sampling_${_s}" vulkan1.2)
endforeach()
_rwkv_vk_shader("${_vk_root}/shaders/sampling/score_rows.comp" sampling_score_rows_sg vulkan1.2 -DSUBGROUP)
_rwkv_vk_shader("${_vk_root}/shaders/sampling/sample_rows.comp" sampling_sample_rows_half vulkan1.2 -DNATIVE_HALF)
_rwkv_vk_shader("${_vk_root}/shaders/sampling/sample_rows.comp" sampling_sample_rows_sg vulkan1.2 -DSUBGROUP -DNATIVE_HALF)

# Adapters (MiSS & NoRA)
foreach(_s IN ITEMS
    miss_reduce
    miss_project
    miss_latent
    miss_expand
    miss_expand_uniform
    miss_latent_merged
    miss_expand_merged
    nora_gemm
    nora_fused)
  _rwkv_vk_shader("${CMAKE_CURRENT_SOURCE_DIR}/adapters/shaders/${_s}.comp" "${_s}" vulkan1.2)
endforeach()

# OpenMOSE MTP
foreach(_s IN ITEMS
    mtp_draft_down
    mtp_gather_head_f16
    mtp_gather_head_i8_nk
    mtp_quantize_f16_to_i8_nk
    mtp_transpose_f16
    mtp_pick
    mtp_pick_confident
    mtp_interleave
    mtp_select_last
    mtp_pack_qkv
    mtp_window_softmax
    mtp_gated_output
    mtp_prefix_positions
    mtp_copy_prefix)
  _rwkv_vk_shader("${CMAKE_CURRENT_SOURCE_DIR}/mtp/shaders/${_s}.comp" "${_s}" vulkan1.2)
endforeach()

add_custom_target(rwkv_vulkan_shaders DEPENDS ${_vk_spirv_outputs})
add_dependencies(rwkv7_fast_backend_core rwkv_vulkan_shaders)

target_sources(rwkv7_fast_backend_core PRIVATE
  adapters/miss/miss_kernels.cpp
  adapters/nora/nora_kernels.cpp
  adapters/table.cpp
  backend/vk_api.cpp
  backend/runtime_compat.cpp
  backend/lifecycle.cpp
  forward/forward.cpp
  kernels/linear/packed_projection.cpp
  kernels/linear/projection.cpp
  kernels/mixing/sparse_ffn.cpp
  kernels/mixing/time_channel_mix.cpp
  kernels/normalization/layer_norm.cpp
  kernels/tensor/elementwise.cpp
  kernels/tensor/transform.cpp
  kernels/wkv/rwkv7_wkv_fp16_v2.cpp
  kernels/wkv/rwkv7_wkv_fp32_v2.cpp
  linear/dispatch.cpp
  mtp/attention.cpp
  mtp/drafter.cpp
  mtp/kernels.cpp
  mtp/speculative_decode.cpp
  mtp/weights.cpp
  state/generation_state.cpp
  weights/load.cpp
  ${_vk_spirv_outputs}
)

target_include_directories(rwkv7_fast_backend_core PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}/include"
  "${_vk_spirv_dir}"
)

if(RWKV7_FAST_BUILD_TESTS)
  add_executable(rwkv_vulkan_sampling_bench EXCLUDE_FROM_ALL "${_vk_root}/test/sampling_bench.cpp")
  target_link_libraries(rwkv_vulkan_sampling_bench PRIVATE rwkv7_fast_backend_core)
  target_include_directories(rwkv_vulkan_sampling_bench PRIVATE "${_vk_root}")
  add_executable(rwkv_vulkan_sampling_test "${_vk_root}/test/sampling_test.cpp")
  target_link_libraries(rwkv_vulkan_sampling_test PRIVATE rwkv7_fast_backend_core)
  target_include_directories(rwkv_vulkan_sampling_test PRIVATE "${_vk_root}")
  # The root enables CTest after adding the backend subdirectories.
  cmake_language(DEFER DIRECTORY "${PROJECT_SOURCE_DIR}" CALL add_test
                 NAME rwkv_vulkan_sampling_test COMMAND "$<TARGET_FILE:rwkv_vulkan_sampling_test>")
  add_executable(rwkv_vulkan_memory_policy_test "${_vk_root}/test/memory_policy_test.cpp")
  target_link_libraries(rwkv_vulkan_memory_policy_test PRIVATE rwkv_vulkan_headers)
  target_include_directories(rwkv_vulkan_memory_policy_test PRIVATE "${_vk_root}/include")
  rwkv_optimize_target(rwkv_vulkan_memory_policy_test)
  add_test(NAME rwkv_vulkan_memory_policy_test COMMAND rwkv_vulkan_memory_policy_test)

  foreach(_test IN ITEMS allocator sb6_projection fp16_projection w8a16_projection wkv_decode prefill_replay tmix_decode cmix_decode)
    add_executable(rwkv_vulkan_${_test}_test EXCLUDE_FROM_ALL "${_vk_root}/test/${_test}_test.cpp")
    target_link_libraries(rwkv_vulkan_${_test}_test PRIVATE rwkv7_fast_backend_core)
    target_include_directories(rwkv_vulkan_${_test}_test PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include")
  endforeach()
  target_include_directories(rwkv_vulkan_sb6_projection_test PRIVATE "${_vk_root}/quant")
endif()

if(APPLE)
  enable_language(OBJCXX)
  add_library(rwkv_vulkan_metal STATIC backend/metal_matmul.mm)
  target_include_directories(rwkv_vulkan_metal PRIVATE "${_vk_root}/include")
  set_target_properties(rwkv_vulkan_metal PROPERTIES OBJCXX_STANDARD 17)
  target_compile_options(rwkv_vulkan_metal PRIVATE -fobjc-arc)
  target_link_libraries(rwkv_vulkan_metal PRIVATE "-framework Metal" "-framework Foundation")
  target_link_libraries(rwkv7_fast_backend_core PRIVATE rwkv_vulkan_metal)
endif()

// Shared FP16 multiply for a single projection and each RKV group.
// The transposed product keeps the K traversal intact. Only the operand
// roles and the output tensor view change, never the physical buffers.
#ifdef TRANSPOSE_PRODUCT
const uint ACC_ROWS = BN;
const uint ACC_COLS = BM;
#define CM2_STORE(mat, dst, tile) coopMatStoreTensorNV(mat, dst, 0, tile, createTensorViewNV(2, false, 1, 0))
#else
const uint ACC_ROWS = BM;
const uint ACC_COLS = BN;
#define CM2_STORE(mat, dst, tile) coopMatStoreTensorNV(mat, dst, 0, tile)
#endif

coopmat<float, gl_ScopeWorkgroup, ACC_ROWS, ACC_COLS, gl_MatrixUseAccumulator> cm2_product(
    uint64_t a_base, uint64_t b_base, uint M, uint N, uint K,
    uint m_base, uint n_base, uint k_start, uint k_end) {
  // Select one load path at compile time. The host checks K partitions
  // and whole BM rows unless CLIP_ROWS zero-fills the last row group.
#if defined(ALIGNED_TILES) && !defined(CLIP_ROWS)
  tensorLayoutNV<2, gl_CooperativeMatrixClampModeUndefinedNV> tlA =
      createTensorLayoutNV(2, gl_CooperativeMatrixClampModeUndefinedNV);
#else
  tensorLayoutNV<2, gl_CooperativeMatrixClampModeConstantNV> tlA =
      createTensorLayoutNV(2, gl_CooperativeMatrixClampModeConstantNV);
#endif
#if defined(FULL_VALUE_WEIGHT) || defined(SHIFT_VALUE_TAIL)
  // Both fixed KN schedules read full weight tiles. The shifted one
  // moves the last column tile back inside N before calling cm2_product.
#if !defined(FIXED_FFN_VALUE_SPLITS) || BN > 4096 || 16384 % (BK * FIXED_FFN_VALUE_SPLITS) != 0
#error Full FFN weight loads require an in-bounds tile and whole K partitions
#endif
#if defined(FULL_VALUE_WEIGHT) && 4096 % BN != 0
#error FULL_VALUE_WEIGHT requires exact column tiling
#endif
#endif
#if defined(ALIGNED_TILES) || defined(FULL_VALUE_WEIGHT) || defined(SHIFT_VALUE_TAIL)
  tensorLayoutNV<2, gl_CooperativeMatrixClampModeUndefinedNV> tlB =
      createTensorLayoutNV(2, gl_CooperativeMatrixClampModeUndefinedNV);
#else
  tensorLayoutNV<2, gl_CooperativeMatrixClampModeConstantNV> tlB =
      createTensorLayoutNV(2, gl_CooperativeMatrixClampModeConstantNV);
#endif
#ifdef LOCAL_K_TILES
  // Local projections always end on a whole BK tile. Offset
  // the base by the tile origin, keep the physical row stride and clip
  // the final M/N tile to its actual extent. The slice still spans BM/BN
  // so out-of-range elements in a partial tile load as zero.
  const uint rows = min(uint(BM), M - m_base);
#if defined(SHIFT_VALUE_TAIL) || defined(ALIGNED_TILES)
  const uint cols = uint(BN);
#else
  const uint cols = min(uint(BN), N - n_base);
#endif
  tlA = setTensorLayoutDimensionNV(tlA, rows, BK);
  tlA = setTensorLayoutStrideNV(tlA, K, 1);
  tlA = sliceTensorLayoutNV(tlA, 0, BM, 0, BK);
#ifdef SLICE_VALUE_WEIGHT
  // KN FFN value. Keep the activation tile local but
  // slice the full K x N weight at each K step.
  tlB = setTensorLayoutDimensionNV(tlB, K, N);
#else
  if (TRANSPOSE_B) {
    tlB = setTensorLayoutDimensionNV(tlB, cols, BK);
    tlB = setTensorLayoutStrideNV(tlB, K, 1);
    tlB = sliceTensorLayoutNV(tlB, 0, BN, 0, BK);
  } else {
    tlB = setTensorLayoutDimensionNV(tlB, BK, cols);
    tlB = setTensorLayoutStrideNV(tlB, N, 1);
    tlB = sliceTensorLayoutNV(tlB, 0, BK, 0, BN);
  }
#endif
#else
  tlA = setTensorLayoutDimensionNV(tlA, M, K);
  if (TRANSPOSE_B) {
    tlB = setTensorLayoutDimensionNV(tlB, N, K);
  } else {
    tlB = setTensorLayoutDimensionNV(tlB, K, N);
  }
#endif
  const tensorViewNV<2, false, 1, 0> tvBT = createTensorViewNV(2, false, 1, 0);

  coopmat<float, gl_ScopeWorkgroup, ACC_ROWS, ACC_COLS, gl_MatrixUseAccumulator> acc =
      coopmat<float, gl_ScopeWorkgroup, ACC_ROWS, ACC_COLS, gl_MatrixUseAccumulator>(0.0);

  for (uint k = k_start; k < k_end; k += uint(BK)) {
#ifdef TRANSPOSE_PRODUCT
    coopmat<float16_t, gl_ScopeWorkgroup, BK, BM, gl_MatrixUseB> xt;
    coopmat<float16_t, gl_ScopeWorkgroup, BN, BK, gl_MatrixUseA> wt;
#ifdef LOCAL_K_TILES
    coopMatLoadTensorNV(xt, F16In(a_base).d, m_base * K + k, tlA, tvBT);
    if (TRANSPOSE_B) {
      coopMatLoadTensorNV(wt, F16In(b_base).d, n_base * K + k, tlB);
    } else {
      coopMatLoadTensorNV(wt, F16In(b_base).d, k * N + n_base, tlB, tvBT);
    }
#else
    // Full tensor views are used only by the direct KN FFN value.
    coopMatLoadTensorNV(xt, F16In(a_base).d, 0, sliceTensorLayoutNV(tlA, m_base, BM, k, BK), tvBT);
    coopMatLoadTensorNV(wt, F16In(b_base).d, 0, sliceTensorLayoutNV(tlB, k, BK, n_base, BN), tvBT);
#endif
    acc = coopMatMulAdd(wt, xt, acc);
#else
    coopmat<float16_t, gl_ScopeWorkgroup, BM, BK, gl_MatrixUseA> ma;
    coopmat<float16_t, gl_ScopeWorkgroup, BK, BN, gl_MatrixUseB> mb;

#ifdef SLICE_VALUE_WEIGHT
    coopMatLoadTensorNV(ma, F16In(a_base).d, m_base * K + k, tlA);
    coopMatLoadTensorNV(mb, F16In(b_base).d, 0, sliceTensorLayoutNV(tlB, k, uint(BK), n_base, uint(BN)));
#elif defined(LOCAL_K_TILES)
    coopMatLoadTensorNV(ma, F16In(a_base).d, m_base * K + k, tlA);
    if (TRANSPOSE_B) {
      coopMatLoadTensorNV(mb, F16In(b_base).d, n_base * K + k, tlB, tvBT);
    } else {
      coopMatLoadTensorNV(mb, F16In(b_base).d, k * N + n_base, tlB);
    }
#else
    coopMatLoadTensorNV(ma, F16In(a_base).d, 0, sliceTensorLayoutNV(tlA, m_base, uint(BM), k, uint(BK)));
    if (TRANSPOSE_B) {
      coopMatLoadTensorNV(mb, F16In(b_base).d, 0, sliceTensorLayoutNV(tlB, n_base, uint(BN), k, uint(BK)), tvBT);
    } else {
      coopMatLoadTensorNV(mb, F16In(b_base).d, 0, sliceTensorLayoutNV(tlB, k, uint(BK), n_base, uint(BN)));
    }
#endif
    acc = coopMatMulAdd(ma, mb, acc);
#endif
  }
  return acc;
}

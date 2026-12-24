#include "linear.hpp"
#include "rwkv7_fast_v4_kernels.cuh"
#include "rwkv_asym_a16.cuh"

namespace rwkv7_server::modeling {

void linear_orig_layout_launch(
    cudaStream_t stream,
    const PathConfig& path,
    LinearGroup group,
    int M,
    int K,
    int N,
    const half* x,
    const GpuTensor* weight_tensor,
    void* workspace,
    std::size_t workspace_bytes,
    half* y) {
  if (weight_tensor == nullptr) {
    std::cerr << "error: null linear weight\n";
    std::exit(1);
  }
  if (weight_tensor->is_asym()) {
    rwkv7_asym_linear_launch(stream, M, K, N, x, weight_tensor->planes.p,
        reinterpret_cast<const half2*>(weight_tensor->scale.p), y, weight_tensor->quant_bits,
        workspace, workspace_bytes);
    return;
  }
  if (weight_tensor->is_int8()) {
    rwkv7_w8a16_linear_launch(
        stream, M, K, N, x, weight_tensor->i8.p,
        reinterpret_cast<const half*>(weight_tensor->scale.p),
        weight_tensor->i8_packed ? W8BLayout::PackedNK
                                 : (weight_tensor->i8_transposed ? W8BLayout::KN : W8BLayout::NK),
        y, workspace, workspace_bytes);
    return;
  }

  const half* weight_orig = hp(weight_tensor);
  if (path.rows == 1) {
    if (group == LinearGroup::AttC2C && K >= 2048) {
      rwkv7_v3a_linear_orig_warp_u4_f16_launch(stream, M, K, N, x, weight_orig, y);
      return;
    }
    if (group == LinearGroup::FfnKey) {
      if (K == 2560) {
        rwkv7_v3a_linear_orig_rows_exact_f16_launch(stream, M, K, N, x, weight_orig, 128, 2, true, y);
        return;
      }
      rwkv7_v3a_linear_orig_rows_exact_f16_launch(stream, M, K, N, x, weight_orig, 128, 2, K <= 1024, y);
    } else {
      rwkv7_v3a_linear_orig_rows_exact_f16_launch(stream, M, K, N, x, weight_orig, 128, 2, group != LinearGroup::AttC2C || K < 2048, y);
    }
    return;
  }
  if (path.rows == 2) {
    if (group == LinearGroup::AttC2C) {
      if (K >= 2048) {
        rwkv7_v3a_linear_orig_warp_u4_f16_launch(stream, M, K, N, x, weight_orig, y);
        return;
      }
      rwkv7_v3a_linear_orig_rows_exact_f16_launch(stream, M, K, N, x, weight_orig, 64, 2, true, y);
    } else if (group == LinearGroup::FfnKey) {
      if (K == 2560) {
        rwkv7_v3a_linear_orig_rows_exact_f16_launch(stream, M, K, N, x, weight_orig, 128, 2, false, y);
        return;
      }
      if (K < 4096) {
        rwkv7_v3a_linear_orig_rows_exact_f16_launch(stream, M, K, N, x, weight_orig, 64, 2, true, y);
      } else {
        rwkv7_v3a_linear_orig_rows_exact_f16_launch(stream, M, K, N, x, weight_orig, 128, 2, false, y);
      }
    } else if (group == LinearGroup::Head && K == 2560) {
      rwkv7_v3a_linear_orig_rows_exact_f16_launch(stream, M, K, N, x, weight_orig, 128, 2, false, y);
    } else {
      rwkv7_v3a_linear_orig_rows_exact_f16_launch(stream, M, K, N, x, weight_orig, 64, 2, true, y);
    }
    return;
  }
  if (group == LinearGroup::AttC2C && K >= 1024) {
    if (path.rows == 3 || path.rows == 4) {
      rwkv7_v3a_linear_orig_warp_u4_f16_launch(stream, M, K, N, x, weight_orig, y);
      return;
    }
    if (path.rows >= 5 && path.rows <= 64 && rwkv7_v3a_lowrank_mma_supported() &&
        (K % 64 == 0) && (N % 16 == 0)) {
      rwkv7_v3a_linear_orig_1way_mma_f16_launch(stream, M, K, N, x, weight_orig, y);
      return;
    }
  }
  if (path.rows >= 3 && rwkv7_v3a_lt_autotune_enabled() &&
      (group != LinearGroup::AttC2C || path.rows >= 5 || K < 1024)) {
    rwkv7_v3a_linear_f16_orig_lt_best_launch(stream, M, K, N, x, weight_orig, workspace, workspace_bytes, y);
    return;
  }
  auto lt = [&](int workspace_mb, int algo) {
    const std::size_t bytes = static_cast<std::size_t>(workspace_mb) << 20;
    if (bytes > workspace_bytes) {
      std::cerr << "error: cublasLt workspace too small\n";
      std::exit(1);
    }
    rwkv7_v3a_linear_f16_orig_lt_cfg_launch(stream, M, K, N, x, weight_orig, workspace, bytes, algo, y);
  };
  if (path.rows == 3) {
    if (group == LinearGroup::Head) {
      if (K <= 2048) {
        rwkv7_v3a_linear_f16_orig_launch(stream, M, K, N, x, weight_orig, y);
        return;
      }
      if (K == 2560) {
        rwkv7_v3a_linear_f16_orig_launch(stream, M, K, N, x, weight_orig, y);
        return;
      }
      rwkv7_v3a_linear_orig_rows_f16_launch(stream, M, K, N, x, weight_orig, 3, 2, y);
    } else if (group == LinearGroup::FfnKey) {
      if (K <= 1024) {
        rwkv7_v3a_linear_orig_rows_cfg_f16_launch(stream, M, K, N, x, weight_orig, 64, 3, 4, y);
        return;
      }
      if (K == 2048) {
        rwkv7_v3a_linear_f16_orig_launch(stream, M, K, N, x, weight_orig, y);
        return;
      }
      if (K == 2560) {
        rwkv7_v3a_linear_f16_orig_launch(stream, M, K, N, x, weight_orig, y);
        return;
      }
      lt(0, 0);
    } else {
      if (K == 768) {
        rwkv7_v3a_linear_orig_rows_f16_launch(stream, M, K, N, x, weight_orig, 1, 2, y);
        return;
      }
      if (K == 1024) {
        rwkv7_v3a_linear_orig_rows_f16_launch(stream, M, K, N, x, weight_orig, 2, 2, y);
        return;
      }
      if (K == 2048) {
        rwkv7_v3a_linear_orig_rows_f16_launch(stream, M, K, N, x, weight_orig, 3, 4, y);
        return;
      }
      if (K == 2560) {
        rwkv7_v3a_linear_orig_rows_f16_launch(stream, M, K, N, x, weight_orig, 3, 2, y);
        return;
      }
      lt(0, 2);
    }
    return;
  }
  if (path.rows == 4) {
    if (group == LinearGroup::FfnKey) {
      if (K <= 1024) {
        rwkv7_v3a_linear_orig_rows_cfg_f16_launch(stream, M, K, N, x, weight_orig, 64, 2, 4, y);
        return;
      }
      if (K == 2048) {
        rwkv7_v3a_linear_f16_orig_launch(stream, M, K, N, x, weight_orig, y);
        return;
      }
      if (K == 2560) {
        rwkv7_v3a_linear_f16_orig_launch(stream, M, K, N, x, weight_orig, y);
        return;
      }
      return lt(0, 0);
    }
    if (group == LinearGroup::AttC2C) {
      if (K <= 1024) {
        rwkv7_v3a_linear_orig_rows_f16_launch(stream, M, K, N, x, weight_orig, 2, 2, y);
        return;
      }
      if (K == 2048) {
        rwkv7_v3a_linear_orig_rows_f16_launch(stream, M, K, N, x, weight_orig, 4, 2, y);
        return;
      }
      if (K == 2560) {
        rwkv7_v3a_linear_orig_rows_f16_launch(stream, M, K, N, x, weight_orig, 4, 2, y);
        return;
      }
      return lt(0, 2);
    }
  }
  if (path.rows >= 48 && rwkv7_v3a_lt_autotune_enabled()) {
    rwkv7_v3a_linear_f16_orig_lt_best_launch(stream, M, K, N, x, weight_orig, workspace, workspace_bytes, y);
    return;
  }
  if (group == LinearGroup::Head) {
    if (K == 768) {
      if (path.rows >= 192 && path.rows < 256) return lt(128, 3);
      if (path.rows >= 96 && path.rows < 160) return lt(0, 1);
    }
    if (K == 1024) {
      if (path.rows >= 256 && path.rows < 384) {
        rwkv7_v3a_linear_f16_orig_launch(stream, M, K, N, x, weight_orig, y);
        return;
      }
      if (path.rows >= 192 && path.rows < 256) return lt(0, 2);
      if (path.rows >= 96 && path.rows < 160) return lt(32, 1);
    }
    if (K == 2048) {
      if (path.rows >= 256 && path.rows < 384) return lt(32, 0);
      if (path.rows >= 192 && path.rows < 256) return lt(32, 6);
      if (path.rows >= 128 && path.rows < 160) return lt(0, 1);
      if (path.rows >= 96 && path.rows < 112) return lt(0, 0);
    }
    if (K == 2560) {
      if (path.rows >= 128 && path.rows < 160) return lt(0, 1);
      if (path.rows >= 80) return lt(0, 0);
      if (path.rows >= 72) return lt(32, 1);
    }
    if (path.rows >= 1024) return lt(128, 0);
    if (path.rows >= 512) return lt(0, 2);
    if (path.rows >= 384) return lt(128, 2);
    if (path.rows >= 256) return lt(0, 1);
    if (path.rows >= 192) return lt(128, 0);
    if (path.rows >= 160) return lt(32, 0);
    if (path.rows >= 128) return lt(128, 0);
    if (path.rows >= 112) return lt(32, 0);
    if (path.rows >= 96) return lt(32, 1);
    if (path.rows >= 80) return lt(32, 2);
    if (path.rows >= 72) return lt(128, 2);
  } else if (group == LinearGroup::AttC2C) {
    if (K == 768) {
      if (path.rows >= 256 && path.rows < 384) return lt(128, 1);
      if (path.rows >= 96 && path.rows < 112) return lt(32, 3);
    }
    if (K == 1024) {
      if (path.rows >= 256 && path.rows < 384) return lt(128, 0);
      if (path.rows >= 96 && path.rows < 112) return lt(32, 6);
    }
    if (K == 2048) {
      if (path.rows >= 256 && path.rows < 384) return lt(32, 3);
      if (path.rows >= 192 && path.rows < 256) return lt(128, 0);
      if (path.rows >= 96 && path.rows < 112) return lt(32, 4);
    }
    if (K == 2560) {
      if (path.rows >= 128 && path.rows < 160) return lt(128, 2);
      if (path.rows >= 112) return lt(128, 3);
      if (path.rows >= 72) return lt(128, 2);
      if (path.rows >= 5) {
        rwkv7_v3a_linear_f16_orig_launch(stream, M, K, N, x, weight_orig, y);
        return;
      }
    }
    if (path.rows >= 1024) return lt(32, 4);
    if (path.rows >= 768) return lt(32, 0);
    if (path.rows >= 512) return lt(32, 1);
    if (path.rows >= 384) return lt(128, 2);
    if (path.rows >= 256) return lt(128, 0);
    if (path.rows >= 192) return lt(0, 0);
    if (path.rows >= 160) return lt(128, 1);
    if (path.rows >= 128) return lt(128, 0);
    if (path.rows >= 112) {
      rwkv7_v3a_linear_f16_orig_launch(stream, M, K, N, x, weight_orig, y);
      return;
    }
    if (path.rows >= 96) return lt(0, 5);
    if (path.rows >= 72) return lt(32, 0);
    if (path.rows >= 48) return lt(32, 6);
    if (path.rows >= 32) return lt(0, 0);
    if (path.rows >= 24) return lt(0, 6);
    if (path.rows >= 12) return lt(0, 0);
    if (path.rows >= 5) return lt(0, 2);
  } else {
    if (K == 768) {
      if (path.rows >= 256 && path.rows < 384) {
        rwkv7_v3a_linear_f16_orig_launch(stream, M, K, N, x, weight_orig, y);
        return;
      }
      if (path.rows >= 96 && path.rows < 112) {
        rwkv7_v3a_linear_f16_orig_launch(stream, M, K, N, x, weight_orig, y);
        return;
      }
    }
    if (K == 1024) {
      if (path.rows >= 256 && path.rows < 384) return lt(32, 2);
      if (path.rows >= 192 && path.rows < 256) return lt(0, 0);
      if (path.rows >= 96 && path.rows < 160) return lt(32, 2);
    }
    if (K == 2048 && path.rows >= 128 && path.rows < 160) return lt(0, 3);
    if (K == 2560) {
      if (path.rows >= 128 && path.rows < 160) return lt(32, 5);
      if (path.rows >= 112) return lt(128, 4);
      if (path.rows >= 80) return lt(0, 3);
      if (path.rows >= 72) return lt(32, 4);
      if (path.rows >= 3) {
        rwkv7_v3a_linear_f16_orig_launch(stream, M, K, N, x, weight_orig, y);
        return;
      }
    }
    if (path.rows >= 1024) return lt(0, 0);
    if (path.rows >= 768) return lt(32, 1);
    if (path.rows >= 512) return lt(128, 3);
    if (path.rows >= 384) return lt(32, 0);
    if (path.rows >= 256) return lt(0, 0);
    if (path.rows >= 192) return lt(0, 3);
    if (path.rows >= 160) return lt(0, 2);
    if (path.rows >= 128) return lt(32, 0);
    if (path.rows >= 112) return lt(32, 3);
    if (path.rows >= 96) return lt(32, 1);
    if (path.rows >= 72) return lt(128, 1);
    if (path.rows >= 64) return lt(0, 0);
    if (path.rows >= 12) return lt(0, 0);
    if (path.rows == 5 || path.rows == 6) return lt(0, 1);
  }
  rwkv7_v3a_linear_f16_orig_launch(stream, M, K, N, x, weight_orig, y);
}

void linear_rank_in_launch(
    cudaStream_t stream,
    int rows,
    int K,
    int N,
    const half* x,
    const half* weight,
    const half* weight_t,
    half* y) {
  if (rows <= lowrank_rows_limit(K)) {
    rwkv7_v3a_linear_t_f16_launch(stream, rows, K, N, x, weight_t, y);
  } else {
    rwkv7_v3a_linear_f16_launch(stream, rows, K, N, x, weight, y);
  }
}

void linear_rank_out_launch(
    cudaStream_t stream,
    int rows,
    int K,
    int N,
    const half* x,
    const half* weight,
    const half* weight_t,
    half* y) {
  if (rows <= lowrank_rows_limit(N) && N >= kLowrankFusedMinC) {
    rwkv7_v3a_linear_t_f16_launch(stream, rows, K, N, x, weight_t, y);
  } else {
    rwkv7_v3a_linear_f16_launch(stream, rows, K, N, x, weight, y);
  }
}

void linear_rank_out_act_launch(
    cudaStream_t stream,
    int rows,
    int K,
    int N,
    const half* x,
    const half* weight,
    const half* weight_t,
    int act,
    half* act_scratch,
    half* y) {
  if (rows <= lowrank_rows_limit(N) && N >= kLowrankFusedMinC) {
    rwkv7_v3a_linear_t_act_f16_launch(stream, rows, K, N, x, weight_t, act, y);
    return;
  }
  if (act == 1) {
    rwkv7_act_tanh_launch(stream, x, act_scratch, static_cast<long long>(rows) * K);
  } else {
    rwkv7_act_sigmoid_launch(stream, x, act_scratch, static_cast<long long>(rows) * K);
  }
  rwkv7_v3a_linear_f16_launch(stream, rows, K, N, act_scratch, weight, y);
}

}  // namespace rwkv7_server::modeling

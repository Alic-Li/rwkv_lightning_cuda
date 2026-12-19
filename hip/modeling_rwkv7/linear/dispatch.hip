#include "linear.hpp"
#include "rwkv7_fast_v4_kernels.hip.hpp"
#include "rwkv/hip/w8a16.hpp"
#include "rwkv_asym_a16.hip.hpp"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <tuple>
#include <vector>
#include <algorithm>

namespace rwkv7_server::modeling {

namespace {

bool fp16_autotune_enabled() {
  static const bool enabled = []() {
    const char* v = std::getenv("RWKV_HIP_FP16_AUTOTUNE");
    if (v == nullptr || v[0] == '\0') return true;
    return std::strcmp(v, "0") != 0 && std::strcmp(v, "false") != 0 &&
           std::strcmp(v, "off") != 0;
  }();
  return enabled;
}

bool profile_summary_enabled() {
  static const bool enabled = []() {
    const char* v = std::getenv("RWKV_PROFILE_SUMMARY");
    return v != nullptr && v[0] != '\0' && std::strcmp(v, "0") != 0 &&
           std::strcmp(v, "false") != 0 && std::strcmp(v, "off") != 0;
  }();
  return enabled;
}

int w8a16_dequant_min_m(int K, int N) {
  static const int env_override = []() {
    const char* v = std::getenv("RWKV_W8A16_DEQUANT_MIN_M");
    if (v == nullptr || v[0] == '\0') return 0;
    const int parsed = std::atoi(v);
    return parsed > 0 ? parsed : 0;
  }();
  if (env_override > 0) return env_override;
  // On MI250 (gfx90a), full INT8->FP16 dequantization of 64 MiB FFN weights
  // costs ~320 MiB of logical weight traffic; fused W8A16 MFMA stays faster
  // up to M=384 on (16384,4096) and up to M=1024 on (4096,16384).
  const std::size_t elems = static_cast<std::size_t>(K) * static_cast<std::size_t>(N);
  if (elems >= (32ULL << 20)) {
    return (N > K) ? 1536 : 512;
  }
  return 192;
}

struct DispatchProfileCollector {
  std::mutex mu;
  // Key: (path_tag, M, K, N) -> call count
  std::map<std::tuple<const char*, int, int, int>, std::uint64_t> counts;

  void record(const char* path, int M, int K, int N) {
    std::lock_guard<std::mutex> lock(mu);
    counts[std::make_tuple(path, M, K, N)] += 1;
  }

  ~DispatchProfileCollector() {
    if (counts.empty()) return;
    std::vector<std::pair<std::uint64_t, std::tuple<const char*, int, int, int>>> rows;
    rows.reserve(counts.size());
    std::uint64_t total = 0;
    for (const auto& kv : counts) {
      rows.emplace_back(kv.second, kv.first);
      total += kv.second;
    }
    std::sort(rows.begin(), rows.end(), [](const auto& a, const auto& b) {
      return a.first > b.first;
    });
    std::fprintf(stderr,
                 "\n[RWKV_PROFILE_SUMMARY] HIP linear_weight_launch (total=%llu):\n"
                 "  %-18s %6s %6s %6s %10s\n",
                 static_cast<unsigned long long>(total), "path", "M", "K", "N", "calls");
    const std::size_t limit = std::min<std::size_t>(rows.size(), 32);
    for (std::size_t i = 0; i < limit; ++i) {
      const auto& [path, m, k, n] = rows[i].second;
      std::fprintf(stderr, "  %-18s %6d %6d %6d %10llu\n",
                   path, m, k, n, static_cast<unsigned long long>(rows[i].first));
    }
  }
};

void record_dispatch_profile(const char* path, int M, int K, int N) {
  static DispatchProfileCollector collector;
  collector.record(path, M, K, N);
}

void linear_orig_layout_launch(
    hipStream_t stream,
    bool gfx90a,
    LinearGroup group,
    int M,
    int K,
    int N,
    const half* x,
    const half* weight_orig,
    DeviceBuffer<unsigned char>& workspace,
    half* y,
    const ProjectionAdapter* adapter) {
  if (adapter != nullptr) {
    const bool shape_ok =
        gfx90a && M == 1 && K == 4096 &&
        (N == 4096 || N == 16384 || N == 65536) &&
        (reinterpret_cast<std::uintptr_t>(x) % 16 == 0) &&
        (reinterpret_cast<std::uintptr_t>(weight_orig) % 16 == 0);
    if (!shape_ok)
      throw std::invalid_argument(
          "adapter latent producer requires the fp16 wave64 decode path");
  }
  auto ensure_workspace = [&](std::size_t bytes) {
    if (workspace.n >= bytes) return true;
    hipStreamCaptureStatus status;
    if (hipStreamIsCapturing(stream, &status) != hipSuccess ||
        status != hipStreamCaptureStatusNone) return false;
    workspace.resize(bytes, "alloc backend hipblasLt workspace");
    return true;
  };
  auto lt = [&](int workspace_mb, int algo) {
    const std::size_t bytes = static_cast<std::size_t>(workspace_mb) << 20;
    if (!ensure_workspace(bytes))
      return rwkv7_v3a_linear_f16_orig_launch(stream, M, K, N, x, weight_orig, y);
    rwkv7_v3a_linear_f16_orig_lt_cfg_launch(stream, M, K, N, x, weight_orig,
                                            workspace.p, bytes, algo, y);
  };
  if (gfx90a && adapter == nullptr && fp16_autotune_enabled() &&
      M >= 4 && (M <= 64 || M % 64 == 0) &&
      K >= 2048 && N >= 2048 && (K & 7) == 0 && (N & 7) == 0) {
    const std::size_t ws_bytes = static_cast<std::size_t>(32) << 20;
    if (!ensure_workspace(ws_bytes))
      return rwkv7_v3a_linear_f16_orig_launch(stream, M, K, N, x, weight_orig, y);
    rwkv7_v3a_linear_f16_orig_tuned_launch(stream, M, K, N, x, weight_orig,
                                          workspace.p, ws_bytes, y);
    return;
  }
  if (gfx90a && K == 4096) {
    // Each wave reads aligned vectors of eight FP16 values from an NK weight.
    const bool wave_shape = (M == 1 && (N == 4096 || N == 16384 || N == 65536)) ||
                            (M == 2 && N == 4096);
    if (wave_shape && (reinterpret_cast<std::uintptr_t>(x) % 16 == 0) &&
        (reinterpret_cast<std::uintptr_t>(weight_orig) % 16 == 0)) {
      rwkv7_v3a_linear_wave64_f16_launch(stream, M, K, N, x, weight_orig, y, adapter);
      return;
    }
    if (adapter != nullptr)
      throw std::invalid_argument(
          "adapter latent producer requires the fp16 wave64 decode path");

    if (N == 4096) {
      switch (M) {
        case 24:
          return lt(0, 0);
        case 3: case 4: case 5: case 7: case 8: case 12:
        case 16: case 32: case 48: case 64:
          return rwkv7_v3a_linear_f16_orig_launch(stream, M, K, N, x, weight_orig, y);
      }
    }
    if (N == 16384 && (M == 4 || M == 7 || M == 8 || M == 16 || M == 32))
      return lt(0, 0);
  }
  if (M == 1) {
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
  if (M == 2) {
    if (group == LinearGroup::AttC2C) {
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
  if (M == 3) {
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
  if (M == 4) {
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
  if (group == LinearGroup::Head) {
    if (K == 768) {
      if (M >= 192 && M < 256) return lt(128, 3);
      if (M >= 96 && M < 160) return lt(0, 1);
    }
    if (K == 1024) {
      if (M >= 256 && M < 384) {
        rwkv7_v3a_linear_f16_orig_launch(stream, M, K, N, x, weight_orig, y);
        return;
      }
      if (M >= 192 && M < 256) return lt(0, 2);
      if (M >= 96 && M < 160) return lt(32, 1);
    }
    if (K == 2048) {
      if (M >= 256 && M < 384) return lt(32, 0);
      if (M >= 192 && M < 256) return lt(32, 6);
      if (M >= 128 && M < 160) return lt(0, 1);
      if (M >= 96 && M < 112) return lt(0, 0);
    }
    if (K == 2560) {
      if (M >= 128 && M < 160) return lt(0, 1);
      if (M >= 80) return lt(0, 0);
      if (M >= 72) return lt(32, 1);
    }
    if (M >= 1024) return lt(128, 0);
    if (M >= 512) return lt(0, 2);
    if (M >= 384) return lt(128, 2);
    if (M >= 256) return lt(0, 1);
    if (M >= 192) return lt(128, 0);
    if (M >= 160) return lt(32, 0);
    if (M >= 128) return lt(128, 0);
    if (M >= 112) return lt(32, 0);
    if (M >= 96) return lt(32, 1);
    if (M >= 80) return lt(32, 2);
    if (M >= 72) return lt(128, 2);
  } else if (group == LinearGroup::AttC2C) {
    if (K == 768) {
      if (M >= 256 && M < 384) return lt(128, 1);
      if (M >= 96 && M < 112) return lt(32, 3);
    }
    if (K == 1024) {
      if (M >= 256 && M < 384) return lt(128, 0);
      if (M >= 96 && M < 112) return lt(32, 6);
    }
    if (K == 2048) {
      if (M >= 256 && M < 384) return lt(32, 3);
      if (M >= 192 && M < 256) return lt(128, 0);
      if (M >= 96 && M < 112) return lt(32, 4);
    }
    if (K == 2560) {
      if (M >= 128 && M < 160) return lt(128, 2);
      if (M >= 112) return lt(128, 3);
      if (M >= 72) return lt(128, 2);
      if (M >= 5) {
        rwkv7_v3a_linear_f16_orig_launch(stream, M, K, N, x, weight_orig, y);
        return;
      }
    }
    if (M >= 1024) return lt(32, 4);
    if (M >= 768) return lt(32, 0);
    if (M >= 512) return lt(32, 1);
    if (M >= 384) return lt(128, 2);
    if (M >= 256) return lt(128, 0);
    if (M >= 192) return lt(0, 0);
    if (M >= 160) return lt(128, 1);
    if (M >= 128) return lt(128, 0);
    if (M >= 112) {
      rwkv7_v3a_linear_f16_orig_launch(stream, M, K, N, x, weight_orig, y);
      return;
    }
    if (M >= 96) return lt(0, 5);
    if (M >= 72) return lt(32, 0);
    if (M >= 48) return lt(32, 6);
    if (M >= 32) return lt(0, 0);
    if (M >= 24) return lt(0, 6);
    if (M >= 12) return lt(0, 0);
    if (M >= 5) return lt(0, 2);
  } else {
    if (K == 768) {
      if (M >= 256 && M < 384) {
        rwkv7_v3a_linear_f16_orig_launch(stream, M, K, N, x, weight_orig, y);
        return;
      }
      if (M >= 96 && M < 112) {
        rwkv7_v3a_linear_f16_orig_launch(stream, M, K, N, x, weight_orig, y);
        return;
      }
    }
    if (K == 1024) {
      if (M >= 256 && M < 384) return lt(32, 2);
      if (M >= 192 && M < 256) return lt(0, 0);
      if (M >= 96 && M < 160) return lt(32, 2);
    }
    if (K == 2048 && M >= 128 && M < 160) return lt(0, 3);
    if (K == 2560) {
      if (M >= 128 && M < 160) return lt(32, 5);
      if (M >= 112) return lt(128, 4);
      if (M >= 80) return lt(0, 3);
      if (M >= 72) return lt(32, 4);
      if (M >= 3) {
        rwkv7_v3a_linear_f16_orig_launch(stream, M, K, N, x, weight_orig, y);
        return;
      }
    }
    if (M >= 1024) return lt(0, 0);
    if (M >= 768) return lt(32, 1);
    if (M >= 512) return lt(128, 3);
    if (M >= 384) return lt(32, 0);
    if (M >= 256) return lt(0, 0);
    if (M >= 192) return lt(0, 3);
    if (M >= 160) return lt(0, 2);
    if (M >= 128) return lt(32, 0);
    if (M >= 112) return lt(32, 3);
    if (M >= 96) return lt(32, 1);
    if (M >= 72) return lt(128, 1);
    if (M >= 64) return lt(0, 0);
    if (M >= 12) return lt(0, 0);
    if (M == 5 || M == 6) return lt(0, 1);
  }
  rwkv7_v3a_linear_f16_orig_launch(stream, M, K, N, x, weight_orig, y);
}

}  // namespace

void linear_weight_launch(hipStream_t stream, bool gfx90a, LinearGroup group,
                          int M, int K, int N, const half* x, const GpuTensor* w,
                          DeviceBuffer<unsigned char>& workspace, half* y,
                          const ProjectionAdapter* adapter) {
  if (w->is_quantized() && (w->shape.size() != 2 || w->shape[0] != N || w->shape[1] != K))
    throw std::runtime_error("quantized projection shape mismatch: " + w->name);
  if (w->is_quantized() && adapter != nullptr)
    throw std::invalid_argument("adapter latent producer is not implemented for quantized weights");
  if (w->is_asym()) {
    if (profile_summary_enabled())
      record_dispatch_profile("sb6_fused_linear", M, K, N);
    rwkv::hip::rwkv7_asym_linear_launch(stream, M, K, N, x, w->planes.p,
                                        reinterpret_cast<const half2*>(w->scale.p), y, w->quant_bits);
  } else if (w->is_int8()) {
    auto ensure_w8_workspace = [&](std::size_t bytes) {
      if (workspace.n >= bytes) return true;
      hipStreamCaptureStatus status;
      if (hipStreamIsCapturing(stream, &status) != hipSuccess ||
          status != hipStreamCaptureStatusNone) return false;
      workspace.resize(bytes, "alloc W8 workspace");
      return true;
    };
    const std::size_t fp16_bytes = static_cast<std::size_t>(K) * static_cast<std::size_t>(N) * sizeof(half);
    const std::size_t fp16_aligned = (fp16_bytes + 255) & ~std::size_t(255);
    const std::size_t out_f32_bytes = static_cast<std::size_t>(M) * static_cast<std::size_t>(N) * sizeof(float);
    const std::size_t out_f32_aligned = (out_f32_bytes + 255) & ~std::size_t(255);
    constexpr std::size_t kBaseW8WorkspaceBytes = static_cast<std::size_t>(128) << 20;
    constexpr std::size_t kLtTailBytes = static_cast<std::size_t>(32) << 20;
    constexpr std::size_t kMaxW8DequantWorkspaceBytes = static_cast<std::size_t>(192) << 20;
    const std::size_t deq_total_bytes = fp16_aligned + out_f32_aligned + kLtTailBytes;
    if (gfx90a && M >= w8a16_dequant_min_m(K, N) && (K & 15) == 0 &&
        deq_total_bytes <= kMaxW8DequantWorkspaceBytes &&
        ensure_w8_workspace(std::max(kBaseW8WorkspaceBytes, deq_total_bytes))) {
      if (profile_summary_enabled())
        record_dispatch_profile("w8_dequant_fp16", M, K, N);
      auto* deq_w = reinterpret_cast<half*>(workspace.p);
      auto* y_f32 = reinterpret_cast<float*>(workspace.p + fp16_aligned);
      void* lt_ws = workspace.p + fp16_aligned + out_f32_aligned;
      const std::size_t lt_ws_bytes = workspace.n - (fp16_aligned + out_f32_aligned);
      rwkv7_w8a16_unpack_nk_launch(stream, K, N, w->i8.p, deq_w);
      rwkv7_v3a_linear_f16_orig_f32out_launch(stream, M, K, N, x, deq_w,
          lt_ws, lt_ws_bytes, y_f32);
      rwkv7_w8a16_scale_f32_to_f16_launch(stream, M, N, y_f32,
          reinterpret_cast<const half*>(w->scale.p), y);
    } else {
      ensure_w8_workspace(kBaseW8WorkspaceBytes);
      if (profile_summary_enabled())
        record_dispatch_profile("w8_fused_linear", M, K, N);
      rwkv7_w8a16_linear_launch(stream, M, K, N, x, w->i8.p,
          reinterpret_cast<const half*>(w->scale.p), W8BLayout::NK, y, workspace.p, workspace.n);
    }
  } else {
    if (profile_summary_enabled())
      record_dispatch_profile("fp16_orig", M, K, N);
    linear_orig_layout_launch(stream, gfx90a, group, M, K, N, x, hp(w), workspace, y, adapter);
  }
}

void linear_rank_in_launch(
    hipStream_t stream,
    bool gfx90a,
    int rows,
    int K,
    int N,
    const half* x,
    const half* weight,
    const half* weight_t,
    half* y) {
  if (rows <= kLowrankInRowsT) {
    rwkv7_v3a_linear_t_f16_launch(stream, rows, K, N, x, weight_t, y);
  } else if (gfx90a && rows >= 256 && weight_t) {
    // On gfx90a, OP_N/OP_N hits slow MT4x16x64 at large prefill M while small M benefits from GSU8 split-K.
    rwkv7_v3a_linear_f16_orig_launch(stream, rows, K, N, x, weight_t, y);
  } else {
    rwkv7_v3a_linear_f16_launch(stream, rows, K, N, x, weight, y);
  }
}

void linear_rank_out_launch(
    hipStream_t stream,
    bool gfx90a,
    int rows,
    int K,
    int N,
    const half* x,
    const half* weight,
    const half* weight_t,
    half* y) {
  if (rows <= kLowrankOutRowsT && N >= kLowrankFusedMinC) {
    rwkv7_v3a_linear_t_f16_launch(stream, rows, K, N, x, weight_t, y);
  } else if (gfx90a && weight_t) {
    // On gfx90a, OP_T/OP_N avoids rocBLAS Tensile picking slow MT4x16x64 on OP_N/OP_N.
    rwkv7_v3a_linear_f16_orig_launch(stream, rows, K, N, x, weight_t, y);
  } else {
    rwkv7_v3a_linear_f16_launch(stream, rows, K, N, x, weight, y);
  }
}

void linear_rank_out_act_launch(
    hipStream_t stream,
    bool gfx90a,
    int rows,
    int K,
    int N,
    const half* x,
    const half* weight,
    const half* weight_t,
    int act,
    half* act_scratch,
    half* y) {
  if (rows <= kLowrankOutRowsT && N >= kLowrankFusedMinC) {
    rwkv7_v3a_linear_t_act_f16_launch(stream, rows, K, N, x, weight_t, act, y);
    return;
  }
  if (act == 1) {
    rwkv7_act_tanh_launch(stream, x, act_scratch, static_cast<long long>(rows) * K);
  } else {
    rwkv7_act_sigmoid_launch(stream, x, act_scratch, static_cast<long long>(rows) * K);
  }
  if (gfx90a && weight_t) {
    rwkv7_v3a_linear_f16_orig_launch(stream, rows, K, N, act_scratch, weight_t, y);
  } else {
    rwkv7_v3a_linear_f16_launch(stream, rows, K, N, act_scratch, weight, y);
  }
}

}  // namespace rwkv7_server::modeling

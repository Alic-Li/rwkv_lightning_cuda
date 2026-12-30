#ifdef __APPLE__
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "rwkv/vulkan/metal_matmul.hpp"

#include <cstdio>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>

namespace rwkv::vk {
namespace {
constexpr char common[] = R"msl(
#include <metal_stdlib>
using namespace metal;
struct Shape { uint m, k, n, kn, relu; };
inline half epilogue(float v, half scale, uint relu) {
  v *= float(scale);
  if (relu) {
    v = max(v, 0.f);
    v *= v;
  }
  return half(v);
}
)msl";

constexpr char mpp_source[] = R"msl(
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp;
#if RANK_IN
using Weight = half;
// Match linear_wagv_tiled.comp's half rounding before the activation.
inline half activate(float sum, uint act) {
  float v = float(half(sum));
  if (act == 1) {
    float e = exp(-2.f * min(abs(v), 20.f));
    float t = (1.f - e) / (1.f + e);
    return half(v < 0.f ? -t : t);
  }
  if (act == 2) {
    float e = exp(-abs(v));
    return half((v >= 0.f ? 1.f : e) / (1.f + e));
  }
  return half(v);
}
#else
using Weight = int8_t;
#endif
template<bool KN>
inline void project(device half* x, device Weight* w, device half* s, device half* y,
                    constant Shape& p, uint2 tile) {
  using Ext = dextents<int, 2>;
  int m = tile.y * BM, n = tile.x * BN;
  auto a = tensor<device half, Ext, tensor_inline>(x, Ext(p.k, p.m)).slice(0, m);
  auto b = tensor<device Weight, Ext, tensor_inline>(
      w, KN ? Ext(p.n, p.k) : Ext(p.k, p.n)).slice(KN ? n : 0, KN ? 0 : n);
  constexpr auto desc = tensor_ops::matmul2d_descriptor(
      BM, BN, int(dynamic_extent), false, !KN, false);
  tensor_ops::matmul2d<desc, execution_simdgroups<SG>> op;
  auto c = op.template get_destination_cooperative_tensor<decltype(a), decltype(b), float>();
  op.run(a, b, c);
  #pragma unroll
  for (ushort i = 0; i < c.get_capacity(); ++i) {
    auto ij = c.get_multidimensional_index(i);
    uint col = n + ij[0], row = m + ij[1];
    if (row < p.m && col < p.n) {
#if RANK_IN
      y[row * p.n + col] = activate(c[i], p.relu);
#else
      y[row * p.n + col] = epilogue(c[i], s[col], p.relu);
#endif
    }
  }
}
kernel void gemm(device half* x [[buffer(0)]], device Weight* w [[buffer(1)]],
                 device half* s [[buffer(2)]], device half* y [[buffer(3)]],
                 constant Shape& p [[buffer(4)]], uint2 tile [[threadgroup_position_in_grid]]) {
#if !RANK_IN
  if (p.kn) return project<true>(x, w, s, y, p, tile);
#endif
  project<false>(x, w, s, y, p, tile);
}
)msl";

constexpr char simd_source[] = R"msl(
#include <metal_simdgroup_matrix>
kernel void gemm(device const half* x [[buffer(0)]], device const char* w [[buffer(1)]],
                 device const half* s [[buffer(2)]], device half* y [[buffer(3)]],
                 constant Shape& p [[buffer(4)]], uint2 tile [[threadgroup_position_in_grid]],
                 uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup half a[32 * 16], b[16 * 64];
  threadgroup float out[32 * 64];
  uint m = tile.y * 32, n = tile.x * 64;
  uint r = (sg / 2) * 16, c = (sg % 2) * 32;
  simdgroup_float8x8 acc[2][4];
  for (uint i = 0; i < 2; ++i)
    for (uint j = 0; j < 4; ++j)
      acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.f);
  for (uint k = 0; k < p.k; k += 16) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if ((p.k & 15) == 0 && n + 64 <= p.n && (p.n & 3) == 0) {
      uint row = m + tid / 4;
      ((threadgroup half4*)a)[tid] = row < p.m
          ? *((device const packed_half4*)(x + row * p.k + k + (tid % 4) * 4)) : half4(0);
      for (uint i = tid; i < 256; i += 128) {
        uint idx = p.kn ? (k + i / 16) * p.n + n + (i % 16) * 4
                        : (n + i / 4) * p.k + k + (i % 4) * 4;
        ((threadgroup half4*)b)[i] = half4(*((device const packed_char4*)(w + idx)));
      }
    } else {
      for (uint i = tid; i < 512; i += 128) {
        uint row = m + i / 16, l = k + i % 16;
        a[i] = row < p.m && l < p.k ? x[row * p.k + l] : half(0);
      }
      for (uint i = tid; i < 1024; i += 128) {
        uint col = n + (p.kn ? i % 64 : i / 16), l = k + (p.kn ? i / 64 : i % 16);
        b[i] = col < p.n && l < p.k ? half(w[p.kn ? l * p.n + col : col * p.k + l]) : half(0);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint l = 0; l < 16; l += 8) {
      simdgroup_half8x8 left[2], right[4];
      for (uint i = 0; i < 2; ++i)
        simdgroup_load(left[i], a + (r + i * 8) * 16 + l, 16);
      for (uint j = 0; j < 4; ++j) {
        uint col = c + j * 8;
        if (p.kn) simdgroup_load(right[j], b + l * 64 + col, 64);
        else simdgroup_load(right[j], b + col * 16 + l, 16, ulong2(0), true);
        for (uint i = 0; i < 2; ++i)
          simdgroup_multiply_accumulate(acc[i][j], left[i], right[j], acc[i][j]);
      }
    }
  }
  for (uint i = 0; i < 2; ++i)
    for (uint j = 0; j < 4; ++j)
      simdgroup_store(acc[i][j], out + (r + i * 8) * 64 + c + j * 8, 64);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint i = tid; i < 2048; i += 128) {
    uint row = m + i / 64, col = n + i % 64;
    if (row < p.m && col < p.n)
      y[row * p.n + col] = epilogue(out[i], s[col], p.relu);
  }
}
)msl";

struct Pipeline {
  id<MTLComputePipelineState> state;
  int m, n, groups;
};

Pipeline compile(id<MTLDevice> device, bool mpp, int m, int n, int groups, bool rank = false) {
  auto options = [MTLCompileOptions new];
  if (mpp) {
#if __MAC_OS_X_VERSION_MAX_ALLOWED >= 260000
    if (@available(macOS 26.0, *)) options.languageVersion = MTLLanguageVersion4_0;
    else return {};
#else
    return {};
#endif
  } else {
    options.languageVersion = MTLLanguageVersion2_3;
  }
  options.preprocessorMacros = @{@"BM": @(m), @"BN": @(n), @"SG": @(groups), @"RANK_IN": @(int(rank))};
  NSError* error = nil;
  auto src = [NSString stringWithFormat:@"%s%s", common, mpp ? mpp_source : simd_source];
  auto lib = [device newLibraryWithSource:src options:options error:&error];
  auto fn = [lib newFunctionWithName:@"gemm"];
  auto state = fn ? [device newComputePipelineStateWithFunction:fn error:&error] : nil;
  if (!state || state.threadExecutionWidth != 32 || state.maxTotalThreadsPerThreadgroup < groups * 32) {
    std::fprintf(stderr, "[rwkv-vulkan] Metal %s unavailable: %s\n", mpp ? "mpp" : "simdgroup",
                 error ? error.localizedDescription.UTF8String : "incompatible pipeline");
    return {};
  }
  return {state, m, n, groups};
}
}  // namespace

struct MetalContext {
  id<MTLDevice> device;
  id<MTLCommandQueue> queue;
  Pipeline pipeline, rank;
  bool mpp;
};

MetalContext* metal_create(const char* device_name, const char* mode) {
  @autoreleasepool {
    auto ctx = std::make_unique<MetalContext>();
    auto device = MTLCreateSystemDefaultDevice();
    if (!device || std::strcmp(device.name.UTF8String, device_name) ||
        ![device supportsFamily:MTLGPUFamilyApple7]) return nullptr;
    ctx->device = device;
    ctx->queue = [device newCommandQueue];
    if (!ctx->queue) return nullptr;
    const bool automatic = !mode || !*mode || !std::strcmp(mode, "auto");
    if ((automatic && [device supportsFamily:static_cast<MTLGPUFamily>(1010)]) ||
        (!automatic && !std::strcmp(mode, "mpp"))) {
      ctx->pipeline = compile(device, true, 32, 128, 4);
      ctx->mpp = ctx->pipeline.state != nil;
      if (ctx->mpp) ctx->rank = compile(device, true, 32, 64, 2, true);
    }
    if (!ctx->mpp && (automatic || !std::strcmp(mode, "simdgroup")))
      ctx->pipeline = compile(device, false, 32, 64, 4);
    return ctx->pipeline.state ? ctx.release() : nullptr;
  }
}

bool metal_has_rank_in(const MetalContext* ctx) { return ctx && ctx->rank.state != nil; }

int metal_min_rows(const MetalContext* ctx, const char* mode) {
  if (!ctx) return 0;
  // Explicit modes allow measuring the crossover, including sync costs.
  if (mode && *mode && std::strcmp(mode, "auto")) return 8;
  return ctx->mpp ? 48 : 128;
}

void metal_destroy(MetalContext* ctx) { delete ctx; }

const char* metal_status(const MetalContext* ctx) {
  return !ctx ? "0" : ctx->mpp ? "1(mpp)" : "1(simdgroup)";
}

void* metal_new_buffer(MetalContext* ctx, std::size_t size, void** heap) {
  @autoreleasepool {
    if (size > ctx->device.maxBufferLength) return nullptr;
    auto desc = [MTLHeapDescriptor new];
    desc.type = MTLHeapTypePlacement;
    desc.storageMode = MTLStorageModeShared;
    desc.size = size;
    auto h = [ctx->device newHeapWithDescriptor:desc];
    auto buf = [h newBufferWithLength:size options:MTLResourceStorageModeShared offset:0];
    *heap = (__bridge void*)h;  // Kept alive by the buffer.
    return (__bridge_retained void*)buf;
  }
}

void metal_release(void* buffer) {
  if (buffer) CFRelease(buffer);
}

bool metal_submit(MetalContext* ctx, const MetalProjection* jobs, const MetalBuffer* buffers, int count) {
  @autoreleasepool {
    auto command = [ctx->queue commandBuffer];
    auto encoder = [command computeCommandEncoder];
    if (!encoder) return false;
    for (int i = 0; i < count; ++i) {
      const auto& job = jobs[i];
      if (i && jobs[i - 1].y == job.x)
        [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];  // FFN key -> value
      const auto& p = job.scale ? ctx->pipeline : ctx->rank;
      [encoder setComputePipelineState:p.state];
      for (int j = 0; j < 4; ++j) {
        if (j == 2 && !job.scale) continue;
        auto b = buffers[4 * i + j];
        [encoder setBuffer:(__bridge id<MTLBuffer>)b.handle offset:b.offset atIndex:j];
      }
      const int shape[] = {job.m, job.k, job.n, job.kn, job.scale ? job.relu_sq : int(job.activation)};
      [encoder setBytes:shape length:sizeof(shape) atIndex:4];
      [encoder dispatchThreadgroups:MTLSizeMake((job.n - 1) / p.n + 1, (job.m - 1) / p.m + 1, 1)
              threadsPerThreadgroup:MTLSizeMake(32 * p.groups, 1, 1)];
    }
    [encoder endEncoding];
    [command commit];
    [command waitUntilCompleted];
    if (command.status != MTLCommandBufferStatusCompleted)
      throw std::runtime_error(command.error ? command.error.localizedDescription.UTF8String
                                             : "Metal GEMM failed");
    return true;
  }
}
}  // namespace rwkv::vk
#endif

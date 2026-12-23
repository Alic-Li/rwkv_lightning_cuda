#include "linear.hpp"
#include "rwkv/hip/runtime_compat.hpp"
#include "rwkv7_fast_v4_kernels.hip.hpp"
#include "test_common.hpp"

#include <cstring>

int main(int argc, char**) {
  if (!rwkv_test::cuda_device_available()) return 77;
  using rwkv_test::require_cuda;
  using namespace rwkv7_fast_v4;
  using namespace rwkv7_server::modeling;
  int device;
  hipDeviceProp_t props{};
  require_cuda(hipGetDevice(&device), "get device");
  require_cuda(hipGetDeviceProperties(&props, device), "get architecture");
  if (!rwkv_hip::is_cdna_arch(props.gcnArchName)) return 77;

  constexpr int K = 2048, N = 2048, rows = 65;
  GpuTensor w;
  w.shape = {N, K};
  // A permuted identity gives an exact reference even for split-K plans.
  std::vector<half> matrix(N * K, __float2half(0.f));
  for (int n = 0; n < N; ++n) matrix[n * K + (n * 7) % K] = __float2half(1.f);
  w.f16.resize(matrix.size(), "allocate weights");
  require_cuda(hipMemcpy(w.f16.p, matrix.data(), matrix.size() * sizeof(half),
                         hipMemcpyHostToDevice), "upload weights");
  std::vector<half> input(rows * K);
  for (int i = 0; i < rows * K; ++i) input[i] = __float2half(float(i % 37 - 18));
  DeviceBuffer<half> x, y;
  DeviceBuffer<unsigned char> workspace;
  rwkv_test::copy_host_to_device(input, x, "allocate input", "upload input");
  y.resize(rows * N, "allocate output");
  hipStream_t stream;
  require_cuda(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking), "create stream");
  auto run = [&](int m, bool capture) {
    require_cuda(hipMemsetAsync(y.p, 0xff, y.n * sizeof(half), stream), "poison output");
    if (capture) {
      require_cuda(hipStreamSynchronize(stream), "before capture");
      require_cuda(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal), "begin capture");
    }
    linear_weight_launch(stream, true, LinearGroup::AttC2C, m, K, N, x.p, &w, workspace, y.p);
    if (capture) {
      hipGraph_t graph;
      hipGraphExec_t exec;
      require_cuda(hipStreamEndCapture(stream, &graph), "end capture");
      require_cuda(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0), "instantiate");
      require_cuda(hipGraphLaunch(exec, stream), "replay");
      require_cuda(hipStreamSynchronize(stream), "complete graph");
      require_cuda(hipGraphExecDestroy(exec), "destroy exec");
      require_cuda(hipGraphDestroy(graph), "destroy graph");
    }
    require_cuda(hipStreamSynchronize(stream), "complete GEMM");
    const auto result = rwkv_test::copy_device_buffer(y, "read result");
    for (int i = 0; i < m; ++i)
      for (int n = 0; n < N; ++n)
        TEST_EQ(__half2float(result[i * N + n]), __half2float(input[i * K + (n * 7) % K]));
  };
  // Warm the ordinary BLAS handle without tuning a decode shape.
  rwkv7_v3a_linear_f16_orig_launch(stream, 8, K, N, x.p, hp(&w), y.p);
  run(8, true);
  TEST_EQ(workspace.n, std::size_t(0));
  run(8, false);
  TEST_EQ(workspace.n, argc == 1 ? std::size_t(32) << 20 : std::size_t(0));
  run(8, true);
  run(64, false);
  run(65, false);
  require_cuda(hipStreamDestroy(stream), "destroy stream");
}

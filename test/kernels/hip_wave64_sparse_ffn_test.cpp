#include "rwkv7_fast_v4_kernels.hip.hpp"
#include "test_common.hpp"

#include <cstring>
#include <vector>

int main() {
  if (!rwkv_test::cuda_device_available()) return 77;
  int device;
  hipDeviceProp_t props{};
  rwkv_test::require_cuda(hipGetDevice(&device), "get device");
  rwkv_test::require_cuda(hipGetDeviceProperties(&props, device), "get architecture");
  if (std::strncmp(props.gcnArchName, "gfx90a", 6) != 0) return 77;

  constexpr int channels = 4096, features = 16384;
  using rwkv7_fast_v4::DeviceBuffer;
  DeviceBuffer<half> input, weight, output;
  // Give each feature one nonzero weight. Four different input tiles
  // contribute to every output, with exactly representable partial sums.
  std::vector<half> matrix(std::size_t(features) * channels, __float2half(0.f));
  for (int f = 0; f < features; ++f)
    matrix[std::size_t(f) * channels + f % channels] = __float2half(1.f);
  rwkv_test::copy_host_to_device(matrix, weight, "allocate FFN weights", "copy FFN weights");
  output.resize(channels, "allocate output");

  for (int positive_lanes : {64, 1, 0}) {
    std::vector<half> preactivation(features);
    std::vector<float> expected(channels, 0.f);
    for (int f = 0; f < features; ++f) {
      // Rotate the singleton bit across waves, including bit 63.
      const int lane = (f % 64 + f / 64) % 64;
      const float value = lane < positive_lanes ? float(1 + f / channels) : -1.f;
      preactivation[f] = __float2half(value);
      if (value > 0.f) expected[f % channels] += value * value;
    }
    rwkv_test::copy_host_to_device(preactivation, input, "allocate input", "copy input");
    rwkv7_cmix_sparse_down_relu_one_launch(nullptr, channels, features, input.p, weight.p,
                                           output.p, true);
    const auto actual = rwkv_test::copy_device_buffer(output, "read sparse FFN output");
    for (int c = 0; c < channels; ++c)
      TEST_EQ(__half2float(actual[c]), expected[c]);
  }
}

#include "rwkv/runtime/rwkv_server_backend.hpp"
#include "test_common.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

using namespace rwkv7_server;

// Run the same prompt in different slots and compare every logit to the
// single-row trajectory. A change to the first argmax is already a failure.
int main(int argc, char** argv) {
  const char* model = std::getenv("RWKV_TEST_MODEL_PATH");
  if (!model || !*model) return 77;
  const bool fp32 = argc > 1 && std::string_view(argv[1]) == "--wkv32";
  const int arg = fp32 ? 2 : 1;
  const int steps = argc > arg ? std::stoi(argv[arg]) : 8;
  TEST_CHECK(steps > 0);
  ModelBackend backend(model, fp32, false, "off", {}, false, {}, {}, true);
  const int vocab = backend.vocab_size();
  if (vocab != 65536) return 77;
  // User: Write a detailed story about a scientist exploring Mars.\n\nAssistant:
  const std::vector<int64_t> prompt{24281, 59, 37580, 332, 55975, 39831, 37598, 332,
                                    60455, 59686, 29352, 47, 261, 5585, 41693, 59};
  std::vector<float> reference(size_t(steps) * vocab);
  for (int batch : {1, 4, 8, 16, 32}) {
    auto pool = backend.create_state(batch);
    DeviceLogits logits;
    VarlenForwardBatch request;
    request.cu_seqlens.push_back(0);
    for (int i = 0; i < batch; ++i) {
      request.tokens.insert(request.tokens.end(), prompt.begin(), prompt.end());
      request.cu_seqlens.push_back(static_cast<int32_t>(request.tokens.size()));
      request.slot_indices.push_back(batch - i - 1);
      request.output_seqs.push_back(i);
      request.output_slots.push_back(batch - i - 1);
    }
    backend.forward_varlen_async(request, pool, logits);
    std::vector<float> values(size_t(batch) * vocab);
    for (int t = 0; t < steps; ++t) {
      backend.sync_decode(logits);
      rwkv7_fast_v4::check_cuda(cudaMemcpy(values.data(), logits.values.p, values.size() * sizeof(float),
                                          cudaMemcpyDeviceToHost), "read dense logits");
      float* expected = reference.data() + size_t(t) * vocab;
      if (batch == 1) {
        std::copy_n(values.data(), vocab, expected);
        TEST_CHECK(std::all_of(expected, expected + vocab, [](float v) { return std::isfinite(v); }));
      }
      for (int i = 0; i < batch; ++i) {
        const float* actual = values.data() + size_t(i) * vocab;
        const auto mismatch = std::mismatch(expected, expected + vocab, actual);
        if (mismatch.first != expected + vocab)
          throw std::runtime_error("dense logits differ at batch " + std::to_string(batch) +
                                   " slot " + std::to_string(i) + " step " + std::to_string(t + 1) +
                                   " vocab index " + std::to_string(mismatch.first - expected));
      }
      if (t + 1 == steps) break;
      const auto token = std::max_element(expected, expected + vocab) - expected;
      backend.forward_decode_indexed_async(std::vector<int64_t>(batch, token), request.slot_indices, pool, logits);
    }
    std::cout << "WKV" << (fp32 ? 32 : 16) << " batch " << batch << " matched " << steps << " steps" << std::endl;
  }
}

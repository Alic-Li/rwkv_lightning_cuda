#include "rwkv/runtime/rwkv_server_backend.hpp"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <string>

using namespace rwkv7_server;

int main(int argc, char** argv) {
  const char* model = std::getenv("RWKV_TEST_MODEL_PATH");
  const char* path = std::getenv("RWKV_TEST_MTP_PATH");
  if (!model || !*model || !path || !*path) return 77;
  MtpOptions mtp{path};
  bool sparse = false, strict = false;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--sparse") sparse = true;
    else if (arg == "--strict-batch-parity") strict = true;
    else if (arg == "--mtp-k" && i + 1 < argc) mtp.depth = std::stoi(argv[++i]);
    else throw std::invalid_argument("invalid MTP test option: " + arg);
  }
  ModelBackend backend(model, false, sparse, sparse ? "no-fc" : "off", {}, false, {}, mtp, strict);
  auto spec = backend.speculative_decoder();
  if (!spec) throw std::runtime_error("MTP not active");
  auto ref = backend.create_state(1);
  auto pool = backend.create_state(2);
  DeviceLogits expected, actual;
  const int v = backend.vocab_size();
  actual.values.resize(2 * v, "test logits");
  std::vector<float> a(v), b(v);
  int token = 0;
  int accepted = 0;
  double worst = 0;
  for (int step = 0; step < 96; ++step) {
    // Teacher force periodic off-distribution tokens to reject a draft.
    if (step % 11 == 6) token = 60000 + step;
    backend.forward_decode({token}, ref, expected);
    accepted += spec->advance(token, 1, pool, actual);
    int elapsed[2];
    rwkv7_fast_v4::check_cuda(cudaMemcpy(elapsed, pool.elapsed.p, sizeof(elapsed), cudaMemcpyDeviceToHost),
                              "test elapsed");
    if (elapsed[0] != 0 || elapsed[1] != step + 1) throw std::runtime_error("incorrect committed MTP prefix");
    rwkv7_fast_v4::check_cuda(
        cudaMemcpy(a.data(), expected.values.p, v * sizeof(float), cudaMemcpyDeviceToHost), "reference");
    rwkv7_fast_v4::check_cuda(
        cudaMemcpy(b.data(), actual.values.p + v, v * sizeof(float), cudaMemcpyDeviceToHost), "verified");
    double err = 0, energy = 0;
    for (int i = 0; i < v; ++i) {
      double diff = a[i] - b[i];
      err += diff * diff;
      energy += a[i] * a[i];
    }
    double rel = std::sqrt(err / energy);
    if (strict ? rel != 0.0 : !(rel < 0.01))
      throw std::runtime_error("MTP relative logits error " + std::to_string(rel) + " at step " +
                               std::to_string(step));
    worst = std::max(worst, rel);
    token = std::max_element(a.begin(), a.end()) - a.begin();
  }
  if (!accepted) throw std::runtime_error("MTP never reused a verified prefix");
  std::cout << "accepted " << accepted << " drafts, worst relative logits error " << std::scientific
            << std::setprecision(6) << worst << '\n';
}

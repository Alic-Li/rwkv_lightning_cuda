#include "rwkv/runtime/rwkv_server_backend.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string_view>
#include <vector>

using namespace rwkv7_server;

int main(int argc, char** argv) {
  const char* model = std::getenv("RWKV_TEST_MODEL_PATH");
  const char* path = std::getenv("RWKV_TEST_MTP_PATH");
  if (!model || !*model || !path || !*path) return 77;
  // The maximum shape needs over 8 GiB just for WKV prefixes at K=3.
  // Keep the default test small enough for machines with limited free VRAM.
  int B = 3;
  bool strict = false;
  for (int i = 1; i < argc; ++i) {
    const std::string_view arg(argv[i]);
    if (arg == "--large") B = MtpOptions::MaxBatch;
    else if (arg == "--default-limit") B = MtpOptions{}.max_batch_size;
    else if (arg == "--strict-batch-parity") strict = true;
    else throw std::invalid_argument("invalid MTP batch test option: " + std::string(arg));
  }
  MtpOptions mtp{path};
  if (B == MtpOptions::MaxBatch) mtp.max_batch_size = B;
  ModelBackend backend(model, false, false, "off", {}, false, {}, mtp, strict);
  const std::vector<int> probes{0, B / 2, B - 1};
  std::vector<int> slots(B);
  for (int i = 0; i < B; ++i) slots[i] = B + 1 - i;
  slots[B / 2] = 1;
  auto spec = backend.speculative_decoder(B);
  if (!spec || backend.speculative_decoder(mtp.max_batch_size + 1))
    throw std::runtime_error("MTP batch dispatch");
  auto pool = backend.create_state(B + 2);
  DeviceLogits actual, expected;
  const int v = backend.vocab_size();
  actual.values.resize((B + 2) * v, "test logits");
  std::vector<GenerationState> refs(B);
  for (int i : probes) refs[i] = backend.create_state(1);
  std::vector<int64_t> tokens(B);
  for (int i = 0; i < B; ++i) tokens[i] = i * 123;
  tokens.back() = 1234;
  std::vector<float> a(v), b(v);
  std::vector<int> lengths(B + 2), elapsed(B + 2);
  double worst = 0;
  int accepted = 0;
  // Each reference sees only its own committed token stream. Check both
  // cursor hits and the first token of each new verification sweep.
  auto check = [&](int i) {
    backend.forward_decode({tokens[i]}, refs[i], expected);
    ++lengths[slots[i]];
    rwkv7_fast_v4::check_cuda(cudaMemcpy(a.data(), expected.values.p, v * sizeof(float),
                                        cudaMemcpyDeviceToHost), "reference logits");
    rwkv7_fast_v4::check_cuda(cudaMemcpy(b.data(), actual.values.p + slots[i] * v, v * sizeof(float),
                                        cudaMemcpyDeviceToHost), "batched logits");
    double err = 0, energy = 0;
    for (int j = 0; j < v; ++j) {
      double diff = a[j] - b[j];
      err += diff * diff;
      energy += a[j] * a[j];
    }
    const double rel = std::sqrt(err / energy);
    if (strict ? rel != 0.0 : !(rel < 0.01))
      throw std::runtime_error("bad MTP logits, row " + std::to_string(i) + " step " +
                               std::to_string(lengths[slots[i]]) + " error " + std::to_string(rel));
    worst = std::max(worst, rel);
    tokens[i] = std::max_element(a.begin(), a.end()) - a.begin();
    if (lengths[slots[i]] % (7 + i) == 3) tokens[i] = 60000 + i;
  };
  for (int sweep = 0; sweep < 32; ++sweep) {
    spec->verify_batch(tokens, slots, pool, actual);
    for (int i = 0; i < B; ++i) {
      if (std::find(probes.begin(), probes.end(), i) == probes.end()) {
        // Force a new sweep for unprobed rows regardless of their guesses.
        ++lengths[slots[i]];
        ++tokens[i];
        continue;
      }
      check(i);
      while (spec->accept(i, tokens[i], slots[i], pool, actual)) {
        spec->sync_accepted();
        ++accepted;
        check(i);
      }
    }
    rwkv7_fast_v4::check_cuda(cudaMemcpy(elapsed.data(), pool.elapsed.p, elapsed.size() * sizeof(int),
                                        cudaMemcpyDeviceToHost), "elapsed");
    if (lengths != elapsed) throw std::runtime_error("incorrect slot lengths");
  }
  if (!accepted) throw std::runtime_error("no batched draft accepted");
  std::cout << "accepted " << accepted << " drafts, worst relative logits error "
            << std::scientific << std::setprecision(6) << worst << '\n';
}

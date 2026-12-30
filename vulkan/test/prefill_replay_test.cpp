#include "rwkv/runtime/rwkv_server_backend.hpp"

#include <openssl/sha.h>

#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <numeric>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace {
template <class T>
void compare(const rwkv7_fast_v4::DeviceBuffer<T>& a, const rwkv7_fast_v4::DeviceBuffer<T>& b,
             const char* name, int step) {
  if (a.n != b.n || a.n == 0) throw std::runtime_error("invalid size for " + std::string(name));
  std::vector<unsigned char> x(a.n * sizeof(T)), y(x.size());
  if (cudaMemcpy(x.data(), a.p, x.size(), cudaMemcpyDeviceToHost) != cudaSuccess ||
      cudaMemcpy(y.data(), b.p, y.size(), cudaMemcpyDeviceToHost) != cudaSuccess)
    throw std::runtime_error("device read failed");
  if (x != y) throw std::runtime_error(std::string(name) + " mismatch at step " + std::to_string(step));
}

// Keep the full readbacks in this opt-in regression. Shortening them or
// restarting the model before the single-row chunks can hide GPU faults.
template <class T>
void snapshot(const rwkv7_fast_v4::DeviceBuffer<T>& buffer, std::size_t count,
              std::vector<unsigned char>& hashes, std::size_t start = 0) {
  if (!count || start > buffer.n || count > buffer.n - start) throw std::runtime_error("invalid snapshot size");
  std::vector<T> data(count);
  const std::size_t bytes = count * sizeof(T);
  if (cudaMemcpy(data.data(), buffer.p + start, bytes, cudaMemcpyDeviceToHost) != cudaSuccess)
    throw std::runtime_error("snapshot read failed");
  if constexpr (std::is_same_v<T, float>) {
    for (float value : data) {
      if (!std::isfinite(value)) throw std::runtime_error("nonfinite snapshot");
    }
  }
  const auto offset = hashes.size();
  hashes.resize(offset + SHA256_DIGEST_LENGTH);
  if (!SHA256(reinterpret_cast<const unsigned char*>(data.data()), bytes, hashes.data() + offset))
    throw std::runtime_error("snapshot digest failed");
}

void save_state(const rwkv7_server::GenerationState& state, std::vector<unsigned char>& hashes) {
  snapshot(state.shift, state.shift.n, hashes);
  snapshot(state.wkv_state, state.wkv_state.n, hashes);
  snapshot(state.elapsed, state.elapsed.n, hashes);
}

void print_digest(const char* label, const std::vector<unsigned char>& hashes) {
  std::array<unsigned char, SHA256_DIGEST_LENGTH> digest{};
  if (!SHA256(hashes.data(), hashes.size(), digest.data())) throw std::runtime_error("snapshot digest failed");
  constexpr char hex[] = "0123456789abcdef";
  std::cout << label << "=";
  for (auto value : digest) std::cout << hex[value >> 4] << hex[value & 15];
  std::cout << '\n';
}

std::vector<std::int64_t> random_tokens(std::mt19937& rng, int vocab_size, int count) {
  std::vector<std::int64_t> ids(count);
  for (auto& id : ids) id = rng() % vocab_size;
  return ids;
}

// Cross-process comparison keeps device initialization and any cached graphs
// independent. The reference contains exactly the active rows, in sweep order.
void compare_logits(rwkv7_server::ModelBackend& model, const char* path, bool save) {
  std::fstream file(path, std::ios::binary | (save ? std::ios::out : std::ios::in));
  if (!file) throw std::runtime_error("cannot open logit reference");
  file.exceptions(std::ios::failbit | std::ios::badbit);
  std::mt19937 rng(1380668983u);
  const int vocab = model.vocab_size();
  auto run = [&](int batch, int length, int decode_steps) {
    auto state = model.create_state(batch);
    rwkv7_server::DeviceLogits logits;
    std::vector<std::vector<std::int64_t>> prompt(batch);
    for (auto& row : prompt) row = random_tokens(rng, vocab, length);
    model.forward_prefill(prompt, state, logits);
    double max_abs = 0, diff2 = 0, ref2 = 0;
    int matches = 0;
    const int steps = std::max(1, decode_steps);
    std::vector<float> values(std::size_t(batch) * vocab), reference(values.size());
    for (int i = 0; i < steps; ++i) {
      if (decode_steps) model.forward_decode(random_tokens(rng, vocab, batch), state, logits);
      const auto bytes = values.size() * sizeof(float);
      if (logits.rows != batch || logits.vocab_size != vocab ||
          cudaMemcpy(values.data(), logits.values.p, bytes, cudaMemcpyDeviceToHost) != cudaSuccess)
        throw std::runtime_error("logit read failed");
      for (float value : values)
        if (!std::isfinite(value)) throw std::runtime_error("nonfinite logit");
      if (save) {
        file.write(reinterpret_cast<const char*>(values.data()), bytes);
        continue;
      }
      file.read(reinterpret_cast<char*>(reference.data()), bytes);
      for (int row = 0; row < batch; ++row) {
        auto a = values.data() + row * vocab;
        auto b = reference.data() + row * vocab;
        matches += std::max_element(a, a + vocab) - a == std::max_element(b, b + vocab) - b;
      }
      for (std::size_t j = 0; j < values.size(); ++j) {
        const double ref = reference[j];
        if (!std::isfinite(ref)) throw std::runtime_error("nonfinite reference");
        const double diff = values[j] - ref;
        max_abs = std::max(max_abs, std::abs(diff));
        diff2 += diff * diff;
        ref2 += ref * ref;
      }
    }
    if (!save) {
      if (ref2 == 0) throw std::runtime_error("zero logit reference");
      std::cout << batch << "x" << (decode_steps ? 1 : length) << " greedy=" << matches << "/"
                << steps * batch << " max_abs=" << max_abs << " relative_l2=" << std::sqrt(diff2 / ref2) << "\n";
    }
  };
  for (int batch : {1, 4, 8, 12, 16, 24, 32, 40, 48, 64}) run(batch, 32, 4);
  for (int batch : {1, 4, 8}) run(batch, 256, 0);
  run(1, 1024, 0);
  if (!save && file.peek() != EOF) throw std::runtime_error("unexpected trailing logits");
  file.close();
}

// Use one state throughout. Generate the next tokens before timing and read
// back only at the end so that copies do not interrupt a run of slow steps.
void check_decode_soak(rwkv7_server::ModelBackend& model, int batch, int steps) {
  std::mt19937 rng(1380668983u);
  auto state = model.create_state(batch);
  rwkv7_server::DeviceLogits logits;
  std::vector<std::vector<std::int64_t>> prompt(batch);
  for (auto& row : prompt) row = random_tokens(rng, model.vocab_size(), 32);
  model.forward_prefill(prompt, state, logits);
  for (int i = 0; i < 12; ++i) model.forward_decode(random_tokens(rng, model.vocab_size(), batch), state, logits);

  using Clock = std::chrono::steady_clock;
  std::vector<double> ms(steps);
  for (auto& sample : ms) {
    const auto ids = random_tokens(rng, model.vocab_size(), batch);
    const auto start = Clock::now();
    model.forward_decode(ids, state, logits);
    sample = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
  }
  std::sort(ms.begin(), ms.end());
  const double mean = std::accumulate(ms.begin(), ms.end(), 0.0) / ms.size();
  const auto last = ms.size() - 1;
  const auto p95 = ms.size() - ms.size() / 20 - 1;
  std::cout << "batch=" << batch << " steps=" << ms.size()
            << " median_ms=" << (ms[last / 2] + ms[ms.size() / 2]) / 2 << " mean_ms=" << mean
            << " p95_ms=" << ms[p95] << " max_ms=" << ms.back()
            << " tok_s=" << 1000.0 * batch / mean << std::endl;

  std::vector<unsigned char> hashes;
  snapshot(logits.values, static_cast<std::size_t>(batch) * model.vocab_size(), hashes);
  save_state(state, hashes);
  print_digest("decode_soak_sha256", hashes);
}

// Rotate the selected slots across graph replays. Include the inactive
// slots in the final state snapshot to catch stray recurrent updates.
void check_indexed_sweep(rwkv7_server::ModelBackend& model) {
  std::mt19937 rng(1380668983u);
  std::vector<unsigned char> hashes;
  for (int batch : {1, 2, 3, 4, 5, 6, 7, 8, 16, 65, 160}) {
    const int capacity = batch + 2;
    auto state = model.create_state(capacity);
    rwkv7_server::DeviceLogits logits;
    std::vector<std::int32_t> slots(batch);
    for (int step = 0; step < 12; ++step) {
      for (int row = 0; row < batch; ++row) slots[row] = (capacity - 1 - row + step) % capacity;
      model.forward_decode_indexed_async(random_tokens(rng, model.vocab_size(), batch), slots, state, logits);
      model.sync_decode(logits);
      // The output is a slot-indexed pool. Its first batch rows may
      // contain inactive slots that have never been written.
      const std::size_t vocab = model.vocab_size();
      for (auto slot : slots) snapshot(logits.values, vocab, hashes, slot * vocab);
    }
    save_state(state, hashes);
  }
  print_digest("indexed_sweep_sha256", hashes);
}

// Replay the large-batch projection boundaries with a single token stream.
// Hash each full FP32 output before the next replay reuses its storage.
void check_logits_sweep(rwkv7_server::ModelBackend& model, const std::vector<int>& batches,
                        int prompt_length, int steps, const char* label) {
  std::mt19937 rng(1380668983u);
  std::vector<unsigned char> hashes;
  for (int batch : batches) {
    auto state = model.create_state(batch);
    rwkv7_server::DeviceLogits logits;
    std::vector<std::vector<std::int64_t>> prompt(batch);
    for (auto& row : prompt) row = random_tokens(rng, model.vocab_size(), prompt_length);
    model.forward_prefill(prompt, state, logits);
    for (int step = 0; step < steps; ++step) {
      model.forward_decode(random_tokens(rng, model.vocab_size(), batch), state, logits);
      if (logits.rows != batch || logits.vocab_size != model.vocab_size())
        throw std::runtime_error("unexpected decode output shape");
      snapshot(logits.values, static_cast<std::size_t>(batch) * model.vocab_size(), hashes);
    }
  }
  print_digest(label, hashes);
}

void check_state_sweep(rwkv7_server::ModelBackend& model) {
  std::mt19937 rng(1380668983u);
  std::vector<unsigned char> hashes;
  for (int batch : {1, 8, 32, 48, 63, 64, 65, 80, 96, 127, 128, 129, 192, 255, 256}) {
    std::cerr << "Checking batch " << batch << '\n';
    auto state = model.create_state(batch);
    rwkv7_server::DeviceLogits logits;
    std::vector<std::vector<std::int64_t>> prompt(batch);
    for (auto& row : prompt) row = random_tokens(rng, model.vocab_size(), batch == 1 ? 128 : 2);
    const auto count = static_cast<std::size_t>(batch) * model.vocab_size();
    model.forward_prefill(prompt, state, logits);
    snapshot(logits.values, count, hashes);
    for (int step = 0; step < 6; ++step) {
      model.forward_decode(random_tokens(rng, model.vocab_size(), batch), state, logits);
      snapshot(logits.values, count, hashes);
    }
    save_state(state, hashes);
  }
  for (int length : {64, 65, 96, 128, 128, 129, 192, 256}) {
    std::cerr << "Checking chunk length " << length << '\n';
    auto state = model.create_state(1);
    rwkv7_server::DeviceLogits logits;
    for (int step = 0; step < 3; ++step) {
      model.forward_prefill({random_tokens(rng, model.vocab_size(), length)}, state, logits);
      snapshot(logits.values, model.vocab_size(), hashes);
      save_state(state, hashes);
    }
  }
  print_digest("state_sweep_sha256", hashes);
}

// Alternate cached graphs with different durations. The reference always
// goes through explicit async submission followed by ordinary stream sync.
void check_decode_waits(rwkv7_server::ModelBackend& model, std::mt19937& rng) {
  struct Pair {
    rwkv7_server::GenerationState a, b;
    rwkv7_server::DeviceLogits immediate, deferred;
  };
  std::array<Pair, 3> runs{};
  constexpr int batches[] = {16, 1, 32};
  for (std::size_t i = 0; i < runs.size(); ++i) {
    auto& run = runs[i];
    run.a = model.create_state(batches[i]);
    run.b = model.create_state(batches[i]);
    std::vector<std::vector<std::int64_t>> prompt(batches[i], std::vector<std::int64_t>(8));
    for (auto& row : prompt)
      for (auto& t : row) t = rng() % model.vocab_size();
    model.forward_prefill(prompt, run.a, run.immediate);
    model.forward_prefill(prompt, run.b, run.deferred);
  }
  for (int step = 1; step <= 12; ++step) {
    for (std::size_t i = 0; i < runs.size(); ++i) {
      auto& run = runs[i];
      std::vector<std::int64_t> tokens(batches[i]);
      for (auto& t : tokens) t = rng() % model.vocab_size();
      if (step == 8) {
        model.forward_decode_async(tokens, run.a, run.immediate);
        model.sync_decode(run.immediate);
      } else {
        model.forward_decode(tokens, run.a, run.immediate);
      }
      model.forward_decode_async(tokens, run.b, run.deferred);
      model.sync_decode(run.deferred);
      compare(run.immediate.values, run.deferred.values, "decode logits", step);
    }
  }
  for (auto& run : runs) {
    compare(run.a.shift, run.b.shift, "decode shift", 12);
    compare(run.a.wkv_state, run.b.wkv_state, "decode WKV", 12);
    compare(run.a.elapsed, run.b.elapsed, "decode elapsed", 12);
  }
  std::cout << "36 matching decode outputs and 3 matching final states across sync modes\n";
}
}  // namespace

int main(int argc, char** argv) {
  const bool sweep = argc == 3 && std::string(argv[2]) == "--state-sweep";
  const bool wide = argc == 3 && std::string(argv[2]) == "--wide-sweep";
  const bool mid = argc == 3 && std::string(argv[2]) == "--mid-sweep";
  const bool ffn = argc == 3 && std::string(argv[2]) == "--ffn-sweep";
  const bool indexed = argc == 3 && std::string(argv[2]) == "--indexed-sweep";
  int first_batch = 0, last_batch = 0;
  int steps = 360;
  std::string mode = "off";
  const bool save = argc == 5 && std::string(argv[2]) == "--save-logits";
  const bool compare_file = argc == 5 && std::string(argv[2]) == "--compare-logits";
  if ((save || compare_file) && (std::string(argv[4]) == "off" || std::string(argv[4]) == "no-fc")) {
    rwkv7_server::ModelBackend model(argv[1], false, true, argv[4]);
    compare_logits(model, argv[3], save);
    return 0;
  }
  if (argc >= 4 && argc <= 6 && std::string(argv[2]) == "--decode-soak") {
    const auto positive = [](const std::string& arg) {
      int value = 0;
      const char* end = arg.data() + arg.size();
      const auto result = std::from_chars(arg.data(), end, value);
      return result.ec == std::errc{} && result.ptr == end && value > 0 ? value : 0;
    };
    const std::string range = argv[3];
    const auto dash = range.find('-');
    first_batch = positive(range.substr(0, dash));
    last_batch = dash == std::string::npos ? first_batch : positive(range.substr(dash + 1));
    if (argc >= 5) steps = positive(argv[4]);
    if (argc == 6) mode = argv[5];
    if (last_batch < first_batch || last_batch > 256 || !steps || (mode != "off" && mode != "no-fc"))
      first_batch = 0;
  }
  if (argc != 2 && !sweep && !wide && !mid && !ffn && !indexed && !first_batch) {
    std::cerr << "usage: rwkv_vulkan_prefill_replay_test MODEL [--state-sweep | --wide-sweep | --mid-sweep | --ffn-sweep | --indexed-sweep | "
                 "--save-logits FILE off|no-fc | --compare-logits FILE off|no-fc | "
                 "--decode-soak FIRST[-LAST] [STEPS [off|no-fc]]] (1 <= FIRST <= LAST <= 256)\n";
    return 2;
  }
  rwkv7_server::ModelBackend model(argv[1], false, true, mode);
  if (mid) {
    // Include every partial row tile and both ends of the two-plane range.
    std::vector<int> batches(129 - 32 + 1);
    std::iota(batches.begin(), batches.end(), 32);
    check_logits_sweep(model, batches, 2, 3, "mid_sweep_sha256");
    return 0;
  }
  if (wide) {
    check_logits_sweep(model, {128, 129, 144, 159, 160, 161, 176, 192, 193, 224, 225, 255, 256},
                       2, 4, "wide_sweep_sha256");
    return 0;
  }
  if (ffn) {
    // Include both neighbors of the five-plane FFN decode path.
    std::vector<int> batches(27);
    std::iota(batches.begin(), batches.end(), 7);
    check_logits_sweep(model, batches, 32, 6, "ffn_sweep_sha256");
    return 0;
  }
  if (indexed) {
    check_indexed_sweep(model);
    return 0;
  }
  if (first_batch) {
    std::cout << "cmix_sparse=" << mode << "\n";
    // Reuse the loaded weights. Each batch starts from fresh state and the same seed.
    for (int batch = first_batch; batch <= last_batch; ++batch)
      check_decode_soak(model, batch, steps);
    return 0;
  }
  if (sweep) {
    check_state_sweep(model);
    return 0;
  }
  auto a = model.create_state(1);
  auto b = model.create_state(1);
  rwkv7_server::DeviceLogits reused;
  std::mt19937 rng(1380668983u);
  int step = 0;
  // Distinct token IDs on each replay. Exercise a short tail, recapture and decode.
  // Switching from 64 to 65 introduces a one-row edge in the second
  // RKV workgroup. Also exercise both larger row-grid transitions.
  for (int length : {128, 128, 128, 128, 128, 128, 128, 128, 17, 128, 128, 128, 1,
                     64, 64, 64, 65, 65, 65, 129, 193}) {
    std::vector<std::int64_t> tokens(length);
    for (auto& t : tokens) t = rng() % model.vocab_size();
    rwkv7_server::DeviceLogits fresh;
    if (length == 1) {
      model.forward_decode(tokens, a, reused);
      model.forward_decode(tokens, b, fresh);
    } else {
      model.forward_prefill({tokens}, a, reused);
      model.forward_prefill({tokens}, b, fresh);
    }
    ++step;
    compare(reused.values, fresh.values, "logits", step);
    compare(a.shift, b.shift, "shift", step);
    compare(a.wkv_state, b.wkv_state, "WKV", step);
    compare(a.elapsed, b.elapsed, "elapsed", step);
  }
  std::cout << step << " bitwise matches for logits and recurrent state\n";
  check_decode_waits(model, rng);
}

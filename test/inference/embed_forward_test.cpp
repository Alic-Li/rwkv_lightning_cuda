#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <string>
#include <vector>

#include "rwkv/io/pth_writer.hpp"
#include "rwkv/runtime/rwkv_server_backend.hpp"
#include "test_common.hpp"

namespace {

constexpr int kLayers = 2;
constexpr int kChannels = 128;
constexpr int kHeads = 2;
constexpr int kHeadSize = 64;
constexpr int kVocab = 65536;
constexpr int kFfn = 512;
constexpr int kRank = 32;

struct TempFileGuard {
  std::filesystem::path path;
  explicit TempFileGuard(std::filesystem::path p) : path(std::move(p)) {}
  ~TempFileGuard() {
    std::error_code ec;
    std::filesystem::remove(path, ec);
  }
};

std::vector<std::uint8_t> to_bf16_bytes(const std::vector<float>& vals) {
  std::vector<std::uint8_t> out(vals.size() * 2);
  for (std::size_t i = 0; i < vals.size(); ++i) {
    std::uint32_t bits = 0;
    std::memcpy(&bits, &vals[i], sizeof(bits));
    const std::uint16_t bf16 = static_cast<std::uint16_t>(bits >> 16);
    out[i * 2] = static_cast<std::uint8_t>(bf16 & 0xFFu);
    out[i * 2 + 1] = static_cast<std::uint8_t>((bf16 >> 8) & 0xFFu);
  }
  return out;
}

llm_infer::WriteTensor make_bf16_tensor(
    const std::string& name,
    std::vector<int> shape,
    float scale,
    float bias,
    int seed) {
  std::size_t n = 1;
  for (int d : shape) n *= static_cast<std::size_t>(d);
  std::vector<float> vals(n);
  for (std::size_t i = 0; i < n; ++i) {
    vals[i] = bias + scale * std::sin(static_cast<float>(i + static_cast<std::size_t>(seed) * 17) * 0.037f);
  }
  llm_infer::WriteTensor t;
  t.name = name;
  t.shape = std::move(shape);
  t.bf16 = true;
  t.data = to_bf16_bytes(vals);
  return t;
}

void write_synthetic_rwkv7_pth(const std::string& path) {
  std::vector<llm_infer::WriteTensor> tensors;
  int seed = 1;

  tensors.push_back(make_bf16_tensor("emb.weight", {kVocab, kChannels}, 0.15f, 0.0f, seed++));
  tensors.push_back(make_bf16_tensor("ln_out.weight", {kChannels}, 0.10f, 1.0f, seed++));
  tensors.push_back(make_bf16_tensor("ln_out.bias", {kChannels}, 0.05f, 0.0f, seed++));
  tensors.push_back(make_bf16_tensor("head.weight", {kVocab, kChannels}, 0.08f, 0.0f, seed++));

  for (int l = 0; l < kLayers; ++l) {
    const std::string p = "blocks." + std::to_string(l) + ".";
    if (l == 0) {
      // Non-trivial ln0 weights verify unfolded emb + ln0 parity.
      tensors.push_back(make_bf16_tensor(p + "ln0.weight", {kChannels}, 0.15f, 1.15f, seed++));
      tensors.push_back(make_bf16_tensor(p + "ln0.bias", {kChannels}, 0.05f, -0.08f, seed++));
    }
    tensors.push_back(make_bf16_tensor(p + "ln1.weight", {kChannels}, 0.08f, 1.0f, seed++));
    tensors.push_back(make_bf16_tensor(p + "ln1.bias", {kChannels}, 0.03f, 0.0f, seed++));
    tensors.push_back(make_bf16_tensor(p + "ln2.weight", {kChannels}, 0.08f, 1.0f, seed++));
    tensors.push_back(make_bf16_tensor(p + "ln2.bias", {kChannels}, 0.03f, 0.0f, seed++));

    for (const char* mix : {"att.x_r", "att.x_w", "att.x_k", "att.x_v", "att.x_a", "att.x_g"}) {
      tensors.push_back(make_bf16_tensor(p + mix, {kChannels}, 0.25f, 0.5f, seed++));
    }
    for (const char* proj : {"att.receptance.weight", "att.key.weight", "att.value.weight", "att.output.weight"}) {
      tensors.push_back(make_bf16_tensor(p + proj, {kChannels, kChannels}, 0.06f, 0.0f, seed++));
    }
    tensors.push_back(make_bf16_tensor(p + "att.w0", {kChannels}, 0.20f, -0.5f, seed++));
    tensors.push_back(make_bf16_tensor(p + "att.w1", {kChannels, kRank}, 0.08f, 0.0f, seed++));
    tensors.push_back(make_bf16_tensor(p + "att.w2", {kRank, kChannels}, 0.08f, 0.0f, seed++));
    tensors.push_back(make_bf16_tensor(p + "att.a0", {kChannels}, 0.15f, 0.0f, seed++));
    tensors.push_back(make_bf16_tensor(p + "att.a1", {kChannels, kRank}, 0.08f, 0.0f, seed++));
    tensors.push_back(make_bf16_tensor(p + "att.a2", {kRank, kChannels}, 0.08f, 0.0f, seed++));
    tensors.push_back(make_bf16_tensor(p + "att.g1", {kChannels, kRank}, 0.08f, 0.0f, seed++));
    tensors.push_back(make_bf16_tensor(p + "att.g2", {kRank, kChannels}, 0.08f, 0.0f, seed++));
    tensors.push_back(make_bf16_tensor(p + "att.k_k", {kChannels}, 0.15f, 0.8f, seed++));
    tensors.push_back(make_bf16_tensor(p + "att.k_a", {kChannels}, 0.15f, 0.5f, seed++));
    tensors.push_back(make_bf16_tensor(p + "att.r_k", {kHeads, kHeadSize}, 0.10f, 0.1f, seed++));
    tensors.push_back(make_bf16_tensor(p + "att.ln_x.weight", {kChannels}, 0.05f, 1.0f, seed++));
    tensors.push_back(make_bf16_tensor(p + "att.ln_x.bias", {kChannels}, 0.02f, 0.0f, seed++));

    if (l > 0) {
      tensors.push_back(make_bf16_tensor(p + "att.v0", {kChannels}, 0.15f, 0.2f, seed++));
      tensors.push_back(make_bf16_tensor(p + "att.v1", {kChannels, kRank}, 0.08f, 0.0f, seed++));
      tensors.push_back(make_bf16_tensor(p + "att.v2", {kRank, kChannels}, 0.08f, 0.0f, seed++));
    }

    tensors.push_back(make_bf16_tensor(p + "ffn.x_k", {kChannels}, 0.25f, 0.5f, seed++));
    tensors.push_back(make_bf16_tensor(p + "ffn.key.weight", {kFfn, kChannels}, 0.05f, 0.0f, seed++));
    tensors.push_back(make_bf16_tensor(p + "ffn.value.weight", {kChannels, kFfn}, 0.05f, 0.0f, seed++));
  }

  llm_infer::write_pth(path, tensors);
}

std::vector<float> copy_logits_host(const rwkv7_server::DeviceLogits& logits) {
  std::vector<float> host(logits.values.n);
  if (!host.empty()) {
    rwkv_test::require_cuda(
        cudaMemcpy(host.data(), logits.values.p, host.size() * sizeof(float), cudaMemcpyDeviceToHost),
        "copy logits D2H");
  }
  return host;
}

int argmax_index(const std::vector<float>& vals) {
  return static_cast<int>(std::distance(vals.begin(), std::max_element(vals.begin(), vals.end())));
}

float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
  TEST_EQ(a.size(), b.size());
  float max_err = 0.0f;
  for (std::size_t i = 0; i < a.size(); ++i) {
    TEST_CHECK(!std::isnan(a[i]) && !std::isinf(a[i]));
    TEST_CHECK(!std::isnan(b[i]) && !std::isinf(b[i]));
    max_err = std::max(max_err, std::fabs(a[i] - b[i]));
  }
  return max_err;
}

}  // namespace

int main() {
  if (!rwkv_test::cuda_device_available()) {
    return 77;
  }

  const auto temp_path = rwkv_test::unique_temp_path("rwkv_embed_forward_test.pth");
  TempFileGuard cleanup(temp_path);
  write_synthetic_rwkv7_pth(temp_path.string());

  rwkv7_server::ModelBackend backend(temp_path.string(), false, false, "off");

#ifdef RWKV_USE_HIP
  {
    auto pool = backend.create_state(2);
    rwkv7_server::DeviceLogits logits;
    rwkv7_server::VarlenForwardBatch batch;
    batch.tokens = {1, 2};
    batch.cu_seqlens = {0, 1, 2};
    batch.slot_indices = {0, 1};
    batch.output_seqs = {0, 1};
    batch.output_slots = {0, 2};
    TEST_THROW(backend.forward_varlen_async(batch, pool, logits));
    batch.output_slots = {1, 1};
    TEST_THROW(backend.forward_varlen_async(batch, pool, logits));
    batch.output_slots.clear();
    batch.slot_indices = {0, 0};
    TEST_THROW(backend.forward_varlen_async(batch, pool, logits));
    TEST_THROW(backend.forward_decode_indexed_async({1, 2}, {0, 0}, pool, logits));
  }
#endif

  TEST_EQ(backend.vocab_size(), kVocab);
  TEST_EQ(backend.hidden_size(), kChannels);
  TEST_EQ(backend.num_layers(), kLayers);

  const half* raw_emb = backend.raw_embedding_table_gpu();
  const half* ln0_w = backend.ln0_weight_gpu();
  const half* ln0_b = backend.ln0_bias_gpu();
  TEST_CHECK(raw_emb != nullptr);
  TEST_CHECK(ln0_w != nullptr);
  TEST_CHECK(ln0_b != nullptr);

  cudaStream_t stream = nullptr;
  rwkv_test::require_cuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "create test stream");

  rwkv7_fast_v4::DeviceBuffer<half> d_embed_step;
  rwkv7_fast_v4::DeviceBuffer<half> d_hidden_out;
  d_embed_step.resize(kChannels, "alloc single embed");
  d_hidden_out.resize(kChannels, "alloc hidden out");

  // 1. Single-step (B=1, T=1) parity vs forward_decode
  auto st_emb = backend.create_state(1);
  auto st_ref = backend.create_state(1);
  rwkv7_server::DeviceLogits logits_emb;
  rwkv7_server::DeviceLogits logits_ref;

  const std::vector<int64_t> decode_tokens = {12, 345, 65530, 987};
  for (std::size_t step = 0; step < decode_tokens.size(); ++step) {
    const int64_t tok = decode_tokens[step];
    rwkv_test::require_cuda(
        cudaMemcpyAsync(
            d_embed_step.p,
            raw_emb + static_cast<std::size_t>(tok) * kChannels,
            static_cast<std::size_t>(kChannels) * sizeof(half),
            cudaMemcpyDeviceToDevice,
            stream),
        "copy raw emb row");
    backend.forward_embeds(d_embed_step.p, 1, 1, true, st_emb, logits_emb, d_hidden_out.p, stream);
    backend.forward_decode({tok}, st_ref, logits_ref);

    const auto h_emb = copy_logits_host(logits_emb);
    const auto h_ref = copy_logits_host(logits_ref);
    const float err = max_abs_diff(h_emb, h_ref);
    std::cout << "[DecodeParity] step=" << step << " tok=" << tok
              << " max_abs_err=" << err << "\n";
    TEST_CHECK(err < 5e-3f);
    TEST_EQ(argmax_index(h_emb), argmax_index(h_ref));

    const auto h_hidden = rwkv_test::copy_device_buffer(d_hidden_out, "copy d_hidden_out");
    float hidden_abs_sum = 0.0f;
    for (half h : h_hidden) {
      const float v = __half2float(h);
      TEST_CHECK(!std::isnan(v) && !std::isinf(v));
      hidden_abs_sum += std::fabs(v);
    }
    TEST_CHECK(hidden_abs_sum > 0.0f);
  }

  // 2. Sequence prefill (B=1, T=4) parity vs forward_prefill
  const std::vector<int64_t> prefill_tokens = {21, 65531, 404, 1234};
  rwkv7_fast_v4::DeviceBuffer<half> d_embed_seq;
  d_embed_seq.resize(prefill_tokens.size() * kChannels, "alloc seq embeds");
  for (std::size_t t = 0; t < prefill_tokens.size(); ++t) {
    rwkv_test::require_cuda(
        cudaMemcpy(
            d_embed_seq.p + t * kChannels,
            raw_emb + static_cast<std::size_t>(prefill_tokens[t]) * kChannels,
            static_cast<std::size_t>(kChannels) * sizeof(half),
            cudaMemcpyDeviceToDevice),
        "copy seq emb row");
  }

  auto st_seq_emb = backend.create_state(1);
  auto st_seq_ref = backend.create_state(1);
  rwkv7_server::DeviceLogits logits_seq_emb;
  rwkv7_server::DeviceLogits logits_seq_ref;
  backend.forward_embeds(
      d_embed_seq.p, 1, static_cast<int>(prefill_tokens.size()), true,
      st_seq_emb, logits_seq_emb, d_hidden_out.p, stream);
  backend.forward_prefill({prefill_tokens}, st_seq_ref, logits_seq_ref);

  const auto h_seq_emb = copy_logits_host(logits_seq_emb);
  const auto h_seq_ref = copy_logits_host(logits_seq_ref);
  const float seq_err = max_abs_diff(h_seq_emb, h_seq_ref);
  std::cout << "[PrefillParity] T=" << prefill_tokens.size() << " max_abs_err=" << seq_err << "\n";
  TEST_CHECK(seq_err < 5e-3f);
  TEST_EQ(argmax_index(h_seq_emb), argmax_index(h_seq_ref));

  // 3. Continuous multimodal embedding perturbation (apply_ln0=true and apply_ln0=false)
  std::vector<float> h_delta(kChannels);
  for (int i = 0; i < kChannels; ++i) {
    h_delta[static_cast<std::size_t>(i)] = 0.65f * std::cos(static_cast<float>(i) * 0.23f);
  }
  const auto h_delta_bits = rwkv_test::to_half_bits(h_delta);
  rwkv7_fast_v4::DeviceBuffer<half> d_cont_embed;
  d_cont_embed.resize(kChannels, "alloc continuous embed");
  rwkv_test::require_cuda(
      cudaMemcpy(d_cont_embed.p, h_delta_bits.data(), kChannels * sizeof(half), cudaMemcpyHostToDevice),
      "upload continuous embed");

  auto st_base = backend.create_state(1);
  auto st_ln0_on = backend.create_state(1);
  auto st_ln0_off = backend.create_state(1);
  rwkv7_server::DeviceLogits l_base, l_on, l_off;

  backend.forward_decode({100}, st_base, l_base);
  backend.forward_embeds(d_cont_embed.p, 1, 1, true, st_ln0_on, l_on, d_hidden_out.p, stream);
  backend.forward_embeds(d_cont_embed.p, 1, 1, false, st_ln0_off, l_off, d_hidden_out.p, stream);

  const auto vb = copy_logits_host(l_base);
  const auto von = copy_logits_host(l_on);
  const auto voff = copy_logits_host(l_off);
  TEST_CHECK(max_abs_diff(vb, von) > 1e-3f);
  TEST_CHECK(max_abs_diff(von, voff) > 1e-3f);

  // Validation checks on invalid inputs
  TEST_THROW(backend.forward_embeds(nullptr, 1, 1, true, st_base, l_base));
  TEST_THROW(backend.forward_embeds(d_cont_embed.p, 0, 1, true, st_base, l_base));

  rwkv_test::require_cuda(cudaStreamDestroy(stream), "destroy test stream");
  std::cout << "ALL EMBED FORWARD TESTS PASSED\n";
  return 0;
}

#include "dataset.hpp"
#include "rwkv/bf16_training/span_rkl.hpp"
#include "rwkv/bf16_training/training.hpp"

#include "rwkv/io/pth_archive.hpp"
#include "rwkv/io/pth_tensor.hpp"

#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <vector>

int main() {
  using namespace rwkv7_state_tuning;
  try {
    const WkvShape shape{2, 7, 3, 64};
    // 14 rows over 2 lanes: ceil(14/interval) + (B - 1) checkpoint slots,
    // plus [B,H,interval] replay scratch.
    const std::size_t dense_slots =
        static_cast<std::size_t>((2 * 7 + kWkvCheckpointInterval - 1) /
                                 kWkvCheckpointInterval) +
        1;
    const std::size_t expected =
        (dense_slots * 3 +
         static_cast<std::size_t>(2 * 3 * kWkvCheckpointInterval)) *
        64 * 64;
    if (wkv_tape_elements(shape) != expected) {
      throw std::runtime_error("unexpected exact WKV tape size");
    }
    const int fake_offsets[1] = {};
    // 40 packed rows over 3 lanes: ceil(40/interval) slots plus one per extra lane.
    const WkvShape packed{3, 40, 2, 64, fake_offsets};
    const std::size_t packed_slots =
        static_cast<std::size_t>((40 + kWkvCheckpointInterval - 1) /
                                 kWkvCheckpointInterval) +
        2;
    if (wkv_checkpoint_elements(packed) != packed_slots * 2 * 64 * 64 ||
        wkv_tape_elements(packed) !=
            (packed_slots * 2 +
             static_cast<std::size_t>(3 * 2 * kWkvCheckpointInterval)) *
                64 * 64) {
      throw std::runtime_error("unexpected packed WKV tape size");
    }
    bool rejected = false;
    try {
      (void)wkv_tape_elements({1, 1, 1, 32});
    } catch (const std::invalid_argument &) {
      rejected = true;
    }
    if (!rejected)
      throw std::runtime_error("invalid head size was accepted");

    const auto checkpoint = std::filesystem::temp_directory_path() /
                            "rwkv_state_tuning_writer_test.pth";
    constexpr int heads = 2, n = 64;
    std::vector<float> runtime(heads * n * n), expected_state(runtime.size());
    for (int h = 0; h < heads; ++h)
      for (int k = 0; k < n; ++k)
        for (int v = 0; v < n; ++v) {
          // Exactly representable BF16 values, asymmetric in K/V.
          const float value = static_cast<float>(h * 64 + k - v);
          runtime[(h * n + k) * n + v] = value;
          expected_state[(h * n + v) * n + k] = value;
        }
    rwkv_bf16_training::save_state_checkpoint_pth_host(
        checkpoint.string(), 1, heads, n, runtime);
    auto archive = llm_infer::PthArchive::open(checkpoint.string());
    if (!archive.ok())
      throw std::runtime_error(archive.status().message());
    auto records = llm_infer::parse_pth_tensor_records(archive.value());
    if (!records.ok() || records.value().size() != 1 ||
        records.value()[0].dtype != llm_infer::TensorDType::kBFloat16)
      throw std::runtime_error("BF16 checkpoint record parse failed");
    auto tensor =
        llm_infer::load_tensor_as_float(archive.value(), records.value()[0]);
    if (!tensor.ok() || tensor.value().values != expected_state)
      throw std::runtime_error("checkpoint state transpose mismatch");
    std::filesystem::remove(checkpoint);

    const auto dataset = std::filesystem::temp_directory_path() /
                         "rwkv_state_tuning_dataset_test.jsonl";
    {
      std::ofstream file(dataset);
      file << "{\"text\":\"hello\\nworld\"}\n";
      file << "{\"text\":\"\\u4f60\\u597d\"}\n";
    }
    {
      rwkv7_state_tuning::JsonlTextReader reader(dataset.string());
      std::string text;
      if (!reader.next(text) || text != "hello\nworld")
        throw std::runtime_error("JSONL escaped text mismatch");
      if (!reader.next(text) || text != "你好" || reader.next(text))
        throw std::runtime_error("JSONL unicode text mismatch");
      if (rwkv7_state_tuning::count_jsonl_rows(dataset.string()) != 2)
        throw std::runtime_error("JSONL row count mismatch");
    }  // Close file handles before deleting the fixture on Windows.
    std::filesystem::remove(dataset);

    const auto masked = std::filesystem::temp_directory_path() /
                        "rwkv_state_tuning_masked_dataset_test.jsonl";
    {
      std::ofstream file(masked);
      file << "{\"text\":\"plain\"}\n";
      file << " { \"segments\" : [ {\"text\":\"User: hi\\n\\nAssistant:\","
              "\"train\":false}, {\"train\":true,\"text\":\" \\u4f60\"} ] } \n";
    }
    {
      rwkv7_state_tuning::JsonlTextReader reader(masked.string());
      std::vector<TextSegment> segments;
      if (!reader.next(segments) || segments.size() != 1 ||
          segments[0].text != "plain" || !segments[0].train)
        throw std::runtime_error("plain row is not one trained segment");
      if (!reader.next(segments) || segments.size() != 2 ||
          segments[0].text != "User: hi\n\nAssistant:" || segments[0].train ||
          segments[1].text != " 你" || !segments[1].train ||
          reader.next(segments))
        throw std::runtime_error("JSONL segments mismatch");
    }
    {
      rwkv7_state_tuning::JsonlTextReader reader(masked.string());
      std::string text;
      bool rejected = false;
      try {
        (void)reader.next(text);
        (void)reader.next(text);
      } catch (const std::runtime_error &) {
        rejected = true;
      }
      if (!rejected)
        throw std::runtime_error("plain reader accepted a masked row");
    }
    std::filesystem::remove(masked);

    for (const char *row :
         {"{\"segments\":[]}", "{\"segments\":[{\"text\":\"a\"}]}",
          "{\"segments\":[{\"train\":true}]}",
          "{\"segments\":[{\"text\":\"a\",\"train\":1}]}",
          "{\"segments\":[{\"text\":\"a\",\"train\":true,\"x\":1}]}",
          "{\"segments\":[{\"text\":\"a\",\"text\":\"b\",\"train\":true}]}",
          "{\"segments\":{\"text\":\"a\",\"train\":true}}",
          "{\"text\":\"a\",\"segments\":[]}",
          "{\"segments\":[{\"text\":\"a\",\"train\":true,\"weight\":1.0,\"advantage\":1.0}]}",
          "{\"segments\":[{\"text\":\"a\",\"train\":true,\"teacher_logp\":0.1}]}",
          "{\"segments\":[{\"text\":\"a\",\"train\":true,\"weight\":-0.5,\"teacher_logp\":-1.0}]}",
          "{\"segments\":[{\"text\":\"a\",\"train\":true,\"weight\":NaN}]}",
          "{\"segments\":[{\"text\":\"a\",\"train\":true,\"weight\":Infinity}]}",
          "{\"segments\":[{\"text\":\"a\",\"train\":true,\"weight\":+1.0}]}",
          "{\"segments\":[{\"text\":\"a\",\"train\":true,\"weight\":.5}]}",
          "{\"segments\":[{\"text\":\"a\",\"train\":true,\"weight\":1.}]}",
          "{\"segments\":[{\"text\":\"a\",\"train\":true,\"weight\":1e}]}"}) {
      const auto bad = std::filesystem::temp_directory_path() /
                       "rwkv_state_tuning_bad_dataset_test.jsonl";
      {
        std::ofstream file(bad);
        file << row << '\n';
      }
      bool rejected_row = false;
      try {
        rwkv7_state_tuning::JsonlTextReader reader(bad.string());
        std::vector<TextSegment> segments;
        (void)reader.next(segments);
      } catch (const std::runtime_error &) {
        rejected_row = true;
      }
      std::filesystem::remove(bad);
      if (!rejected_row)
        throw std::runtime_error(std::string("accepted bad row: ") + row);
    }

    // Multi-mode segment parsing: SFT + signed weight/advantage + online RKL
    // freely mixed inside one JSONL line.
    const auto multimode = std::filesystem::temp_directory_path() /
                           "rwkv_state_tuning_multimode_dataset_test.jsonl";
    {
      std::ofstream file(multimode);
      file << "{\"segments\":["
              "{\"text\":\"Prompt:\",\"train\":false},"
              "{\"text\":\" good\",\"train\":true,\"weight\":1.5},"
              "{\"text\":\" bad\",\"train\":true,\"advantage\":-0.75},"
              "{\"text\":\" skip\",\"train\":true,\"weight\":0},"
              "{\"text\":\" rkl\",\"train\":true,\"teacher_logp\":-1.25},"
              "{\"text\":\" clamp\",\"train\":true,\"teacher_logp\":5e-5},"
              "{\"text\":\" wrkl\",\"train\":true,\"weight\":0.5,\"teacher_logp\":-2.5}"
              "]}\n";
    }
    {
      rwkv7_state_tuning::JsonlTextReader reader(multimode.string());
      std::vector<TextSegment> segs;
      if (!reader.next(segs) || segs.size() != 7)
        throw std::runtime_error("multi-mode segment count mismatch");
      if (segs[0].train || segs[0].weight != 1.0f || segs[0].has_teacher_logp)
        throw std::runtime_error("masked segment mismatch");
      if (!segs[1].train || std::abs(segs[1].weight - 1.5f) > 1e-6f ||
          segs[1].has_teacher_logp)
        throw std::runtime_error("weighted SFT segment mismatch");
      if (!segs[2].train || std::abs(segs[2].weight + 0.75f) > 1e-6f ||
          segs[2].has_teacher_logp)
        throw std::runtime_error("advantage segment mismatch");
      if (!segs[3].train || segs[3].weight != 0.0f)
        throw std::runtime_error("zero-weight segment mismatch");
      if (!segs[4].train || segs[4].weight != 1.0f || !segs[4].has_teacher_logp ||
          std::abs(segs[4].teacher_logp + 1.25f) > 1e-6f)
        throw std::runtime_error("RKL segment mismatch");
      if (!segs[5].has_teacher_logp || segs[5].teacher_logp != 0.0f)
        throw std::runtime_error("tiny positive teacher_logp was not clamped to 0");
      if (std::abs(segs[6].weight - 0.5f) > 1e-6f || !segs[6].has_teacher_logp ||
          std::abs(segs[6].teacher_logp + 2.5f) > 1e-6f)
        throw std::runtime_error("weighted RKL segment mismatch");
    }
    std::filesystem::remove(multimode);

    // Host-side RKL span tile resolution: single-token fast path, exact
    // multi-token spans, adjacent same-length spans, and tile-boundary splits.
    {
      using namespace rwkv_bf16_training;
      const TokenRklMeta none{};
      std::vector<TokenRklMeta> tile = {
          // Row 0..1: split tail of a 3-token span from previous tile
          {-3.0f, 3, 1},
          {-3.0f, 3, 2},
          // Row 2: non-RKL SFT token
          none,
          // Row 3: single-token RKL span
          {-1.2f, 1, 0},
          // Row 4..6: complete 3-token RKL span
          {-3.6f, 3, 0},
          {-3.6f, 3, 1},
          {-3.6f, 3, 2},
          // Row 7..8: complete 2-token RKL span
          {-0.8f, 2, 0},
          {-0.8f, 2, 1},
          // Row 9..10: adjacent complete 2-token RKL span
          {-1.4f, 2, 0},
          {-1.4f, 2, 1},
          // Row 11..12: split head of a 3-token span crossing end of tile
          {-6.0f, 3, 0},
          {-6.0f, 3, 1},
      };
      const int n = static_cast<int>(tile.size());
      std::vector<float> out_lp(n);
      std::vector<int> out_start(n), out_len(n);
      const auto summary = resolve_rkl_tile_spans(
          tile.data(), n, out_lp.data(), out_start.data(), out_len.data());
      if (!summary.has_rkl || !summary.has_multi_token_spans)
        throw std::runtime_error("expected multi-token RKL tile summary");
      // Split prefix falls back to per-token -3.0/3 = -1.0, span_len = 1.
      for (int r : {0, 1}) {
        if (out_len[r] != 1 || out_start[r] != r ||
            std::abs(out_lp[r] + 1.0f) > 1e-6f)
          throw std::runtime_error("split prefix fallback mismatch");
      }
      if (!std::isnan(out_lp[2]) || out_len[2] != 0)
        throw std::runtime_error("non-RKL row mismatch");
      if (out_len[3] != 1 || out_start[3] != 3 ||
          std::abs(out_lp[3] + 1.2f) > 1e-6f)
        throw std::runtime_error("single-token RKL row mismatch");
      for (int r : {4, 5, 6}) {
        if (out_len[r] != 3 || out_start[r] != 4 ||
            std::abs(out_lp[r] + 3.6f) > 1e-6f)
          throw std::runtime_error("3-token span resolution mismatch");
      }
      for (int r : {7, 8}) {
        if (out_len[r] != 2 || out_start[r] != 7 ||
            std::abs(out_lp[r] + 0.8f) > 1e-6f)
          throw std::runtime_error("first 2-token span resolution mismatch");
      }
      for (int r : {9, 10}) {
        if (out_len[r] != 2 || out_start[r] != 9 ||
            std::abs(out_lp[r] + 1.4f) > 1e-6f)
          throw std::runtime_error("second 2-token span resolution mismatch");
      }
      for (int r : {11, 12}) {
        if (out_len[r] != 1 || out_start[r] != r ||
            std::abs(out_lp[r] + 2.0f) > 1e-6f)
          throw std::runtime_error("split suffix fallback mismatch");
      }
      // Single-token-only tile must keep has_multi_token_spans == false.
      std::vector<TokenRklMeta> single_tile = {none, {-0.5f, 1, 0}, none};
      std::vector<float> s_lp(3);
      std::vector<int> s_start(3), s_len(3);
      const auto s_summary = resolve_rkl_tile_spans(
          single_tile.data(), 3, s_lp.data(), s_start.data(), s_len.data());
      if (!s_summary.has_rkl || s_summary.has_multi_token_spans)
        throw std::runtime_error("single-token tile set multi-token flag");
    }
  } catch (const std::exception &error) {
    std::cerr << "state_tuning_api_test failed: " << error.what() << '\n';
    return 1;
  }
  return 0;
}

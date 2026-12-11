// Host-side checks for the adapter-aware decode-graph plumbing: the graph key
// must cover every adapter property that a captured launch bakes in, the latent
// scratch bound must cover both adapter launchers, and the adapter-table epoch
// must be monotonic. No GPU is touched, so this runs on every build host.
#include "adapter_merge.hpp"
#include "adapter_table.hpp"
#include "forward.hpp"
#include "test_common.hpp"

#include <algorithm>
#include <cstdint>
#include <iostream>
#include <vector>

using namespace rwkv7_server::modeling;
using rwkv7_server::RowAdapters;

namespace {

void check_scratch_bound_covers_launchers() {
  const int channels = 4096;
  const int ffn = 16384;
  for (int rows : {1, 8, 32}) {
    for (int rank : {8, 64, 1024}) {
      const std::size_t bound = rwkv7_miss::adapter_latent_scratch_bound(
          rows, rank, std::max(channels, ffn));
      TEST_CHECK(bound > 0);
      // Per-target launcher: only the FFN value target consumes F inputs.
      TEST_CHECK(bound >= rwkv7_miss::forward_rows_scratch(rows, channels, rank));
      TEST_CHECK(bound >= rwkv7_miss::forward_rows_scratch(rows, ffn, rank));
      // Merged launcher: point 1 can queue the three C-input targets together and
      // point 4 queues the single F-input target.
      rwkv7_miss::MergeJob jobs[rwkv7_miss::kMergeJobMax];
      int count = 0;
      for (int i = 0; i < 3; ++i)
        jobs[count++] = {nullptr, nullptr, nullptr, channels, channels};
      jobs[count++] = {nullptr, nullptr, nullptr, channels, ffn};
      jobs[count++] = {nullptr, nullptr, nullptr, ffn, channels};
      TEST_CHECK(bound >=
                 rwkv7_miss::forward_rows_merged_scratch(rows, jobs, count, rank));
    }
  }
  TEST_CHECK(rwkv7_miss::adapter_latent_scratch_bound(0, 64, ffn) == 0);
  TEST_CHECK(rwkv7_miss::adapter_latent_scratch_bound(1, 0, ffn) == 0);
  TEST_CHECK(rwkv7_miss::adapter_latent_scratch_bound(1, 64, 0) == 0);
}

DecodeGraphKey base_key() {
  DecodeGraphKey key;
  key.head_data_ptr = reinterpret_cast<const void*>(static_cast<std::uintptr_t>(0x10000));
  key.B = 1;
  key.S = 1;
  key.use_wkv32 = false;
  key.cmix_sparse = "no-fc";
  key.x0_p = reinterpret_cast<const void*>(static_cast<std::uintptr_t>(0x20000));
  key.shift_p = reinterpret_cast<const void*>(static_cast<std::uintptr_t>(0x30000));
  key.wkv_p = reinterpret_cast<const void*>(static_cast<std::uintptr_t>(0x40000));
  key.elapsed_p = reinterpret_cast<const void*>(static_cast<std::uintptr_t>(0x50000));
  key.lt_ws_p = reinterpret_cast<const void*>(static_cast<std::uintptr_t>(0x60000));
  key.out_p = reinterpret_cast<const void*>(static_cast<std::uintptr_t>(0x70000));
  return key;
}

void check_graph_key_covers_adapter_identity() {
  const DecodeGraphKey reference = base_key();
  const DecodeGraphKeyHash hash;
  TEST_CHECK(reference == base_key());
  TEST_CHECK(hash(reference) == hash(base_key()));
  // An adapter-free graph must never equal an adapter graph of the same shape.
  DecodeGraphKey adapter = reference;
  adapter.adapter_mode = 1;
  adapter.adapter_table_p = reinterpret_cast<const void*>(static_cast<std::uintptr_t>(0x80000));
  adapter.adapter_row_slot_p = reinterpret_cast<const void*>(static_cast<std::uintptr_t>(0x90000));
  adapter.adapter_latent_p = reinterpret_cast<const void*>(static_cast<std::uintptr_t>(0xa0000));
  adapter.adapter_signature = 0x1234;
  TEST_CHECK(!(adapter == reference));
  TEST_CHECK(adapter == adapter);
  // Every captured-in adapter property must distinguish two graphs.
  std::vector<DecodeGraphKey> variants;
  auto add = [&](void (*mutate)(DecodeGraphKey&)) {
    DecodeGraphKey key = adapter;
    mutate(key);
    variants.push_back(key);
  };
  add([](DecodeGraphKey& k) { k.adapter_mode = 2; });
  add([](DecodeGraphKey& k) { k.adapter_mode = 3; });
  add([](DecodeGraphKey& k) { k.adapter_mode = 4; });
  add([](DecodeGraphKey& k) {
    k.adapter_table_p = reinterpret_cast<const void*>(static_cast<std::uintptr_t>(0x81000));
  });
  add([](DecodeGraphKey& k) {
    k.adapter_row_slot_p = reinterpret_cast<const void*>(static_cast<std::uintptr_t>(0x91000));
  });
  add([](DecodeGraphKey& k) {
    k.adapter_latent_p = reinterpret_cast<const void*>(static_cast<std::uintptr_t>(0xa1000));
  });
  add([](DecodeGraphKey& k) { k.adapter_signature = 0x5678; });
  for (const auto& variant : variants) TEST_CHECK(!(variant == adapter));
}

// RowAdapters owns device pointers; these are fake addresses that are never
// dereferenced, but they must be cleared before the destructor runs.
struct FakeRowAdapters {
  RowAdapters rows;

  FakeRowAdapters(int slots, int max_rank, std::uintptr_t table, std::uintptr_t slot_map) {
    rows.slots = slots;
    rows.max_rank = max_rank;
    rows.present.assign(192, 1);
    rows.table.p = reinterpret_cast<rwkv7_miss::Linear*>(table);
    rows.row_slot.p = reinterpret_cast<int*>(slot_map);
  }
  ~FakeRowAdapters() {
    rows.table.p = nullptr;
    rows.row_slot.p = nullptr;
  }
};

void check_packed_signature_tracks_structure_only() {
  FakeRowAdapters first(2, 64, 0x100000, 0x200000);
  const std::uint64_t signature = packed_adapter_signature(first.rows);
  TEST_CHECK(signature != 0);

  // Different adapter weights/scales of the same shape keep the signature: the
  // table contents are re-uploaded before a replay, so one graph can serve them.
  {
    FakeRowAdapters other(2, 64, 0x100000, 0x200000);
    other.rows.leases.push_back(nullptr);
    other.rows.leases.push_back(nullptr);
    other.rows.scales.push_back(0.25f);
    other.rows.scales.push_back(1.0f);
    TEST_CHECK(packed_adapter_signature(other.rows) == signature);
  }
  // Structure changes must retire the graph.
  {
    FakeRowAdapters other(1, 64, 0x100000, 0x200000);
    TEST_CHECK(packed_adapter_signature(other.rows) != signature);
  }
  {
    FakeRowAdapters other(2, 128, 0x100000, 0x200000);
    TEST_CHECK(packed_adapter_signature(other.rows) != signature);
  }
  {
    FakeRowAdapters other(2, 64, 0x101000, 0x200000);
    TEST_CHECK(packed_adapter_signature(other.rows) != signature);
  }
  {
    FakeRowAdapters other(2, 64, 0x100000, 0x201000);
    TEST_CHECK(packed_adapter_signature(other.rows) != signature);
  }
  {
    FakeRowAdapters other(2, 64, 0x100000, 0x200000);
    other.rows.present[7] = 0;
    TEST_CHECK(packed_adapter_signature(other.rows) != signature);
  }
}

void check_uniform_signature_tracks_structure_only() {
  std::vector<std::uint8_t> present(192, 1);
  const std::uint64_t signature = uniform_adapter_signature(present, 64);
  TEST_CHECK(signature != 0);
  // Same presence/ranks, different adapter weights or scale: still one graph.
  TEST_CHECK(uniform_adapter_signature(present, 64) == signature);
  TEST_CHECK(uniform_adapter_signature(present, 128) != signature);
  present[100] = 0;
  TEST_CHECK(uniform_adapter_signature(present, 64) != signature);
}

void check_table_content_signature_reacts_to_content() {
  std::vector<rwkv7_miss::Linear> table(192);
  for (std::size_t i = 0; i < table.size(); ++i) {
    table[i].in = 4096;
    table[i].out = 4096;
    table[i].rank = 64;
    table[i].scale = 1.0f;
    table[i].d = reinterpret_cast<const half*>(static_cast<std::uintptr_t>(0x10000 + i));
  }
  const std::uint64_t signature = adapter_table_content_signature(table);
  TEST_CHECK(adapter_table_content_signature(table) == signature);
  std::vector<rwkv7_miss::Linear> scaled = table;
  scaled[3].scale = 0.5f;  // same structure, new scale -> must re-upload
  TEST_CHECK(adapter_table_content_signature(scaled) != signature);
  std::vector<rwkv7_miss::Linear> reloaded = table;
  reloaded[5].d = reinterpret_cast<const half*>(static_cast<std::uintptr_t>(0x20000));
  TEST_CHECK(adapter_table_content_signature(reloaded) != signature);
  auto packed = table;
  packed.front().packed_a = table.front().d;
  TEST_CHECK(adapter_table_content_signature(packed) != signature);
  packed = table;
  packed.front().packed_d = table.front().d;
  TEST_CHECK(adapter_table_content_signature(packed) != signature);
}

void check_epoch_is_monotonic() {
  const std::uint64_t before = adapter_graph_epoch();
  const std::uint64_t bumped = bump_adapter_graph_epoch();
  TEST_CHECK(bumped > before);
  TEST_CHECK(adapter_graph_epoch() == bumped);
  TEST_CHECK(bump_adapter_graph_epoch() > bumped);
}

}  // namespace

int main() {
  try {
    check_scratch_bound_covers_launchers();
    check_graph_key_covers_adapter_identity();
    check_packed_signature_tracks_structure_only();
    check_uniform_signature_tracks_structure_only();
    check_table_content_signature_reacts_to_content();
    check_epoch_is_monotonic();
    std::cout << "adapter decode-graph key tests passed\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}

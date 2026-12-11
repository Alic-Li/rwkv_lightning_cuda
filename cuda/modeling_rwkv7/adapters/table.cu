#include "adapter_table.hpp"

namespace rwkv7_server::modeling {

using namespace rwkv7_fast_v4;

void validate_adapter_dims(const rwkv7_miss::AdapterHandle& adapter, const ModelDims& dims) {
  for (const auto& t : adapter.package->tensors)
    if (t.layer < 0 || t.layer >= dims.layers || t.target < 0 ||
        t.target >= rwkv7_miss::TargetCount ||
        t.in != (t.target == rwkv7_miss::FfnValue ? dims.ffn : dims.channels) ||
        t.out != (t.target == rwkv7_miss::FfnKey ? dims.ffn : dims.channels))
      throw std::runtime_error("MiSS target incompatible with base model dimensions");
}

// [layer][target][slot] table of (lease, scale) slots plus which layer/target
// pairs any slot covers (absent pairs launch nothing).
void build_adapter_table(const std::vector<std::pair<const rwkv7_miss::GpuLease*, float>>& keys,
                         const ModelDims& dims, std::vector<rwkv7_miss::Linear>& table,
                         std::vector<std::uint8_t>& present, int& max_rank) {
  const int slots = static_cast<int>(keys.size());
  const std::size_t per_slot = static_cast<std::size_t>(dims.layers) * rwkv7_miss::TargetCount;
  table.assign(per_slot * static_cast<std::size_t>(slots), rwkv7_miss::Linear{});
  present.assign(per_slot, 0);
  max_rank = 0;
  for (int slot = 0; slot < slots; ++slot) {
    const auto& blocks = keys[static_cast<std::size_t>(slot)].first->blocks;
    for (int layer = 0; layer < dims.layers && layer < static_cast<int>(blocks.size()); ++layer) {
      for (int target = 0; target < rwkv7_miss::TargetCount; ++target) {
        auto linear = blocks[static_cast<std::size_t>(layer)][static_cast<std::size_t>(target)];
        if (!linear.d) continue;
        linear.scale = keys[static_cast<std::size_t>(slot)].second;
        const std::size_t index = static_cast<std::size_t>(layer) * rwkv7_miss::TargetCount + target;
        table[index * slots + slot] = linear;
        present[index] = 1;
        max_rank = std::max(max_rank, linear.rank);
      }
    }
  }
}

// Rebuild the device mirror of a packed batch's adapters. Slots deduplicate
// (lease, scale) pairs; the table is [layer][target][slot] so each layer and
// target passes one contiguous slice to a single forward_rows launch.
void refresh_row_adapters(RowAdapters& rows, int batch, const ModelDims& dims, cudaStream_t stream) {
  if (!rows.dirty) return;
  if (static_cast<int>(rows.leases.size()) != batch || rows.scales.size() != rows.leases.size())
    throw std::runtime_error("packed adapter rows do not match decode batch");
  std::vector<int> row_slot(static_cast<std::size_t>(batch), -1);
  std::vector<std::pair<const rwkv7_miss::GpuLease*, float>> keys;
  for (int r = 0; r < batch; ++r) {
    const auto* lease = rows.leases[static_cast<std::size_t>(r)].get();
    const float scale = rows.scales[static_cast<std::size_t>(r)];
    if (!lease || scale == 0.0f) continue;
    const std::pair<const rwkv7_miss::GpuLease*, float> key{lease, scale};
    auto it = std::find(keys.begin(), keys.end(), key);
    if (it == keys.end()) it = keys.insert(keys.end(), key);
    row_slot[static_cast<std::size_t>(r)] = static_cast<int>(it - keys.begin());
  }
  const int slots = static_cast<int>(keys.size());
  std::vector<rwkv7_miss::Linear> table;
  build_adapter_table(keys, dims, table, rows.present, rows.max_rank);
  rows.slots = slots;
  if (slots > 0) {
    rows.row_slot.resize(static_cast<std::size_t>(batch), "packed adapter row slots");
    rows.table.resize(table.size(), "packed adapter table");
    check_cuda(cudaMemcpyAsync(rows.row_slot.p, row_slot.data(), row_slot.size() * sizeof(int),
                               cudaMemcpyHostToDevice, stream), "upload packed adapter row slots");
    check_cuda(cudaMemcpyAsync(rows.table.p, table.data(), table.size() * sizeof(rwkv7_miss::Linear),
                               cudaMemcpyHostToDevice, stream), "upload packed adapter table");
    // Host vectors die at return; pageable copies are staged, but make the
    // ordering explicit since this runs only on batch membership changes.
    check_cuda(cudaStreamSynchronize(stream), "sync packed adapter table");
  }
  rows.dirty = false;
}

}  // namespace rwkv7_server::modeling

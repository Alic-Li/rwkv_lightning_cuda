#pragma once

#include "rwkv/runtime/rwkv_server_backend.hpp"

namespace rwkv7_server::modeling {

using rwkv7_fast_v4::ModelDims;

void validate_adapter_dims(const rwkv7_miss::AdapterHandle& adapter, const ModelDims& dims);

void build_adapter_table(const std::vector<std::pair<const rwkv7_miss::GpuLease*, float>>& keys,
                         const ModelDims& dims, std::vector<rwkv7_miss::Linear>& table,
                         std::vector<std::uint8_t>& present, int& max_rank);

void refresh_row_adapters(RowAdapters& rows, int batch, const ModelDims& dims, cudaStream_t stream);

}  // namespace rwkv7_server::modeling

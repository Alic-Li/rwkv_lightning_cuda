// GPU check that the fused (merged-launch) adapter corrections reproduce the
// per-target forward_rows reference, for every slot layout the backend uses:
// packed rows with mixed MiSS / NoRA / absent targets, uniform adapter,
// relu^2-on-load FFN value input, partial 256-output tiles and tail ranks.
#include "adapter_merge.hpp"
#include "rwkv/runtime/rwkv_gpu_runtime.hpp"
#include "test_common.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <random>
#include <vector>

using rwkv7_fast_v4::DeviceBuffer;
using namespace rwkv7_miss;

namespace {
void check(cudaError_t e) {
  if (e != cudaSuccess)
    throw std::runtime_error(cudaGetErrorString(e));
}
template <class T> void upload(DeviceBuffer<T> &d, const std::vector<T> &h) {
  d.resize(h.size(), "test");
  if (!h.empty())
    check(cudaMemcpy(d.p, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice));
}
template <class T> std::vector<T> read(const DeviceBuffer<T> &d) {
  std::vector<T> h(d.n);
  if (d.n)
    check(cudaMemcpy(h.data(), d.p, d.n * sizeof(T), cudaMemcpyDeviceToHost));
  return h;
}

// The production layer's six targets: four C->C, ffn key C->F, ffn value F->C.
struct TargetDims {
  int in, out;
};
TargetDims dims_of(int C, int F, int t) {
  switch (t) {
  case FfnKey:
    return {C, F};
  case FfnValue:
    return {F, C};
  default:
    return {C, C};
  }
}

// Fused path applies corrections in the four dependency points forward.hip
// flushes (att key/value/receptance, att output, ffn key, ffn value).
const std::vector<std::vector<int>> &groups() {
  static const std::vector<std::vector<int>> g = {
      {Receptance, Key, Value}, {Output}, {FfnKey}, {FfnValue}};
  return g;
}

struct Case {
  int rows, C, F, rank;
};

void compare(const std::vector<half> &got, const std::vector<half> &ref,
             const char *what) {
  double max_err = 0, max_ref = 0;
  std::size_t exact = 0;
  for (std::size_t i = 0; i < got.size(); ++i) {
    const double a = __half2float(got[i]), b = __half2float(ref[i]);
    max_err = std::max(max_err, std::abs(a - b));
    max_ref = std::max(max_ref, std::abs(b));
    if (a == b)
      ++exact;
  }
  const double tol = 1e-6 + 1e-3 * max_ref;
  if (!(max_err <= tol))
    throw std::runtime_error(std::string("fused mismatch: ") + what +
                             " max_err=" + std::to_string(max_err) +
                             " tol=" + std::to_string(tol));
  std::cout << "  " << what << ": bit-identical " << (exact == got.size() ? "yes" : "no")
            << ", max|diff|=" << max_err << "\n";
}

void run_case(const Case &c, bool ffn_value_present, bool relu2_ffn_value) {
  const int rows = c.rows, C = c.C, F = c.F, rank = c.rank;
  const int slots = 3;
  const int max_rank = rank;
  std::cout << "case rows=" << rows << " C=" << C << " F=" << F << " rank=" << rank
            << " relu2=" << relu2_ffn_value << "\n";

  // Slot 0 carries every target, slot 1 a sparse subset, slot 2 nothing.
  const int mask0 = (1 << TargetCount) - 1;
  const int mask1 = (1 << Receptance) | (1 << Value) | (1 << FfnKey) |
                    (1 << FfnValue);
  std::vector<Linear> table(TargetCount * slots);
  std::vector<Linear> uniform(TargetCount);
  std::vector<DeviceBuffer<half>> d_buf(TargetCount), a_buf(TargetCount),
      at_buf(TargetCount);
  std::vector<DeviceBuffer<half>> x_buf(TargetCount), y0_buf(TargetCount);
  std::vector<std::vector<half>> x_host(TargetCount), y0_host(TargetCount);
  std::vector<std::uint8_t> present(TargetCount, 0);

  for (int t = 0; t < TargetCount; ++t) {
    const TargetDims d = dims_of(C, F, t);
    std::vector<half> mat;
    if (t == Receptance || t == Output || t == FfnKey) {
      // MiSS: D[out, rank]
      mat.resize(static_cast<std::size_t>(d.out) * rank);
      for (std::size_t i = 0; i < mat.size(); ++i)
        mat[i] = __float2half(0.05f * std::cos(0.013f * static_cast<float>(i + t)));
    } else if (t == FfnValue) {
      // NoRA A^T[in, rank]: rank % 8 == 0 exercises the vectorized loads.
      mat.resize(static_cast<std::size_t>(d.in) * rank);
      for (std::size_t i = 0; i < mat.size(); ++i)
        mat[i] = __float2half(0.04f * std::sin(0.021f * static_cast<float>(i + t)));
      upload(at_buf[t], mat);
    } else {
      // NoRA A[rank, in] for one target, A^T for another.
      mat.resize(static_cast<std::size_t>(rank) * d.in);
      for (std::size_t i = 0; i < mat.size(); ++i)
        mat[i] = __float2half(0.03f * std::sin(0.017f * static_cast<float>(i + t)));
      if (t == Key)
        upload(a_buf[t], mat);
      else
        upload(at_buf[t], mat);
    }
    Linear w;
    w.in = d.in;
    w.out = d.out;
    w.rank = rank;
    w.scale = 0.7f + 0.1f * static_cast<float>(t);
    if (t == Receptance || t == Output || t == FfnKey) {
      upload(d_buf[t], mat);
      w.d = d_buf[t].p;
    } else if (t == FfnValue) {
      upload(d_buf[t], std::vector<half>(static_cast<std::size_t>(d.out) * rank,
                                         __float2half(0.02f)));
      w.d = d_buf[t].p;
      w.at = at_buf[t].p;
    } else if (t == Key) {
      upload(d_buf[t], std::vector<half>(static_cast<std::size_t>(d.out) * rank,
                                         __float2half(0.02f)));
      w.d = d_buf[t].p;
      w.a = a_buf[t].p;
    } else {
      upload(d_buf[t], std::vector<half>(static_cast<std::size_t>(d.out) * rank,
                                         __float2half(0.02f)));
      w.d = d_buf[t].p;
      w.at = at_buf[t].p;
    }
    if (mask0 & (1 << t))
      table[t * slots + 0] = w;
    if (mask1 & (1 << t))
      table[t * slots + 1] = w;
    uniform[t] = w;
    present[t] = 1;
  }
  if (!ffn_value_present)
    present[FfnValue] = 0;
  // Target with no D anywhere behaves as a base row: its y must stay untouched.
  const int absent = Output;
  for (int s = 0; s < slots; ++s)
    table[absent * slots + s] = Linear{};

  std::vector<int> row_slot(rows);
  for (int r = 0; r < rows; ++r)
    row_slot[r] = r % 7 == 6 ? -1 : (r % 7) % slots;

  for (int t = 0; t < TargetCount; ++t) {
    if (!present[t])
      continue;
    const TargetDims d = dims_of(C, F, t);
    x_host[t].resize(static_cast<std::size_t>(rows) * d.in);
    y0_host[t].resize(static_cast<std::size_t>(rows) * d.out);
    for (std::size_t i = 0; i < x_host[t].size(); ++i)
      x_host[t][i] = __float2half(0.3f * std::sin(0.011f * static_cast<float>(i + t)));
    for (std::size_t i = 0; i < y0_host[t].size(); ++i)
      y0_host[t][i] = __float2half(0.02f * std::sin(0.007f * static_cast<float>(i + t)));
    upload(x_buf[t], x_host[t]);
    upload(y0_buf[t], y0_host[t]);
  }

  // Reference: one forward_rows() per target, exactly the pre-merge path.
  DeviceBuffer<Linear> T;
  DeviceBuffer<int> R;
  upload(T, table);
  upload(R, row_slot);
  std::vector<std::vector<half>> ref(TargetCount);
  for (int t = 0; t < TargetCount; ++t) {
    if (!present[t])
      continue;
    const TargetDims d = dims_of(C, F, t);
    DeviceBuffer<half> Y;
    upload(Y, y0_host[t]);
    DeviceBuffer<float> L;
    L.resize(forward_rows_scratch(rows, d.in, max_rank), "latent");
    forward_rows(nullptr, rows, d.in, d.out, max_rank, R.p, T.p + t * slots,
                 x_buf[t].p, Y.p, L.p, t == FfnValue && relu2_ffn_value);
    ref[t] = read(Y);
  }
  check(cudaDeviceSynchronize());

  // Fused: the same corrections, grouped into per-point merged launch pairs.
  std::vector<DeviceBuffer<half>> live(TargetCount);
  for (int t = 0; t < TargetCount; ++t)
    if (present[t])
      upload(live[t], y0_host[t]);
  for (const auto &group : groups()) {
    std::vector<MergeJob> jobs;
    bool relu2 = false;
    for (int t : group) {
      if (!present[t])
        continue;
      const TargetDims d = dims_of(C, F, t);
      MergeJob job;
      job.x = x_buf[t].p;
      job.y = live[t].p;
      job.table = T.p + t * slots;
      job.in = d.in;
      job.out = d.out;
      if (t == FfnValue && relu2_ffn_value)
        relu2 = true;
      jobs.push_back(job);
    }
    if (jobs.empty())
      continue;
    DeviceBuffer<float> L;
    L.resize(forward_rows_merged_scratch(rows, jobs.data(),
                                         static_cast<int>(jobs.size()), max_rank),
             "latent");
    forward_rows_merged(nullptr, rows, jobs.data(),
                        static_cast<int>(jobs.size()), max_rank, R.p, L.p, relu2);
  }
  check(cudaDeviceSynchronize());
  for (int t = 0; t < TargetCount; ++t) {
    if (!present[t])
      continue;
    compare(read(live[t]), ref[t], ("packed target " + std::to_string(t)).c_str());
  }

  // Absent target keeps its output untouched for every row.
  const std::vector<half> untouched = read(live[absent]);
  if (untouched.size() != y0_host[absent].size() ||
      std::memcmp(untouched.data(), y0_host[absent].data(),
                  untouched.size() * sizeof(half)) != 0)
    throw std::runtime_error("absent target modified its output");

  // Uniform adapter: null row_slot applies slot 0's table to every row.
  DeviceBuffer<Linear> U;
  upload(U, uniform);
  for (int t = 0; t < TargetCount; ++t) {
    if (!present[t])
      continue;
    const TargetDims d = dims_of(C, F, t);
    DeviceBuffer<half> Y;
    upload(Y, y0_host[t]);
    DeviceBuffer<float> L;
    L.resize(forward_rows_scratch(rows, d.in, max_rank), "latent");
    forward_rows(nullptr, rows, d.in, d.out, max_rank, nullptr, U.p + t,
                 x_buf[t].p, Y.p, L.p, t == FfnValue && relu2_ffn_value);
    ref[t] = read(Y);
  }
  for (int t = 0; t < TargetCount; ++t)
    if (present[t])
      upload(live[t], y0_host[t]);
  for (const auto &group : groups()) {
    std::vector<MergeJob> jobs;
    bool relu2 = false;
    for (int t : group) {
      if (!present[t])
        continue;
      const TargetDims d = dims_of(C, F, t);
      MergeJob job;
      job.x = x_buf[t].p;
      job.y = live[t].p;
      job.table = U.p + t;
      job.in = d.in;
      job.out = d.out;
      if (t == FfnValue && relu2_ffn_value)
        relu2 = true;
      jobs.push_back(job);
    }
    if (jobs.empty())
      continue;
    DeviceBuffer<float> L;
    L.resize(forward_rows_merged_scratch(rows, jobs.data(),
                                         static_cast<int>(jobs.size()), max_rank),
             "latent");
    forward_rows_merged(nullptr, rows, jobs.data(),
                        static_cast<int>(jobs.size()), max_rank, nullptr, L.p, relu2);
  }
  check(cudaDeviceSynchronize());
  for (int t = 0; t < TargetCount; ++t) {
    if (!present[t])
      continue;
    compare(read(live[t]), ref[t], ("uniform target " + std::to_string(t)).c_str());
  }

  // Scratch sizing must cover every job the merged launch writes.
  std::vector<MergeJob> one(1);
  one[0].x = x_buf[FfnKey].p;
  one[0].y = live[FfnKey].p;
  one[0].table = T.p + FfnKey * slots;
  one[0].in = C;
  one[0].out = F;
  TEST_CHECK(forward_rows_merged_scratch(rows, one.data(), 1, max_rank) >=
             forward_rows_scratch(rows, C, max_rank));
}

// Compare the actual MI250 direct kernel with the table-based implementation.
// Require the same FP16 output, including the intermediate rounding of ReLU².
void check_packed_direct(int in, int out, bool square) {
  constexpr int rows = 32, rank = 64;
  std::mt19937 generator(5472);
  std::uniform_real_distribution<float> distribution(-0.125f, 0.125f);
  auto values = [&](std::size_t count) {
    std::vector<half> data(count);
    for (auto &value : data) value = __float2half(distribution(generator));
    return data;
  };
  DeviceBuffer<half> a, d, packed_d, input, expected, actual;
  upload(a, values(rank * in));
  const auto weights = values(out * rank);
  upload(d, weights);
  std::vector<half> packed(weights.size());
  for (int col = 0; col < out; ++col) {
    for (int q = 0; q < rank; ++q) {
      const int tile = (col / 16) * 4 + q / 16;
      const int lane = (q % 4) * 16 + col % 16;
      packed[(tile * 64 + lane) * 4 + q % 16 / 4] = weights[col * rank + q];
    }
  }
  upload(packed_d, packed);
  upload(input, values(rows * in));
  const auto base = values(rows * out);
  upload(expected, base);
  upload(actual, base);
  Linear linear{in, out, rank, 0.75f, d.p, a.p, nullptr, packed_d.p, a.p};
  DeviceBuffer<Linear> table;
  upload(table, std::vector<Linear>{linear});
  MergeJob job{input.p, expected.p, table.p, in, out};
  DeviceBuffer<float> latent;
  latent.resize(forward_rows_merged_scratch(rows, &job, 1, rank), "latent");
  forward_rows_merged(nullptr, rows, &job, 1, rank, nullptr, latent.p,
                      false, 0, nullptr, true);
  job.y = actual.p;
  job.direct = &linear;
  job.relu_out = square;
  forward_rows_merged(nullptr, rows, &job, 1, rank, nullptr, latent.p,
                      false, 0, nullptr, true);
  auto ref = read(expected);
  if (square)
    for (auto &value : ref) {
      const auto f = std::max(0.f, __half2float(value));
      value = __float2half(f * f);
    }
  const auto result = read(actual);
  TEST_CHECK(std::memcmp(ref.data(), result.data(), result.size() * sizeof(half)) == 0);
}

void check_mixed_rank_rowshare() {
  // Mixed-rank batch with max_rank % 4 != 0 exercises expand_rows_kernel's
  // 16-byte aligned LDS padding when a rank % 8 == 0 slot uses uint4 writes.
  constexpr int rows = 32, in = 128, out = 256, r0 = 8, r1 = 10, max_rank = 10;
  std::vector<half> d0(out * r0), at0(in * r0), d1(out * r1), at1(in * r1);
  for (std::size_t i = 0; i < d0.size(); ++i) d0[i] = __float2half(0.05f * std::sin(0.013f * float(i + 1)));
  for (std::size_t i = 0; i < at0.size(); ++i) at0[i] = __float2half(0.04f * std::cos(0.017f * float(i + 1)));
  for (std::size_t i = 0; i < d1.size(); ++i) d1[i] = __float2half(0.05f * std::cos(0.019f * float(i + 1)));
  for (std::size_t i = 0; i < at1.size(); ++i) at1[i] = __float2half(0.04f * std::sin(0.023f * float(i + 1)));
  std::vector<half> hx(rows * in), hy0(rows * out);
  for (std::size_t i = 0; i < hx.size(); ++i) hx[i] = __float2half(0.25f * std::sin(0.011f * float(i + 3)));
  for (std::size_t i = 0; i < hy0.size(); ++i) hy0[i] = __float2half(0.02f * std::cos(0.007f * float(i + 5)));
  DeviceBuffer<half> gd0, gat0, gd1, gat1, gx, gy_ref, gy_got;
  upload(gd0, d0); upload(gat0, at0); upload(gd1, d1); upload(gat1, at1);
  upload(gx, hx); upload(gy_ref, hy0); upload(gy_got, hy0);
  std::vector<Linear> tab = {
      Linear{in, out, r0, 1.0f, gd0.p, nullptr, gat0.p},
      Linear{in, out, r1, 1.0f, gd1.p, nullptr, gat1.p}};
  std::vector<int> row_slot(rows);
  for (int r = 0; r < rows; ++r) row_slot[r] = r & 1;
  DeviceBuffer<Linear> gtab; DeviceBuffer<int> grs;
  upload(gtab, tab); upload(grs, row_slot);
  DeviceBuffer<float> lat_ref, lat_got;
  lat_ref.resize(forward_rows_scratch(rows, in, max_rank), "lat_ref");
  forward_rows(nullptr, rows, in, out, max_rank, grs.p, gtab.p, gx.p, gy_ref.p, lat_ref.p, false);
  MergeJob job{gx.p, gy_got.p, gtab.p, in, out};
  lat_got.resize(forward_rows_merged_scratch(rows, &job, 1, max_rank), "lat_got");
  forward_rows_merged(nullptr, rows, &job, 1, max_rank, grs.p, lat_got.p, false);
  check(cudaDeviceSynchronize());
  compare(read(gy_got), read(gy_ref), "mixed-rank rowshare");
}

void fused_argument_checks() {
  MergeJob jobs[kMergeJobMax + 1]{};
  for (int j = 0; j <= kMergeJobMax; ++j) {
    jobs[j].x = jobs[j].y = nullptr;
    jobs[j].table = nullptr;
    jobs[j].in = jobs[j].out = 1;
  }
  float scratch = 0;
  TEST_THROW(forward_rows_merged(nullptr, 1, jobs, kMergeJobMax + 1, 8, nullptr,
                                 &scratch));
  TEST_THROW(forward_rows_merged(nullptr, 1, jobs, 1, 8, nullptr, &scratch));
  TEST_THROW(forward_rows_merged(nullptr, 1, nullptr, 1, 8, nullptr, &scratch));
  // A null scratch is not dereferenced before the argument check.
  TEST_THROW(forward_rows_merged(nullptr, 1, jobs, 1, 8, nullptr, nullptr));
}
} // namespace

int main() {
  if (!rwkv_test::cuda_device_available()) {
    std::cout << "no GPU device; skipping fused adapter test\n";
    return 77;
  }
  try {
    int device = 0;
    hipDeviceProp_t properties{};
    check(hipGetDevice(&device));
    check(hipGetDeviceProperties(&properties, device));
    if (std::strncmp(properties.gcnArchName, "gfx90a", 6) == 0) {
      setenv("RWKV_HIP_PACK64", "1", 1);
      check_packed_direct(4096, 4096, false);
      check_packed_direct(4096, 16384, true);
      check_packed_direct(16384, 4096, false);
    }
    fused_argument_checks();
    check_mixed_rank_rowshare();
    for (const Case &c : {Case{1, 300, 600, 24}, Case{32, 1024, 2048, 64}, Case{9, 300, 600, 24}, Case{17, 128, 256, 16},
                          Case{5, 512, 512, 64}, Case{33, 96, 128, 8}}) {
      run_case(c, true, false);
      run_case(c, true, true);
      run_case(c, false, false);
    }
  } catch (const std::exception &e) {
    std::cerr << "FAILED: " << e.what() << "\n";
    return 1;
  }
  std::cout << "fused adapter paths match the per-target reference\n";
  return 0;
}

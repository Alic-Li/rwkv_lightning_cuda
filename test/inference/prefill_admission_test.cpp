#include <atomic>
#include <chrono>
#include <future>
#include <iostream>
#include <thread>
#include <vector>

#include "rwkv/server/rwkv_prefill_admission.hpp"
#include "test_common.hpp"

namespace {

rwkv7_server::PrefillCapacity make_detailed_capacity(
    std::size_t free_bytes,
    std::size_t reserve_bytes = 0,
    int default_chunk_size = 256) {
  rwkv7_server::PrefillCapacity cap;
  cap.free_vram_bytes = free_bytes;
  cap.total_vram_bytes = free_bytes + (8ULL << 30);
  cap.reserve_vram_bytes = reserve_bytes;
  cap.state_bytes_per_row = 12ULL << 20;          // 12 MiB/row
  cap.logits_bytes_per_row = 256ULL << 10;        // 256 KiB/row
  cap.sampler_bytes_per_row = 512ULL << 10;       // 512 KiB/row
  cap.arena_bytes_per_token = 200ULL << 10;       // 200 KiB/token (~13.1 GiB for 256x256)
  cap.arena_bytes_per_output_row = 128ULL << 10;  // 128 KiB/row
  cap.cublas_lt_workspace_bytes = 128ULL << 20;   // 128 MiB
  cap.default_chunk_size = default_chunk_size;
  cap.bytes_per_batch = 2 * cap.state_bytes_per_row + cap.logits_bytes_per_row;
  cap.max_batch_size = static_cast<int>(
      (free_bytes > reserve_bytes ? free_bytes - reserve_bytes : 0) / cap.bytes_per_batch);
  return cap;
}

}  // namespace

int main() {
  try {
    // 1. Legacy mock capacity: FIFO queueing, cancellation, idle stall rejection, and
    // reference-only hard_max_bsz (no immediate throw when free VRAM later grows).
    std::atomic<int> dynamic_limit{4};
    std::atomic<int> refresh_count{0};
    rwkv7_server::PrefillAdmissionController controller(
        [&]() {
          ++refresh_count;
          rwkv7_server::PrefillCapacity capacity;
          capacity.max_batch_size = dynamic_limit.load();
          capacity.free_vram_bytes = static_cast<std::size_t>(capacity.max_batch_size) * 1024;
          capacity.bytes_per_batch = 1024;
          return capacity;
        },
        std::chrono::milliseconds(400));

    auto first = controller.acquire(3, "first");
    TEST_CHECK(first.has_value());
    TEST_EQ(controller.snapshot(false).reserved_batch_size, 3);

    dynamic_limit.store(3);
    auto waiter = std::async(std::launch::async, [&]() {
      return controller.acquire(1, "waiter");
    });
    TEST_CHECK(waiter.wait_for(std::chrono::milliseconds(150)) == std::future_status::timeout);

    first.reset();
    auto second = waiter.get();
    TEST_CHECK(second.has_value());
    TEST_EQ(controller.snapshot(false).reserved_batch_size, 1);
    second.reset();

    // Startup hard_max_bsz was 4; when free VRAM increases to 6, bsz=5 is admitted!
    dynamic_limit.store(6);
    auto above_startup_hard = controller.acquire(5, "above_startup_hard");
    TEST_CHECK(above_startup_hard.has_value());
    above_startup_hard.reset();

    // When free VRAM is 4 and nothing is reserved, bsz=5 stalls and is rejected.
    dynamic_limit.store(4);
    bool overflow = false;
    try {
      controller.acquire(5, "overflow");
    } catch (const rwkv7_server::PrefillBatchLimitExceeded& error) {
      overflow = true;
      TEST_EQ(error.request_batch_size(), 5);
      TEST_EQ(error.max_batch_size(), 4);
    }
    TEST_CHECK(overflow);

    std::atomic<bool> cancelled{false};
    dynamic_limit.store(0);
    auto cancelled_waiter = std::async(std::launch::async, [&]() {
      return controller.acquire(1, "cancelled", [&]() { return cancelled.load(); });
    });
    TEST_CHECK(
        cancelled_waiter.wait_for(std::chrono::milliseconds(150)) == std::future_status::timeout);
    cancelled.store(true);
    TEST_CHECK(!cancelled_waiter.get().has_value());
    TEST_EQ(controller.snapshot(false).queued_requests, static_cast<std::size_t>(0));
    TEST_CHECK(refresh_count.load() >= 4);

    // 2. Non-uniform prompt lengths + actual_chunk_len + resident arena reuse/reclaim.
    std::atomic<std::size_t> free_vram{4ULL << 30};  // 4 GiB free (much less than 13 GiB)
    std::atomic<std::size_t> resident_arena{0};
    std::atomic<std::size_t> resident_lt{0};
    std::atomic<int> reclaim_calls{0};

    rwkv7_server::PrefillAdmissionController detailed(
        [&]() { return make_detailed_capacity(free_vram.load(), 0, 256); },
        std::chrono::milliseconds(150),
        [&]() {
          return rwkv7_server::WorkspaceFootprint{resident_arena.load(), resident_lt.load()};
        },
        [&]() { ++reclaim_calls; });

    // 1 long prompt (1000 tokens) + 255 short prompts (10 tokens):
    // Phase 1 runs 256 rows x 10 tokens (~532 MiB arena), Phase 2 runs 1 row x 256 tokens (~51 MiB).
    // Naive 256 x 256 would be ~13.1 GiB and fail on 4 GiB free VRAM, whereas actual peak fits!
    std::vector<int> skewed_lengths(256, 10);
    skewed_lengths[0] = 1000;
    auto skewed_permit = detailed.acquire(
        rwkv7_server::PrefillRequest{256, skewed_lengths, true, "skewed"});
    TEST_CHECK(skewed_permit.has_value());
    TEST_EQ(skewed_permit->actual_chunk_len(), 256);
    TEST_CHECK(skewed_permit->reserved_bytes() < (4ULL << 30));
    skewed_permit->release();
    TEST_EQ(detailed.snapshot(false).reserved_vram_bytes, static_cast<std::size_t>(0));

    // Short uniform batch: actual_chunk_len = min(256, 12) = 12, not 256!
    std::vector<int> short_lengths(64, 12);
    auto short_permit = detailed.acquire(
        rwkv7_server::PrefillRequest{64, short_lengths, true, "short_uniform"});
    TEST_CHECK(short_permit.has_value());
    TEST_EQ(short_permit->actual_chunk_len(), 12);
    const std::size_t reserved_without_arena = short_permit->reserved_bytes();
    short_permit->release();

    // When resident arena covers the batch's arena + lt workspace, incremental reservation drops!
    resident_arena.store(512ULL << 20);
    resident_lt.store(128ULL << 20);
    auto warm_permit = detailed.acquire(
        rwkv7_server::PrefillRequest{64, short_lengths, true, "warm_arena"});
    TEST_CHECK(warm_permit.has_value());
    TEST_CHECK(warm_permit->reserved_bytes() < reserved_without_arena);
    warm_permit->release();

    // After reclamation, resident arena resets to 0 so next request no longer counts it as reusable.
    resident_arena.store(0);
    resident_lt.store(0);
    auto cold_again = detailed.acquire(
        rwkv7_server::PrefillRequest{64, short_lengths, true, "cold_after_reclaim"});
    TEST_CHECK(cold_again.has_value());
    TEST_EQ(cold_again->reserved_bytes(), reserved_without_arena);
    cold_again->release();

    // 3. Concurrent acquire calls must serialize check + reserve under one lock and never
    // double-spend the same free VRAM. Each 64-row short request needs ~1.07 GiB.
    free_vram.store(1500ULL << 20);  // Enough for one 64-row request, NOT two concurrently!
    auto holder = detailed.acquire(
        rwkv7_server::PrefillRequest{64, short_lengths, true, "holder"});
    TEST_CHECK(holder.has_value());
    auto contender = std::async(std::launch::async, [&]() {
      return detailed.acquire(
          rwkv7_server::PrefillRequest{64, short_lengths, true, "contender"});
    });
    TEST_CHECK(contender.wait_for(std::chrono::milliseconds(200)) == std::future_status::timeout);
    holder->release();
    auto admitted_contender = contender.get();
    TEST_CHECK(admitted_contender.has_value());
    admitted_contender->release();

    // 4. Reclaim callback fires when stalled with nothing in flight and resident workspace > 0.
    free_vram.store(100ULL << 20);
    resident_arena.store(1ULL << 30);
    resident_lt.store(128ULL << 20);
    bool stalled_rejected = false;
    try {
      detailed.acquire(rwkv7_server::PrefillRequest{64, short_lengths, true, "stalled"});
    } catch (const rwkv7_server::PrefillBatchLimitExceeded&) {
      stalled_rejected = true;
    }
    TEST_CHECK(stalled_rejected);
    TEST_CHECK(reclaim_calls.load() >= 1);

    // 5. While active decode holds VRAM (reserved==0, active_work==true), a waiting
    // prefill must wait past idle_stall_timeout instead of being rejected early.
    std::atomic<bool> active_work{true};
    std::atomic<std::size_t> decode_free_vram{100ULL << 20};
    rwkv7_server::PrefillAdmissionController decode_guarded(
        [&]() { return make_detailed_capacity(decode_free_vram.load(), 0, 256); },
        std::chrono::milliseconds(120),
        {},
        {},
        [&]() { return active_work.load(); });
    auto waiting_for_decode = std::async(std::launch::async, [&]() {
      return decode_guarded.acquire(
          rwkv7_server::PrefillRequest{64, short_lengths, true, "wait_decode"});
    });
    TEST_CHECK(
        waiting_for_decode.wait_for(std::chrono::milliseconds(260)) == std::future_status::timeout);
    active_work.store(false);
    decode_free_vram.store(4ULL << 30);
    auto after_decode = waiting_for_decode.get();
    TEST_CHECK(after_decode.has_value());
    after_decode->release();

    // Once active_work is false and VRAM stays insufficient, it rejects after idle_stall_timeout.
    decode_free_vram.store(100ULL << 20);
    bool idle_rejected = false;
    try {
      decode_guarded.acquire(
          rwkv7_server::PrefillRequest{64, short_lengths, true, "idle_reject"});
    } catch (const rwkv7_server::PrefillBatchLimitExceeded&) {
      idle_rejected = true;
    }
    TEST_CHECK(idle_rejected);

    std::cout << "rwkv_prefill_admission_test passed\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "rwkv_prefill_admission_test failed: " << error.what() << "\n";
    return 1;
  }
}

#include "rwkv/runtime/graph_capture_guard.hpp"

#include <atomic>
#include <chrono>
#include <iostream>
#include <stdexcept>
#include <thread>
#include <vector>

namespace {

using rwkv7_server::detail::ReentrantCaptureExclusiveGuard;
using rwkv7_server::detail::ReentrantCaptureSharedGuard;

void require(bool cond, const char* msg) {
  if (!cond) throw std::runtime_error(msg);
}

// 8 concurrent readers must all hold the shared lock simultaneously; a plain
// exclusive mutex would deadlock on the rendezvous wait.
void test_concurrent_readers() {
  constexpr int kReaders = 8;
  std::atomic<int> inside{0};
  std::atomic<bool> failed{false};
  std::vector<std::thread> threads;
  threads.reserve(kReaders);
  for (int i = 0; i < kReaders; ++i) {
    threads.emplace_back([&]() {
      ReentrantCaptureSharedGuard g;
      // Nested shared lock inside guarded path (mirrors zero() reentrancy).
      ReentrantCaptureSharedGuard nested;
      inside.fetch_add(1, std::memory_order_acq_rel);
      const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
      while (inside.load(std::memory_order_acquire) < kReaders) {
        if (std::chrono::steady_clock::now() > deadline) {
          failed.store(true, std::memory_order_release);
          return;
        }
        std::this_thread::yield();
      }
    });
  }
  for (auto& t : threads) t.join();
  require(!failed.load(), "readers failed to hold shared lock concurrently");
}

// Reentrant nesting combinations on one thread must never self-deadlock and
// must release the lock cleanly when all guards exit.
void test_reentrancy_modes() {
  {
    ReentrantCaptureExclusiveGuard w1;
    {
      ReentrantCaptureExclusiveGuard w2;
      ReentrantCaptureSharedGuard r_in_w;
      ReentrantCaptureSharedGuard r_in_w2;
    }
  }
  {
    ReentrantCaptureSharedGuard r1;
    {
      ReentrantCaptureExclusiveGuard w_in_r;
      ReentrantCaptureSharedGuard r_in_w;
    }
    // Outer shared lock must still be held and cleanly released on scope exit.
  }
  // Verify lock is fully free for another thread after nested scopes exit.
  std::atomic<bool> acquired{false};
  std::thread t([&]() {
    ReentrantCaptureExclusiveGuard w;
    acquired.store(true, std::memory_order_release);
  });
  t.join();
  require(acquired.load(), "exclusive lock remained stuck after reentrant release");
}

// Concurrent readers + exclusive writers must never overlap.
void test_writer_exclusivity_stress() {
  std::atomic<int> active_readers{0};
  std::atomic<int> active_writers{0};
  std::atomic<bool> violation{false};

  std::vector<std::thread> threads;
  for (int r = 0; r < 4; ++r) {
    threads.emplace_back([&]() {
      for (int i = 0; i < 4000; ++i) {
        ReentrantCaptureSharedGuard g;
        ReentrantCaptureSharedGuard nested;
        active_readers.fetch_add(1, std::memory_order_acq_rel);
        if (active_writers.load(std::memory_order_acquire) != 0) {
          violation.store(true, std::memory_order_release);
        }
        active_readers.fetch_sub(1, std::memory_order_acq_rel);
      }
    });
  }
  for (int w = 0; w < 2; ++w) {
    threads.emplace_back([&]() {
      for (int i = 0; i < 1000; ++i) {
        ReentrantCaptureExclusiveGuard g;
        ReentrantCaptureSharedGuard nested_read;
        const int prev_w = active_writers.fetch_add(1, std::memory_order_acq_rel);
        if (prev_w != 0 || active_readers.load(std::memory_order_acquire) != 0) {
          violation.store(true, std::memory_order_release);
        }
        std::this_thread::yield();
        active_writers.fetch_sub(1, std::memory_order_acq_rel);
      }
    });
  }
  for (auto& t : threads) t.join();
  require(!violation.load(), "reader/writer exclusivity invariant violated");
}

}  // namespace

int main() {
  test_concurrent_readers();
  test_reentrancy_modes();
  test_writer_exclusivity_stress();
  std::cout << "rwkv_capture_guard_test passed\n";
  return 0;
}

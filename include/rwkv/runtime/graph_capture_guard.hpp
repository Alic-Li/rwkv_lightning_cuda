#pragma once
#include <shared_mutex>

namespace rwkv7_server {

namespace detail {

// Reentrant reader-writer lock for HIP graph capture isolation.
// - Non-capture GPU ops (alloc/free/copy/zero/sample) acquire the shared read lock
//   so concurrent workers run in parallel without global serialization.
// - Actual HIP stream captures acquire the exclusive write lock so no legacy-stream
//   operation from another thread overlaps capture.
// - Thread-local depths make nested read-in-read (e.g. zero() inside guarded paths),
//   read-in-write (e.g. buffer cleanup during capture), and nested writes deadlock-free.
class ReentrantCaptureLock {
  static std::shared_mutex& mutex() {
    // Immortal: static caches (e.g., AdapterCache) release GPU buffers during
    // teardown and lock this guard after other function-local statics run dtors.
    static auto& instance = *new std::shared_mutex();
    return instance;
  }

  struct ThreadState {
    int shared_depth = 0;
    int exclusive_depth = 0;
  };

  static ThreadState& tls() {
    thread_local ThreadState state;
    return state;
  }

 public:
  static void lock_shared() {
    auto& st = tls();
    if (st.exclusive_depth > 0) {
      ++st.shared_depth;
      return;
    }
    if (st.shared_depth++ == 0) {
      mutex().lock_shared();
    }
  }

  static void unlock_shared() {
    auto& st = tls();
    if (--st.shared_depth == 0 && st.exclusive_depth == 0) {
      mutex().unlock_shared();
    }
  }

  static void lock_exclusive() {
    auto& st = tls();
    if (st.exclusive_depth++ == 0) {
      if (st.shared_depth > 0) {
        mutex().unlock_shared();
      }
      mutex().lock();
    }
  }

  static void unlock_exclusive() {
    auto& st = tls();
    if (--st.exclusive_depth == 0) {
      mutex().unlock();
      if (st.shared_depth > 0) {
        mutex().lock_shared();
      }
    }
  }
};

class ReentrantCaptureSharedGuard {
 public:
  ReentrantCaptureSharedGuard() { ReentrantCaptureLock::lock_shared(); }
  ~ReentrantCaptureSharedGuard() { ReentrantCaptureLock::unlock_shared(); }
  ReentrantCaptureSharedGuard(const ReentrantCaptureSharedGuard&) = delete;
  ReentrantCaptureSharedGuard& operator=(const ReentrantCaptureSharedGuard&) = delete;
};

class ReentrantCaptureExclusiveGuard {
 public:
  ReentrantCaptureExclusiveGuard() { ReentrantCaptureLock::lock_exclusive(); }
  ~ReentrantCaptureExclusiveGuard() { ReentrantCaptureLock::unlock_exclusive(); }
  ReentrantCaptureExclusiveGuard(const ReentrantCaptureExclusiveGuard&) = delete;
  ReentrantCaptureExclusiveGuard& operator=(const ReentrantCaptureExclusiveGuard&) = delete;
};

}  // namespace detail

// Shared guard for non-capture legacy-stream ops: concurrent across workers,
// pauses only while another thread holds HipCaptureWriteGuard for stream capture.
class HipCaptureGuard {
#ifdef RWKV_USE_HIP
  detail::ReentrantCaptureSharedGuard lock_;
#endif
 public:
  HipCaptureGuard() = default;
  HipCaptureGuard(const HipCaptureGuard&) = delete;
  HipCaptureGuard& operator=(const HipCaptureGuard&) = delete;
};

// Exclusive guard for HIP stream capture windows.
class HipCaptureWriteGuard {
#ifdef RWKV_USE_HIP
  detail::ReentrantCaptureExclusiveGuard lock_;
#endif
 public:
  HipCaptureWriteGuard() = default;
  HipCaptureWriteGuard(const HipCaptureWriteGuard&) = delete;
  HipCaptureWriteGuard& operator=(const HipCaptureWriteGuard&) = delete;
};

}  // namespace rwkv7_server

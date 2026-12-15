#include "progress.hpp"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string_view>
#ifdef _WIN32
#include <windows.h>
#else
#include <sys/ioctl.h>
#include <unistd.h>
#endif

namespace mtp_train {
namespace {

bool interactive() {
  const char *term = std::getenv("TERM");
  if (term && std::string_view(term) == "dumb")
    return false;
#ifdef _WIN32
  HANDLE handle = GetStdHandle(STD_OUTPUT_HANDLE);
  DWORD mode;
  return GetConsoleMode(handle, &mode) &&
         SetConsoleMode(handle, mode | ENABLE_VIRTUAL_TERMINAL_PROCESSING);
#else
  return isatty(STDOUT_FILENO);
#endif
}

size_t columns() {
  // Leave the last column unused to avoid automatic wrapping.
#ifdef _WIN32
  CONSOLE_SCREEN_BUFFER_INFO info{};
  if (GetConsoleScreenBufferInfo(GetStdHandle(STD_OUTPUT_HANDLE), &info))
    return info.srWindow.Right - info.srWindow.Left;
#else
  winsize size{};
  if (ioctl(STDOUT_FILENO, TIOCGWINSZ, &size) == 0 && size.ws_col)
    return size.ws_col - 1;
#endif
  return 79;
}

std::string progress_line(uint64_t step, uint64_t total, int epoch, int epochs,
                          double speed, uint64_t eta, size_t width) {
  const double fraction = std::min(1.0, double(step) / total);
  std::ostringstream text;
  text << std::fixed << std::setprecision(2) << 100 * fraction << "%  step "
       << step << '/' << total;
  if (width >= 60)
    text << "  epoch " << epoch << '/' << epochs;
  if (step && width >= 76)
    text << "  " << std::setprecision(0) << speed << " tok/s";
  if (step && width >= 55)
    text << "  ETA " << std::setfill('0') << std::setw(2) << eta / 3600 << ':'
         << std::setw(2) << eta / 60 % 60 << ':' << std::setw(2) << eta % 60;
  const auto status = text.str();
  const size_t bars = width > status.size() + 4
                          ? std::min<size_t>(40, width - status.size() - 4)
                          : 0;
  if (!bars)
    return status.substr(0, width);
  const size_t filled = size_t(fraction * bars);
  std::string bar(bars, ' ');
  std::fill_n(bar.begin(), filled, '=');
  if (filled < bars)
    bar[filled] = '>';
  return "[" + bar + "]  " + status;
}

std::string metric_line(const StepMetrics &s, size_t width) {
  std::ostringstream text;
  text << std::fixed << std::setprecision(width >= 80 ? 5 : 3)
       << "loss=" << s.loss();
  if (width >= 58)
    text << "  kl=" << s.kl[0] << '/' << s.kl[1] << '/' << s.kl[2];
  if (width >= 40)
    text << (width >= 72 ? "  grad_norm=" : "  gn=") << s.grad_norm;
  text << "  lr=" << std::scientific << std::setprecision(2) << s.lr;
  auto line = text.str();
  text << "  targets=" << s.targets[0] << '/' << s.targets[1] << '/'
       << s.targets[2] << "  row=" << s.row;
  if (text.str().size() <= width)
    return text.str();
  return line.substr(0, width);
}

} // namespace

std::string StepMetrics::log_line() const {
  std::ostringstream text;
  text << "step=" << step << " epoch=" << epoch << " row=" << row
       << " targets=" << targets[0] << ',' << targets[1] << ',' << targets[2]
       << " kl=" << kl[0] << ',' << kl[1] << ',' << kl[2] << " loss=" << loss()
       << " grad_norm=" << grad_norm << " lr=" << lr;
  return text.str();
}

Progress::Progress(const std::filesystem::path &output, uint64_t total,
                   int epochs)
    : log_(output / "train.log", std::ios::app), total_(total), epochs_(epochs),
      started_(Clock::now()), live_(interactive()) {
  if (!log_)
    throw std::runtime_error("cannot open " + (output / "train.log").string());
  if (live_) {
    const auto width = columns();
    std::cout
        << progress_line(0, total_, 1, epochs_, 0, 0, width) << '\n'
        << std::string_view("Waiting for first update...").substr(0, width)
        << '\n'
        << std::flush;
  }
}

void Progress::record(const StepMetrics &s, size_t positions) {
  const auto line = s.log_line();
  log_ << line << std::endl;
  if (!log_)
    throw std::runtime_error("failed to write MTP train.log");
  if (!live_) {
    std::cout << line << std::endl;
    return;
  }
  positions_ += positions;
  const double elapsed =
      std::chrono::duration<double>(Clock::now() - started_).count();
  const double speed = elapsed > 0 ? positions_ / elapsed : 0;
  const auto remaining = total_ > s.step ? total_ - s.step : 0;
  const auto eta = uint64_t(std::ceil(elapsed / s.step * remaining));
  const size_t width = columns();
  std::cout << "\033[2A\r\033[2K"
            << progress_line(s.step, total_, s.epoch, epochs_, speed, eta,
                             width)
            << "\n\r\033[2K" << metric_line(s, width) << '\n'
            << std::flush;
}

} // namespace mtp_train

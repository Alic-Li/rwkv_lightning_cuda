#include "tune_modules/options.hpp"
#include <exception>
#include <iostream>
#ifdef RWKV_NCCL_DP
#include "nccl_dp.hpp"
#endif

int main(int argc, char **argv) {
  try {
    const auto options = rwkv_tune::parse(argc, argv);
#ifdef RWKV_NORA_TUNE
    if (options.config_only)
      return 0;
#endif
#ifdef RWKV_NCCL_DP
    // Spawn ranks before any GPU resources are created.
    const int launch_status = rwkv_dp::launch(options.devices);
    if (launch_status >= 0)
      return launch_status;
#endif
    rwkv_tune::train(options);
  } catch (const std::exception &error) {
    std::cerr << '\n'
              << rwkv_tune::program_name << ": " << error.what() << '\n';
    return 1;
  }
  return 0;
}

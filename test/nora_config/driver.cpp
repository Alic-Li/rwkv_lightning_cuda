#include "tune_modules/options.hpp"
#include <exception>
#include <iostream>

int main(int argc, char **argv) {
  try {
    return rwkv_tune::parse(argc, argv).config_only ? 0 : 3;
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}

#pragma once

#include "rwkv/runtime/mtp_options.hpp"

// OpenMOSE G1l-7.2B sidecar v1. The shared block was trained at depths 1..3.
// https://github.com/OpenMOSE/RWKV-Infer-Next/blob/b22a905/docs/mtp.md
namespace rwkv7_server::modeling::mtp {
constexpr int C = 4096, V = 65536, DraftVocab = 16384;
constexpr int Layers = 32, HeadSize = 64;
constexpr int FirstTap = 9, SecondTap = 19;
constexpr int DefaultDepth = MtpOptions::DefaultDepth, MaxDepth = MtpOptions::MaxDepth;
constexpr int MaxBatch = MtpOptions::MaxBatch;
constexpr int MaxVerifyRows = MaxDepth + 1;
constexpr int Window = 512, D = 128, H = 16, KV = 4, Group = H / KV;
}  // namespace rwkv7_server::modeling::mtp

#!/usr/bin/env bash
set -euo pipefail

repo_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
build_dir=${RWKV_HIP_BUILD_DIR:-"$repo_root/build-hip"}
server="$build_dir/rwkv_lighting_cuda"

if [[ ! -x "$server" ]] || ! grep -Eq '^RWKV_GPU_BACKEND:STRING=HIP$' "$build_dir/CMakeCache.txt"; then
  echo "Expected a HIP server build in $build_dir (see hip/README.zh-CN.md)." >&2
  exit 1
fi

rocm_root=${ROCM_PATH:-/opt/rocm}
if [[ -d "$rocm_root/lib" ]]; then
  export LD_LIBRARY_PATH="$rocm_root/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi

exec "$server" --vocab-path "$repo_root/assets/rwkv_vocab_v20230424.txt" \
  "$@" --prefix-cache-capacity "vram:32G,ram:0G"

#!/usr/bin/env bash
set -euo pipefail

base_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
runtime="$base_dir/runtime/llama-b13024"
cuda_libs="$base_dir/runtime/cudart-llama-b13024-bin-ubuntu-cuda-12.8-x64"
export LD_LIBRARY_PATH="$cuda_libs:$runtime:/usr/lib/wsl/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

exec "$runtime/llama-server" \
  -m "$base_dir/models/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf" \
  --load-mode mmap --lazy-mode on --cpu-moe -ngl auto \
  -c "${QWEN4_CONTEXT:-16384}" -np 1 -b 256 -ub 128 -t 6 -tb 6 -fa auto \
  --reasoning on --reasoning-effort high --alias qwen4 --host 127.0.0.1 --port 8080 "$@"

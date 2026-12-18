#!/usr/bin/env bash
source /workspace/mroc_llama_workspace/rocm-env.sh
B=/workspace/mroc_llama_workspace/llm-rig/src/unsloth-llama-b13171-mix-8dc11a8
export LD_LIBRARY_PATH="$ROCM_PATH/lib:$B"
M=/workspace/mroc_llama_workspace/llm-rig/models/NemoChonk-Nano-95B-A7B-Preview-GGUF/NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf
exec "$B/llama-server" -m "$M" -dev ROCm1,ROCm0 -ts 24,20 -ngl 99 -c 8192 --n-cpu-moe 99 --moe-cache-mib 16000 --moe-cache-cpu-share 1.0 -t 16 --host 127.0.0.1 --port 8082 "$@"

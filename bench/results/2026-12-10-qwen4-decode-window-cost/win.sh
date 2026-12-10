#!/bin/sh
# win.sh DEV: verify-window cost by width on one card
export LD_LIBRARY_PATH=/opt/rocm/lib
exec /workspace/merge0229/build-q4lite-hip/strata-q4-lite --model /workspace/Strata/Strata-data/models/qwen4-35b-a3b/Qwen4-35B-A3B-Balanced.strata --ple-gguf /workspace/Strata/Strata-data/models/qwen4-35b-a3b/Qwen4-35B-A3B-PLE-Q4.gguf --mtp /workspace/Strata/Strata-data/models/qwen4-35b-a3b/Qwen4-35B-A3B-MTP.strata --max-ctx 8192 --device $1 --prompts /workspace/qwen4-bench/pipe/p4096.ids --bench-window 2,3,4,5,6,8,12,16 --reps 12

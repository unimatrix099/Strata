#!/usr/bin/env bash
# llsrv.sh LABEL MODEL [extra args]: Unsloth's llama.cpp build (b13171-mix-8dc11a8, ROCm) as a server on port 8082, same settings as llama-ref.sh
source /workspace/mroc_llama_workspace/rocm-env.sh
B=/workspace/mroc_llama_workspace/llm-rig/src/unsloth-llama-b13171-mix-8dc11a8
export LD_LIBRARY_PATH="$ROCM_PATH/lib:$B"
L=$1; M=$2; shift 2
pkill -x llama-server 2>/dev/null; sleep 2
nohup "$B/llama-server" -m "$M" -dev ROCm1,ROCm0 -ts 24,20 -ngl 99 -c 16384 --n-cpu-moe 99 --moe-cache-mib 16000 --moe-cache-cpu-share 1.0 -t 16 --no-mmproj --temp 1.0 --top-p 1.0 --top-k 0 --min-p 0.005 --host 127.0.0.1 --port 8082 "$@" > /workspace/nc-work/unsloth/srv-$L.txt 2>&1 &
for i in $(seq 1 400); do curl -s -m 2 http://127.0.0.1:8082/health | grep -q ok && { echo READY; exit 0; }; sleep 1; done; echo TIMEOUT; tail -3 /workspace/nc-work/unsloth/srv-$L.txt; exit 1

#!/usr/bin/env bash
# serve.sh LABEL [engine args...] : start the HTTP server on $PORT (default 8090), wait for health
source /workspace/mroc_llama_workspace/rocm-env.sh
M=${M:-/workspace/mroc_llama_workspace/llm-rig/models/NemoChonk-Nano-95B-A7B-Preview-GGUF/NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf}
B=${B:-/workspace/strata-nc/build-nc/strata-nemochonk}
PORT=${PORT:-8090}; L=$1; shift; mkdir -p runs
alive() { ps -eo stat,comm | awk '$2=="strata-nemochon" && $1!~/^Z/{f=1} END{exit !f}'; }
pkill -x strata-nemochon 2>/dev/null; while alive; do sleep 0.5; done
nohup "$B" --model "$M" --port $PORT --host 127.0.0.1 "$@" > runs/srv-$L.txt 2>&1 &
for i in $(seq 1 120); do curl -s -m 2 http://127.0.0.1:$PORT/health | grep -q ok && { echo READY; exit 0; }; alive || { echo DIED; tail -5 runs/srv-$L.txt; exit 1; }; sleep 1; done; echo TIMEOUT; exit 1

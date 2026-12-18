#!/usr/bin/env bash
# nc.sh LABEL [engine args...]  -> runs the engine one-shot/bench, log in runs/LABEL.txt
source /workspace/mroc_llama_workspace/rocm-env.sh
M=${M:-/workspace/mroc_llama_workspace/llm-rig/models/NemoChonk-Nano-95B-A7B-Preview-GGUF/NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf}
B=${B:-/workspace/strata-nc/build-nc/strata-nemochonk}
L=$1; shift; mkdir -p runs
timeout ${TMO:-900} "$B" --model "$M" "$@" > runs/$L.txt 2>&1; echo "rc=$?" >> runs/$L.txt
grep -E "^\[nc\]   (GPU|Peer|Total)|Loaded in|^\| *[A-Za-z0-9]|ERROR|rc=|tok/s" runs/$L.txt | grep -v "Prompt tokens" | cut -c1-330

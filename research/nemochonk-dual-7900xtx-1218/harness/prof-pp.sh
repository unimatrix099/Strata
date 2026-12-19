#!/usr/bin/env bash
# prof-pp.sh LABEL NCHARS [engine args]: rocprofv3 kernel trace of one real-text prompt (one-shot engine, --gen 4)
source /workspace/mroc_llama_workspace/rocm-env.sh
M=/workspace/mroc_llama_workspace/llm-rig/models/NemoChonk-Nano-95B-A7B-Preview-GGUF/NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf
B=/workspace/strata-nc/build-nc/strata-nemochonk
L=$1; N=$2; shift 2
TXT=$(cat /workspace/strata-nc/docs/DETAILS.md /workspace/strata-nc/docs/SETTINGS.md /workspace/strata-nc/docs/AMD_HIP.md /workspace/strata-nc/docs/BATCHING.md | head -c $N)
rm -rf prof-$L; mkdir -p prof-$L
rocprofv3 --kernel-trace --stats -d prof-$L -o run -- "$B" --model "$M" --prompt "$TXT" --gen 4 "$@" > prof-$L-out.txt 2> prof-$L-err.txt
grep -E 'tok/s|Prefill|prefill' prof-$L-out.txt prof-$L-err.txt | tail -4 | cut -c1-200

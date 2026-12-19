#!/usr/bin/env bash
# llcmp.sh: Unsloth's 3-bit and 4-bit files in Unsloth's llama.cpp build: generation and prompt speed
cd /workspace/nc-work
G=/workspace/mroc_llama_workspace/llm-rig/models/NemoChonk-Nano-95B-A7B-Preview-GGUF
run() { ./unsloth/llsrv.sh $1 $2 | tail -1; echo "$1 (Unsloth llama.cpp): gen $(PORT=8082 python3 genbench.py ll-$1 2>&1 | tail -1)"; echo "  $(PORT=8082 timeout 900 python3 longctx.py 8000 ll-$1 2>&1 | tail -1 | cut -c1-150)"; }
run uq3 $G/UD-Q3_K_XL/NemoChonk-Nano-95B-A7B-Preview-UD-Q3_K_XL.gguf
run uq4 $G/UD-Q4_K_XL/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf
pkill -x llama-server

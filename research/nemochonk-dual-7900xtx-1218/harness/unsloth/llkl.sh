#!/usr/bin/env bash
# llkl.sh: KL divergence of Unsloth's 3-bit and 4-bit files against the original (BF16 dense, MXFP4 experts) with llama-perplexity
source /workspace/mroc_llama_workspace/rocm-env.sh
B=/workspace/mroc_llama_workspace/llm-rig/src/unsloth-llama-b13171-mix-8dc11a8
export LD_LIBRARY_PATH="$ROCM_PATH/lib:$B"
cd /workspace/nc-work/unsloth
G=/workspace/mroc_llama_workspace/llm-rig/models/NemoChonk-Nano-95B-A7B-Preview-GGUF
C="-dev ROCm1,ROCm0 -ts 24,20 -ngl 99 --n-cpu-moe 99 --moe-cache-mib 16000 --moe-cache-cpu-share 1.0 -t 16 -c 512 -b 512 -f evalset-plain.txt"
timeout 3000 $B/llama-perplexity -m $G/NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf $C --kl-divergence-base base.kld > kl-base.txt 2>&1; echo "base rc=$?"; grep -E 'Final estimate|tokens per second' kl-base.txt | tail -2
for q in "uq3 $G/UD-Q3_K_XL/NemoChonk-Nano-95B-A7B-Preview-UD-Q3_K_XL.gguf" "uq4 $G/UD-Q4_K_XL/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf"; do set -- $q
  timeout 3000 $B/llama-perplexity -m $2 $C --kl-divergence-base base.kld --kl-divergence > kl-$1.txt 2>&1; echo "$1 rc=$?"
  grep -E 'Mean    KLD|Same top p|Mean PPL\(Q\)|Mean PPL\(base\)|Maximum KLD|99.0%   KLD' kl-$1.txt
done

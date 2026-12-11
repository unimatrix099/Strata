#!/bin/sh
cd /workspace/qwen4-bench/gguf
E="STRATA_PF_F16=1 STRATA_ATTN_LANECELL=0 STRATA_Q4_OPT=1"
BENCH_MODE=all sh runq4b.sh final-6k 8092 2 $E --max-context 262144 --prefill 6144 > final-6k.out 2>&1
BENCH_MODE=all sh runq4b.sh final-8k 8093 2 $E --max-context 262144 --prefill 8192 > final-8k.out 2>&1

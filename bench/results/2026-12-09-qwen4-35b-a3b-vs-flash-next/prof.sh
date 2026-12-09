#!/bin/sh
# prof.sh LABEL ENV...   (env as NAME=VAL args)
L=$1; shift
env STRATA_Q4_PROFILE=1 "$@" timeout 600 /workspace/merge0229/build-q4lite-hip/strata-q4-lite --model /workspace/Strata/Strata-data/models/qwen4-35b-a3b/Qwen4-35B-A3B-Balanced.strata --ple-gguf /workspace/Strata/Strata-data/models/qwen4-35b-a3b/Qwen4-35B-A3B-PLE-Q4.gguf --mtp /workspace/Strata/Strata-data/models/qwen4-35b-a3b/Qwen4-35B-A3B-MTP.strata --spec 2 --device 1 --max-ctx 8192 --ids-file /workspace/qwen4-bench/lru.ids --gen 300 > /workspace/qwen4-bench/prof-$L.txt 2>&1
echo "== $L"; /bin/grep -E 'refused|RDNA23|plain decode|spec K=|IDENTICAL|SUMMARY' /workspace/qwen4-bench/prof-$L.txt | cut -c1-250

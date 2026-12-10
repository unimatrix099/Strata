#!/bin/sh
# one.sh N SPLIT [extra]: the pipeline in one process (back on card 1, front on card 0)
M=/workspace/Strata/Strata-data/models/qwen4-35b-a3b
E=/workspace/merge0229/build-q4lite-hip/strata-q4-lite
C="--model $M/Qwen4-35B-A3B-Balanced.strata --ple-gguf $M/Qwen4-35B-A3B-PLE-Q4.gguf --max-ctx 36000 --gen ${GEN:-200} --reps ${REPS:-2}"
B="--mtp $M/Qwen4-35B-A3B-MTP.strata --spec 2"
[ -n "$NOMTP" ] && B=""
n=$1; sp=$2; shift 2
timeout 900 $E $C $B --device 1 --ids-file p$n.ids --pipe-part one --pipe-front 0 --pipe-split $sp "$@" > one-$n-$sp.log 2>&1
echo rc=$?
grep -E "^pipe|error|failed" one-$n-$sp.log | cut -c1-220

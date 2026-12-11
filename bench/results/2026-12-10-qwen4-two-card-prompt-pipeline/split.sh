#!/bin/sh
# split.sh N: plain decode through the layer split (card 0 layers [0,22), card 1 the rest), against ref plain on card 1 (NOMTP)
M=/workspace/Strata/Strata-data/models/qwen4-35b-a3b
E=/workspace/merge0229/build-q4lite-hip/strata-q4-lite
C="--model $M/Qwen4-35B-A3B-Balanced.strata --ple-gguf $M/Qwen4-35B-A3B-PLE-Q4.gguf --max-ctx 36000 --gen ${GEN:-200} --reps ${REPS:-2}"
n=$1
timeout 900 $E $C --device 1 --ids-file p$n.ids --pipe-part split --pipe-front 0 --pipe-split 22 > split-$n.log 2>&1
grep -E "^pipe|error|failed" split-$n.log | cut -c1-220

#!/bin/sh
# run.sh ref N [extra]     |    run.sh pipe N SPLIT [extra]   (a = layers [0, SPLIT) on card 0, b = the rest + decode on card 1)
M=/workspace/Strata/Strata-data/models/qwen4-35b-a3b
E=/workspace/merge0229/build-q4lite-hip/strata-q4-lite
C="--model $M/Qwen4-35B-A3B-Balanced.strata --ple-gguf $M/Qwen4-35B-A3B-PLE-Q4.gguf --max-ctx 36000 --gen ${GEN:-200} --reps ${REPS:-2}"
B="--mtp $M/Qwen4-35B-A3B-MTP.strata --spec 2"
[ -n "$NOMTP" ] && B=""
mode=$1
if [ "$mode" = ref ]; then
  n=$2; shift 2
  timeout 900 $E $C $B --device 1 --ids-file p$n.ids --pipe-part ref "$@" > ref-$n.log 2>&1
  grep -E "^pipe|error|failed" ref-$n.log | cut -c1-220
else
  n=$2; sp=$3; shift 3
  F=/tmp/claude-1000/q4pipe.$$; rm -f $F $F.go; mkfifo $F $F.go
  timeout 900 $E $C --device 0 --vram-reserve-mib 3072 --usage-profile off --ids-file p$n.ids --pipe-part a --pipe-fifo $F --pipe-split $sp "$@" > pipe-a-$n-$sp.log 2>&1 &
  timeout 900 $E $C $B --device 1 --ids-file p$n.ids --pipe-part b --pipe-fifo $F --pipe-split $sp "$@" > pipe-b-$n-$sp.log 2>&1
  wait
  rm -f $F $F.go
  grep -E "^pipe|error|failed" pipe-a-$n-$sp.log pipe-b-$n-$sp.log | cut -c1-220
fi

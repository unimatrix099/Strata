#!/bin/bash
cd /workspace/ar1121
until /bin/grep -q "M2 DONE" m2.txt; do sleep 20; done
P=/workspace/Strata/engine/strata-ar1121-h
T="STRATA_PREFILL_TIMING=1 STRATA_DECODE_TIMING=1 STRATA_VERIFY_PROFILE=1"
( cd /workspace/Strata; E="STRATA_SCORES_THREAD=1 STRATA_TOPK_REF=1 LD_LIBRARY_PATH=/opt/rocm/lib"
  echo "== fused"; env $E STRATA_PARITY_FUSE=1 ./build-hip-prod/qsa_scores_gfx1100_parity --dec 2>&1 | /bin/grep -E "DEC cases|MISMATCH|differ|SELECT ctx=(8000|131075|240000) nq=(1|2|4) capacity=262144"
  echo "== two calls"; env $E ./build-hip-prod/qsa_scores_gfx1100_parity --dec 2>&1 | /bin/grep -E "DEC cases|MISMATCH|differ"
  echo "== full"; env $E ./build-hip-prod/qsa_scores_gfx1100_parity --full 2>&1 | tail -2 )
run() { ./exp.sh $1 $P "$T $2" "" 2 $3 | /bin/grep -E "CTX "; python3 prof.py $1 | awk '{print $1,$3,$5,$7,$9}' | paste - - ; }
run W-short "STRATA_SELECT_LONG_AT=100000000" 16000,32000,48000,64000
run W-fused "STRATA_SELECT_LONG_AT=0" 16000,32000,48000,64000
echo Q16 DONE

#!/bin/bash
cd /workspace/ar1121
until /bin/grep -q "Q12 DONE" q12.txt; do sleep 20; done
P=/workspace/Strata/engine/strata-ar1121-g
T="STRATA_PREFILL_TIMING=1 STRATA_DECODE_TIMING=1 STRATA_VERIFY_PROFILE=1"
( cd /workspace/Strata; for e in "STRATA_SP_CH=2048" "STRATA_SP_CH=8192" "STRATA_SL_GRID=96" "STRATA_SL_GRID=48" "STRATA_SL_QG=1" "STRATA_SL_QG=1 STRATA_SL_GRID=96 STRATA_SP_CH=8192"; do echo "== $e"; env $e STRATA_PARITY_FUSE=1 STRATA_SCORES_THREAD=1 STRATA_TOPK_REF=1 LD_LIBRARY_PATH=/opt/rocm/lib ./build-hip-prod/qsa_scores_gfx1100_parity --dec 2>&1 | /bin/grep -E "DEC cases|SELECT ctx=(8000|131075|240000) nq=(2|4) capacity=262144"; done )
run() { ./exp.sh $1 $P "$T $2" "" 2 8000,240000 | /bin/grep -E "CTX "; python3 prof.py $1 | awk '{print $1,$3,$5,$7,$9}' | paste - - ; }
run V-ch8192 "STRATA_SP_CH=8192"
run V-grid96 "STRATA_SL_GRID=96"
run V-grid96-ch8192 "STRATA_SL_GRID=96 STRATA_SP_CH=8192"
run V-qg "STRATA_SL_QG=1"
run V-long-ch8192 "STRATA_SELECT_FUSE=0 STRATA_SP_CH=8192"
run V-at0-grid96-ch8192 "STRATA_SL_GRID=96 STRATA_SP_CH=8192 STRATA_SELECT_LONG_AT=0"
echo Q13 DONE

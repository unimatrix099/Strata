#!/bin/bash
cd /workspace/ar1121
until /bin/grep -q "Q13 DONE" q13.txt; do sleep 20; done
( cd /workspace/Strata; for e in "STRATA_SL_GRID=48" "STRATA_SL_GRID=32" "STRATA_SL_GRID=24" "STRATA_SL_GRID=16" "STRATA_SL_GRID=48 STRATA_SP_CH=1024" "STRATA_SL_GRID=48 STRATA_SP_CH=512" "STRATA_SL_GRID=48 STRATA_SL_QG=1" "STRATA_SL_GRID=48 STRATA_SP_CH=4096"; do echo "== $e"; env $e STRATA_PARITY_FUSE=1 STRATA_SCORES_THREAD=1 STRATA_TOPK_REF=1 LD_LIBRARY_PATH=/opt/rocm/lib ./build-hip-prod/qsa_scores_gfx1100_parity --dec 2>&1 | /bin/grep -E "DEC cases|SELECT ctx=(8000|131075|240000) nq=(1|2|4) capacity=262144" | awk '{print $2,$3,$5,$6,$7}'; done )
echo Q14 DONE

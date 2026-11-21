#!/bin/bash
cd /workspace/ar1121
P=/workspace/Strata/engine/strata-ar1121-f
T="STRATA_PREFILL_TIMING=1 STRATA_DECODE_TIMING=1"
( cd /workspace/Strata; STRATA_PARITY_FUSE=1 STRATA_SCORES_THREAD=1 STRATA_TOPK_REF=1 LD_LIBRARY_PATH=/opt/rocm/lib ./build-hip-prod/qsa_scores_gfx1100_parity --dec 2>&1 | /bin/grep -v "^PASS" )
./exp.sh P2-long-prof $P "$T STRATA_VERIFY_PROFILE=1 STRATA_SELECT_FUSE=0" "" 2 8000,128000,240000 | /bin/grep -E "CTX "; python3 prof.py P2-long-prof | tail -12
./exp.sh P2-fuse-prof $P "$T STRATA_VERIFY_PROFILE=1" "" 2 8000,128000,240000 | /bin/grep -E "CTX "; python3 prof.py P2-fuse-prof | tail -12
./exp.sh P2-fuse-at0-prof $P "$T STRATA_VERIFY_PROFILE=1 STRATA_SELECT_LONG_AT=0" "" 2 8000,128000,240000 | /bin/grep -E "CTX "; python3 prof.py P2-fuse-at0-prof | tail -12
for i in 1 2; do
./exp.sh F2-long-$i $P "$T STRATA_SELECT_FUSE=0" "" 2 8000,128000,240000 | /bin/grep -E "CTX "
./exp.sh F2-fuse-$i $P "$T" "" 2 8000,128000,240000 | /bin/grep -E "CTX "
./exp.sh F2-fuse-at0-$i $P "$T STRATA_SELECT_LONG_AT=0" "" 2 8000,128000,240000 | /bin/grep -E "CTX "
done
echo Q12 DONE

#!/bin/bash
cd /workspace/ar1121
P=/workspace/Strata/engine/strata-ar1121-g
T="STRATA_PREFILL_TIMING=1 STRATA_DECODE_TIMING=1 STRATA_VERIFY_PROFILE=1"
run() { ./exp.sh $1 $P "$T $2" "" 2 $3 | /bin/grep -E "CTX "; python3 prof.py $1 | awk '{print $1,$3,$5,$7,$9}' | paste - - ; }
run V2-grid48 "STRATA_SL_GRID=48" 128000,240000
run V2-grid64 "STRATA_SL_GRID=64" 128000,240000
run V2-grid48-ch1024 "STRATA_SL_GRID=48 STRATA_SP_CH=1024" 128000,240000
run V2-at0-grid48-ch1024 "STRATA_SL_GRID=48 STRATA_SP_CH=1024 STRATA_SELECT_LONG_AT=0" 8000,32000
echo Q15 DONE

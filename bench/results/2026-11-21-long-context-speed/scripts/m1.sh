#!/bin/bash
cd /workspace/ar1121
P=/workspace/Strata/engine/strata-prod-1121b
T="STRATA_DECODE_TIMING=1"
./mexp.sh MS-serial-32k $P "$T" "" "" 32000 1,2,4,8
./mexp.sh MP-par8-32k $P "$T" "" "parallel=8" 32000 1,2,4,8
echo M1 DONE

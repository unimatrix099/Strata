#!/bin/bash
cd /workspace/ar1121
until /bin/grep -q "Q15 DONE" q15.txt; do sleep 20; done
P=/workspace/Strata/engine/strata-prod-1121b
T="STRATA_DECODE_TIMING=1"
C8="--conversation-cache-mib 40960 --conversation-cache-slots 8"
./mexp.sh MT-serial-32k $P "$T" "" "" 32000 1,2
./mexp.sh MT-serial-128k $P "$T" "" "" 128000 1,2,4,8
./mexp.sh MT-cache8-128k $P "$T" "$C8" "" 128000 1,2,4,8
./mexp.sh MT-par4-128k $P "$T" "$C8" "parallel=4" 128000 1,2,4
./mexp.sh MT-cache8-240k $P "$T" "$C8" "" 240000 1,2,4,8
./mexp.sh MT-serial-240k $P "$T" "" "" 240000 1,2,4,8
echo M2 DONE

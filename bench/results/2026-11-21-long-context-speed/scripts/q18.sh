#!/bin/bash
cd /workspace/ar1121
until /bin/grep -q "Q17 DONE" q17.txt; do sleep 20; done
O=/workspace/Strata/engine/strata-prod-1121b
T="STRATA_PREFILL_TIMING=1 STRATA_DECODE_TIMING=1"
./mexp.sh TT2-timing $O "$T STRATA_SPLIT_TIMING=1 STRATA_DRAFT_TIMING=1" "" "" 240000 1
./mexp.sh TT2-kvres0 $O "$T" "--kv-resident 0" "" 240000 1
./mexp.sh TT2-noprefetch $O "$T STRATA_KV_PREFETCH=UNSET" "" "" 240000 1
echo Q18 DONE

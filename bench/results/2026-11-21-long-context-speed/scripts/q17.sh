#!/bin/bash
cd /workspace/ar1121
O=/workspace/Strata/engine/strata-prod-1121b
P=/workspace/Strata/engine/strata-ar1121-h
T="STRATA_PREFILL_TIMING=1 STRATA_DECODE_TIMING=1"
./mexp.sh TT-240k $O "$T" "" "" 240000 1
VALIDATE=1 EXTRA_BENCH=1 ./exp.sh F3-new-1 $P "$T STRATA_SELECT_LONG_AT=32768" "" 2 8000,128000,240000 | /bin/grep -E "CTX |VALIDATE|needles|MISS|median"
EXTRA_BENCH=1 ./exp.sh F3-old-1 $O "$T" "" 2 8000,128000,240000 | /bin/grep -E "CTX |median"
for i in 2 3; do
./exp.sh F3-new-$i $P "$T STRATA_SELECT_LONG_AT=32768" "" 2 8000,128000,240000 | /bin/grep -E "CTX "
./exp.sh F3-old-$i $O "$T" "" 2 8000,128000,240000 | /bin/grep -E "CTX "
done
echo Q17 DONE

#!/usr/bin/env bash
# sweep.sh BASE_LABEL "base args" "label:args" ... ; quick bench per variant
cd /workspace/nc-work; BL=$1; BASE=$2; shift 2
for v in "$@"; do L=${v%%:*}; A=${v#*:}; ./serve.sh $BL-$L $BASE $A >/dev/null || { echo "$L: server failed"; tail -3 runs/srv-$BL-$L.txt; continue; }; python3 bench.py $BL-$L ${MODE---quick} | grep SUMMARY; done

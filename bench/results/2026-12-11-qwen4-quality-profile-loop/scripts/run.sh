#!/bin/sh
# run.sh LABEL [drive.py options: --set K=V, --arg "--flag v", --mode, --reps]: one arm of the research loop -> results.txt
L=$1; shift
cd /workspace/qwen4-bench/loop
/workspace/Strata/.venv/bin/python drive.py base.json out-$L "$@" > out-$L.txt 2>&1
echo "$L $* :: $(grep SUMMARY out-$L.txt)" | tee -a results.txt

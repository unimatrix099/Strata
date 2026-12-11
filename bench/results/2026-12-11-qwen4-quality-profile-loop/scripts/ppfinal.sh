#!/bin/sh
cd /workspace/qwen4-bench/loop
P=/workspace/Strata/.venv/bin/python
F="--set STRATA_ATTN_LANECELL=0 --set STRATA_Q4_OPT=1"
$P ppcheck.py base.json fref $F --arg "--short-read 100000"
$P ppcheck.py base.json final $F --arg "--prefill 6144" --ref ppcheck-fref.json
$P ppcheck.py base.json final-pf12k $F --ref ppcheck-fref.json

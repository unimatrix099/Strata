#!/bin/sh
cd /workspace/qwen4-bench/loop
P=/workspace/Strata/.venv/bin/python
$P ppcheck.py base.json q4-newdefault --set STRATA_PF_F16=- --set STRATA_ATTN_LANECELL=0 --set STRATA_Q4_OPT=1 --arg "--prefill 6144" --ref ppcheck-fref.json
$P ppcheck.py q38.json q38-newdefault --ref ppcheck-q38-ref.json
$P garble.py q38.json q38-newdefault 2>&1 | tail -2

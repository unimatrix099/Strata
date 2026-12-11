#!/bin/sh
cd /workspace/qwen4-bench/loop
P=/workspace/Strata/.venv/bin/python
$P garble.py q38.json q38-default 2>&1 | tail -4
$P ppcheck.py q38.json q38-ref --arg "--short-read 100000"
$P ppcheck.py q38.json q38-default --ref ppcheck-q38-ref.json
$P ppcheck.py q38.json q38-f16off --set STRATA_PF_F16=0 --ref ppcheck-q38-ref.json
$P ppcheck.py q38.json q38-f16one --set STRATA_PF_F16=1 --ref ppcheck-q38-ref.json

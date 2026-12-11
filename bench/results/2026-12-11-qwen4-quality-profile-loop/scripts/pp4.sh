#!/bin/sh
cd /workspace/qwen4-bench/loop
P=/workspace/Strata/.venv/bin/python
F="--set STRATA_ATTN_LANECELL=0 --set STRATA_Q4_OPT=1"
$P ppcheck.py base.json q4-nowmma $F --set STRATA_PF_F16=0 --set STRATA_GFX11_WMMA_DEFAULTS=0 --ref ppcheck-fref.json
$P ppcheck.py base.json q4-nofused $F --set STRATA_PF_F16=0 --set STRATA_GFX11_WMMA_DEFAULTS=0 --set STRATA_PF_FUSED=0 --set STRATA_QFUSE=0 --set STRATA_HIP_WMMA=0 --set STRATA_PA_FAST=0 --ref ppcheck-fref.json
$P ppcheck.py base.json q4-fref-b $F --arg "--short-read 100000" --arg "--kv fp16" --ref ppcheck-fref.json

#!/bin/sh
cd /workspace/qwen4-bench/q38
sh run38b.sh reg-def 8094 2 > reg-def.out 2>&1
sh run38b.sh reg-fix 8095 2 STRATA_PF_F16=1 > reg-fix.out 2>&1
sh run38b.sh reg-fix-lc 8096 2 STRATA_PF_F16=1 STRATA_ATTN_LANECELL=0 > reg-fix-lc.out 2>&1

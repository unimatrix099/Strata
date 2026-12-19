#!/usr/bin/env bash
# benchx.sh: grouped-expert micro-benchmark on card 1 with a per-kernel split
source /workspace/mroc_llama_workspace/rocm-env.sh
cd /workspace/nc-work; rm -rf prof-bx; mkdir prof-bx
NC_BENCH_EXPERT=1 rocprofv3 --kernel-trace -d prof-bx -o run -- /workspace/strata-nc/build-nc/nc_unit_test 2>&1 | grep bench
python3 - <<'P'
import sqlite3
c=sqlite3.connect('/workspace/nc-work/prof-bx/run_results.db')
for r in c.execute("select substr(name,19,26),count(*),avg(duration)/1e6,min(duration)/1e6 from kernels where name like '%mxfp4%' or name like '%w2_%' group by 1"): print('  %-28s %3dx avg %.3f ms min %.3f ms'%r)
P

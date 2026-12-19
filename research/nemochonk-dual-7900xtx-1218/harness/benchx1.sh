#!/usr/bin/env bash
# benchx1.sh [env...]: single-token expert kernels on cold weights (card 1), per-kernel durations from a kernel trace
source /workspace/mroc_llama_workspace/rocm-env.sh
cd /workspace/nc-work; rm -rf prof-bx1; mkdir prof-bx1
env "$@" NC_BENCH_EXPERT1=1 rocprofv3 --kernel-trace -d prof-bx1 -o run -- /workspace/strata-nc/build-nc/nc_unit_test 2>&1 | grep bench | tail -1
python3 - <<'P'
import sqlite3,statistics as st
c=sqlite3.connect('/workspace/nc-work/prof-bx1/run_results.db')
for nm in ('w1_act_batched','w2_accum_batched'):
    v=[r[0]/1e3 for r in c.execute(f"select duration from kernels where name like '%{nm}%'")]
    v=v[len(v)//4:]
    print(f'  {nm:18s} n={len(v)} median {st.median(v):5.2f} us  p10 {sorted(v)[len(v)//10]:5.2f}  p90 {sorted(v)[len(v)*9//10]:5.2f}   -> 7.9 MB at {7.9e3/st.median(v):4.0f} GB/s, minus 3.3 us fixed {7.9e3/(st.median(v)-3.3):4.0f} GB/s')
P

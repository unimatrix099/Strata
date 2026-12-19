#!/usr/bin/env bash
# prof-gen.sh LABEL MTP: kernel trace of 200 generated tokens; prints the expert kernels' mean time per launch
source /workspace/mroc_llama_workspace/rocm-env.sh
M=/workspace/mroc_llama_workspace/llm-rig/models/NemoChonk-Nano-95B-A7B-Preview-GGUF/NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf
L=$1; rm -rf prof-g-$L; mkdir prof-g-$L
rocprofv3 --kernel-trace -d prof-g-$L -o run -- /workspace/strata-nc/build-nc/strata-nemochonk --model $M --chat "${PROMPT:-Write a detailed essay about the history and impact of the printing press.}" --gen ${GEN:-200} --gpu-ids 1 --peer-device 0 --peer-reserve-gb 1.5 --mtp $2 --mtp-head-rows 131072 --dense-q8 1 --ctx 131072 --chunk 1024 --cpu-threads 12 > prof-g-$L-out.txt 2> prof-g-$L-err.txt
grep -E 'tg:' prof-g-$L-err.txt | cut -c1-110
python3 - <<P
import sqlite3
c=sqlite3.connect('/workspace/nc-work/prof-g-$L/run_results.db')
for r in c.execute("select agent_abs_index,substr(name,19,26),count(*)/200.0,avg(duration)/1e3,sum(duration)/1e6/200 from kernels where name like '%mxfp4%' group by 1,2 order by 1,2"): print('  card %d %-26s %5.1f/tok %6.1f us  %.3f ms/tok'%r)
for r in c.execute("select agent_abs_index,sum(duration)/1e6/200 from kernels group by 1"): print('  card %d total kernel %.2f ms/tok'%r)
P

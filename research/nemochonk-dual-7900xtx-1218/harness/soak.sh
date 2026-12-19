#!/usr/bin/env bash
# soak.sh: candidate build under production settings on port 8090, then soak.py; on a timeout, record the stuck process
cd /workspace/nc-work; source /workspace/mroc_llama_workspace/rocm-env.sh
B=/workspace/strata-prod/nemochonk/bin/$(cat soak-candidate.txt)
B=$B ./serve.sh soak --gpu-ids 1 --peer-device 0 --peer-reserve-gb 1.5 --mtp 1 --mtp-head-rows 131072 --dense-q8 1 --ctx 131072 --chunk 1024 --cpu-threads 12 --temp 1.0 --top-p 1.0 --min-p 0.005 --reasoning high || exit 1
python3 soak.py; rc=$?
if [ $rc -eq 2 ]; then
  P=$(ps -eo pid,stat,comm | awk '$3=="strata-nemochon" && $2!~/^Z/{print $1}' | head -1)
  echo "== stuck process $P"; rocm-smi --showuse 2>/dev/null | grep 'GPU use'
  for pass in 1 2; do echo "-- thread snapshot $pass"; for t in /proc/$P/task/*; do echo "$(basename $t) $(awk '{print $3, "utime", $14, "stime", $15}' $t/stat) syscall: $(cut -c1-60 $t/syscall 2>/dev/null) comm: $(cat $t/comm)"; done; sleep 5; done
  tail -5 runs/srv-soak.txt | cut -c1-200
  echo "(server left running for inspection)"
else
  pkill -x strata-nemochon
fi
echo "soak rc=$rc"

#!/usr/bin/env bash
# klset.sh LABEL MODEL [engine args]: next-token logits of the evaluation set (16 texts, every 64 tokens) for one configuration
source /workspace/mroc_llama_workspace/rocm-env.sh
cd /workspace/nc-work/unsloth; L=$1; M=$2; shift 2
timeout 1800 /workspace/strata-nc/build-nc/strata-nemochonk --model "$M" --gpu-ids 1 --peer-device 0 --peer-reserve-gb 1.5 --ctx 8192 --cpu-threads 12 --mtp 0 \
  --logits-batch evalset.txt --logits-out logits-$L.bin --logits-step 64 "$@" > run-$L.txt 2>&1
grep -E 'logits-batch|ERROR|Loaded in' run-$L.txt | cut -c1-160; ls -la logits-$L.bin | awk '{print $5/1048576/1" records"}'

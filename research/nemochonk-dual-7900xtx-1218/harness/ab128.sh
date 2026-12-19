#!/usr/bin/env bash
# ab128.sh: 128K prompt A/B of the indexer switches on one build
cd /workspace/nc-work
A="--gpu-ids 1 --peer-device 0 --peer-reserve-gb 1.5 --mtp 1 --mtp-head-rows 131072 --dense-q8 1 --ctx 262144 --chunk 1024 --cpu-threads 12"
for cfg in "1 1" "1 0" "0 0" "1 1" "0 0"; do
  set -- $cfg
  NC_HIP_WMMA=$1 NC_IDX_SAMPLE=$2 ./serve.sh ab-w$1-s$2 $A > /dev/null
  echo "wmma=$1 sample=$2: $(python3 longctx.py 125000 ab | tail -1)"
done

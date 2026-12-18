#!/usr/bin/env bash
# exp.sh LABEL [extra engine args]: no-MTP and MTP greedy generation speed for the current build (peer + dense-q8)
cd /workspace/nc-work; L=$1; shift
BASE="--gpu-ids 1 --peer-device 0 --peer-reserve-gb 1.5 --dense-q8 1 --ctx 65536 --cpu-threads 12"
./serve.sh $L-n $BASE "$@" >/dev/null || { echo "$L: server failed"; tail -3 runs/srv-$L-n.txt; exit 1; }
python3 genbench.py $L-nomtp
[ "${NOMTP_ONLY:-0}" = 1 ] && exit 0
./serve.sh $L-m $BASE --mtp 1 "$@" >/dev/null || { echo "$L: mtp server failed"; exit 1; }
python3 genbench.py $L-mtp

#!/bin/sh
# go.sh NAME PARALLEL REPLICAS "C list"
NAME=$1; PAR=$2; REP=$3; CL=$4
python3 -I - "$NAME" "$PAR" "$REP" <<'PY'
import json,sys
n,par,rep=sys.argv[1],int(sys.argv[2]),int(sys.argv[3])
c=json.load(open('/workspace/merge0229/bench/results/2026-12-09-qwen4-35b-a3b-vs-flash-next/qwen4-balanced-rep2.json'))
c['port']=8084; c['log']=f'/workspace/qwen4-bench/par/engine-{n}.log'
a=c['args']; a[a.index('--max-ctx')+1]='32768'
if par>1: c['parallel']=par; a+=['--parallel',str(par)]
if rep==1: c.pop('replicas'); c['gpu']=[1]; i=a.index('--vram-reserve'); del a[i:i+2]
json.dump(c,open(f'/workspace/qwen4-bench/par/{n}.json','w'),indent=1)
PY
cd /workspace/merge0229/terminal
setsid /workspace/Strata/.venv/bin/python serve/server.py --engine strata --config /workspace/qwen4-bench/par/$NAME.json --port 8084 > /workspace/qwen4-bench/par/server-$NAME.log 2>&1 &
SP=$!
for i in $(seq 1 120); do curl -s -m 3 http://127.0.0.1:8084/health | /bin/grep -q '"loaded": true' && break; sleep 5; done
for c in $CL; do /workspace/Strata/.venv/bin/python /workspace/merge0229/bench/results/2026-12-09-qwen4-35b-a3b-vs-flash-next/conc.py 8084 $NAME-c$c $c 2; done
E=$(ps -eo pid,args | /bin/grep -E "^ *[0-9]+ /workspace/merge0229/build-q4lite-hip/strata-q4-lite" | awk '{print $1}')
kill $SP $E 2>/dev/null; sleep 8

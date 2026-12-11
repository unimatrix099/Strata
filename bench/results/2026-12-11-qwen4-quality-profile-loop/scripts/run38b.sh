#!/bin/sh
# run38.sh LABEL PORT PIPELINE_WINDOWS [NAME=VAL env ...]: Qwen3.8 Flash-Next decode bench (8 prompts x 2, 384 tokens) on the merged engine
L=$1; PORT=$2; PW=$3; shift 3
W=/workspace/qwen4-bench/q38
/workspace/Strata/.venv/bin/python -I - "$L" "$PORT" "$PW" "$@" <<'PY'
import json,sys
l,port,pw,extra=sys.argv[1],int(sys.argv[2]),sys.argv[3],sys.argv[4:]
c=json.load(open('/workspace/merge0229/bench/results/2026-12-09-qwen4-35b-a3b-vs-flash-next/swift-merged-fd0.json'))
c['port']=port; c['log']=f'/workspace/qwen4-bench/q38/engine-{l}.log'
a=c['args']; a[a.index('--pipeline-windows')+1]=pw
for e in extra:
    k,v=e.split('=',1); c['env'][k]=v
json.dump(c,open(f'/workspace/qwen4-bench/q38/{l}.json','w'),indent=1)
PY
cd /workspace/merge0229/terminal
setsid /workspace/Strata/.venv/bin/python serve/server.py --engine strata --config $W/$L.json --port $PORT > $W/server-$L.log 2>&1 &
SP=$!
for i in $(seq 1 180); do curl -s -m 3 http://127.0.0.1:$PORT/health | grep -q '"loaded": true' && break; sleep 5; done
/workspace/Strata/.venv/bin/python /workspace/merge0229/bench/results/2026-12-09-qwen4-35b-a3b-vs-flash-next/bench.py $PORT $L 2 all | grep -iE "decode|prefill"
E=$(ps -eo pid,args | grep -E "^ *[0-9]+ /workspace/merge0229/build-hip-fn/strata" | awk '{print $1}')
kill $SP $E 2>/dev/null; sleep 10

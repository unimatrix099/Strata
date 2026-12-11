#!/bin/sh
# serve.sh LABEL PORT [engine args...]: start the server with the Balanced config on card 1 plus the given engine args, run pipe_serve.py, stop it
L=$1; PORT=$2; shift 2
D=/workspace/merge0229/bench/results/2026-12-10-qwen4-pipeline-serve
W=/workspace/qwen4-bench/pipe-serve; mkdir -p $W
/workspace/Strata/.venv/bin/python -I - "$L" "$PORT" "$@" <<'PY'
import json,sys
l,port,extra=sys.argv[1],int(sys.argv[2]),sys.argv[3:]
c=json.load(open('/workspace/merge0229/bench/results/2026-12-09-qwen4-35b-a3b-vs-flash-next/qwen4-balanced.json'))
c['port']=port; c['log']=f'/workspace/qwen4-bench/pipe-serve/engine-{l}.log'
a=c['args']; a[a.index('--max-ctx')+1]='65536'; a+=extra
json.dump(c,open(f'/workspace/qwen4-bench/pipe-serve/{l}.json','w'),indent=1)
PY
cd /workspace/merge0229/terminal
setsid /workspace/Strata/.venv/bin/python serve/server.py --engine strata --config $W/$L.json --port $PORT > $W/server-$L.log 2>&1 &
SP=$!
for i in $(seq 1 120); do curl -s -m 3 http://127.0.0.1:$PORT/health | grep -q '"loaded": true' && break; sleep 5; done
/workspace/Strata/.venv/bin/python $D/pipe_serve.py $PORT $L
E=$(ps -eo pid,args | grep -E "^ *[0-9]+ /workspace/merge0229/build-q4lite-hip/strata-q4-lite" | awk '{print $1}')
kill $SP $E 2>/dev/null; sleep 8

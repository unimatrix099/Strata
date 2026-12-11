#!/bin/sh
# withserver.sh CONFIG PORT LOG -- CMD...: start the server on CONFIG, wait until loaded, run CMD, stop server + engine by PID
CFG=$1; PORT=$2; LOG=$3; shift 4
cd /workspace/merge0229/terminal
setsid /workspace/Strata/.venv/bin/python serve/server.py --engine strata --config $CFG --port $PORT > $LOG 2>&1 &
SP=$!
for i in $(seq 1 240); do curl -s -m 3 http://127.0.0.1:$PORT/health | grep -q '"loaded": true' && break; sleep 5; done
"$@"
E=$(ps -eo pid,args | grep -E "^ *[0-9]+ /workspace/merge0229/build-(hip-q4/strata|q4lite-hip/strata-q4-lite) " | awk '{print $1}')
kill $SP $E 2>/dev/null; sleep 8

#!/bin/sh
# runq4.sh LABEL PORT PIPELINE_WINDOWS [NAME=VAL env | --flag value ...]: Qwen4-35B-A3B UD-Q4_K_M on the main engine (q4_lite build),
# layer split over both cards, decode bench (bench.py decode: 8 prompts x 2, 384 tokens) - same harness as Qwen3.8 (run38.sh) and q4-lite
L=$1; PORT=$2; PW=$3; shift 3
W=/workspace/qwen4-bench/gguf
/workspace/Strata/.venv/bin/python -I - "$L" "$PORT" "$PW" "$@" <<'PY'
import json,sys
l,port,pw,extra=sys.argv[1],int(sys.argv[2]),sys.argv[3],sys.argv[4:]
c=json.load(open('/workspace/merge0229/bench/results/2026-12-09-qwen4-35b-a3b-vs-flash-next/swift-merged-fd0.json'))
D='/workspace/Strata/Strata-data/models/qwen4-gguf'
c['exe']='/workspace/merge0229/build-hip-q4/strata'
c['model_name']='qwen4-35b-a3b-ud-q4_k_m'
c['tokenizer']=D+'/pack-trunk40/tokenizer'
c['port']=port; c['log']=f'/workspace/qwen4-bench/gguf/engine-{l}.log'
a=["--pack",D+"/pack-trunk40","--native",D+"/qwen4-35b-a3b-trunk40.gguf","--native-dense-gguf",D+"/qwen4-35b-a3b-trunk40.gguf",
   "--ple-gguf",D+"/q4km-ple.gguf","--expert-profile",D+"/expert-profile.bin","--expert-cache","auto",
   "--prefill","12288","--spec","3","--spec-min-p","0.7","--mtp",D+"/mtp-rt","--max-context","65536","--kv","int8",
   "--vram-reserve-mib","700","--vram-reserve-later-mib","2048","--pipeline-windows",pw,"--ple-io","ram"]
env={}
if 'NOMTP' in extra:   # no drafter: plain decode (and no lookup drafts)
    extra=[e for e in extra if e!='NOMTP']
    for f in ('--mtp','--spec-min-p'):
        j=a.index(f); del a[j:j+2]
    a[a.index('--spec')+1]='2'   # a native pack needs --spec >= 2 (lookup drafts without the draft layer)
if 'ONECARD' in extra:   # card 1 alone, no layer split
    extra=[e for e in extra if e!='ONECARD']
    c['gpu']=[1]; c.pop('layer_split',None); c.pop('gpus_asked',None)
i=0
while i<len(extra):
    e=extra[i]
    if e.startswith('--'):
        if e in a: a[a.index(e)+1]=extra[i+1]
        else: a+=[e,extra[i+1]]
        i+=2; continue
    k,v=e.split('=',1); env[k]=v; i+=1
c['args']=a; c['env'].update(env)
json.dump(c,open(f'/workspace/qwen4-bench/gguf/{l}.json','w'),indent=1)
PY
cd /workspace/merge0229/terminal
setsid /workspace/Strata/.venv/bin/python serve/server.py --engine strata --config $W/$L.json --port $PORT > $W/server-$L.log 2>&1 &
SP=$!
for i in $(seq 1 180); do curl -s -m 3 http://127.0.0.1:$PORT/health | grep -q '"loaded": true' && break; sleep 5; done
curl -s -m 300 http://127.0.0.1:$PORT/v1/chat/completions -H 'Content-Type: application/json' -d '{"messages":[{"role":"user","content":"What is the capital of France, and what river runs through it? Two short sentences."}],"max_tokens":400,"temperature":0}' | python3 -I -c "import sys,json; m=json.load(sys.stdin)['choices'][0]['message']; print('ANSWER:', (m.get('content') or '')[-300:].replace(chr(10),' '))"
/workspace/Strata/.venv/bin/python /workspace/merge0229/bench/results/2026-12-09-qwen4-35b-a3b-vs-flash-next/bench.py $PORT $L 2 ${BENCH_MODE:-decode} | grep -iE "decode|prefill"
E=$(ps -eo pid,args | grep -E "^ *[0-9]+ /workspace/merge0229/build-hip-q4/strata" | awk '{print $1}')
kill $SP $E 2>/dev/null; sleep 10

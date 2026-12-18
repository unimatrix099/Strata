#!/usr/bin/env python3
# greedy-cmp.py LABEL [engine args...]: run the Strata engine one-shot on each reference prompt, compare text with llama.cpp
import json,subprocess,sys,os
ref=json.load(open('ref-llama.json')); label=sys.argv[1]; extra=sys.argv[2:]
env=dict(os.environ)
M='/workspace/mroc_llama_workspace/llm-rig/models/NemoChonk-Nano-95B-A7B-Preview-GGUF/NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf'
B=os.environ.get('B','/workspace/strata-nc/build-nc/strata-nemochonk')
res=[]
for r in ref:
    p=subprocess.run([B,'--model',M,'--prompt',r['prompt'],'--gen','64',*extra],capture_output=True,text=True,timeout=900)
    out=p.stdout
    # generated text = stdout without [nc] lines
    text='\n'.join(l for l in out.split('\n') if not l.startswith('[nc]'))
    a=text.strip(); b=r['text'].strip()
    n=0
    while n<min(len(a),len(b)) and a[n]==b[n]: n+=1
    res.append({'prompt':r['prompt'],'text':text,'common_chars':n,'ref_len':len(b)})
    print(f"{n:4d}/{len(b):4d} chars same | {a[max(0,n-20):n+40]!r}", flush=True)
json.dump(res,open(f'runs/greedy-{label}.json','w'),indent=1)

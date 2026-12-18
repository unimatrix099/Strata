#!/usr/bin/env python3
"""bench.py LABEL [--quick] : real-text benchmark through the HTTP server (port $PORT, default 8090).
Generation: 4 prompts x 256 tokens, greedy and sampled (temp 1.0). Prompts: real prose at ~1K/4K/16K tokens (fresh nonce each)."""
import json,sys,os,time,urllib.request,random,hashlib
port=os.environ.get('PORT','8090'); label=sys.argv[1]; quick='--quick' in sys.argv
def call(msgs,max_tokens,temp,seed=1):
    body={"messages":msgs,"max_tokens":max_tokens,"temperature":temp,"reasoning_effort":"none","seed":seed,"top_p":1.0,"min_p":0.005}
    r=urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions",json.dumps(body).encode(),{"Content-Type":"application/json"})
    t=time.time(); j=json.load(urllib.request.urlopen(r,timeout=1200)); j['wall']=time.time()-t; return j
GEN=["Write a detailed essay about the history and impact of the printing press.",
     "Write a Python class implementing an LRU cache with get and put, with type hints, docstrings and a small test.",
     "Explain how a transformer neural network processes a sentence, step by step, for a technical reader.",
     "Write a short story about a lighthouse keeper who discovers a message in a bottle."]
docs='/workspace/strata-nc/docs/'
corpus=''.join(open(docs+f,errors='ignore').read() for f in ['DETAILS.md','SETTINGS.md','AMD_HIP.md','BATCHING.md'])
def doc(nchars,off): return corpus[off:off+nchars]
res={'label':label,'gen':[],'pp':[]}
texts={}
for temp in ([0.0] if quick else [0.0,1.0]):
    for i,p in enumerate(GEN):
        j=call([{"role":"user","content":p}],256,temp,seed=7+i); t=j['timings']
        txt=j['choices'][0]['message']['content']
        res['gen'].append({'temp':temp,'i':i,'tps':t['predicted_per_second'],'n':t['predicted_n'],'hit':t['vram_hit_pct'],'mtp':t['mtp_accept_pct'],'pp_tps':t['prompt_per_second'],'pp_n':t['prompt_n'],'sha':hashlib.sha1(txt.encode()).hexdigest()[:10],'text':txt})
        print(f"gen temp={temp} #{i}: {t['predicted_n']} tok @ {t['predicted_per_second']:.1f} t/s  hit {t['vram_hit_pct']:.1f}%  mtp {t['mtp_accept_pct']:.0f}%  sha {res['gen'][-1]['sha']}",flush=True)
random.seed(time.time())
for nchars in ([4500,18000] if quick else [4500,18000,72000]):
    for rep in range(1 if quick else 2):
        off=random.randrange(0,len(corpus)-nchars-1)
        j=call([{"role":"user","content":f"[{random.random()}] Summarize the key points of the following documentation in five sentences.\n\n"+doc(nchars,off)}],64,0.0); t=j['timings']
        res['pp'].append({'n':t['prompt_n'],'tps':t['prompt_per_second'],'tg':t['predicted_per_second'],'ttft':t['prompt_ms']/1000})
        print(f"prompt {t['prompt_n']} tok @ {t['prompt_per_second']:.0f} t/s ({t['prompt_ms']/1000:.2f} s)  then gen {t['predicted_per_second']:.1f} t/s",flush=True)
g0=[x['tps'] for x in res['gen'] if x['temp']==0.0]; g1=[x['tps'] for x in res['gen'] if x['temp']==1.0]
print(f"SUMMARY {label}: greedy {sum(g0)/len(g0):.1f} t/s"+(f" | sampled {sum(g1)/len(g1):.1f} t/s" if g1 else "")+" | prompts "+' '.join(f"{x['n']}:{x['tps']:.0f}" for x in res['pp']))
os.makedirs('runs',exist_ok=True); json.dump(res,open(f'runs/bench-{label}.json','w'),indent=1)

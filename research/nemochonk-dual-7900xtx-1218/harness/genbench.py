#!/usr/bin/env python3
"""genbench.py LABEL [max_tokens]: 4 greedy generation prompts, reasoning off. Prints mean tok/s and one sha over all texts."""
import json,sys,os,urllib.request,hashlib
port=os.environ.get('PORT','8090'); label=sys.argv[1]; mt=int(sys.argv[2]) if len(sys.argv)>2 else 256
GEN=["Write a detailed essay about the history and impact of the printing press.",
     "Write a Python class implementing an LRU cache with get and put, with type hints, docstrings and a small test.",
     "Explain how a transformer neural network processes a sentence, step by step, for a technical reader.",
     "Write a short story about a lighthouse keeper who discovers a message in a bottle."]
tps=[];h=hashlib.sha1();mtp=[];texts=[]
for rep in range(2):
  for i,p in enumerate(GEN):
    body={"messages":[{"role":"user","content":p}],"max_tokens":mt,"temperature":0,"reasoning_effort":"none"}
    r=urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions",json.dumps(body).encode(),{"Content-Type":"application/json"})
    j=json.load(urllib.request.urlopen(r,timeout=600)); t=j['timings']
    if rep==1: tps.append(t['predicted_per_second']); mtp.append(t['mtp_accept_pct']); h.update(j['choices'][0]['message']['content'].encode()); texts.append(j['choices'][0]['message']['content'])
print(f"{label}\t{sum(tps)/4:.1f}\t{'/'.join('%.0f'%x for x in tps)}\tmtp {sum(mtp)/4:.0f}%\tsha {h.hexdigest()[:10]}")
json.dump(texts,open(f'runs/gen-{label}.json','w'))

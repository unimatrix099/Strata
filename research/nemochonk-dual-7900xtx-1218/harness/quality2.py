#!/usr/bin/env python3
"""quality2.py LABEL : 150 generated mental-arithmetic problems (fixed seed), greedy, reasoning off. Hard enough that the
model misses some: a drop against the reference config shows numeric damage."""
import json,sys,os,urllib.request,random,re
port=os.environ.get('PORT','8090'); label=sys.argv[1]; random.seed(1234)
P=[]
for i in range(60):
    a=random.randint(100,999); b=random.randint(11,99); P.append((f"What is {a} * {b}? Reply with the number only.",a*b))
for i in range(50):
    a=random.randint(10,99); b=random.randint(10,99); c=random.randint(2,9); d=random.randint(10,99); P.append((f"What is ({a} + {b}) * {c} - {d}? Reply with the number only.",(a+b)*c-d))
for i in range(40):
    a=random.randint(1000,99999); b=random.randint(1000,99999); P.append((f"What is {a} + {b}? Reply with the number only.",a+b))
ok=0; miss=[]
for q,a in P:
    body={"messages":[{"role":"user","content":q}],"max_tokens":24,"temperature":0,"reasoning_effort":"none"}
    r=urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions",json.dumps(body).encode(),{"Content-Type":"application/json"})
    t=json.load(urllib.request.urlopen(r,timeout=300))['choices'][0]['message']['content']
    nums=re.findall(r'-?\d+',t.replace(',','').replace(' ',''))
    good=bool(nums) and int(nums[-1])==a; ok+=good
    if not good: miss.append((q,a,t))
print(f"QUALITY2 {label}: {ok}/{len(P)}  (mult {sum(1 for q,a,t in miss if '*' in q and '(' not in q)} missed of 60, expr {sum(1 for q,a,t in miss if '(' in q)} of 50, add {sum(1 for q,a,t in miss if '*' not in q)} of 40)")
json.dump(miss,open(f'runs/quality2-{label}.json','w'),indent=1)

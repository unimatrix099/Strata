#!/usr/bin/env python3
"""conc.py PORT LABEL C [reps]: C concurrent greedy 384-token requests (different prompts), aggregate + per-stream tok/s"""
import json,sys,time,threading,urllib.request,statistics as st
port,label,C=sys.argv[1],sys.argv[2],int(sys.argv[3]); reps=int(sys.argv[4]) if len(sys.argv)>4 else 2
P=["Write a short story (about 400 words) about a lighthouse keeper who finds a message in a bottle.",
"Write a Python implementation of an LRU cache class with get and put methods, O(1) each, with docstrings and a short usage example.",
"Explain how a refrigerator works to a 12-year-old, in about 300 words.",
"Write a polite email to a landlord asking to fix a broken heater, mentioning it has been a week.",
"Write a SQL query that finds the top 5 customers by total order value in 2025, with table definitions.",
"Give me 15 ideas for a weekend trip near Munich, one line each with why it is worth it.",
"Solve step by step: a train leaves at 9:40 at 84 km/h, another at 10:10 at 105 km/h on the same track; when does the second catch up?",
"Write a Rust function that parses a CSV line with quoted fields into a Vec<String>, with tests."]
def post(m,n):
    b={"messages":[{"role":"user","content":m}],"max_tokens":n,"temperature":0,"seed":1,"cache_prompt":False}
    return json.load(urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions",json.dumps(b).encode(),{"Content-Type":"application/json"}),timeout=3600))
post("Say hi.",16)
aggs=[];pers=[]
for r in range(reps):
    res=[None]*C
    def w(i):
        res[i]=post(P[(i+r)%8],384)
    t0=time.time(); th=[threading.Thread(target=w,args=(i,)) for i in range(C)]
    [t.start() for t in th]; [t.join() for t in th]; el=time.time()-t0
    toks=sum(x["usage"]["completion_tokens"] for x in res); aggs.append(toks/el)
    pers+= [x["timings"]["predicted_per_second"] for x in res]
print(label,"C=%d"%C,"aggregate %.1f tok/s (median of %d)"%(st.median(aggs),reps),"per-stream median %.1f"%st.median(pers),flush=True)

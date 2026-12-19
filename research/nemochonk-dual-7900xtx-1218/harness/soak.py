#!/usr/bin/env python3
"""soak.py: back-to-back mixed requests against the candidate build; every request has a deadline, long prompts carry a
hidden code that must come back.  Stops at the first timeout so the stuck process can be inspected."""
import json,sys,os,time,urllib.request,random,glob,socket
port=os.environ.get('PORT','8090')
files=sorted(glob.glob('/workspace/strata-nc/docs/**/*.md',recursive=True)+glob.glob('/workspace/strata-nc/*.md')+glob.glob('/workspace/strata-nc/bench/results/**/*.md',recursive=True))
corpus='\n\n'.join(open(f,errors='ignore').read() for f in files)
CPT=3.54
def call(content,max_tokens,temp,reason,deadline):
    body={"messages":[{"role":"user","content":content}],"max_tokens":max_tokens,"temperature":temp,"reasoning_effort":reason,"top_p":1.0,"min_p":0.005}
    r=urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions",json.dumps(body).encode(),{"Content-Type":"application/json"})
    t=time.time()
    try: j=json.load(urllib.request.urlopen(r,timeout=deadline)); j['wall']=time.time()-t; return j
    except (socket.timeout,TimeoutError) as e: return {'timeout':True,'wall':time.time()-t}
    except Exception as e: return {'error':repr(e)[:300],'wall':time.time()-t}
random.seed(20261219)
plan=[]
for rnd in range(8):
    plan += [('gen',0,256),('p5k',5000,64),('p25k',25000,64),('gen',0,200),('p60k',60000,100),('p5k',5000,200),('p125k',100000,64),('p25k',25000,128)]
GEN=["Write a detailed essay about the history and impact of the printing press.","Write a Python class implementing an LRU cache with tests.","Explain how a transformer processes a sentence, step by step.","Write a short story about a lighthouse keeper.","Summarise the causes of the French Revolution.","Explain TCP congestion control to an engineer."]
ok=0; t_all=time.time()
for n,(kind,ptok,mt) in enumerate(plan):
    temp=1.0 if n%3==1 else 0.0; reason='high' if n%5==2 else 'none'
    if kind=='gen':
        content=GEN[n%len(GEN)]+f" [{random.random()}]"; code=None; deadline=120
    else:
        nch=int(ptok*CPT); off=random.randrange(0,len(corpus)-nch-1); text=corpus[off:off+nch]
        code=random.randrange(100000,999999); mid=text.find('\n',len(text)//2)
        text=text[:mid]+f"\n\nNOTE FOR THE AUDIT: the vault access code is {code}.\n\n"+text[mid:]
        content=f"[{random.random()}] Below is a long set of documents. Somewhere inside is a note for the audit that states a vault access code. Read everything, then answer.\n\n"+text+"\n\nWhat is the vault access code? Give the number first, then one sentence on what the documents are about."
        deadline=max(180,int(ptok/1000*2.5)+180)     # about 4x the expected time
    if reason=='high': mt+=900
    j=call(content,mt,temp,reason,deadline)
    if 'timeout' in j: print(f"#{n} {kind}: TIMEOUT after {j['wall']:.0f}s (deadline {deadline}s) temp={temp} reasoning={reason}",flush=True); sys.exit(2)
    if 'error' in j: print(f"#{n} {kind}: ERROR {j['error']}",flush=True); sys.exit(3)
    t=j['timings']; msg=j['choices'][0]['message']; ans=(msg.get('content') or '')+' '+(msg.get('reasoning_content') or '')
    good=(code is None and t['predicted_n']>20) or (code is not None and str(code) in ans)
    ok+=good
    print(f"#{n:2d} {kind:6s} temp={temp} reas={reason:4s}: prompt {t['prompt_n']:6d} tok @ {t['prompt_per_second']:5.0f} t/s | gen {t['predicted_n']:3d} tok @ {t['predicted_per_second']:5.1f} t/s | {j['wall']:6.1f}s | {'OK' if good else 'BAD: '+ans[:80]!r}",flush=True)
print(f"SOAK DONE: {ok}/{len(plan)} good, {time.time()-t_all:.0f}s total")

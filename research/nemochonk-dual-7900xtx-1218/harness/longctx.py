#!/usr/bin/env python3
"""longctx.py TARGET_TOKENS [LABEL]: one long real-text prompt with a hidden fact in the middle; reports prompt/gen speed and recall. PORT env (8090)."""
import json,sys,os,time,urllib.request,random,glob
port=os.environ.get('PORT','8090'); target=int(sys.argv[1]); label=sys.argv[2] if len(sys.argv)>2 else str(target)
files=sorted(glob.glob('/workspace/strata-nc/docs/**/*.md',recursive=True)+glob.glob('/workspace/strata-nc/*.md')+glob.glob('/workspace/strata-nc/bench/results/**/*.md',recursive=True)+glob.glob('/workspace/strata-nc/research/**/*.md',recursive=True))
corpus='\n\n'.join(open(f,errors='ignore').read() for f in files)
def call(content,max_tokens):
    body={"messages":[{"role":"user","content":content}],"max_tokens":max_tokens,"temperature":0.0,"reasoning_effort":"none"}
    r=urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions",json.dumps(body).encode(),{"Content-Type":"application/json"})
    t=time.time()
    try: j=json.load(urllib.request.urlopen(r,timeout=3600))
    except urllib.error.HTTPError as e: return {'error':e.read().decode()[:400],'wall':time.time()-t}
    j['wall']=time.time()-t; return j
print(f"corpus {len(corpus)} chars from {len(files)} files",flush=True)
j=call(f"[{random.random()}] Reply OK.\n\n"+corpus[:60000],1); cpt=60000/j['timings']['prompt_n']
nchars=int(target*cpt); reps=nchars//len(corpus)+1
text=(corpus*reps)[:nchars] if nchars>len(corpus) else corpus[:nchars]
code=random.randrange(100000,999999); mid=len(text)//2; mid=text.find('\n',mid)
text=text[:mid]+f"\n\nNOTE FOR THE AUDIT: the vault access code is {code}.\n\n"+text[mid:]
print(f"chars/token {cpt:.2f}, sending {len(text)} chars (corpus repeated {reps}x)",flush=True)
j=call(f"[{random.random()}] Below is a long set of documents. Somewhere inside is a note for the audit that states a vault access code. Read everything, then answer with the code only.\n\n"+text+"\n\nWhat is the vault access code? Answer with the number only."+(" Then, on a new line, write a 150-word summary of what the documents are about." if os.environ.get("GEN") else ""),300 if os.environ.get("GEN") else 64)
if 'error' in j: print(f"RESULT {label}: ERROR after {j['wall']:.1f}s: {j['error']}"); sys.exit(1)
t=j['timings']; ans=j['choices'][0]['message']['content'].strip()
print(f"RESULT {label}: prompt {t['prompt_n']} tok @ {t['prompt_per_second']:.0f} t/s ({t['prompt_ms']/1000:.1f} s) | gen {t['predicted_n']} tok @ {t['predicted_per_second']:.1f} t/s | recall {'OK' if str(code) in ans else 'WRONG'} (code {code}, answer {ans[:60]!r})")
